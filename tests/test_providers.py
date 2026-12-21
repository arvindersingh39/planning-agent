"""OpenRouter / OpenAI-compatible support, against a mock HTTP transport. No network, no cost."""

from __future__ import annotations

import json
from pathlib import Path

import httpx2
import pytest

from planning_council.chat_backend import ChatBackend, parse_json_text
from planning_council.config import AgentConfig, CouncilConfig, ProviderConfig, load_config, load_dotenv
from planning_council.llm import AgentError, CallSpec
from planning_council.models import Comparison
from planning_council.routing import Router, doctor

from conftest import FakeLLM

CATALOG = {"data": [
    {"id": "google/gemini-x", "supported_parameters": ["structured_outputs", "response_format", "tools", "reasoning"],
     "top_provider": {"max_completion_tokens": 8000}, "pricing": {"prompt": "0.000001", "completion": "0.000004"}},
    {"id": "meta/llama-x", "supported_parameters": ["tools", "tool_choice"], "pricing": {"prompt": "0", "completion": "0"}},
    {"id": "tiny/plain", "supported_parameters": [], "pricing": {}},
]}


def completion(content=None, tool_args=None, finish="stop", cost=0.002):
    msg = {"role": "assistant", "content": content}
    if tool_args is not None:
        msg["tool_calls"] = [{"id": "c1", "type": "function", "function": {"name": "submit", "arguments": json.dumps(tool_args)}}]
        finish = "tool_calls"
    usage = {"prompt_tokens": 1200, "completion_tokens": 300, "prompt_tokens_details": {"cached_tokens": 200}}
    if cost is not None:
        usage["cost"] = cost
    return {"id": "gen-1", "model": "m", "choices": [{"message": msg, "finish_reason": finish}], "usage": usage}


class Server:
    def __init__(self, replies: list):
        self.replies = list(replies)
        self.posts: list[dict] = []
        self.headers: list[dict] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        if request.method == "GET" and request.url.path.endswith("/models"):
            return httpx2.Response(200, json=CATALOG)
        self.posts.append(json.loads(request.content))
        self.headers.append(dict(request.headers))
        reply = self.replies.pop(0)
        if isinstance(reply, tuple):
            return httpx2.Response(reply[0], text=reply[1])
        return httpx2.Response(200, json=reply)


def backend(server, monkeypatch, kind="openrouter"):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    p = ProviderConfig(kind=kind, base_url="https://openrouter.ai/api/v1", api_key_env="OPENROUTER_API_KEY")
    return ChatBackend("openrouter", p, client=httpx2.Client(transport=httpx2.MockTransport(server)), sleep=lambda s: None)


def spec(model, tools=(), content=None, effort="high", max_tokens=32000):
    return CallSpec("judge", AgentConfig(model=model, effort=effort, max_tokens=max_tokens, provider="openrouter"),
                    [{"type": "text", "text": "shared context", "cache_control": {"type": "ephemeral", "ttl": "1h"}}],
                    content or [{"type": "text", "text": "compare"}], Comparison, tools=tools)


def test_json_schema_mode_for_models_that_support_it(monkeypatch):
    s = Server([completion('{"reasoning": "r", "winner": "first"}')])
    res = backend(s, monkeypatch).run([spec("google/gemini-x", tools=("web_search",))])["judge"]
    assert res.output.winner == "first"
    body = s.posts[0]
    assert body["response_format"]["type"] == "json_schema" and body["response_format"]["json_schema"]["strict"]
    assert body["provider"] == {"require_parameters": True}
    assert body["plugins"] == [{"id": "web"}]
    assert body["reasoning"] == {"effort": "high"}
    assert body["max_tokens"] == 8000  # clamped to the model's output limit
    assert body["messages"][0]["content"][0]["cache_control"] == {"type": "ephemeral"}  # google/ uses cache markers
    assert s.headers[0]["authorization"] == "Bearer sk-or-test"
    assert res.usage.cost_usd == pytest.approx(0.002)  # cost as reported by OpenRouter
    assert res.usage.cache_read_tokens == 200


def test_tools_mode_with_nudge(monkeypatch):
    s = Server([completion("Let me think about it."), completion(tool_args={"reasoning": "r", "winner": "second"})])
    res = backend(s, monkeypatch).run([spec("meta/llama-x")])["judge"]
    assert res.output.winner == "second"
    first = s.posts[0]
    assert first["tools"][0]["function"]["name"] == "submit" and first["tool_choice"] == "required"
    assert "response_format" not in first and "reasoning" not in first
    assert "cache_control" not in json.dumps(first)  # meta/ models don't take cache markers
    assert s.posts[1]["messages"][-1]["content"].startswith("Now call the `submit` function")


def test_text_mode_parses_fenced_json_and_repairs_once(monkeypatch):
    s = Server([completion("not json at all"), completion('```json\n{"reasoning": "r", "winner": "tie"}\n```', cost=None)])
    res = backend(s, monkeypatch).run([spec("tiny/plain")])["judge"]
    assert res.output.winner == "tie"
    assert "matches this JSON schema" in s.posts[0]["messages"][1]["content"][-1]["text"]
    assert "was not valid" in s.posts[1]["messages"][-1]["content"]
    assert res.usage.cost_usd == pytest.approx(0.002)  # first reply's reported cost; second had none and free catalogue price


def test_400_on_structured_mode_falls_back_to_text(monkeypatch):
    s = Server([(400, "response_format not supported"), completion('{"reasoning": "r", "winner": "first"}')])
    res = backend(s, monkeypatch).run([spec("google/gemini-x")])["judge"]
    assert res.output.winner == "first"
    assert "response_format" not in s.posts[1]


def test_retries_rate_limits_then_errors_clearly(monkeypatch):
    s = Server([(429, "slow down"), completion('{"reasoning": "r", "winner": "first"}')])
    assert backend(s, monkeypatch).run([spec("google/gemini-x")])["judge"].output.winner == "first"
    with pytest.raises(AgentError, match="rejected the API key"):
        backend(Server([(401, "bad key")]), monkeypatch).run([spec("google/gemini-x")])
    with pytest.raises(AgentError, match="max_tokens"):
        backend(Server([completion("partial", finish="length")]), monkeypatch).run([spec("google/gemini-x")])


def test_pdf_becomes_file_part(monkeypatch):
    s = Server([completion('{"reasoning": "r", "winner": "first"}')])
    doc = {"type": "document", "title": "paper.pdf", "source": {"type": "base64", "media_type": "application/pdf", "data": "QUJD"}}
    backend(s, monkeypatch).run([spec("google/gemini-x", content=[doc, {"type": "text", "text": "compare"}])])
    part = s.posts[0]["messages"][1]["content"][0]
    assert part == {"type": "file", "file": {"filename": "paper.pdf", "file_data": "data:application/pdf;base64,QUJD"}}


def test_missing_key_is_reported(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    p = ProviderConfig(kind="openrouter", base_url="https://x/api/v1", api_key_env="OPENROUTER_API_KEY")
    with pytest.raises(AgentError, match="OPENROUTER_API_KEY"):
        ChatBackend("openrouter", p, client=httpx2.Client(transport=httpx2.MockTransport(Server([])))).run([spec("google/gemini-x")])


def test_parse_json_text():
    assert parse_json_text('Sure! {"a": 1} hope that helps') == {"a": 1}


# ---------------------------------------------------------------- config + routing


TOML = '''
[council]
provider = "openrouter"

[providers.local]
kind = "openai_compatible"
base_url = "http://localhost:11434/v1"

[agents.planner]
provider = "anthropic"
model = "claude-opus-5-5"

[agents.arbiter]
model = "google/gemini-x"

[[critics]]
name = "engineering"
model = "meta/llama-x"

[[critics]]
name = "math"
model = "google/gemini-x"

[[critics]]
name = "validity"
provider = "local"
model = "qwen-local"
'''


def test_config_providers_and_adaptation(tmp_path):
    f = tmp_path / "council.toml"
    f.write_text(TOML)
    cfg = load_config(f)
    assert cfg.provider_name(cfg.planner) == "anthropic"
    assert cfg.provider_name(cfg.arbiter) == "openrouter"
    assert cfg.providers["openrouter"].base_url == "https://openrouter.ai/api/v1"  # built-in default kept
    assert cfg.providers["local"].kind == "openai_compatible"
    math = next(c for c in cfg.critics if c.name == "math")
    assert math.tools == ["code_execution"]
    warnings = cfg.adapt_to_providers()
    assert math.tools == [] and any("code sandbox" in w for w in warnings)
    assert CouncilConfig.from_dict(cfg.to_dict()).providers["local"].base_url == "http://localhost:11434/v1"


def test_router_sends_each_agent_to_its_provider(tmp_path):
    f = tmp_path / "council.toml"
    f.write_text(TOML)
    cfg = load_config(f)
    a_calls, o_calls = [], []
    fake_a = FakeLLM({"x": lambda s: a_calls.append(s) or Comparison(reasoning="", winner="first")})
    fake_o = FakeLLM({"x": lambda s: o_calls.append(s) or Comparison(reasoning="", winner="second")})
    router = Router(cfg, backends={"anthropic": fake_a, "openrouter": fake_o})
    specs = [CallSpec("p", cfg.planner, [], [], Comparison, meta={"role": "x"}),
             CallSpec("a", cfg.arbiter, [], [], Comparison, meta={"role": "x"})]
    out = router.run(specs)
    assert out["p"].output.winner == "first" and out["a"].output.winner == "second"
    assert [s.key for s in a_calls] == ["p"] and [s.key for s in o_calls] == ["a"]


def test_preflight_catches_bad_model_ids_and_keys(tmp_path, monkeypatch):
    f = tmp_path / "council.toml"
    f.write_text(TOML.replace('model = "meta/llama-x"', 'model = "claude-opus-5-5"'))
    cfg = load_config(f)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    server = Server([])
    chat = ChatBackend("openrouter", cfg.providers["openrouter"], client=httpx2.Client(transport=httpx2.MockTransport(server)))
    router = Router(cfg, backends={"openrouter": chat, "local": FakeLLM({}), "anthropic": FakeLLM({})})
    with pytest.raises(AgentError, match="critic engineering: 'claude-opus-5-5' is not a model id"):
        router.preflight({"planner", "arbiter", "critic"})
    monkeypatch.delenv("OPENROUTER_API_KEY")
    with pytest.raises(AgentError, match="needs an API key"):
        router.preflight({"arbiter"})


def test_doctor_table(tmp_path, monkeypatch):
    f = tmp_path / "council.toml"
    f.write_text(TOML)
    cfg = load_config(f)
    cfg.adapt_to_providers()
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    chat = ChatBackend("openrouter", cfg.providers["openrouter"], client=httpx2.Client(transport=httpx2.MockTransport(Server([]))))
    local = ChatBackend("local", cfg.providers["local"],
                        client=httpx2.Client(transport=httpx2.MockTransport(lambda r: httpx2.Response(404))))
    lines = doctor(cfg, Router(cfg, backends={"openrouter": chat, "local": local}))
    table = "\n".join(lines)
    assert "| judge | google/gemini-x | openrouter | disputes | json schema | yes | - | set |" in table
    assert "| critic | meta/llama-x | openrouter | engineering | submit function |" in table
    assert "| critic | qwen-local | local | validity | JSON in text (validated) |" in table


def test_dotenv(tmp_path, monkeypatch):
    monkeypatch.delenv("PC_TEST_KEY", raising=False)
    monkeypatch.setenv("PC_EXISTING", "keep")
    f = tmp_path / ".env"
    f.write_text('# keys\nexport PC_TEST_KEY="abc123"\nPC_EXISTING=override\n')
    names = load_dotenv(f)
    import os
    assert os.environ["PC_TEST_KEY"] == "abc123" and os.environ["PC_EXISTING"] == "keep"
    assert names == ["PC_TEST_KEY"]
    monkeypatch.delenv("PC_TEST_KEY")


def test_default_model_and_use_everywhere(tmp_path):
    f = tmp_path / "council.toml"
    f.write_text('[council]\nprovider = "openrouter"\ndefault_model = "google/gemini-x"\n\n[agents.planner]\nmodel = "meta/llama-x"\n')
    cfg = load_config(f)
    assert cfg.planner.model == "meta/llama-x"  # explicit wins
    assert cfg.arbiter.model == cfg.triage.judge.model == "google/gemini-x"
    assert all(c.model == "google/gemini-x" for c in cfg.critics)
    assert next(c for c in cfg.critics if c.name == "math").lens  # defaults kept
    cfg.use_everywhere("openrouter", "tiny/plain")
    assert {a.model for _, a in cfg.all_agents()} == {"tiny/plain"}
    assert {cfg.provider_name(a) for _, a in cfg.all_agents()} == {"openrouter"}


# ---------------------------------------------------------------- models.toml

def test_models_file_overrides_council_and_infers_provider(tmp_path):
    (tmp_path / "council.toml").write_text(
        '[providers.local]\nkind = "openai_compatible"\nbase_url = "http://localhost:11434/v1"\n\n'
        '[agents.planner]\nmodel = "claude-opus-5-5"\n')
    (tmp_path / "models.toml").write_text(
        'default = "openai/gpt-6.3-astra"\nplanner = "anthropic/claude-opus-5.5"\n'
        'critic_math = "claude-opus-5-5"\ncritic_validity = "local:qwen3"\ntriage_judge = ""\n')
    cfg = load_config(tmp_path / "council.toml")  # models.toml found next to council.toml
    roles = {r: (cfg.provider_name(a), a.model) for r, a in cfg.all_agents()}
    assert roles["planner"] == ("openrouter", "anthropic/claude-opus-5.5")  # models.toml beats council.toml
    assert roles["critic math"] == ("anthropic", "claude-opus-5-5")
    assert roles["critic validity"] == ("local", "qwen3")
    assert roles["arbiter"] == roles["triage judge"] == ("openrouter", "openai/gpt-6.3-astra")  # empty -> default
    assert next(c for c in cfg.critics if c.name == "math").lens  # critic instructions untouched


def test_models_file_rejects_typos(tmp_path):
    (tmp_path / "models.toml").write_text('planer = "openai/gpt-6.3-astra"\n')
    with pytest.raises(ValueError, match="unknown role.*planer"):
        load_config(None, tmp_path / "models.toml")


def test_model_ref_parsing():
    from planning_council.config import default_providers, parse_model_ref
    p = default_providers()
    assert parse_model_ref("anthropic/claude-fable-5.2:batch", p) == ("openrouter", "anthropic/claude-fable-5.2:batch")
    assert parse_model_ref("claude-opus-5-5", p) == ("anthropic", "claude-opus-5-5")
    assert parse_model_ref("openrouter:openai/gpt-6.3-astra", p) == ("openrouter", "openai/gpt-6.3-astra")
    assert parse_model_ref("anthropic:claude-opus-5-5", p) == ("anthropic", "claude-opus-5-5")


def test_three_roles_cover_every_agent(tmp_path):
    (tmp_path / "models.toml").write_text(
        'planner = "anthropic/claude-opus-5.5"\ncritic = "google/gemini-helium"\njudge = "openai/gpt-6.3-astra"\n')
    cfg = load_config(None, tmp_path / "models.toml")
    roles = {r: a.model for r, a in cfg.all_agents()}
    assert roles["planner"] == roles["researcher"] == roles["triage card"] == "anthropic/claude-opus-5.5"
    assert roles["critic engineering"] == roles["critic validity"] == roles["critic math"] == "google/gemini-helium"
    assert roles["arbiter"] == roles["triage judge"] == "openai/gpt-6.3-astra"
    assert {cfg.provider_name(a) for _, a in cfg.all_agents()} == {"openrouter"}


# ---------------------------------------------------------------- tolerant replies (the GPT "missing title" failure)

BRIEF_NO_TITLE = {"goal": "Generate synthetic multi-timeframe series.", "non_goals": [], "complexity_budget": "small package",
                  "requirements": [{"id": "R1", "text": "Reproduce volatility clustering", "acceptance": "ACF of |r| matches"}],
                  "approaches": [], "chosen_approach": "rough vol", "rationale": "fits", "riskiest_assumption": "x",
                  "assumptions": [], "questions": []}


def brief_spec():
    from planning_council.models import Brief
    return CallSpec("brief", AgentConfig(model="google/gemini-x", provider="openrouter"),
                    [{"type": "text", "text": "ctx"}], [{"type": "text", "text": "write the brief"}], Brief)


def test_missing_minor_field_is_filled_not_fatal(monkeypatch):
    s = Server([completion(json.dumps(BRIEF_NO_TITLE))])
    res = backend(s, monkeypatch).run([brief_spec()])["brief"]
    assert res.output.title == "" and res.filled == ["title"]
    assert len(s.posts) == 1  # no retry needed


def test_missing_essential_content_gets_a_precise_repair(monkeypatch):
    empty = {**BRIEF_NO_TITLE, "requirements": []}
    s = Server([completion(json.dumps(empty)), completion(json.dumps({**BRIEF_NO_TITLE, "title": "Synth TS"}))])
    res = backend(s, monkeypatch).run([brief_spec()])["brief"]
    assert res.output.title == "Synth TS"
    repair = s.posts[1]["messages"][-1]["content"]
    assert "requirements is empty" in repair and "title, goal" in repair


def test_council_derives_title_when_missing(cfg):
    from planning_council.council import UI, PlanRun
    from planning_council.models import Brief
    from conftest import FakeLLM, critic, draft
    llm = FakeLLM({"brief": lambda s: Brief.model_validate({**BRIEF_NO_TITLE, "title": ""}),
                   "planner": lambda s: draft(), "critic": lambda s: critic()})
    run = PlanRun.create("# Multi-timeframe synthetic generator\nDetails...", [], cfg, llm, UI(quiet=True))
    run.run()
    assert run.state.title == "Multi-timeframe synthetic generator"
