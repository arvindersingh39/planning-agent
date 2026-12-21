"""OpenRouter and other OpenAI-style /chat/completions providers.

Any model works. How the structured reply is obtained depends on what the model
supports (read from OpenRouter's model catalog):

    json_schema  response_format with a strict JSON schema (and OpenRouter routes
                 only to endpoints that honour it)
    tools        a strict `submit` function the model is asked to call
    text         "reply with only JSON matching this schema", parsed and validated,
                 with one repair attempt

Every reply is validated with pydantic regardless of mode. Web search uses
OpenRouter's `web` plugin. There is no code sandbox outside Anthropic.
"""

from __future__ import annotations

import json
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable

import httpx2

from .config import ProviderConfig
from .llm import AgentError, AgentRefusal, CallResult, CallSpec, Usage
from .schema import ReplyInvalid, repair_request, strict_schema, validate_reply

EFFORT = {"low": "low", "medium": "medium", "high": "high", "xhigh": "xhigh", "max": "xhigh"}
CACHE_CONTROL_PREFIXES = ("anthropic/", "google/")  # providers that use explicit cache markers
RETRY_STATUS = {408, 429, 500, 502, 503, 504}
MAX_HTTP_RETRIES = 4
MAX_REPAIRS = 2
MAX_NUDGES = 2


@dataclass
class ModelInfo:
    id: str
    supported: set[str] = field(default_factory=set)
    max_output: int | None = None
    price_in: float = 0.0  # USD per token
    price_out: float = 0.0


def _num(x: Any) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return 0.0


def parse_json_text(text: str) -> Any:
    t = text.strip()
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", t, re.S)
    if fence:
        t = fence.group(1)
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        start, end = t.find("{"), t.rfind("}")
        if start != -1 and end > start:
            return json.loads(t[start:end + 1])
        raise


class ChatExchange:
    """One agent call to a chat-completions provider, possibly over several requests."""

    def __init__(self, spec: CallSpec, provider: ProviderConfig, info: ModelInfo | None):
        self.spec = spec
        self.provider = provider
        self.info = info
        self.schema = strict_schema(spec.output)
        self.mode = self._choose_mode()
        self.cache_ok = provider.kind == "openrouter" and spec.agent.model.startswith(CACHE_CONTROL_PREFIXES)
        self.messages = self._convert()
        self._add_mode_instruction()
        self.usage = Usage()
        self.tool_calls: Counter = Counter()
        self.result = None
        self.error: AgentError | None = None
        self.repairs = 0
        self.nudges = 0
        self.filled: list[str] = []
        self.model = spec.agent.model

    # ---------------------------------------------------------- request

    def _choose_mode(self) -> str:
        forced = getattr(self.provider, "output_mode", "auto")
        if forced in ("json_schema", "tools", "text"):
            return forced
        sup = self.info.supported if self.info else set()
        if "structured_outputs" in sup:
            return "json_schema"
        if "tools" in sup:
            return "tools"
        return "text"

    def _convert(self) -> list[dict[str, Any]]:
        sys_text = "\n\n".join(b.get("text", "") for b in self.spec.system)
        system: Any = sys_text
        if self.cache_ok:
            system = [{"type": "text", "text": sys_text, "cache_control": {"type": "ephemeral"}}]
        parts = []
        for b in self.spec.content:
            if b["type"] == "text":
                part = {"type": "text", "text": b["text"]}
                if self.cache_ok and "cache_control" in b:
                    part["cache_control"] = {"type": "ephemeral"}
                parts.append(part)
            elif b["type"] == "document":
                name = b.get("title", "document.pdf")
                if self.provider.kind == "openrouter":
                    parts.append({"type": "file", "file": {"filename": name,
                                                           "file_data": f"data:application/pdf;base64,{b['source']['data']}"}})
                else:
                    parts.append({"type": "text", "text": f"[PDF '{name}' attached but this provider can't read PDFs]"})
        return [{"role": "system", "content": system}, {"role": "user", "content": parts}]

    def _add_mode_instruction(self) -> None:
        if self.mode == "tools":
            note = "When you are done, call the `submit` function with your final result."
        elif self.mode == "text":
            note = ("Reply with only a JSON object (no prose, no code fences) that matches this JSON schema:\n"
                    + json.dumps(self.schema))
        else:
            return
        self.messages[-1]["content"].append({"type": "text", "text": note})

    def body(self) -> dict[str, Any]:
        a = self.spec.agent
        max_tokens = a.max_tokens
        if self.info and self.info.max_output:
            max_tokens = min(max_tokens, self.info.max_output)
        b: dict[str, Any] = {"model": a.model, "messages": self.messages, "max_tokens": max_tokens}
        if self.mode == "json_schema":
            b["response_format"] = {"type": "json_schema", "json_schema": {
                "name": self.spec.output.__name__, "strict": True, "schema": self.schema}}
            if self.provider.kind == "openrouter":
                b["provider"] = {"require_parameters": True}
        elif self.mode == "tools":
            b["tools"] = [{"type": "function", "function": {
                "name": "submit", "description": "Submit your final structured result. Call it exactly once, as your last action.",
                "parameters": self.schema, "strict": True}}]
            if self.info and "tool_choice" in self.info.supported:
                b["tool_choice"] = "required"
        if self.provider.kind == "openrouter":
            if "web_search" in self.spec.tools:
                b["plugins"] = [{"id": "web"}]
            if self.info and "reasoning" in self.info.supported:
                b["reasoning"] = {"effort": EFFORT.get(a.effort, "medium")}
        return b

    # ---------------------------------------------------------- response

    @property
    def finished(self) -> bool:
        return self.result is not None or self.error is not None

    def downgrade(self) -> bool:
        """After a 400 on a structured mode, fall back to plain-text JSON. Returns False if already text."""
        if self.mode == "text":
            return False
        self.mode = "text"
        self.messages = self._convert()
        self._add_mode_instruction()
        return True

    def absorb(self, data: dict[str, Any]) -> None:
        self._account(data)
        if data.get("error"):
            err = data["error"]
            self.error = AgentError(f"{self.spec.key}: provider error: {err.get('message', err) if isinstance(err, dict) else err}")
            return
        choices = data.get("choices") or []
        if not choices:
            self.error = AgentError(f"{self.spec.key}: empty response from provider")
            return
        choice = choices[0]
        msg = choice.get("message") or {}
        finish = choice.get("finish_reason")
        self.model = data.get("model", self.model)
        if finish == "length":
            self.error = AgentError(f"{self.spec.key}: hit max_tokens ({self.spec.agent.max_tokens}) on {self.model}; "
                                    "raise max_tokens or pick a model with longer output")
            return
        if finish == "content_filter" or (msg.get("refusal") and not msg.get("content")):
            self.error = AgentRefusal(f"{self.spec.key}: {self.model} declined the request")
            return
        if self.mode == "tools":
            call = next((c for c in msg.get("tool_calls") or [] if c.get("function", {}).get("name") == "submit"), None)
            if call is not None:
                self._accept(call["function"].get("arguments") or "{}", assistant={"role": "assistant", "content": msg.get("content") or ""})
                return
            if msg.get("content"):  # some models answer in text anyway; try that before nudging
                try:
                    self.result, self.filled = validate_reply(self.spec.output, self.schema, parse_json_text(msg["content"]))
                    return
                except (json.JSONDecodeError, ReplyInvalid):
                    pass
            if self.nudges >= MAX_NUDGES:
                self.error = AgentError(f"{self.spec.key}: {self.model} never called the submit function")
                return
            self.nudges += 1
            self.messages = self.messages + [{"role": "assistant", "content": msg.get("content") or ""},
                                             {"role": "user", "content": "Now call the `submit` function with your final result."}]
            return
        self._accept(msg.get("content") or "", assistant={"role": "assistant", "content": msg.get("content") or ""})

    def _accept(self, raw: str, assistant: dict[str, Any]) -> None:
        try:
            data = parse_json_text(raw) if isinstance(raw, str) else raw
            self.result, self.filled = validate_reply(self.spec.output, self.schema, data)
        except (json.JSONDecodeError, ReplyInvalid) as exc:
            problem = "it was not valid JSON" if isinstance(exc, json.JSONDecodeError) else str(exc)
            if self.repairs >= MAX_REPAIRS:
                self.error = AgentError(f"{self.spec.key}: {self.model} returned invalid output {MAX_REPAIRS + 1} times: {problem[:300]}")
                return
            self.repairs += 1
            ask = repair_request(problem[:600], self.schema)
            if self.mode == "text":
                ask += " Reply with only the JSON object."
            elif self.mode == "tools":
                ask += " Call the `submit` function with it."
            self.messages = self.messages + [assistant, {"role": "user", "content": ask}]

    def _account(self, data: dict[str, Any]) -> None:
        u = data.get("usage") or {}
        inp = int(u.get("prompt_tokens") or 0)
        out = int(u.get("completion_tokens") or 0)
        cached = int((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        a = self.spec.agent
        if u.get("cost") is not None:
            cost = _num(u["cost"])
        elif a.price_in or a.price_out:
            cost = (inp * a.price_in + out * a.price_out) / 1e6
        elif self.info:
            cost = inp * self.info.price_in + out * self.info.price_out
        else:
            cost = 0.0
        self.usage.add(Usage(input_tokens=inp - cached, output_tokens=out, cache_read_tokens=cached, cost_usd=cost))
        if "web_search" in self.spec.tools and self.provider.kind == "openrouter":
            self.tool_calls["web_search"] += 1


class ChatBackend:
    def __init__(self, name: str, provider: ProviderConfig, client: httpx2.Client | None = None,
                 max_workers: int = 6, sleep: Callable[[float], None] = time.sleep):
        self.name = name
        self.provider = provider
        self.client = client or httpx2.Client(timeout=httpx2.Timeout(900.0, connect=20.0))
        self.max_workers = max_workers
        self.sleep = sleep
        self._catalog: dict[str, ModelInfo] | None = None

    @property
    def base(self) -> str:
        if not self.provider.base_url:
            raise AgentError(f"Provider '{self.name}' has no base_url in council.toml.")
        return self.provider.base_url.rstrip("/")

    def _headers(self) -> dict[str, str]:
        key = self.provider.api_key()
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        return headers

    def require_key(self) -> None:
        if self.provider.api_key_env and not self.provider.api_key():
            raise AgentError(f"Provider '{self.name}' needs an API key: set {self.provider.api_key_env} "
                             "in your environment or in a .env file next to council.toml.")

    # ---------------------------------------------------------- catalog

    def catalog(self) -> dict[str, ModelInfo]:
        if self._catalog is None:
            self._catalog = {}
            try:
                r = self.client.get(f"{self.base}/models", headers=self._headers())
                r.raise_for_status()
                for m in r.json().get("data", []):
                    pricing = m.get("pricing") or {}
                    top = m.get("top_provider") or {}
                    self._catalog[m["id"]] = ModelInfo(
                        id=m["id"], supported=set(m.get("supported_parameters") or []),
                        max_output=top.get("max_completion_tokens"),
                        price_in=_num(pricing.get("prompt")), price_out=_num(pricing.get("completion")))
            except (httpx2.HTTPError, ValueError, KeyError):
                pass  # catalogue is optional for generic servers; modes fall back to text
        return self._catalog

    def model_info(self, model: str) -> ModelInfo | None:
        return self.catalog().get(model)

    def unknown_models(self, models: list[str]) -> list[str]:
        cat = self.catalog()
        if not cat:  # generic server without a catalogue: can't check
            return []
        return [m for m in models if m not in cat]

    # ---------------------------------------------------------- calls

    def _post(self, ex: ChatExchange) -> dict[str, Any] | None:
        for attempt in range(MAX_HTTP_RETRIES + 1):
            try:
                r = self.client.post(f"{self.base}/chat/completions", headers=self._headers(), json=ex.body())
            except httpx2.TransportError as exc:
                if attempt == MAX_HTTP_RETRIES:
                    raise AgentError(f"{ex.spec.key}: network error talking to {self.name}: {exc}") from exc
                self.sleep(min(2 ** (attempt + 1), 30))
                continue
            if r.status_code == 200:
                return r.json()
            detail = r.text[:300]
            if r.status_code in RETRY_STATUS and attempt < MAX_HTTP_RETRIES:
                self.sleep(min(2 ** (attempt + 1), 30))
                continue
            if r.status_code == 400 and ex.downgrade():
                return None  # retry the call in plain-text JSON mode
            if r.status_code == 401:
                raise AgentError(f"{self.name} rejected the API key (check {self.provider.api_key_env or 'the key'}).")
            if r.status_code == 402:
                raise AgentError(f"{self.name}: insufficient credits for {ex.spec.agent.model}.")
            if r.status_code == 404:
                raise AgentError(f"{self.name}: model '{ex.spec.agent.model}' not found.")
            raise AgentError(f"{ex.spec.key}: {self.name} returned HTTP {r.status_code}: {detail}")
        raise AgentError(f"{ex.spec.key}: {self.name} kept failing after retries")

    def drive(self, ex: ChatExchange) -> ChatExchange:
        try:
            while not ex.finished:
                data = self._post(ex)
                if data is not None:
                    ex.absorb(data)
        except AgentError as exc:
            ex.error = exc
        return ex

    def run(self, specs: list[CallSpec]) -> dict[str, CallResult]:
        self.require_key()
        exchanges = [ChatExchange(s, self.provider, self.model_info(s.agent.model)) for s in specs]
        with ThreadPoolExecutor(max_workers=max(1, min(self.max_workers, len(exchanges)))) as pool:
            list(pool.map(self.drive, exchanges))
        errors = [ex.error for ex in exchanges if ex.error is not None]
        if errors:
            raise errors[0]
        return {ex.spec.key: CallResult(ex.result, ex.usage, ex.tool_calls, ex.model, ex.filled) for ex in exchanges}
