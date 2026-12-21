"""Send each agent's call to its provider, so one council can mix models.

    planner on Anthropic, a critic on OpenRouter's Gemini, another on GPT...
    -> Router groups the calls of a step by provider and runs the groups in parallel.
"""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

import anthropic

from .chat_backend import ChatBackend
from .config import CouncilConfig
from .llm import LLM, AgentError, BatchBackend, CallResult, CallSpec, SyncBackend


class Router:
    def __init__(self, cfg: CouncilConfig, progress: Callable[[str], None] | None = None,
                 backends: dict[str, Any] | None = None):
        self.cfg = cfg
        self.progress = progress or (lambda m: None)
        self.backends: dict[str, Any] = dict(backends or {})

    def backend(self, name: str):
        if name not in self.backends:
            p = self.cfg.providers.get(name)
            if p is None:
                raise AgentError(f"Unknown provider '{name}'. Define it under [providers.{name}] in council.toml.")
            if p.kind == "anthropic":
                kwargs: dict[str, Any] = {"max_retries": 4}
                if p.api_key():
                    kwargs["api_key"] = p.api_key()
                if p.base_url:
                    kwargs["base_url"] = p.base_url
                sync = SyncBackend(client=anthropic.Anthropic(**kwargs), fallbacks=self.cfg.fallbacks,
                                   web_max_uses=self.cfg.web_max_uses, cache_ttl=self.cfg.cache_ttl)
                self.backends[name] = (BatchBackend(sync, poll_seconds=self.cfg.batch_poll_seconds, progress=self.progress)
                                       if self.cfg.batch else sync)
            elif p.kind in ("openrouter", "openai_compatible"):
                self.backends[name] = ChatBackend(name, p)
            else:
                raise AgentError(f"Provider '{name}' has unknown kind '{p.kind}' (use anthropic, openrouter or openai_compatible).")
        return self.backends[name]

    def run(self, specs: list[CallSpec]) -> dict[str, CallResult]:
        groups: dict[str, list[CallSpec]] = defaultdict(list)
        for s in specs:
            groups[self.cfg.provider_name(s.agent)].append(s)
        if len(groups) == 1:
            name, group = next(iter(groups.items()))
            return self.backend(name).run(group)
        results: dict[str, CallResult] = {}
        with ThreadPoolExecutor(max_workers=len(groups)) as pool:
            futures = [pool.submit(self.backend(name).run, group) for name, group in groups.items()]
            for f in futures:
                results.update(f.result())
        return results

    def preflight(self, roles: set[str] | None = None) -> None:
        """Fail fast on missing keys or unknown model ids, before any money is spent."""
        problems = []
        by_provider: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for role, agent in self.cfg.all_agents():
            if roles is not None and role.split()[0] not in roles:
                continue
            by_provider[self.cfg.provider_name(agent)].append((role, agent.model))
        for name, agents in by_provider.items():
            b = self.backend(name)
            if isinstance(b, ChatBackend):
                try:
                    b.require_key()
                except AgentError as exc:
                    problems.append(str(exc))
                    continue
                unknown = b.unknown_models(sorted({m for _, m in agents}))
                for role, model in agents:
                    if model in unknown:
                        problems.append(f"{role}: '{model}' is not a model id on {name}. "
                                        "Use ids like 'vendor/model' from https://openrouter.ai/models.")
        if problems:
            raise AgentError("Configuration problems:\n- " + "\n- ".join(dict.fromkeys(problems)))


USED_FOR = {"planner": "plan", "researcher": "prior-art search", "triage_card": "triage cards",
            "arbiter": "disputes", "triage_judge": "triage comparisons"}


def doctor(cfg: CouncilConfig, router: Router, live: bool = False) -> list[str]:
    """One row per role (planner / critic / judge) and model, with capabilities. live=True: one tiny call per model."""
    import os

    from .chat_backend import ChatExchange
    from .config import group_of, model_targets
    from .models import Comparison

    active = {f"critic_{c.name}" for c in cfg.active_critics()}
    rows: dict[tuple[str, str, str], list[str]] = {}
    agents: dict[tuple[str, str], Any] = {}
    for key, agent in model_targets(cfg).items():
        if key.startswith("critic_") and key not in active:
            continue
        name = cfg.provider_name(agent)
        label = USED_FOR.get(key, key.removeprefix("critic_"))
        rows.setdefault((group_of(key), name, agent.model), []).append(label)
        agents.setdefault((name, agent.model), agent)

    lines = ["| Role | Model | Runs on | Used for | Structured output | Thinking | Code sandbox | Key |",
             "|---|---|---|---|---|---|---|---|"]
    for (group, name, model), used in sorted(rows.items(), key=lambda kv: ["planner", "critic", "judge"].index(kv[0][0])):
        p = cfg.providers.get(name)
        if p is None:
            lines.append(f"| {group} | {model} | {name} (undefined) | {', '.join(used)} | - | - | - | - |")
            continue
        if p.api_key():
            key = "set"
        elif p.kind == "anthropic" and not p.api_key_env:
            key = "set" if os.environ.get("ANTHROPIC_API_KEY") else "not set (ok after `ant auth login`)"
        else:
            key = f"MISSING ({p.api_key_env})"
        if p.kind == "anthropic":
            mode, thinking = "guaranteed schema", "yes"
            sandbox = "yes" if group == "critic" and any("code_execution" in c.tools for c in cfg.active_critics()
                                                         if cfg.provider_name(c) == name and c.model == model) else "-"
        else:
            b = router.backend(name)
            info = b.model_info(model)
            if info is None and b.catalog():
                mode = "UNKNOWN MODEL ID"
            else:
                probe = CallSpec("probe", agents[(name, model)], [{"type": "text", "text": ""}], [{"type": "text", "text": ""}], Comparison)
                mode = {"json_schema": "json schema", "tools": "submit function", "text": "JSON in text (validated)"}[
                    ChatExchange(probe, p, info).mode]
            thinking = "yes" if info and "reasoning" in info.supported else "-"
            sandbox = "no" if group == "critic" else "-"
        lines.append(f"| {group} | {model} | {name} | {', '.join(used)} | {mode} | {thinking} | {sandbox} | {key} |")

    if live:
        lines.append("")
        for (name, model), agent in agents.items():
            spec = CallSpec(f"doctor-{name}-{model}", agent, [{"type": "text", "text": "You compare two options."}],
                            [{"type": "text", "text": "Which is larger, 2 or 3? Treat '3' as first and '2' as second."}],
                            Comparison, meta={"role": "doctor"})
            try:
                r = router.backend(name).run([spec])[spec.key]
                lines.append(f"live {model} ({name}): OK, cost ${r.usage.cost_usd:.4f}")
            except Exception as exc:  # report every failure, keep checking the rest
                lines.append(f"live {model} ({name}): FAILED: {exc}")
    return lines
