"""Configuration: built-in defaults, optionally overridden by a council.toml."""

from __future__ import annotations

import os
import tomllib
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any

DEFAULT_MODEL = "claude-opus-5-5"


@dataclass
class AgentConfig:
    model: str = DEFAULT_MODEL
    effort: str = "high"  # low | medium | high | xhigh | max
    max_tokens: int = 32000
    provider: str = ""  # "" = the council's default provider
    price_in: float = 0.0  # optional USD per million input tokens, for cost estimates
    price_out: float = 0.0  # optional USD per million output tokens


@dataclass
class ProviderConfig:
    """Where an agent's model is served.

    kind:
      anthropic          Anthropic's API (all features: code sandbox, web search, batch, caching, fallback)
      openrouter         OpenRouter: any model on openrouter.ai (web search via its plugin)
      openai_compatible  Any other OpenAI-style /chat/completions server (e.g. a local Ollama or vLLM)
    """

    kind: str = "anthropic"
    base_url: str = ""
    api_key_env: str = ""  # name of the environment variable holding the key (never the key itself)
    output_mode: str = "auto"  # chat providers: auto | json_schema | tools | text

    def api_key(self) -> str | None:
        return os.environ.get(self.api_key_env) if self.api_key_env else None


def default_providers() -> dict[str, ProviderConfig]:
    return {
        "anthropic": ProviderConfig(kind="anthropic"),
        "openrouter": ProviderConfig(kind="openrouter", base_url="https://openrouter.ai/api/v1",
                                     api_key_env="OPENROUTER_API_KEY"),
    }


@dataclass
class CriticConfig:
    name: str
    lens: str = ""
    enabled: bool = True
    tools: list[str] = field(default_factory=list)  # "code_execution", "web_search"
    gate: str = "always"  # "always" | "math": after round 1, run only when math changed
    model: str = DEFAULT_MODEL
    effort: str = "high"  # round 1 (finding flaws)
    verify_effort: str = "medium"  # later rounds (checking fixes and diffs)
    max_tokens: int = 32000
    provider: str = ""
    price_in: float = 0.0
    price_out: float = 0.0

    def agent(self, round_number: int) -> AgentConfig:
        effort = self.effort if round_number <= 1 else self.verify_effort
        return AgentConfig(model=self.model, effort=effort, max_tokens=self.max_tokens, provider=self.provider,
                           price_in=self.price_in, price_out=self.price_out)


ENGINEERING_LENS = (
    "Engineering & Simplicity. (1) Buildability: missing steps, hidden dependencies, steps too vague "
    "for a coding agent to execute, wrong or outdated libraries, data format and I/O problems, "
    "environment and installation issues, error handling where data enters the tool. (2) Right size: "
    "every module, step and dependency must earn its place against the complexity budget. Raise "
    "over-engineering (a framework where a script would do, premature abstraction, speculative "
    "features, configurability nobody asked for) as issues, with a concrete cut as the fix."
)

VALIDITY_LENS = (
    "Research validity. Will the tool's outputs be trustworthy and useful for the research? "
    "Validation against ground truth or reference results; baselines and controls; data handling "
    "(leakage, batch effects, normalisation, missing data, outliers); reproducibility (pinned "
    "versions, seeds, provenance of inputs and outputs); silent failure modes (wrong results that "
    "look plausible); and whether existing tools or published methods already solve part of this "
    "(reuse beats rebuild)."
)

MATH_LENS = (
    "Math & statistics. Correctness of formulas and derivations; assumptions behind statistical "
    "tests (independence, normality, equal variance) and multiple-comparison control; sample size "
    "and power; uncertainty quantification and error propagation; units and dimensional "
    "consistency; numerical stability (overflow/underflow, ill-conditioning, optimiser convergence, "
    "floating-point comparisons); parameter identifiability; edge cases (empty groups, n=1, "
    "division by zero, ties); algorithmic cost versus the data sizes in the Recon profile. Every "
    "step that involves math must have a Math spec with known-answer tests."
)


def default_critics() -> list[CriticConfig]:
    return [
        CriticConfig(name="engineering", lens=ENGINEERING_LENS),
        CriticConfig(name="validity", lens=VALIDITY_LENS),
        CriticConfig(name="math", lens=MATH_LENS, tools=["code_execution"], gate="math"),
    ]


@dataclass
class TriageConfig:
    max_build_days: float = 0.0  # 0 = no limit
    swiss_rounds: int = 0  # 0 = automatic
    recent_decisions: int = 15
    card: AgentConfig = field(default_factory=lambda: AgentConfig(effort="medium", max_tokens=16000))
    judge: AgentConfig = field(default_factory=lambda: AgentConfig(effort="low", max_tokens=8000))


@dataclass
class CouncilConfig:
    max_rounds: int = 5
    max_cost_usd: float = 10.0
    max_strikes: int = 2
    late_issues_per_critic: int = 1
    web: bool = True
    web_max_uses: int = 5
    batch: bool = False
    batch_poll_seconds: int = 30
    fallbacks: bool = True
    cache_ttl: str = "1h"  # "5m" | "1h"
    domain: str = ""
    output_dir: str = "runs"
    provider: str = "anthropic"  # default provider for agents that don't name one
    providers: dict[str, ProviderConfig] = field(default_factory=default_providers)
    planner: AgentConfig = field(default_factory=lambda: AgentConfig(effort="high", max_tokens=64000))
    arbiter: AgentConfig = field(default_factory=lambda: AgentConfig(effort="high"))
    researcher: AgentConfig = field(default_factory=lambda: AgentConfig(effort="medium"))
    critics: list[CriticConfig] = field(default_factory=default_critics)
    triage: TriageConfig = field(default_factory=TriageConfig)

    def active_critics(self) -> list[CriticConfig]:
        return [c for c in self.critics if c.enabled]

    def provider_name(self, agent: AgentConfig | CriticConfig) -> str:
        return agent.provider or self.provider

    def provider_of(self, agent: AgentConfig | CriticConfig) -> ProviderConfig:
        name = self.provider_name(agent)
        if name not in self.providers:
            raise ValueError(f"Unknown provider '{name}'. Define it under [providers.{name}] in council.toml.")
        return self.providers[name]

    def all_agents(self) -> list[tuple[str, AgentConfig | CriticConfig]]:
        agents: list[tuple[str, AgentConfig | CriticConfig]] = [
            ("planner", self.planner), ("arbiter", self.arbiter), ("researcher", self.researcher),
            ("triage card", self.triage.card), ("triage judge", self.triage.judge)]
        agents += [(f"critic {c.name}", c) for c in self.active_critics()]
        return agents

    def use_everywhere(self, provider: str | None = None, model: str | None = None) -> None:
        """Put every agent on one provider and/or model (the --provider / --model flags)."""
        for _, agent in self.all_agents():
            if provider:
                agent.provider = provider
            if model:
                agent.model = model
        for c in self.critics:  # disabled critics too, so enabling one later is consistent
            if provider:
                c.provider = provider
            if model:
                c.model = model
        if provider:
            self.provider = provider

    def adapt_to_providers(self) -> list[str]:
        """Switch off Anthropic-only features for agents on other providers. Returns warnings."""
        warnings = []
        for c in self.critics:
            if "code_execution" in c.tools and self.provider_of(c).kind != "anthropic":
                c.tools = [t for t in c.tools if t != "code_execution"]
                warnings.append(f"critic '{c.name}' runs on {self.provider_name(c)}: no code sandbox outside Anthropic, "
                                "so it reviews without running code and can't mark issues verified.")
        if self.batch:
            others = [n for n, a in self.all_agents() if self.provider_of(a).kind != "anthropic"]
            if others:
                warnings.append(f"--batch applies only to Anthropic agents; these run at normal speed and price: {', '.join(others)}.")
        if self.fallbacks:
            others = [n for n, a in self.all_agents() if self.provider_of(a).kind != "anthropic"]
            if others and len(others) == len(self.all_agents()):
                warnings.append("refusal fallback is Anthropic-only; it's inactive because no agent uses Anthropic.")
        return warnings

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CouncilConfig":
        cfg = cls()
        simple = {f.name for f in fields(cls)} - {"planner", "arbiter", "researcher", "critics", "triage", "providers"}
        for key in simple & data.keys():
            setattr(cfg, key, data[key])
        for name, p in data.get("providers", {}).items():
            base = asdict(cfg.providers[name]) if name in cfg.providers else {}
            cfg.providers[name] = ProviderConfig(**{**base, **p})
        for role in ("planner", "arbiter", "researcher"):
            if role in data:
                setattr(cfg, role, replace(getattr(cfg, role), **data[role]))
        if "critics" in data:
            cfg.critics = [CriticConfig(**c) for c in data["critics"]]
        if "triage" in data:
            t = dict(data["triage"])
            card = replace(cfg.triage.card, **t.pop("card", {}))
            judge = replace(cfg.triage.judge, **t.pop("judge", {}))
            cfg.triage = replace(cfg.triage, card=card, judge=judge, **t)
        return cfg


def load_config(path: str | Path | None = None, models: str | Path | None = None) -> CouncilConfig:
    """Defaults, then council.toml (the given path, or ./council.toml if present), then models.toml.

    models.toml is looked for next to council.toml (or in the current folder) unless a path is given.
    """
    if path is None and Path("council.toml").exists():
        path = Path("council.toml")
    cfg = _load_council_toml(path) if path is not None else CouncilConfig()
    models_path = Path(models) if models else (Path(path).parent if path else Path(".")) / "models.toml"
    if models or models_path.exists():
        apply_models_file(cfg, models_path)
    return cfg


def _load_council_toml(path: str | Path) -> CouncilConfig:
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    data: dict[str, Any] = dict(raw.get("council", {}))
    if "providers" in raw:
        data["providers"] = raw["providers"]
    agents = {k: dict(v) for k, v in raw.get("agents", {}).items()}
    critics_raw = [dict(c) for c in raw.get("critics", [])] or None
    default_model = data.pop("default_model", None)
    if default_model:  # every agent that doesn't name a model uses this one
        for role in ("planner", "arbiter", "researcher", "triage_card", "triage_judge"):
            agents.setdefault(role, {}).setdefault("model", default_model)
        if critics_raw is None:
            critics_raw = [{"name": c.name} for c in default_critics()]
        for c in critics_raw:
            c.setdefault("model", default_model)
    for role in ("planner", "arbiter", "researcher"):
        if role in agents:
            data[role] = agents[role]
    if critics_raw is not None:
        defaults = {c.name: c for c in default_critics()}
        merged = []
        for entry in critics_raw:
            base = asdict(defaults[entry["name"]]) if entry.get("name") in defaults else {}
            merged.append({**base, **entry})
        data["critics"] = merged
    if "triage" in raw or "triage_card" in agents or "triage_judge" in agents:  # noqa: SIM102
        t = dict(raw.get("triage", {}))
        if "triage_card" in agents:
            t["card"] = agents["triage_card"]
        if "triage_judge" in agents:
            t["judge"] = agents["triage_judge"]
        data["triage"] = t
    return CouncilConfig.from_dict(data)


def load_dotenv(path: str | Path = ".env") -> list[str]:
    """Read KEY=VALUE lines from a .env file into the environment (existing variables win).
    Returns the names set. Keep .env out of version control."""
    p = Path(path)
    if not p.exists():
        return []
    names = []
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip().removeprefix("export ").strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value
            names.append(key)
    return names


# --------------------------------------------------------------------------- models.toml

#: The three roles you choose models for, and the internal agents each one covers.
ROLE_GROUPS = {
    "planner": ("planner", "researcher", "triage_card"),  # writes the plan; also does prior-art search, triage cards
    "critic": ("critic_*",),                               # every critic angle (engineering, validity, math)
    "judge": ("arbiter", "triage_judge"),                  # settles disputes; also compares ideas in triage
}


def group_of(agent_key: str) -> str:
    if agent_key.startswith("critic_"):
        return "critic"
    return next(g for g, members in ROLE_GROUPS.items() if agent_key in members)


def parse_model_ref(ref: str, providers: dict[str, ProviderConfig]) -> tuple[str, str]:
    """'vendor/model' -> OpenRouter; 'claude-...' -> Anthropic; 'provider:model' picks a provider explicitly."""
    ref = ref.strip()
    head, sep, tail = ref.partition(":")
    if sep and "/" not in head and head in providers:
        return head, tail.strip()
    return ("openrouter", ref) if "/" in ref else ("anthropic", ref)


def model_targets(cfg: CouncilConfig) -> dict[str, Any]:
    """Internal agent key -> its config object."""
    return {"planner": cfg.planner, "researcher": cfg.researcher, "triage_card": cfg.triage.card,
            "arbiter": cfg.arbiter, "triage_judge": cfg.triage.judge,
            **{f"critic_{c.name}": c for c in cfg.critics}}


def apply_models_file(cfg: CouncilConfig, path: str | Path) -> dict[str, tuple[str, str]]:
    """Set models from models.toml: `planner`, `critic`, `judge` (empty = keep the current model).

    Optional fine-grained overrides, for anyone who wants them: researcher, triage_card, arbiter,
    triage_judge, critic_<name>. They win over their role's line. Everything here wins over council.toml.
    """
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    entries = {k: str(v).strip() for k, v in raw.items() if isinstance(v, str) and str(v).strip()}
    targets = model_targets(cfg)
    valid = {"default", *ROLE_GROUPS, *targets}
    unknown = sorted(set(raw) - valid)
    if unknown:
        raise ValueError(f"{path}: unknown role(s) {', '.join(unknown)}. Use planner, critic and judge.")
    applied: dict[str, tuple[str, str]] = {}
    for key, agent in targets.items():
        ref = entries.get(key) or entries.get(group_of(key)) or entries.get("default")
        if not ref:
            continue
        provider, model = parse_model_ref(ref, cfg.providers)
        if provider not in cfg.providers:
            raise ValueError(f"{path}: {key} uses provider '{provider}', which isn't defined in council.toml.")
        agent.provider, agent.model = provider, model
        applied[key] = (provider, model)
    return applied
