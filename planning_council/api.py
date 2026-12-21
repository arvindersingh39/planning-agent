"""Python API. The CLI is a thin wrapper around this.

    from planning_council import Council, load_config
    council = Council(load_config("council.toml"))
    result = council.plan("Build a tool that ...", context=["notes.md", "data/sample.csv"])
    print(result.status, result.plan_path)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .config import CouncilConfig, load_config
from .council import UI, PlanRun
from .llm import LLM
from .routing import Router
from .models import PlanState
from .triage import TriageResult, TriageRun, parse_ideas, record_decision


@dataclass
class PlanResult:
    run_dir: Path
    status: str
    exit_reason: str
    cost_usd: float
    state: PlanState

    @property
    def plan_path(self) -> Path:
        return self.run_dir / "PLAN.md"


def make_llm(cfg: CouncilConfig, ui: UI) -> Router:
    """Routes each agent's calls to its provider (Anthropic, OpenRouter, other OpenAI-style servers)."""
    return Router(cfg, progress=lambda m: ui.info(f"  {m}"))


class Council:
    def __init__(self, config: CouncilConfig | None = None, *, interactive: bool = False, quiet: bool = False,
                 llm: LLM | None = None, ui: UI | None = None):
        self.cfg = config or load_config()
        self.ui = ui or UI(interactive=interactive, quiet=quiet)
        for warning in self.cfg.adapt_to_providers():
            self.ui.info(f"note: {warning}")
        self.llm = llm or make_llm(self.cfg, self.ui)

    def _preflight(self, roles: set[str]) -> None:
        if hasattr(self.llm, "preflight"):
            self.llm.preflight(roles)  # type: ignore[attr-defined]

    def _plan_roles(self) -> set[str]:
        return {"planner", "arbiter", "critic"} | ({"researcher"} if self.cfg.web else set())

    def plan(self, problem: str, context: list[str | Path] | None = None, out_dir: str | Path | None = None) -> PlanResult:
        self._preflight(self._plan_roles())
        run = PlanRun.create(problem, context or [], self.cfg, self.llm, self.ui, out_dir)
        self.ui.info(f"Run folder: {run.run_dir}")
        return self._finish(run)

    def resume(self, run_dir: str | Path, feedback: list[str] | None = None) -> PlanResult:
        self._preflight(self._plan_roles())
        run = PlanRun.load(run_dir, self.cfg, self.llm, self.ui, feedback)
        return self._finish(run)

    def _finish(self, run: PlanRun) -> PlanResult:
        state = run.run()
        return PlanResult(run.run_dir, state.status, state.exit_reason, state.cost_usd, state)

    def triage(self, ideas: list[str] | None = None, *, ideas_file: str | Path | None = None,
               generate: int = 0, problem: str = "", profile: str | Path | None = None,
               decisions: str | Path = "decisions.jsonl", out_dir: str | Path | None = None) -> TriageResult:
        self._preflight({"triage"})
        profile_text = _read_profile(profile)
        label = "ideas"
        if ideas_file:
            ideas = parse_ideas(Path(ideas_file).read_text())
            label = Path(ideas_file).stem
        cost = 0.0
        if generate:
            generated, cost = TriageRun.generate_ideas(problem, generate, self.cfg, self.llm, profile_text)
            ideas = (ideas or []) + generated
            label = problem.splitlines()[0] if problem else label
        run = TriageRun(ideas or [], self.cfg, self.llm, self.ui, profile_text, Path(decisions),
                        Path(out_dir) if out_dir else None, label)
        run.cost = cost
        return run.run()

    def doctor(self, live: bool = False) -> list[str]:
        from .routing import doctor
        return doctor(self.cfg, self.llm if isinstance(self.llm, Router) else make_llm(self.cfg, self.ui), live)


def _read_profile(profile: str | Path | None) -> str:
    if profile:
        return Path(profile).read_text()
    default = Path("research_profile.md")
    return default.read_text() if default.exists() else ""


def decide(triage_dir: str | Path, pick: int, reason: str, decisions: str | Path = "decisions.jsonl") -> str:
    """Record which triaged idea you chose (1 = top of the ranking), so future triage learns your taste."""
    data = json.loads((Path(triage_dir) / "state.json").read_text())
    ranking, titles = data["ranking"], data["titles"]
    if not 1 <= pick <= len(ranking):
        raise ValueError(f"--pick must be between 1 and {len(ranking)}")
    picked = titles[ranking[pick - 1]]
    over = [titles[i] for i in ranking if i != ranking[pick - 1]]
    record_decision(Path(decisions), picked, over, reason, str(triage_dir))
    return picked
