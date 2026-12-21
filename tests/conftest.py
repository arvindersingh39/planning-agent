"""A scripted fake LLM and output builders, so the loop logic is tested with no API calls."""

from __future__ import annotations

from collections import Counter
from typing import Any, Callable

import pytest

from planning_council.config import CouncilConfig
from planning_council.llm import CallResult, CallSpec, Usage
from planning_council.models import (ArbiterOutput, Brief, CriticOutput, Edit, IssueResponse, NewIssue, PlannerOutput,
                                     Requirement, Ruling, Verification)


class FakeLLM:
    def __init__(self, handlers: dict[str, Callable[[CallSpec], Any]], cost: float = 0.01):
        self.handlers = handlers
        self.cost = cost
        self.calls: list[CallSpec] = []

    def run(self, specs: list[CallSpec]) -> dict[str, CallResult]:
        out = {}
        for s in specs:
            self.calls.append(s)
            res = self.handlers[s.meta["role"]](s)
            tool_calls: Counter = Counter()
            if isinstance(res, tuple):
                res, tool_calls = res
            out[s.key] = CallResult(res, Usage(cost_usd=self.cost), tool_calls, s.agent.model)
        return out

    def roles(self, role: str, round_number: int | None = None) -> list[CallSpec]:
        return [c for c in self.calls if c.meta["role"] == role and (round_number is None or c.meta.get("round") == round_number)]


def brief() -> Brief:
    return Brief(title="Plate fitter", goal="Fit dose-response curves from plate-reader CSVs.", non_goals=["GUI"],
                 complexity_budget="one script, ~300 lines",
                 requirements=[Requirement(id="R1", text="Load plate CSVs", acceptance="loads sample.csv"),
                               Requirement(id="R2", text="Fit 4PL curves", acceptance="recovers known IC50")],
                 approaches=[], chosen_approach="scipy curve_fit", rationale="simple", riskiest_assumption="fits converge",
                 assumptions=["CSV exported from the reader"], questions=[])


def ins(anchor: str, title: str, body: str) -> Edit:
    return Edit(op="insert", anchor=anchor, after="", title=title, body=body)


def rep(anchor: str, title: str, body: str) -> Edit:
    return Edit(op="replace", anchor=anchor, after="", title=title, body=body)


TRACE_FULL = "| Requirement | Steps | Acceptance test |\n|---|---|---|\n| R1 | §step-load | loads |\n| R2 | §step-fit | IC50 |"
TRACE_MISSING_R2 = "| Requirement | Steps | Acceptance test |\n|---|---|---|\n| R1 | §step-load | loads |"


def draft(trace: str = TRACE_FULL) -> PlannerOutput:
    return PlannerOutput(edits=[
        ins("goal", "Goal", "Fit curves."),
        ins("inputs", "Inputs", "CSV with well, conc, signal."),
        ins("architecture", "Architecture", "fit.py"),
        ins("traceability", "Requirements → steps → tests", trace),
        ins("guardrails", "Global guardrails", "Never drop wells silently."),
        ins("step-load", "Load data", "**Objective:** load\n**Done when:** `python fit.py --check` prints 96 wells"),
        ins("step-fit", "Fit curves", "**Math spec:** 4PL $$y = d + (a-d)/(1+(x/c)^b)$$\n**Done when:** known IC50 recovered within 5%"),
        ins("validation", "Validation", "Known-answer test on simulated plate."),
        ins("out-of-scope", "Out of scope", "GUI"),
    ], responses=[], requirement_updates=[], changelog="first draft")


def revise(responses: list[IssueResponse], edits: list[Edit] | None = None) -> PlannerOutput:
    return PlannerOutput(edits=edits or [], responses=responses, requirement_updates=[], changelog="revised")


def resp(issue_id: str, action: str = "fixed", assumption: str = "") -> IssueResponse:
    return IssueResponse(issue_id=issue_id, action=action, explanation="see edits", assumption=assumption)  # type: ignore[arg-type]


def new_issue(title: str, severity: str = "blocking", quote: str = "", late: bool = False, verified: bool = False) -> NewIssue:
    return NewIssue(title=title, severity=severity, section="step-load", quote=quote, description=f"{title} problem",  # type: ignore[arg-type]
                    suggested_fix="fix it", evidence="", verified=verified, late=late)


def critic(new: list[NewIssue] | None = None, verify: list[tuple[str, str]] | None = None) -> CriticOutput:
    return CriticOutput(premortem="", verifications=[Verification(issue_id=i, verdict=v, reason="checked") for i, v in (verify or [])],  # type: ignore[arg-type]
                        new_issues=new or [], summary="ok")


def arbiter(*rulings: tuple[str, str]) -> ArbiterOutput:
    return ArbiterOutput(rulings=[Ruling(issue_id=i, decision=d, reason="ruled", user_question="") for i, d in rulings])  # type: ignore[arg-type]


@pytest.fixture
def cfg(tmp_path) -> CouncilConfig:
    c = CouncilConfig()
    c.web = False
    c.output_dir = str(tmp_path / "runs")
    return c
