"""Data model.

Two kinds of model live here:

* Agent outputs: what each agent returns. These are sent to the API as JSON
  schemas (see schema.py), so the model's reply is always schema-valid.
* Run state: the shared ledger every agent reads, persisted to state.json so a
  run can be resumed.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

# --------------------------------------------------------------------------
# Agent outputs
# --------------------------------------------------------------------------


class Requirement(BaseModel):
    id: str = Field(description="R1, R2, ...")
    text: str = Field(description="What the tool must do. At most 30 words.")
    acceptance: str = Field(
        description="A concrete check showing the built tool meets this requirement. At most 30 words."
    )


class Approach(BaseModel):
    name: str
    summary: str = Field(description="At most 40 words.")
    tradeoffs: str = Field(description="At most 40 words.")


class QuestionForUser(BaseModel):
    question: str
    why_it_matters: str = Field(description="What in the plan changes depending on the answer. At most 25 words.")
    default_assumption: str = Field(description="What the plan will assume if the user does not answer.")


class Brief(BaseModel):
    title: str = Field(description="Short name for the tool, 2-6 words.")
    goal: str = Field(description="At most 60 words.")
    non_goals: list[str]
    complexity_budget: str = Field(
        description="The largest the solution should be, e.g. 'one script, ~300 lines' or 'small package, <=4 modules'."
    )
    requirements: list[Requirement]
    approaches: list[Approach] = Field(description="2-3 candidate approaches, including the chosen one.")
    chosen_approach: str
    rationale: str = Field(description="Why the chosen approach beats the others. At most 60 words.")
    riskiest_assumption: str = Field(description="The assumption most likely to sink the project if false.")
    assumptions: list[str]
    questions: list[QuestionForUser] = Field(description="Only questions whose answer would materially change the plan.")

    def content_problems(self) -> list[str]:
        problems = []
        if not self.goal.strip():
            problems.append("goal is empty")
        if not [r for r in self.requirements if r.text.strip()]:
            problems.append("requirements is empty; give 3-8 requirements, each with an acceptance check")
        return problems


class Finding(BaseModel):
    name: str
    url: str
    what_it_does: str = Field(description="At most 30 words.")
    coverage: Literal["full", "partial", "related"]
    caveats: str = Field(description="Maintenance, licence, fit. At most 25 words.")


class PriorArt(BaseModel):
    findings: list[Finding]
    summary: str = Field(description="At most 60 words.")
    recommendation: str = Field(description="Build, reuse, or build on top of something specific. At most 40 words.")


class Section(BaseModel):
    anchor: str = Field(description="Stable lowercase id, e.g. 'architecture' or 'step-load-data'.")
    title: str
    body: str = Field(description="Markdown body, without the heading.")


class Edit(BaseModel):
    op: Literal["replace", "insert", "delete"]
    anchor: str
    after: str = Field(
        description="For insert: anchor of the section to insert after, or empty to append at the end. Otherwise empty."
    )
    title: str = Field(description="For replace/insert. Empty for delete.")
    body: str = Field(description="For replace/insert: the full new body. Empty for delete.")


class IssueResponse(BaseModel):
    issue_id: str
    action: Literal["fixed", "disputed", "needs_user"]
    explanation: str = Field(description="For fixed: which sections changed and how. For disputed: why the issue is wrong. At most 60 words.")
    assumption: str = Field(description="For needs_user: the assumption the plan now makes. Otherwise empty.")


class RequirementUpdate(BaseModel):
    op: Literal["add", "replace", "drop"]
    id: str = Field(description="Requirement id. For add, leave empty to auto-number.")
    text: str
    acceptance: str
    issue_id: str = Field(description="The issue that justifies this change. Required for drop.")


class PlannerOutput(BaseModel):
    edits: list[Edit]
    responses: list[IssueResponse]
    requirement_updates: list[RequirementUpdate]
    changelog: str = Field(description="What changed this round. At most 60 words.")


class Verification(BaseModel):
    issue_id: str
    verdict: Literal["accept", "reject"]
    reason: str = Field(description="At most 40 words.")


class NewIssue(BaseModel):
    title: str = Field(description="At most 12 words.")
    severity: Literal["blocking", "note"]
    section: str = Field(description="Anchor of the plan section concerned, or 'brief'.")
    quote: str = Field(description="Exact text copied from the plan that the issue is about. Required for blocking issues after round 1 (copy it from added lines in the diff).")
    description: str = Field(description="What goes wrong, concretely. At most 80 words.")
    suggested_fix: str = Field(description="At most 40 words.")
    evidence: str = Field(description="Code you ran and its output, if any. At most 40 lines. Otherwise empty.")
    verified: bool = Field(description="True only if this issue rests on code you actually executed.")
    late: bool = Field(description="True to raise a blocking issue that does not quote changed text. Limited use; see instructions.")


class CriticOutput(BaseModel):
    premortem: str = Field(description="Round 1 only: how this tool fails six months from now, from your angle. At most 3 sentences. Empty in later rounds.")
    verifications: list[Verification]
    new_issues: list[NewIssue]
    summary: str = Field(description="At most 30 words.")


class Ruling(BaseModel):
    issue_id: str
    decision: Literal["resolved", "dismissed", "upheld", "needs_user", "note"]
    reason: str = Field(description="At most 50 words.")
    user_question: str = Field(description="For needs_user: the exact question to ask the user. Otherwise empty.")


class ArbiterOutput(BaseModel):
    rulings: list[Ruling]


class ExistingTool(BaseModel):
    name: str
    url: str
    coverage: Literal["full", "partial", "related"]


class IdeaCard(BaseModel):
    title: str
    bottleneck: str = Field(description="Which research bottleneck this removes. At most 30 words.")
    usage: str = Field(description="Who uses it and how often. At most 20 words.")
    build_days: float = Field(description="Estimated person-days to a working first version.")
    first_result_days: float = Field(description="Estimated days until it gives a first useful result.")
    p_success: float = Field(description="Probability (0-1) it works well enough to be used.")
    riskiest_assumption: str
    cheapest_test: str = Field(description="An experiment of at most one day that confirms or kills the riskiest assumption.")
    existing_tools: list[ExistingTool]
    reuse: str = Field(description="How reusable across the user's other projects. At most 20 words.")
    summary: str = Field(description="At most 40 words.")

    def content_problems(self) -> list[str]:
        return [] if self.title.strip() else ["title is empty"]


class Comparison(BaseModel):
    reasoning: str = Field(description="At most 60 words.")
    winner: Literal["first", "second", "tie"]


class GeneratedIdea(BaseModel):
    title: str
    description: str = Field(description="At most 60 words.")


class IdeaList(BaseModel):
    ideas: list[GeneratedIdea]


# --------------------------------------------------------------------------
# Run state
# --------------------------------------------------------------------------

Severity = Literal["blocking", "note"]
Status = Literal["open", "resolved", "dismissed", "needs_user"]
CaseKind = Literal["dispute", "needs_user_claim", "verify_fix", "final", "late"]

#: Decisions the arbiter may give for each kind of case.
ALLOWED_DECISIONS: dict[str, tuple[str, ...]] = {
    "dispute": ("dismissed", "upheld", "resolved", "needs_user"),
    "needs_user_claim": ("needs_user", "upheld", "dismissed"),
    "verify_fix": ("resolved", "upheld"),
    "final": ("resolved", "dismissed", "needs_user"),
    "late": ("upheld", "note", "dismissed"),
}


class Event(BaseModel):
    round: int
    actor: str
    kind: str
    text: str


class Issue(BaseModel):
    id: str
    title: str
    severity: Severity
    status: Status = "open"
    raised_by: str  # "critic:<name>", "system", "user"
    raised_round: int
    section: str = ""
    quote: str = ""
    description: str = ""
    suggested_fix: str = ""
    evidence: str = ""
    verified: bool = False
    strikes: int = 0
    awaiting_verification: bool = False
    system_key: str = ""
    user_question: str = ""
    user_answer: str = ""
    user_asked: bool = False
    assumption: str = ""
    history: list[Event] = Field(default_factory=list)

    @property
    def blocking_open(self) -> bool:
        return self.status == "open" and self.severity == "blocking"

    def log(self, round: int, actor: str, kind: str, text: str) -> None:
        self.history.append(Event(round=round, actor=actor, kind=kind, text=text))

    def last_event(self, kind: str) -> Event | None:
        return next((e for e in reversed(self.history) if e.kind == kind), None)


class Assumption(BaseModel):
    id: str
    text: str
    confirmed: bool = False
    source: str = "brief"


class Case(BaseModel):
    issue_id: str
    kind: CaseKind


class RoundLog(BaseModel):
    number: int
    planner: PlannerOutput | None = None
    critics: dict[str, CriticOutput] = Field(default_factory=dict)
    skipped_critics: dict[str, str] = Field(default_factory=dict)
    cases: list[Case] = Field(default_factory=list)
    arbiter: ArbiterOutput | None = None
    diff: str = ""
    notes: list[str] = Field(default_factory=list)
    cost_usd: float = 0.0
    open_blocking: int = 0


RunStatus = Literal["new", "running", "converged", "max_rounds", "budget", "error"]


class PlanState(BaseModel):
    version: int = 2
    problem: str
    title: str = ""
    recon: str = ""
    context_text: str = ""
    pdf_paths: list[str] = Field(default_factory=list)
    prior_art: PriorArt | None = None
    brief: Brief | None = None
    assumptions: list[Assumption] = Field(default_factory=list)
    clarifications: list[str] = Field(default_factory=list)
    sections: list[Section] = Field(default_factory=list)
    previous_view: str = ""
    issues: list[Issue] = Field(default_factory=list)
    rounds: list[RoundLog] = Field(default_factory=list)
    late_used: dict[str, int] = Field(default_factory=dict)
    suppressed_checks: list[str] = Field(default_factory=list)
    phase: Literal["setup", "debate", "done"] = "setup"
    status: RunStatus = "new"
    exit_reason: str = ""
    cost_usd: float = 0.0
    setup_cost_usd: float = 0.0
    round_limit: int = 0
    cost_limit: float = 0.0
    created: str = ""

    # ---- ledger helpers

    def issue(self, issue_id: str) -> Issue | None:
        return next((i for i in self.issues if i.id == issue_id), None)

    def next_issue_id(self) -> str:
        return f"I{len(self.issues) + 1}"

    def open_blocking(self) -> list[Issue]:
        return [i for i in self.issues if i.blocking_open]

    def requirement_ids(self) -> list[str]:
        return [r.id for r in self.brief.requirements] if self.brief else []
