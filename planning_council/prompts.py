"""Prompts and how the shared state is shown to each agent.

Request layout (so every agent reuses one cached prefix):

    system   = [shared context: preamble, problem, recon, files, prior art, Brief]  <- cache
    user     = [PDF documents]                                                     <- cache
               [current plan + diff]                                               <- cache
               [role instructions + this agent's task]                             (not cached)

Role instructions go last, so the planner, critics and arbiter share the cached
prefix. Calls with server tools (math critic, researcher) have a different
tool list, so they keep their own cache.
"""

from __future__ import annotations

from typing import Any

from .config import CouncilConfig, CriticConfig
from .models import ALLOWED_DECISIONS, Case, Issue, PlanState
from .plan_doc import REQUIRED_ANCHORS

PREAMBLE = """You are one member of a planning council. A Planner writes a build plan for a research tool, Critics look for flaws from specific angles, and an Arbiter settles disputes. The final plan goes to a coding agent that builds the tool from it and cannot ask the council anything. Your role and task for this call are at the end of the user message.

Ground rules for every member:
- Be concrete: name files, functions, libraries, columns, commands and numbers. Vague advice ("consider adding validation") is useless to a coding agent.
- Facts about the user's files come from the Recon profile. Trust it over guesses.
- Respect the Brief's complexity budget and non-goals. Bigger is not better.
- Be terse. Respect field word limits, refer to plan sections by [§anchor] and to issues by ID, and never restate the plan.
- Return your answer in the requested structured format."""

DOMAIN_PRESETS: dict[str, list[str]] = {
    "bioinformatics": [
        "Reference genome and annotation versions pinned and recorded (e.g. GRCh38, Ensembl release).",
        "Coordinate conventions (0- vs 1-based, half-open intervals) and chromosome naming (chr1 vs 1).",
        "Batch effects, and confounding between batch and condition; normalisation suited to the analysis.",
        "Multiple testing across genes/features (FDR control); independence assumptions between samples.",
        "Sample/ID mix-ups: sample-sheet joins, duplicate IDs, concordance checks where possible.",
        "File edge cases: gzip vs bgzip, CRLF, header lines, files too large for memory.",
    ],
    "wet-lab": [
        "Plate edge/position effects; randomised or balanced layouts; positive and negative controls on every plate.",
        "Technical vs biological replicates: the unit of analysis and the n used in statistics.",
        "Curve fitting (e.g. 4PL): parameter bounds, failed fits, no extrapolation beyond the tested range.",
        "Outlier and bad-well rules fixed before seeing results, applied by code, and logged.",
        "Instrument export formats, units and firmware changes; saturation and limits of detection.",
        "Normalisation to controls and its effect on the variance.",
    ],
    "ml-eval": [
        "Data leakage: train/test overlap, temporal leakage, group/subject leakage, preprocessing fit on all data.",
        "Splits and cross-validation that match how the model will be used.",
        "Strong, simple baselines; metrics suited to class imbalance and the decision being made.",
        "Variance across seeds and data splits; confidence intervals, not single numbers.",
        "No tuning on the test set; the test set used once.",
    ],
}


def cache_mark(ttl: str) -> dict[str, Any]:
    return {"type": "ephemeral", "ttl": "1h"} if ttl == "1h" else {"type": "ephemeral"}


# ---------------------------------------------------------------- shared context


def shared_system(state: PlanState, cfg: CouncilConfig) -> list[dict[str, Any]]:
    parts = [PREAMBLE, f"# Problem\n{state.problem}", f"# Recon profile (ground truth about attached files)\n{state.recon or '(none)'}"]
    if state.context_text:
        parts.append(f"# Attached text files\n{state.context_text}")
    if state.prior_art:
        pa = state.prior_art
        lines = [f"- {f.name} ({f.coverage}): {f.what_it_does} {f.url} - {f.caveats}" for f in pa.findings]
        parts.append("# Prior art (from a web search)\n" + "\n".join(lines) + f"\nSummary: {pa.summary}\nRecommendation: {pa.recommendation}")
    if state.brief:
        parts.append(render_brief(state))
    if state.clarifications:
        parts.append("# User clarifications\n" + "\n".join(f"- {c}" for c in state.clarifications))
    return [{"type": "text", "text": "\n\n".join(parts), "cache_control": cache_mark(cfg.cache_ttl)}]


def render_brief(state: PlanState) -> str:
    b = state.brief
    assert b is not None
    reqs = "\n".join(f"- {r.id}: {r.text} (acceptance: {r.acceptance})" for r in b.requirements)
    assumptions = "\n".join(f"- {a.id}{' (confirmed by user)' if a.confirmed else ''}: {a.text}" for a in state.assumptions) or "- none"
    approaches = "\n".join(f"- {a.name}: {a.summary} Trade-offs: {a.tradeoffs}" for a in b.approaches)
    return (
        f"# Brief: {b.title}\nGoal: {b.goal}\nNon-goals: {'; '.join(b.non_goals) or 'none'}\n"
        f"Complexity budget: {b.complexity_budget}\nRequirements:\n{reqs}\n"
        f"Approaches considered:\n{approaches}\nChosen: {b.chosen_approach}. Why: {b.rationale}\n"
        f"Riskiest assumption (Step 1 must test it): {b.riskiest_assumption}\nAssumptions:\n{assumptions}"
    )


def plan_block(plan_view: str, diff: str, ttl: str, round_number: int) -> dict[str, Any]:
    text = f"# Current plan (after the Planner's round-{round_number} edits)\n{plan_view or '(empty)'}"
    if diff and round_number > 1:
        text += f"\n\n# Diff from the previous version\n```diff\n{diff}\n```"
    return {"type": "text", "text": text, "cache_control": cache_mark(ttl)}


# ---------------------------------------------------------------- ledger views


def issue_full(i: Issue) -> str:
    lines = [f"[{i.id}] {i.severity.upper()} · raised by {i.raised_by} (round {i.raised_round})"
             + (f" · §{i.section}" if i.section else "") + (f" · strikes {i.strikes}" if i.strikes else ""),
             f"  {i.title}"]
    if i.quote:
        lines.append(f'  Quote: "{i.quote}"')
    if i.description:
        lines.append(f"  Problem: {i.description}")
    if i.suggested_fix:
        lines.append(f"  Suggested fix: {i.suggested_fix}")
    if i.evidence:
        tag = "verified by executed code" if i.verified else "unverified"
        lines.append(f"  Evidence ({tag}):\n" + "\n".join("    " + l for l in i.evidence.splitlines()))
    for kind, label in (("response", "Planner"), ("verification", "Critic"), ("ruling", "Arbiter")):
        ev = i.last_event(kind)
        if ev:
            lines.append(f"  Last {label} (round {ev.round}): {ev.text}")
    if i.user_answer:
        lines.append(f"  User answered: {i.user_answer}")
    return "\n".join(lines)


def issue_short(i: Issue) -> str:
    ev = i.last_event("ruling") or i.last_event("verification") or i.last_event("response")
    why = f" ({ev.text})" if ev else ""
    return f"- [{i.id}] {i.title}: {i.status}{why}"


def _closed(state: PlanState, limit: int = 40) -> str:
    closed = [i for i in state.issues if i.status in ("resolved", "dismissed") and i.severity == "blocking"]
    return "\n".join(issue_short(i) for i in closed[-limit:]) or "- none"


# ---------------------------------------------------------------- role tasks


def brief_task(feedback: str = "", previous: str = "") -> str:
    text = """# Your role: Planner (framing)
Write the Brief, a one-page framing the whole council will work from.
- requirements: few and essential (typically 3-8), each with a concrete acceptance check. Number them R1, R2, ...
- complexity_budget: the smallest solution that meets the requirements.
- approaches: 2-3 genuinely different options, including the chosen one; say why it wins.
- riskiest_assumption: what would most likely sink this. The plan's first step will test it.
- If prior art already solves the problem or a major part, the chosen approach should reuse it.
- questions: only those whose answer would materially change the plan, each with a default assumption.
- If the problem statement names a riskiest assumption or a cheapest test (e.g. from idea triage), use it."""
    if previous:
        text += f"\n\n# Previous Brief\n{previous}"
    if feedback:
        text += f"\n\n# The user asked for these changes\n{feedback}"
    return text


def prior_art_task() -> str:
    return """# Your role: Researcher
Search the web for existing software (packages, tools, pipelines) and published methods that already do what the problem asks, or major parts of it. Prefer maintained, widely used options. Report at most 8 findings, with real URLs from your searches. Use coverage 'full' only if a finding does essentially everything asked."""


def planner_task(state: PlanState, round_number: int) -> str:
    open_blocking = [i for i in state.issues if i.blocking_open]
    notes = [i for i in state.issues if i.status == "open" and i.severity == "note"]
    needs_user = [i for i in state.issues if i.status == "needs_user"]
    required = "\n".join(f"- {a}: {t}" for a, t in REQUIRED_ANCHORS.items())

    if not state.sections:
        task = f"""# Your role: Planner
You own the plan.

# Task: write the first full plan (round {round_number})
Return `edits` that insert every section in reading order (op "insert", `after` empty). Required sections (anchor: title):
{required}

Put the build steps after §guardrails and before §validation. Each build step is its own section with anchor `step-<short-slug>` (e.g. step-load-plates) and a title without a number (code numbers the steps). Step body format:
**Objective:** ...
**Depends on:** §step-... or none
**Build:** concrete files, functions, CLI commands
**Math spec:** only if the step involves formulas, statistics or numerical methods: formulas (LaTeX), assumptions, numerical notes, known-answer tests
**Done when:** runnable checks with expected results
**Caveats:** pitfalls specific to this step, as "Don't X, because Y"

The §traceability body is a markdown table | Requirement | Steps | Acceptance test |, with one row per Brief requirement (R1, R2, ...), referencing steps as §step-<slug>.
The first step must test the Brief's riskiest assumption as cheaply as possible.
Stay within the complexity budget. Write for a coding agent that cannot ask questions: exact names, formats and commands.
Put cross-cutting "never do X because Y" rules in §guardrails. Put step-specific pitfalls in that step's Caveats, not both."""
    else:
        task = f"""# Your role: Planner
You own the plan.

# Task: revise the plan (round {round_number})
Add one `responses` entry for every open blocking issue below:
- fixed: change the plan (with edits) so the issue's core problem is gone; say which sections changed.
- disputed: only if the issue is factually wrong or outside the Brief; give the reason. The Arbiter rules. Don't dispute to avoid work.
- needs_user: only if resolving it needs a fact or preference only the user has (their data, equipment, goals). Put the assumption the plan now makes in `assumption`, and write it into the plan.
Notes are optional: adopt those worth it (respond "fixed") and ignore the rest.

Edits: return only the sections you change. replace = full new body for an existing anchor; insert = new section (set `after`); delete = remove it. Leave unrelated sections alone and keep earlier fixes intact; the critics see the diff.
If an issue shows a requirement is wrong, use requirement_updates (drop needs an issue_id) and update §traceability to match.
Issues raised by 'system' are code checks; they close automatically once the check passes."""

    ledger = ["# Open blocking issues", "\n\n".join(issue_full(i) for i in open_blocking) or "none"]
    if notes:
        ledger += ["# Open notes (optional)", "\n".join(f"- [{i.id}] {i.title}: {i.description}" for i in notes)]
    if needs_user:
        ledger += ["# Waiting on the user (the plan must state the assumption it makes)",
                   "\n".join(f"- [{i.id}] {i.user_question or i.title} -> assumption: {i.assumption or 'state one'}" for i in needs_user)]
    if state.issues:
        ledger += ["# Closed issues (keep these fixes intact)", _closed(state)]
    return task + "\n\n" + "\n".join(ledger)


def critic_task(state: PlanState, critic: CriticConfig, cfg: CouncilConfig, round_number: int) -> str:
    preset = DOMAIN_PRESETS.get(cfg.domain, [])
    domain = ("\nDomain checklist (" + cfg.domain + "):\n" + "\n".join(f"- {x}" for x in preset)) if preset and critic.name != "engineering" else ""
    head = f"""# Your role: {critic.name} critic
Your angle: {critic.lens}{domain}

Severity: blocking = must change before building, or the tool fails, gives wrong results, or wastes significant effort. note = worthwhile but optional; notes are never debated. If you would still build it as written, it's a note. Don't inflate severity and don't invent issues: for a sound plan, reporting none is the right answer.
Stay inside the Brief: don't raise issues that only expand scope.
Don't re-raise closed issues unless you have new evidence, and don't duplicate open issues raised by others.
Every issue must say what concretely goes wrong and how to fix it, and point at a §section."""

    if round_number <= 1:
        task = """# Task (round 1)
1. Pre-mortem: in at most 3 sentences, the most plausible story of how this tool failed or gave wrong results six months from now, from your angle.
2. Turn that story, and anything else you find, into issues. You may also challenge the Brief itself (section "brief").
Leave `verifications` empty."""
    else:
        mine = [i for i in state.issues if i.raised_by == f"critic:{critic.name}" and i.awaiting_verification]
        left = cfg.late_issues_per_critic - state.late_used.get(critic.name, 0)
        task = f"""# Task (round {round_number})
1. Verify the fixes for your issues listed below: accept if the core problem is gone (even if fixed differently from your suggestion); otherwise reject with a specific reason.
2. Review only the diff; the unchanged parts were already reviewed. A new blocking issue must put in `quote` an exact piece of text from an added (+) line of the diff. Without one it is filed as a note. Exception: set late=true for a genuine blocker you missed earlier that doesn't involve changed text. You have {max(left, 0)} of these left this run, and the Arbiter must approve each one.
Leave `premortem` empty.

# Your issues awaiting verification
{chr(10).join(issue_full(i) for i in mine) or 'none'}"""

    others = [i for i in state.issues if i.status == "open" and i.raised_by != f"critic:{critic.name}"]
    tail = ["# Open issues raised by others (don't duplicate)", "\n".join(issue_short(i) for i in others) or "- none",
            "# Closed issues (don't re-raise)", _closed(state)]
    sandbox = ""
    if "code_execution" in critic.tools:
        sandbox = """

# Your sandbox
You can run code. Common scientific Python libraries are usually installed; check with a quick import. Use it to check claims instead of reasoning about them:
- check derivations symbolically (sympy)
- known-answer tests: simulate data with known true parameters and check the proposed method recovers them
- numerical stability on edge cases, and timing on inputs scaled to the Recon data sizes
Run a few targeted checks, not a full test suite. If an issue rests on code you ran, set verified=true and put the essential code and output in `evidence`."""
    return head + "\n\n" + task + "\n\n" + "\n".join(tail) + sandbox


CASE_HELP = {
    "dispute": "The Planner disputes this issue. dismissed = the issue is wrong; upheld = the Planner must fix it; resolved = the plan already handles it; needs_user = only the user can settle it.",
    "needs_user_claim": "The Planner says only the user can resolve this. needs_user = agree; upheld = the council can decide this, so the Planner must fix it; dismissed = not a real issue.",
    "verify_fix": "The Planner says it fixed this issue, and its author can't verify it. resolved = fixed; upheld = not fixed.",
    "final": "This issue reached the strike limit. Decide now: resolved, dismissed or needs_user. The debate on it ends here.",
    "late": "A critic raised a blocking issue that is not tied to changed text. upheld = genuine blocker, stays open; note = valid but not blocking; dismissed = wrong.",
}


def arbiter_task(state: PlanState, cases: list[Case]) -> str:
    blocks = []
    for c in cases:
        issue = state.issue(c.issue_id)
        if issue is None:
            continue
        allowed = " | ".join(ALLOWED_DECISIONS[c.kind])
        blocks.append(f"## Case {c.issue_id} (kind: {c.kind}; allowed: {allowed})\n{CASE_HELP[c.kind]}\n{issue_full(issue)}")
    return """# Your role: Arbiter
You rule only on the cases below. Rule on the evidence in the plan, the diff and the case history, not on who argues more.
- A reproducible counterexample (evidence from executed code) beats argument.
- Dismiss issues that only expand the plan beyond the Brief, or that the plan already handles.
- needs_user is only for facts or preferences only the user has (their data, equipment, constraints, goals), never for engineering decisions the council can make. Put the exact question in user_question.
Give exactly one ruling per case, using only the decisions allowed for its kind.

""" + "\n\n".join(blocks)


# ---------------------------------------------------------------- triage


def triage_system(profile: str, decisions: list[dict[str, Any]], ttl: str) -> list[dict[str, Any]]:
    text = "You help a researcher decide which tool ideas are worth building. Judge against their profile, not generic value.\n\n"
    text += f"# Research profile\n{profile.strip() or '(no profile given; assume a busy academic researcher who values tools that save time on recurring analysis and produce trustworthy results)'}"
    if decisions:
        lines = [f"- Picked \"{d.get('picked', '')}\" over {', '.join(d.get('over', [])) or 'others'}: {d.get('reason', '')}" for d in decisions]
        text += "\n\n# The researcher's past decisions (their taste; weigh these heavily)\n" + "\n".join(lines)
    return [{"type": "text", "text": text, "cache_control": cache_mark(ttl)}]


def card_task(idea: str, web: bool) -> str:
    search = "Use web search to find existing tools or methods that already do this, with real URLs. " if web else ""
    return f"""# Task: assess one idea
{search}Give honest estimates for a single researcher; don't flatter the idea. The cheapest test must be something doable in under a day that would confirm or kill the riskiest assumption.

# Idea
{idea}"""


def compare_task(first: str, second: str) -> str:
    return f"""# Task: which idea should the researcher pursue first?
Weigh value to their research, cost, chance of success, time to first result, reuse across projects, and whether existing tools make building unnecessary. The order shown is random; don't favour either position. Answer tie only if they are genuinely indistinguishable.

# Idea shown first
{first}

# Idea shown second
{second}"""


def generate_task(problem: str, n: int) -> str:
    return f"""# Task: generate candidate tool ideas
Propose {n} genuinely different tools or approaches the researcher could build to address the problem below, from the smallest useful script to more ambitious options. Avoid near-duplicates.

# Problem
{problem}"""
