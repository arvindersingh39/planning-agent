"""The plan as a list of anchored sections, and the deterministic checks on it.

* Agents see the plan with anchors ("## [§architecture] Architecture"). Steps
  are numbered by code from their order, so inserting a step never forces the
  planner to renumber the rest.
* The planner returns edits (replace / insert / delete), never a full rewrite;
  untouched sections cannot change.
* Code computes the unified diff, checks that late issues quote changed text,
  checks requirement traceability, and renders the final PLAN.md.
"""

from __future__ import annotations

import difflib
import re

from .models import Edit, Section

REQUIRED_ANCHORS = {
    "goal": "Goal, non-goals and complexity budget",
    "inputs": "Inputs and data schemas",
    "architecture": "Architecture",
    "traceability": "Requirements → steps → tests",
    "guardrails": "Global guardrails",
    "validation": "Validation and acceptance tests",
    "out-of-scope": "Out of scope",
}
PRE_STEP_ANCHORS = ("goal", "inputs", "architecture", "traceability", "guardrails")
STEP_PREFIX = "step-"
MATH_MARKERS = re.compile(r"math spec|\$\$|\\\(|\\\[|\\frac|\\sum|\\sigma", re.IGNORECASE)
STEP_REF = re.compile(r"§(step-[a-z0-9-]+)")


def normalise_anchor(anchor: str) -> str:
    a = anchor.strip().lstrip("§").lower()
    a = re.sub(r"[^a-z0-9-]+", "-", a).strip("-")
    return a or "section"


_STEP_NUMBER = re.compile(r"^\s*(?:step\s*\d+[a-z]?\s*[:.)\-–—]\s*)+", re.IGNORECASE)


def clean_title(title: str) -> str:
    """Drop step numbers a model put in a title ("Step 3: Fit..."); code numbers steps itself."""
    return _STEP_NUMBER.sub("", title).strip() or title.strip()


def is_step(anchor: str) -> bool:
    return anchor.startswith(STEP_PREFIX)


def step_numbers(sections: list[Section]) -> dict[str, int]:
    nums: dict[str, int] = {}
    for s in sections:
        if is_step(s.anchor):
            nums[s.anchor] = len(nums) + 1
    return nums


# ---------------------------------------------------------------- edits


def apply_edits(sections: list[Section], edits: list[Edit]) -> tuple[list[Section], list[str]]:
    """Apply edits in order. Returns the new sections and any problems found."""
    out = [s.model_copy() for s in sections]
    problems: list[str] = []
    for e in edits:
        anchor = normalise_anchor(e.anchor)
        idx = next((i for i, s in enumerate(out) if s.anchor == anchor), None)
        if e.op == "delete":
            if idx is None:
                problems.append(f"delete: no section §{anchor}")
            else:
                out.pop(idx)
            continue
        title = e.title.strip() or (out[idx].title if idx is not None else anchor)
        new = Section(anchor=anchor, title=clean_title(title) if is_step(anchor) else title, body=e.body.strip())
        if e.op == "replace" and idx is not None:
            out[idx] = new
            continue
        if e.op == "replace":
            problems.append(f"replace: no section §{anchor}; inserted instead")
        if idx is not None:  # insert of an existing anchor: treat as replace
            out[idx] = new
            continue
        after = normalise_anchor(e.after) if e.after.strip() else ""
        pos = next((i + 1 for i, s in enumerate(out) if s.anchor == after), None) if after else None
        if after and pos is None:
            problems.append(f"insert: no section §{after} to insert after; appended")
        out.insert(pos if pos is not None else _default_position(out, anchor), new)
    return out, problems


def _default_position(sections: list[Section], anchor: str) -> int:
    """Append steps after the last step (before validation etc.); other sections at the end."""
    if is_step(anchor):
        steps = [i for i, s in enumerate(sections) if is_step(s.anchor)]
        if steps:
            return steps[-1] + 1
        pre = [i for i, s in enumerate(sections) if s.anchor in PRE_STEP_ANCHORS]
        if pre:
            return pre[-1] + 1
    return len(sections)


# ---------------------------------------------------------------- views


def render_agent_view(sections: list[Section]) -> str:
    """The plan as agents see it: anchors visible, steps numbered."""
    nums = step_numbers(sections)
    parts = []
    for s in sections:
        if is_step(s.anchor):
            parts.append(f"### [§{s.anchor}] Step {nums[s.anchor]}: {clean_title(s.title)}\n{s.body}")
        else:
            parts.append(f"## [§{s.anchor}] {s.title}\n{s.body}")
    return "\n\n".join(parts)


def render_final(sections: list[Section], requirements_md: str = "") -> str:
    """The plan body for PLAN.md: no anchors, step references turned into 'Step N'."""
    nums = step_numbers(sections)

    def refs(text: str) -> str:
        return STEP_REF.sub(lambda m: f"Step {nums[m.group(1)]}" if m.group(1) in nums else m.group(0), text)

    parts = []
    in_steps = False
    counter = 0
    for s in sections:
        if is_step(s.anchor):
            if not in_steps:
                counter += 1
                parts.append(f"## {counter}. Build steps")
                in_steps = True
            parts.append(f"### Step {nums[s.anchor]}: {clean_title(s.title)}\n{refs(s.body)}")
            continue
        in_steps = False
        counter += 1
        body = refs(s.body)
        if s.anchor == "traceability" and requirements_md:
            body = requirements_md + "\n\n" + body
        parts.append(f"## {counter}. {s.title}\n{body}")
    return "\n\n".join(parts)


# ---------------------------------------------------------------- diffs


def unified_diff(old: str, new: str) -> str:
    lines = difflib.unified_diff(old.splitlines(), new.splitlines(), "previous", "current", n=2, lineterm="")
    return "\n".join(lines)


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def added_text(diff: str) -> str:
    added = [l[1:] for l in diff.splitlines() if l.startswith("+") and not l.startswith("+++")]
    return _norm(" ".join(added))


def quote_in_diff(quote: str, diff: str, min_chars: int = 12) -> bool:
    q = _norm(quote)
    return len(q) >= min_chars and q in added_text(diff)


def touches_math(old: list[Section], new: list[Section]) -> bool:
    """True if any section that changed contains math (before or after the change)."""
    old_map = {s.anchor: s for s in old}
    new_map = {s.anchor: s for s in new}
    for anchor in old_map.keys() | new_map.keys():
        a, b = old_map.get(anchor), new_map.get(anchor)
        if a is not None and b is not None and a.body == b.body and a.title == b.title:
            continue
        for s in (a, b):
            if s is not None and MATH_MARKERS.search(s.body):
                return True
    return False


# ---------------------------------------------------------------- checks


def structure_problems(sections: list[Section], requirement_ids: list[str]) -> dict[str, str]:
    """Deterministic checks. Returns {check_key: description} for every failing check."""
    problems: dict[str, str] = {}
    anchors = {s.anchor for s in sections}
    for anchor, title in REQUIRED_ANCHORS.items():
        if anchor not in anchors:
            problems[f"missing:{anchor}"] = f"The plan has no §{anchor} section ({title})."
    steps = [s for s in sections if is_step(s.anchor)]
    if not steps:
        problems["missing:steps"] = "The plan has no build steps (sections with anchors starting 'step-')."
    for s in steps:
        if "done when" not in s.body.lower():
            problems[f"done-when:{s.anchor}"] = f"§{s.anchor} has no 'Done when' line with a runnable check."

    trace = next((s for s in sections if s.anchor == "traceability"), None)
    if trace is not None:
        step_anchors = {s.anchor for s in steps}
        rows = trace.body.splitlines()
        for rid in requirement_ids:
            pattern = re.compile(rf"\b{re.escape(rid)}\b")
            hits = [r for r in rows if pattern.search(r)]
            if not hits:
                problems[f"trace:{rid}"] = f"Requirement {rid} is not in the traceability table."
                continue
            linked = {m for r in hits for m in STEP_REF.findall(r)}
            if not linked:
                problems[f"trace:{rid}"] = f"Requirement {rid} is not linked to any step (reference steps as §step-...)."
            elif not linked & step_anchors:
                problems[f"trace:{rid}"] = f"Requirement {rid} references steps that do not exist: {', '.join(sorted(linked))}."
    return problems
