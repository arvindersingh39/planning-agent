"""The planning debate: setup (recon, prior art, Brief), then rounds until code says stop.

Each round:
  1. Planner edits the plan and answers every open blocking issue.
  2. Code applies the edits, builds the diff, runs the structure/traceability checks.
  3. Critics (in parallel) verify fixes to their own issues and raise new ones.
     After round 1, a new blocking issue must quote changed text (or spend a
     limited 'late' token), otherwise it becomes a note.
  4. Arbiter runs only if there are disputes, stuck issues or late issues.
  5. Code stops when no blocking issue is open, or at the round/cost limit.
"""

from __future__ import annotations

import base64
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any, Iterable, Iterator

from . import prompts
from .config import CouncilConfig
from .llm import LLM, AgentError, CallResult, CallSpec
from .models import (ALLOWED_DECISIONS, Assumption, Brief, Case, CriticOutput, Issue, PlannerOutput, PlanState,
                     PriorArt, Requirement, RequirementUpdate, RoundLog, ArbiterOutput, IssueResponse)
from .plan_doc import apply_edits, quote_in_diff, render_agent_view, structure_problems, touches_math, unified_diff
from .recon import gather

DEFAULT_DECISION = {"dispute": "upheld", "needs_user_claim": "upheld", "verify_fix": "upheld",
                    "final": "needs_user", "late": "note"}


class UI:
    """Progress output and (optionally) questions for the user."""

    def __init__(self, interactive: bool = False, quiet: bool = False, answers: Iterable[str] | None = None,
                 stream=sys.stderr):
        self.interactive = interactive
        self.quiet = quiet
        self._answers: Iterator[str] | None = iter(answers) if answers is not None else None
        self.stream = stream

    def info(self, msg: str) -> None:
        if not self.quiet:
            print(msg, file=self.stream, flush=True)

    def ask(self, question: str, default: str = "") -> str:
        """Ask the user. Returns '' when not interactive or the user just presses Enter."""
        if not self.interactive:
            return ""
        if self._answers is not None:
            return next(self._answers, "").strip()
        hint = f" [Enter = {default}]" if default else ""
        try:
            return input(f"\n{question}{hint}\n> ").strip()
        except EOFError:
            return ""


def slugify(text: str, max_len: int = 40) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return s[:max_len].rstrip("-") or "run"


def _norm_title(t: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", t.lower()).strip()


class PlanRun:
    def __init__(self, state: PlanState, cfg: CouncilConfig, llm: LLM, run_dir: Path, ui: UI | None = None):
        self.state = state
        self.cfg = cfg
        self.llm = llm
        self.run_dir = Path(run_dir)
        self.ui = ui or UI()
        self._pdfs: list[dict[str, Any]] | None = None

    # ------------------------------------------------------------ construction

    @classmethod
    def create(cls, problem: str, context: list[str | Path], cfg: CouncilConfig, llm: LLM,
               ui: UI | None = None, out_dir: str | Path | None = None) -> "PlanRun":
        ui = ui or UI()
        recon = gather(context)
        for w in recon.warnings:
            ui.info(f"recon: {w}")
        state = PlanState(problem=problem.strip(), recon=recon.profile, context_text=recon.text_context,
                          pdf_paths=[str(p.resolve()) for p in recon.pdfs],
                          created=datetime.now().isoformat(timespec="seconds"),
                          round_limit=cfg.max_rounds, cost_limit=cfg.max_cost_usd)
        base = Path(out_dir or cfg.output_dir)
        name = f"{datetime.now():%Y-%m-%d-%H%M}-{slugify(problem.splitlines()[0] if problem.strip() else 'run')}"
        run_dir = base / name
        n = 2
        while run_dir.exists():
            run_dir = base / f"{name}-{n}"
            n += 1
        run_dir.mkdir(parents=True)
        (run_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))
        run = cls(state, cfg, llm, run_dir, ui)
        run.save()
        return run

    @classmethod
    def load(cls, run_dir: str | Path, cfg: CouncilConfig, llm: LLM, ui: UI | None = None,
             feedback: list[str] | None = None) -> "PlanRun":
        run_dir = Path(run_dir)
        state = PlanState.model_validate_json((run_dir / "state.json").read_text())
        run = cls(state, cfg, llm, run_dir, ui)
        # A resume grants a fresh allowance of rounds and spend on top of what was used.
        state.round_limit = len(state.rounds) + cfg.max_rounds
        state.cost_limit = state.cost_usd + cfg.max_cost_usd
        state.status = "running"
        state.exit_reason = ""
        if state.phase == "done":
            state.phase = "debate"
        n = len(state.rounds)
        for text in feedback or []:
            issue = Issue(id=state.next_issue_id(), title=text[:80], severity="blocking", raised_by="user",
                          raised_round=n, description=text)
            issue.log(n, "user", "raised", text)
            state.issues.append(issue)
            state.clarifications.append(f"User feedback: {text}")
        for issue in state.issues:  # offer unanswered questions again on resume
            if issue.status == "needs_user" and not issue.user_answer:
                issue.user_asked = False
        (run_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))
        return run

    # ------------------------------------------------------------ main loop

    def run(self) -> PlanState:
        s = self.state
        try:
            if s.phase == "setup":
                self._setup()
            s.phase = "debate"
            s.status = "running"
            self._ask_user_questions()
            while True:
                stop = self._limit_reason()
                if stop:
                    self._finish(*stop)
                    break
                rec = self._round()
                self.ui.info(f"[round {rec.number}] done: {rec.open_blocking} blocking issue(s) open, "
                             f"${s.cost_usd:.2f} spent so far")
                self._ask_user_questions()
                self.save()
                if not s.open_blocking():
                    self._finish("converged", f"No blocking issues open after round {rec.number}.")
                    break
        except AgentError as exc:
            s.status = "error"
            s.exit_reason = str(exc)
            self.save()
            self._write_outputs()
            raise
        return s

    # ------------------------------------------------------------ setup

    def _setup(self) -> None:
        s, cfg = self.state, self.cfg
        s.status = "running"
        if cfg.web and s.prior_art is None:
            self.ui.info("[setup] searching for prior art...")
            res = self._call([self._spec("prior_art", cfg.researcher, prompts.prior_art_task(), PriorArt,
                                         tools=("web_search",), meta={"role": "prior_art"})])
            s.prior_art = res["prior_art"].output  # type: ignore[assignment]
            full = [f for f in s.prior_art.findings if f.coverage == "full"]
            for f in full:
                self.ui.info(f"[setup] NOTE: an existing tool may already solve this: {f.name} ({f.url})")
            self.save()

        self.ui.info("[setup] writing the Brief...")
        answered: dict[str, str] = {}  # question -> the user's answer
        unanswered: dict[str, str] = {}  # question -> the default assumption the plan will use

        def write_brief(feedback: str = "", previous: str = "") -> None:
            res = self._call([self._spec("brief", cfg.planner, prompts.brief_task(feedback, previous), Brief,
                                         meta={"role": "brief"})])
            brief: Brief = res["brief"].output  # type: ignore[assignment]
            brief.requirements = [Requirement(id=f"R{i + 1}", text=r.text, acceptance=r.acceptance)
                                  for i, r in enumerate(brief.requirements)]
            if not brief.title.strip():
                first = next((l.strip("# ").strip() for l in s.problem.splitlines() if l.strip()), "Tool")
                brief.title = " ".join(first.split()[:8])
            s.brief, s.title = brief, brief.title

        write_brief()
        if self.ui.interactive:
            # 1. Questions first: answers can change the scope, so the Brief is rewritten to include them
            #    before you're asked to approve it.
            for _ in range(2):
                new_answers = []
                for q in s.brief.questions:
                    if q.question in answered or q.question in unanswered:
                        continue
                    answer = self.ui.ask(f"{q.question}\n(why it matters: {q.why_it_matters})", default=q.default_assumption)
                    if answer:
                        answered[q.question] = answer
                        new_answers.append(f"Q: {q.question}\nA: {answer}")
                        s.clarifications.append(f"Q: {q.question} A: {answer}")
                    else:
                        unanswered[q.question] = q.default_assumption
                if not new_answers:
                    break
                self.ui.info("[setup] rewriting the Brief with your answers...")
                write_brief("Rewrite the Brief so its goal, requirements, non-goals and complexity budget reflect these "
                            "answers from the user. Where an answer asks for something infeasible or unsound, say so in "
                            "the Brief's assumptions or non-goals rather than silently dropping it.\n\n" + "\n\n".join(new_answers),
                            prompts.render_brief(s))
            # 2. Then approval, with as many change rounds as you need (up to 4).
            for _ in range(4):
                self.ui.info("\n" + prompts.render_brief(s))
                change = self.ui.ask("Approve this Brief? Press Enter to approve, or type the changes you want.")
                if not change:
                    break
                s.clarifications.append(f"User's changes to the Brief: {change}")
                write_brief(change, prompts.render_brief(s))
        else:
            unanswered = {q.question: q.default_assumption for q in s.brief.questions}

        s.assumptions = [Assumption(id=f"A{i + 1}", text=a) for i, a in enumerate(s.brief.assumptions)]
        for question, answer in answered.items():
            s.assumptions.append(Assumption(id=f"A{len(s.assumptions) + 1}", text=f"{question} -> {answer}",
                                            confirmed=True, source="user"))
        for question, default in unanswered.items():
            s.assumptions.append(Assumption(id=f"A{len(s.assumptions) + 1}", text=f"{default} (re: {question})", source="brief"))
        s.phase = "debate"
        self.save()

    # ------------------------------------------------------------ one round

    def _round(self) -> RoundLog:
        s, cfg = self.state, self.cfg
        n = len(s.rounds) + 1
        rec = RoundLog(number=n)
        cost_before = s.cost_usd
        old_sections = list(s.sections)
        old_view = render_agent_view(old_sections)
        open_before = [i.id for i in s.open_blocking()]
        responded: dict[str, str] = {}

        # 1. planner
        if n == 1 or not s.sections or open_before:
            self.ui.info(f"[round {n}] planner {'drafting' if not s.sections else f'revising ({len(open_before)} blocking issue(s))'}...")
            prev_diff = s.rounds[-1].diff if s.rounds else ""
            content = self._pdf_blocks() + [prompts.plan_block(old_view, prev_diff, cfg.cache_ttl, n - 1),
                                            {"type": "text", "text": prompts.planner_task(s, n)}]
            res = self._call([CallSpec("planner", cfg.planner, prompts.shared_system(s, cfg), content, PlannerOutput,
                                       meta={"role": "planner", "round": n})])
            out: PlannerOutput = res["planner"].output  # type: ignore[assignment]
            rec.planner = out
            s.sections, problems = apply_edits(s.sections, out.edits)
            rec.notes += problems
            self._apply_requirement_updates(out.requirement_updates, n, rec)
            responded = self._apply_responses(out.responses, n, rec)
            for iid in open_before:
                issue = s.issue(iid)
                if issue and iid not in responded and issue.blocking_open and issue.raised_by != "system":
                    issue.strikes += 1
                    issue.log(n, "system", "strike", "not addressed by the planner")

        # 2. code checks
        new_view = render_agent_view(s.sections)
        diff = unified_diff(old_view, new_view)
        rec.diff = diff
        math_changed = touches_math(old_sections, s.sections)
        self._system_checks(n, rec, planner_ran=rec.planner is not None)

        # 3. critics
        plan_blk = prompts.plan_block(new_view, diff, cfg.cache_ttl, n)
        specs, ran = [], []
        for c in cfg.active_critics():
            go, why = self._should_run(c, n, diff, math_changed)
            if not go:
                rec.skipped_critics[c.name] = why
                continue
            content = self._pdf_blocks() + [plan_blk, {"type": "text", "text": prompts.critic_task(s, c, cfg, n)}]
            specs.append(CallSpec(f"critic-{c.name}", c.agent(n), prompts.shared_system(s, cfg), content, CriticOutput,
                                  tools=tuple(c.tools), meta={"role": "critic", "critic": c.name, "round": n}))
            ran.append(c)
        late_ids: list[str] = []
        if specs:
            skipped = f" (skipped: {', '.join(f'{k}: {v}' for k, v in rec.skipped_critics.items())})" if rec.skipped_critics else ""
            self.ui.info(f"[round {n}] critics reviewing: {', '.join(c.name for c in ran)}{skipped}")
            results = self._call(specs)
            for c in ran:
                r = results[f"critic-{c.name}"]
                rec.critics[c.name] = r.output  # type: ignore[assignment]
                late_ids += self._apply_critic(c.name, r, n, diff, rec)

        # 4. arbiter, only when needed
        cases = self._build_cases(responded, late_ids)
        if cases:
            rec.cases = cases
            self.ui.info(f"[round {n}] arbiter ruling on {len(cases)} case(s)...")
            content = self._pdf_blocks() + [plan_blk, {"type": "text", "text": prompts.arbiter_task(s, cases)}]
            res = self._call([CallSpec("arbiter", cfg.arbiter, prompts.shared_system(s, cfg), content, ArbiterOutput,
                                       meta={"role": "arbiter", "round": n, "cases": [c.model_dump() for c in cases]})])
            rec.arbiter = res["arbiter"].output  # type: ignore[assignment]
            self._apply_rulings(cases, rec.arbiter, n, rec)

        s.previous_view = new_view
        rec.open_blocking = len(s.open_blocking())
        rec.cost_usd = s.cost_usd - cost_before
        s.rounds.append(rec)
        return rec

    # ------------------------------------------------------------ round pieces

    def _apply_requirement_updates(self, updates: list[RequirementUpdate], n: int, rec: RoundLog) -> None:
        s = self.state
        if not s.brief or not updates:
            return
        reqs = s.brief.requirements
        for u in updates:
            existing = next((r for r in reqs if r.id == u.id), None)
            if u.op == "add":
                new_id = u.id if u.id and not existing else f"R{max([int(r.id[1:]) for r in reqs if r.id[1:].isdigit()] or [0]) + 1}"
                reqs.append(Requirement(id=new_id, text=u.text, acceptance=u.acceptance))
                rec.notes.append(f"requirement {new_id} added: {u.text}")
            elif u.op == "replace" and existing:
                existing.text, existing.acceptance = u.text or existing.text, u.acceptance or existing.acceptance
                rec.notes.append(f"requirement {u.id} changed: {existing.text}")
            elif u.op == "drop" and existing:
                justifying = s.issue(u.issue_id)
                if justifying is None:
                    rec.notes.append(f"refused to drop {u.id}: no valid issue cited")
                    continue
                reqs.remove(existing)
                rec.notes.append(f"requirement {u.id} dropped (justified by {u.issue_id})")
            else:
                rec.notes.append(f"requirement update ignored: {u.op} {u.id}")

    def _apply_responses(self, responses: list[IssueResponse], n: int, rec: RoundLog) -> dict[str, str]:
        responded: dict[str, str] = {}
        for r in responses:
            issue = self.state.issue(r.issue_id)
            if issue is None or issue.status != "open":
                rec.notes.append(f"planner responded to unknown or closed issue {r.issue_id}")
                continue
            issue.log(n, "planner", "response", f"{r.action}: {r.explanation}")
            responded[issue.id] = r.action
            if issue.severity == "note":
                if r.action == "fixed":
                    issue.status = "resolved"
                continue
            if r.action == "fixed" and issue.raised_by != "system":
                issue.awaiting_verification = True
            elif r.action == "needs_user":
                issue.assumption = r.assumption
        return responded

    def _system_checks(self, n: int, rec: RoundLog, planner_ran: bool) -> None:
        s = self.state
        problems = {k: v for k, v in structure_problems(s.sections, s.requirement_ids()).items()
                    if k not in s.suppressed_checks}
        existing = {i.system_key: i for i in s.issues if i.raised_by == "system" and i.status == "open"}
        for key, issue in existing.items():
            if key not in problems:
                issue.status = "resolved"
                issue.log(n, "system", "verification", "accept: the code check now passes")
            elif planner_ran and issue.raised_round < n:
                issue.strikes += 1
                issue.log(n, "system", "verification", "reject: the code check still fails")
        for key, desc in problems.items():
            if key in existing:
                continue
            section = key.split(":", 1)[1] if key.startswith(("missing:", "done-when:")) else "traceability"
            issue = Issue(id=s.next_issue_id(), title=desc[:90], severity="blocking", raised_by="system",
                          raised_round=n, section=section, description=desc, system_key=key,
                          suggested_fix="Edit the plan so this code check passes.")
            issue.log(n, "system", "raised", desc)
            s.issues.append(issue)

    def _should_run(self, critic, n: int, diff: str, math_changed: bool) -> tuple[bool, str]:
        if n == 1:
            return True, ""
        if any(i.raised_by == f"critic:{critic.name}" and i.awaiting_verification for i in self.state.issues):
            return True, ""
        if not diff.strip():
            return False, "plan unchanged"
        if critic.gate == "math" and not math_changed:
            return False, "no math changed"
        return True, ""

    def _apply_critic(self, name: str, result: CallResult, n: int, diff: str, rec: RoundLog) -> list[str]:
        s, cfg = self.state, self.cfg
        out: CriticOutput = result.output  # type: ignore[assignment]
        actor = f"critic:{name}"
        ran_code = sum(v for k, v in result.tool_calls.items() if "code" in k) > 0

        for v in out.verifications:
            issue = s.issue(v.issue_id)
            if issue is None or issue.raised_by != actor or not issue.awaiting_verification:
                continue
            issue.log(n, actor, "verification", f"{v.verdict}: {v.reason}")
            issue.awaiting_verification = False
            if v.verdict == "accept":
                issue.status = "resolved"
            else:
                issue.strikes += 1
        for issue in s.issues:
            if issue.raised_by == actor and issue.awaiting_verification:
                issue.awaiting_verification = False
                issue.strikes += 1
                issue.log(n, actor, "verification", "reject: the critic did not confirm the fix")

        open_titles = {_norm_title(i.title) for i in s.issues if i.status in ("open", "needs_user")}
        late_ids: list[str] = []
        for d in out.new_issues:
            if _norm_title(d.title) in open_titles:
                rec.notes.append(f"{actor}: duplicate issue skipped: {d.title}")
                continue
            severity, late = d.severity, False
            if severity == "blocking" and n > 1 and not quote_in_diff(d.quote, diff):
                if d.late and s.late_used.get(name, 0) < cfg.late_issues_per_critic:
                    s.late_used[name] = s.late_used.get(name, 0) + 1
                    late = True
                else:
                    severity = "note"
                    rec.notes.append(f"{actor}: '{d.title}' did not quote changed text; filed as a note")
            verified = d.verified and ran_code
            if d.verified and not ran_code:
                rec.notes.append(f"{actor}: '{d.title}' claimed verified but no code ran; marked unverified")
            issue = Issue(id=s.next_issue_id(), title=d.title, severity=severity, raised_by=actor, raised_round=n,
                          section=d.section, quote=d.quote, description=d.description, suggested_fix=d.suggested_fix,
                          evidence=d.evidence, verified=verified)
            issue.log(n, actor, "raised", d.title + (" (late)" if late else ""))
            s.issues.append(issue)
            open_titles.add(_norm_title(d.title))
            if late:
                late_ids.append(issue.id)
        return late_ids

    def _build_cases(self, responded: dict[str, str], late_ids: list[str]) -> list[Case]:
        s, cfg = self.state, self.cfg
        cases: dict[str, str] = {}
        for iid, action in responded.items():
            issue = s.issue(iid)
            if issue is None or not issue.blocking_open or action not in ("disputed", "needs_user"):
                continue
            kind = "dispute" if action == "disputed" else "needs_user_claim"
            cases[iid] = "final" if issue.strikes >= cfg.max_strikes - 1 else kind
        for issue in s.issues:
            if issue.awaiting_verification and issue.id not in cases:  # nobody else can verify it
                cases[issue.id] = "final" if issue.strikes >= cfg.max_strikes - 1 else "verify_fix"
        for issue in s.open_blocking():
            if issue.strikes >= cfg.max_strikes and issue.id not in cases:
                cases[issue.id] = "final"
        for iid in late_ids:
            cases.setdefault(iid, "late")
        return [Case(issue_id=k, kind=v) for k, v in cases.items()]  # type: ignore[arg-type]

    def _apply_rulings(self, cases: list[Case], out: ArbiterOutput, n: int, rec: RoundLog) -> None:
        s = self.state
        by_id = {r.issue_id: r for r in out.rulings}
        for case in cases:
            issue = s.issue(case.issue_id)
            if issue is None:
                continue
            r = by_id.get(case.issue_id)
            decision = r.decision if r and r.decision in ALLOWED_DECISIONS[case.kind] else None
            if r and decision is None:
                rec.notes.append(f"arbiter gave '{r.decision}' for {case.kind} case {issue.id}; not allowed, default applied")
            if decision is None:
                decision = DEFAULT_DECISION[case.kind]
            reason = r.reason if r else "no ruling given; default applied"
            issue.log(n, "arbiter", "ruling", f"{decision}: {reason}")
            issue.awaiting_verification = False
            if decision == "resolved":
                issue.status = "resolved"
            elif decision == "dismissed":
                issue.status = "dismissed"
            elif decision == "needs_user":
                issue.status = "needs_user"
                issue.user_question = (r.user_question if r and r.user_question else "") or issue.user_question or \
                    f"The council could not settle '{issue.title}' ({issue.description}). How should the plan handle it?"
            elif decision == "note":
                issue.severity = "note"
            elif decision == "upheld" and case.kind != "late":
                issue.strikes += 1
            if issue.raised_by == "system" and decision in ("resolved", "dismissed", "needs_user"):
                s.suppressed_checks.append(issue.system_key)

    # ------------------------------------------------------------ stopping & questions

    def _limit_reason(self) -> tuple[str, str] | None:
        s = self.state
        done = len(s.rounds)
        open_n = len(s.open_blocking())
        if done >= s.round_limit:
            return "max_rounds", f"Reached the round limit ({s.round_limit}) with {open_n} blocking issue(s) open."
        if s.cost_usd >= s.cost_limit:
            return "budget", f"Spent ${s.cost_usd:.2f} of the ${s.cost_limit:.2f} limit."
        if s.rounds:
            projected = mean(r.cost_usd for r in s.rounds[-3:])
            if s.cost_usd + projected > s.cost_limit:
                return "budget", (f"Another round would cost about ${projected:.2f}, exceeding the ${s.cost_limit:.2f} "
                                  f"limit (spent ${s.cost_usd:.2f}). {open_n} blocking issue(s) open.")
        return None

    def _ask_user_questions(self) -> None:
        if not self.ui.interactive:
            return
        s = self.state
        n = len(s.rounds)
        for issue in s.issues:
            if issue.status != "needs_user" or issue.user_asked:
                continue
            issue.user_asked = True
            question = issue.user_question or issue.title
            default = issue.assumption or "keep the plan's current assumption"
            answer = self.ui.ask(f"[{issue.id}] {question}", default=default)
            if answer:
                issue.user_answer = answer
                issue.status = "open"
                issue.strikes = 0
                issue.log(n, "user", "answer", answer)
                s.clarifications.append(f"Re {issue.id} ({question}): {answer}")

    def _finish(self, status: str, reason: str) -> None:
        s = self.state
        s.status = status  # type: ignore[assignment]
        s.exit_reason = reason
        s.phase = "done"
        self.save()
        self._write_outputs()
        self.ui.info(f"\n{status.upper()}: {reason}\nCost: ${s.cost_usd:.2f} (estimate). Plan: {self.run_dir / 'PLAN.md'}")

    # ------------------------------------------------------------ plumbing

    def _spec(self, key: str, agent, task: str, output, tools: tuple[str, ...] = (), meta: dict | None = None) -> CallSpec:
        content = self._pdf_blocks() + [{"type": "text", "text": task}]
        return CallSpec(key, agent, prompts.shared_system(self.state, self.cfg), content, output, tools, meta or {})

    def _call(self, specs: list[CallSpec]) -> dict[str, CallResult]:
        results = self.llm.run(specs)
        for key, r in results.items():
            if getattr(r, "filled", None):
                self.ui.info(f"  note: {key} reply ({r.model}) left out {', '.join(r.filled[:6])}; filled with empty values")
            self.state.cost_usd += r.usage.cost_usd
            if self.state.phase == "setup":
                self.state.setup_cost_usd += r.usage.cost_usd
        return results

    def _pdf_blocks(self) -> list[dict[str, Any]]:
        if self._pdfs is None:
            blocks = []
            for p in self.state.pdf_paths:
                path = Path(p)
                if not path.exists():
                    self.ui.info(f"warning: attached PDF missing: {p}")
                    continue
                data = base64.standard_b64encode(path.read_bytes()).decode()
                blocks.append({"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": data},
                               "title": path.name})
            if blocks:
                blocks[-1]["cache_control"] = prompts.cache_mark(self.cfg.cache_ttl)
            self._pdfs = blocks
        return list(self._pdfs)

    def save(self) -> None:
        (self.run_dir / "state.json").write_text(self.state.model_dump_json(indent=2))

    def _write_outputs(self) -> None:
        from .report import write_plan_outputs
        write_plan_outputs(self.state, self.run_dir)
