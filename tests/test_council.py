"""The debate loop's stopping rules, tested with a scripted fake LLM."""

from __future__ import annotations

from collections import Counter

import pytest

from planning_council.council import UI, PlanRun
from planning_council.llm import AgentError

from conftest import (TRACE_FULL, TRACE_MISSING_R2, FakeLLM, arbiter, brief, critic, draft, new_issue, rep, resp,
                      revise)


def script(planner=None, critics=None, arbiter_fn=None):
    planner = planner or {}
    critics = critics or {}

    def planner_h(spec):
        n = spec.meta["round"]
        out = planner.get(n)
        if callable(out):
            out = out(spec)
        return out or (draft() if n == 1 else revise([]))

    def critic_h(spec):
        out = critics.get((spec.meta["critic"], spec.meta["round"]))
        if callable(out):
            out = out(spec)
        return out or critic()

    return {
        "brief": lambda s: brief(),
        "planner": planner_h,
        "critic": critic_h,
        "arbiter": arbiter_fn or (lambda s: arbiter()),
    }


def make_run(cfg, handlers, interactive=False, answers=None, cost=0.01):
    llm = FakeLLM(handlers, cost)
    run = PlanRun.create("Fit dose-response curves from plate CSVs", [], cfg, llm,
                         UI(interactive=interactive, quiet=True, answers=answers))
    return run, llm


def step_load_edit(n: int, extra: str = ""):
    return rep("step-load", "Load data", f"**Objective:** load (revision {n}) {extra}\n**Done when:** prints 96 wells")


def test_converges_after_critic_verifies_fix(cfg):
    run, llm = make_run(cfg, script(
        planner={2: revise([resp("I1")], [step_load_edit(2, "Validate columns with a schema.")])},
        critics={("engineering", 1): critic([new_issue("No input validation")]),
                 ("engineering", 2): critic(verify=[("I1", "accept")])},
    ))
    state = run.run()
    assert state.status == "converged"
    assert len(state.rounds) == 2
    assert state.issue("I1").status == "resolved"
    assert state.rounds[1].skipped_critics == {"math": "no math changed"}
    assert not llm.roles("arbiter")  # nothing disputed, so the arbiter never ran
    plan = (run.run_dir / "PLAN.md").read_text()
    assert "Step 1: Load data" in plan and "Step 2: Fit curves" in plan
    assert "§step" not in plan
    assert "R2" in plan and "recovers known IC50" in plan  # requirements rendered into traceability
    assert (run.run_dir / "report.md").exists() and (run.run_dir / "transcript.md").exists()


def test_converges_in_round_one_when_clean(cfg):
    run, llm = make_run(cfg, script())
    state = run.run()
    assert state.status == "converged" and len(state.rounds) == 1
    assert len(llm.roles("critic", 1)) == 3  # all three critics review round 1


def test_untraced_requirement_blocks_convergence(cfg):
    run, _ = make_run(cfg, script(planner={
        1: draft(TRACE_MISSING_R2),
        2: lambda spec: revise([resp(run.state.open_blocking()[0].id)],
                               [rep("traceability", "Requirements → steps → tests", TRACE_FULL)]),
    }))
    state = run.run()
    system = [i for i in state.issues if i.raised_by == "system"]
    assert len(system) == 1 and system[0].system_key == "trace:R2"
    assert system[0].status == "resolved"
    assert state.status == "converged" and len(state.rounds) == 2


def test_strike_limit_ends_ping_pong_with_a_question_for_the_user(cfg):
    run, llm = make_run(cfg, script(
        planner={n: revise([resp("I1")], [step_load_edit(n)]) for n in range(2, 6)},
        critics={**{("engineering", 1): critic([new_issue("Wrong delimiter handling")])},
                 **{("engineering", n): critic(verify=[("I1", "reject")]) for n in range(2, 6)}},
        arbiter_fn=lambda s: arbiter(("I1", "upheld")),  # 'upheld' is not allowed for a final case
    ))
    state = run.run()
    issue = state.issue("I1")
    assert issue.status == "needs_user"
    assert state.status == "converged" and len(state.rounds) == 3
    assert [c.kind for c in state.rounds[2].cases] == ["final"]
    plan = (run.run_dir / "PLAN.md").read_text()
    assert "Unconfirmed assumptions" in plan and "I1" in plan


def test_dispute_goes_to_arbiter_and_can_be_dismissed(cfg):
    run, llm = make_run(cfg, script(
        planner={2: revise([resp("I1", "disputed")])},
        critics={("validity", 1): critic([new_issue("Needs a GPU")])},
        arbiter_fn=lambda s: arbiter(("I1", "dismissed")),
    ))
    state = run.run()
    assert state.issue("I1").status == "dismissed"
    assert state.status == "converged" and len(state.rounds) == 2
    assert [c.kind for c in state.rounds[1].cases] == ["dispute"]


def test_late_issue_must_quote_changed_text(cfg):
    cfg.max_rounds = 2
    run, _ = make_run(cfg, script(
        planner={2: revise([resp("I1")], [step_load_edit(2, "Validate columns with a pandera schema.")])},
        critics={("engineering", 1): critic([new_issue("No validation")]),
                 ("engineering", 2): critic([new_issue("Unquoted complaint", quote="text that is not in the diff")],
                                            verify=[("I1", "accept")]),
                 ("validity", 2): critic([new_issue("Schema too strict", quote="Validate columns with a pandera schema")])},
    ))
    state = run.run()
    by_title = {i.title: i for i in state.issues}
    assert by_title["Unquoted complaint"].severity == "note"
    assert by_title["Schema too strict"].severity == "blocking"
    assert state.status == "max_rounds"
    assert "Open blocking issues" in (run.run_dir / "PLAN.md").read_text()


def test_late_token_goes_to_arbiter_once_per_critic(cfg):
    cfg.max_rounds = 3
    run, llm = make_run(cfg, script(
        planner={2: revise([resp("I1")], [step_load_edit(2)]),
                 3: lambda spec: revise([resp(i.id) for i in run.state.open_blocking()], [step_load_edit(3)])},
        critics={("engineering", 1): critic([new_issue("First issue")]),
                 ("engineering", 2): critic([new_issue("Missed blocker", late=True)], verify=[("I1", "accept")]),
                 ("engineering", 3): critic([new_issue("Second late attempt", late=True)], verify=[("I2", "accept")])},
        arbiter_fn=lambda s: arbiter(*[(c["issue_id"], "upheld") for c in s.meta["cases"]]),
    ))
    state = run.run()
    by_title = {i.title: i for i in state.issues}
    assert [c.kind for c in state.rounds[1].cases] == ["late"]
    assert by_title["Missed blocker"].status == "resolved"
    assert by_title["Second late attempt"].severity == "note"  # token already spent
    assert state.status == "converged"


def test_stops_at_cost_limit(cfg):
    cfg.max_cost_usd = 10.0
    run, _ = make_run(cfg, script(critics={("engineering", 1): critic([new_issue("Problem")])}), cost=3.0)
    state = run.run()
    assert state.status == "budget" and len(state.rounds) == 1


def test_projects_next_round_cost(cfg):
    cfg.max_cost_usd = 7.0  # setup 1 + round 1 (planner + 3 critics) 4 = 5; another round ~4 would exceed 7
    run, _ = make_run(cfg, script(critics={("engineering", 1): critic([new_issue("Problem")])}), cost=1.0)
    state = run.run()
    assert state.status == "budget" and "Another round" in state.exit_reason


def test_resume_with_feedback_adds_a_user_issue(cfg):
    cfg.max_rounds = 1
    handlers = script(critics={("engineering", 1): critic([new_issue("Problem")])})
    run, llm = make_run(cfg, handlers)
    assert run.run().status == "max_rounds"

    def planner2(spec):
        return revise([resp(i.id) for i in resumed.state.open_blocking()], [step_load_edit(2)])

    handlers["planner"] = lambda spec: planner2(spec)
    handlers["critic"] = lambda spec: critic(verify=[("I1", "accept")]) if spec.meta["critic"] == "engineering" else critic()
    handlers["arbiter"] = lambda spec: arbiter(("I2", "resolved"))
    resumed = PlanRun.load(run.run_dir, cfg, llm, UI(quiet=True), feedback=["Use R, not Python"])
    state = resumed.run()
    user_issue = state.issue("I2")
    assert user_issue.raised_by == "user" and user_issue.status == "resolved"
    assert [c.kind for c in state.rounds[1].cases] == ["verify_fix"]  # no critic can verify a user's issue
    assert state.status == "converged"


def test_interactive_answer_reopens_issue(cfg):
    run, _ = make_run(cfg, script(
        planner={2: revise([resp("I1", "needs_user", assumption="96-well plates")]),
                 3: revise([resp("I1")], [step_load_edit(3, "Supports 384-well plates.")])},
        critics={("engineering", 1): critic([new_issue("Plate format unknown")]),
                 ("engineering", 3): critic(verify=[("I1", "accept")])},
        arbiter_fn=lambda s: arbiter(("I1", "needs_user")),
    ), interactive=True, answers=["", "We use 384-well plates"])
    state = run.run()
    issue = state.issue("I1")
    assert issue.user_answer == "We use 384-well plates"
    assert issue.status == "resolved"
    assert any("384-well" in c for c in state.clarifications)
    assert state.status == "converged" and len(state.rounds) == 3


def test_verified_flag_requires_code_to_have_run(cfg):
    run, _ = make_run(cfg, script(critics={
        ("math", 1): lambda s: (critic([new_issue("Fake check", "note", verified=True),
                                        new_issue("Real check", "note", verified=True)]), Counter()),
    }))
    state = run.run()
    assert not any(i.verified for i in state.issues)

    run2, _ = make_run(cfg, script(critics={
        ("math", 1): lambda s: (critic([new_issue("Real check", "note", verified=True)]), Counter({"bash_code_execution": 2})),
    }))
    state2 = run2.run()
    assert state2.issues[0].verified


def test_math_critic_gets_sandbox_and_others_share_prefix(cfg):
    run, llm = make_run(cfg, script())
    run.run()
    crit = {c.meta["critic"]: c for c in llm.roles("critic", 1)}
    assert crit["math"].tools == ("code_execution",)
    assert crit["engineering"].tools == ()
    # Shared cached prefix: same system blocks and plan block for every critic.
    assert crit["engineering"].system == crit["validity"].system == crit["math"].system
    assert crit["engineering"].content[0] == crit["validity"].content[0]


def test_agent_error_saves_state(cfg):
    def boom(spec):
        raise AgentError("planner: the model declined (category: bio)")
    run, _ = make_run(cfg, {"brief": lambda s: brief(), "planner": boom})
    with pytest.raises(AgentError):
        run.run()
    assert run.state.status == "error"
    assert (run.run_dir / "state.json").exists()


def test_brief_questions_come_before_approval_and_reshape_the_brief(cfg):
    from planning_council.models import QuestionForUser
    asked: list[str] = []

    class RecordingUI(UI):
        def ask(self, question, default=""):
            asked.append(question.splitlines()[0])
            return super().ask(question, default)

    def brief_h(spec):
        b = brief()
        task = spec.content[-1]["text"]
        if "answers from the user" in task:  # the rewrite after answers
            assert "Options surfaces too" in task
            b.title = "Rewritten with answers"
            b.questions = []
        else:
            b.questions = [QuestionForUser(question="Which data types?", why_it_matters="scope", default_assumption="prices"),
                           QuestionForUser(question="Which use?", why_it_matters="tails", default_assumption="backtesting")]
        return b

    llm = FakeLLM({**script(), "brief": brief_h})
    ui = RecordingUI(interactive=True, quiet=True, answers=["Options surfaces too", "", ""])
    run = PlanRun.create("problem", [], cfg, llm, ui)
    state = run.run()
    assert asked[:3] == ["Which data types?", "Which use?", "Approve this Brief? Press Enter to approve, or type the changes you want."]
    assert state.brief.title == "Rewritten with answers"
    confirmed = [a.text for a in state.assumptions if a.confirmed]
    assert confirmed == ["Which data types? -> Options surfaces too"]
    assert any("backtesting (re: Which use?)" == a.text for a in state.assumptions if not a.confirmed)


def test_step_numbers_in_titles_are_not_duplicated(cfg):
    from conftest import ins
    d = draft()
    d.edits = [ins(e.anchor, "Step 7: Load data" if e.anchor == "step-load" else e.title, e.body) for e in d.edits]
    run, _ = make_run(cfg, script(planner={1: d}))
    run.run()
    plan = (run.run_dir / "PLAN.md").read_text()
    assert "### Step 1: Load data" in plan and "Step 1: Step" not in plan
