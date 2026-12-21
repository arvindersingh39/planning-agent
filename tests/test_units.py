"""Unit tests: plan editing, diffs, checks, schemas, recon, triage maths."""

from __future__ import annotations

import json

from planning_council.models import Edit, IdeaCard, ExistingTool, Comparison, PlannerOutput, CriticOutput
from planning_council.plan_doc import (apply_edits, quote_in_diff, render_agent_view, render_final, structure_problems,
                                       touches_math, unified_diff)
from planning_council.recon import gather
from planning_council.schema import strict_schema
from planning_council.triage import Game, TriageRun, bootstrap_p_best, bradley_terry, parse_ideas, load_decisions, record_decision
from planning_council.council import UI

from conftest import FakeLLM, draft, rep


def sections():
    s, problems = apply_edits([], draft().edits)
    assert not problems
    return s


def test_edits_leave_other_sections_untouched():
    s = sections()
    new, problems = apply_edits(s, [rep("step-load", "Load data", "new body\n**Done when:** ok"),
                                    Edit(op="insert", anchor="step-qc", after="step-load", title="QC", body="**Done when:** ok"),
                                    Edit(op="delete", anchor="guardrails", after="", title="", body="")])
    assert not problems
    anchors = [x.anchor for x in new]
    assert anchors.index("step-qc") == anchors.index("step-load") + 1
    assert "guardrails" not in anchors
    old = {x.anchor: x for x in s}
    for x in new:
        if x.anchor not in ("step-load", "step-qc"):
            assert x == old[x.anchor]


def test_steps_are_numbered_by_code_and_refs_resolved():
    s, _ = apply_edits(sections(), [Edit(op="insert", anchor="step-qc", after="step-load", title="QC", body="**Done when:** ok")])
    view = render_agent_view(s)
    assert "[§step-fit] Step 3: Fit curves" in view
    final = render_final(s)
    assert "| R2 | Step 3 |" in final and "§" not in final


def test_quote_must_be_in_added_lines():
    s = sections()
    new, _ = apply_edits(s, [rep("step-load", "Load data", "Validate columns with pandera.\n**Done when:** ok")])
    diff = unified_diff(render_agent_view(s), render_agent_view(new))
    assert quote_in_diff("validate columns   with pandera", diff)
    assert not quote_in_diff("Fit curves", diff)  # unchanged text
    assert not quote_in_diff("pandera", diff)  # too short to be a real quote


def test_touches_math_only_when_math_sections_change():
    s = sections()
    no_math, _ = apply_edits(s, [rep("step-load", "Load data", "x\n**Done when:** ok")])
    assert not touches_math(s, no_math)
    math, _ = apply_edits(s, [rep("step-fit", "Fit curves", "**Math spec:** changed\n**Done when:** ok")])
    assert touches_math(s, math)


def test_structure_checks():
    s = sections()
    assert structure_problems(s, ["R1", "R2"]) == {}
    probs = structure_problems(s, ["R1", "R2", "R3"])
    assert set(probs) == {"trace:R3"}
    no_done, _ = apply_edits(s, [rep("step-load", "Load data", "no check here")])
    assert "done-when:step-load" in structure_problems(no_done, ["R1", "R2"])
    missing, _ = apply_edits(s, [Edit(op="delete", anchor="validation", after="", title="", body="")])
    assert "missing:validation" in structure_problems(missing, ["R1", "R2"])


def test_schemas_are_strict():
    for model in (PlannerOutput, CriticOutput, IdeaCard):
        schema = strict_schema(model)
        text = json.dumps(schema)
        assert "$ref" not in text and "$defs" not in text

        def walk(node):
            if isinstance(node, dict):
                if node.get("type") == "object":
                    assert node["additionalProperties"] is False
                    assert set(node["required"]) == set(node["properties"])
                for v in node.values():
                    walk(v)
            elif isinstance(node, list):
                for v in node:
                    walk(v)
        walk(schema)


def test_recon_profiles_csv(tmp_path):
    f = tmp_path / "plate.csv"
    f.write_text("well,conc,signal,label\nA1,0.1,100,ctrl\nA2,1,,drug\nA3,10,40.5,drug\n")
    notes = tmp_path / "notes.md"
    notes.write_text("Use 4PL.")
    r = gather([f, notes, tmp_path / "missing.csv"])
    assert "3 data rows, 4 columns" in r.profile
    assert "| signal | float | 33.3% |" in r.profile
    assert "| conc | float | 0.0% |" in r.profile
    assert "Use 4PL." in r.text_context
    assert any("not found" in w for w in r.warnings)


# ---------------------------------------------------------------- triage


def test_parse_ideas():
    assert parse_ideas("## A\ntext\n## B\nmore") == ["A\ntext", "B\nmore"]
    assert parse_ideas("- one\n* two\n3. three\nnot an idea") == ["one", "two", "three"]


def test_bradley_terry_orders_consistent_winners():
    games = [Game(0, 1, 1), Game(1, 2, 1), Game(0, 2, 1), Game(0, 1, 1)]
    p = bradley_terry(3, games)
    assert p[0] > p[1] > p[2]
    assert abs(sum(bootstrap_p_best(3, games)) - 1) < 1e-9


def card(title: str, full: bool = False) -> IdeaCard:
    return IdeaCard(title=title, bottleneck="b", usage="weekly", build_days=3, first_result_days=1, p_success=0.7,
                    riskiest_assumption="r", cheapest_test="t", reuse="high", summary="s",
                    existing_tools=[ExistingTool(name="tool", url="https://example.org", coverage="full" if full else "partial")])


def run_triage(cfg, judge, ideas, cards_by_idea, tmp_path):
    def card_h(spec):
        return cards_by_idea[spec.meta["idea"]]

    def judge_h(spec):
        return judge(spec.meta["first"], spec.meta["second"])

    llm = FakeLLM({"card": card_h, "judge": judge_h})
    return TriageRun(ideas, cfg, llm, UI(quiet=True), decisions_path=tmp_path / "d.jsonl", out_dir=tmp_path).run(), llm


def test_triage_ranks_by_judged_quality(cfg, tmp_path):
    ideas = ["a", "b", "c", "d", "e"]
    quality = {0: 1, 1: 5, 2: 3, 3: 4, 4: 2}
    cards = {i: card(i.upper()) for i in ideas}

    def judge(first, second):
        return Comparison(reasoning="", winner="first" if quality[first] > quality[second] else "second")

    res, llm = run_triage(cfg, judge, ideas, cards, tmp_path)
    assert res.ranking[0] == 1
    assert not res.too_close
    assert (res.out_dir / "TRIAGE.md").exists()
    assert any(p.name.startswith("1-") for p in (res.out_dir / "picks").iterdir())
    # every pair judged in both orders
    pairs = [(c.meta["first"], c.meta["second"]) for c in llm.calls if c.meta["role"] == "judge"]
    assert all((b, a) in pairs for a, b in pairs)


def test_position_bias_becomes_ties(cfg, tmp_path):
    ideas = ["a", "b", "c", "d"]
    cards = {i: card(i.upper()) for i in ideas}
    res, _ = run_triage(cfg, lambda f, s: Comparison(reasoning="", winner="first"), ideas, cards, tmp_path)
    assert all(g.score == 0.5 for g in res.games)
    assert res.too_close


def test_existing_tool_filter(cfg, tmp_path):
    ideas = ["a", "b", "c"]
    cards = {"a": card("A", full=True), "b": card("B"), "c": card("C")}
    res, _ = run_triage(cfg, lambda f, s: Comparison(reasoning="", winner="tie"), ideas, cards, tmp_path)
    assert res.reuse == [0] and 0 not in res.ranking
    assert "Use an existing tool instead" in (res.out_dir / "TRIAGE.md").read_text()


def test_decisions_feed_the_judge(cfg, tmp_path):
    record_decision(tmp_path / "d.jsonl", "B", ["A"], "saves me hours weekly")
    assert load_decisions(tmp_path / "d.jsonl", 10)[0]["picked"] == "B"
    ideas = ["a", "b"]
    cards = {"a": card("A"), "b": card("B")}
    _, llm = run_triage(cfg, lambda f, s: Comparison(reasoning="", winner="tie"), ideas, cards, tmp_path)
    judge_call = next(c for c in llm.calls if c.meta["role"] == "judge")
    assert "saves me hours weekly" in judge_call.system[0]["text"]


def test_schema_keeps_fields_named_like_keywords():
    """Regression: fields named 'title' (Brief, Section, NewIssue, IdeaCard...) must survive schema cleaning."""
    from planning_council.models import Brief, Section, NewIssue, IdeaCard, Edit, GeneratedIdea
    for model in (Brief, Section, NewIssue, IdeaCard, Edit, GeneratedIdea):
        schema = strict_schema(model)
        assert set(schema["properties"]) == set(model.model_fields), model.__name__
        assert "title" in schema["properties"] and "title" in schema["required"]
        assert "title" not in {k for k in schema if k != "properties"}  # pydantic's label is still dropped


def test_every_output_schema_matches_its_model():
    """Each nested object in every agent schema lists exactly the model's fields."""
    from planning_council import models as m
    from pydantic import BaseModel
    outputs = (m.Brief, m.PriorArt, m.PlannerOutput, m.CriticOutput, m.ArbiterOutput, m.IdeaCard, m.Comparison, m.IdeaList)
    for model in outputs:
        def check(cls, node):
            assert set(node["properties"]) == set(cls.model_fields), cls.__name__
            for name, f in cls.model_fields.items():
                ann = f.annotation
                inner = getattr(ann, "__args__", (ann,))[0] if getattr(ann, "__origin__", None) is list else ann
                if isinstance(inner, type) and issubclass(inner, BaseModel):
                    sub = node["properties"][name]
                    check(inner, sub["items"] if sub.get("type") == "array" else sub)
        check(model, strict_schema(model))
