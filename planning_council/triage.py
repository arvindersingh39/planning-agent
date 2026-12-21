"""Idea triage: decide which ideas deserve a full plan.

1. One cheap card per idea (value, cost, chance of success, riskiest
   assumption, cheapest test, existing tools via web search).
2. Code filters: ideas fully covered by an existing tool -> "use X instead";
   ideas over the time budget -> parked.
3. Swiss-style tournament of pairwise comparisons, judged against the user's
   research profile and past decisions. Each pair is judged twice with the
   order swapped; disagreement counts as a tie, cancelling position bias.
4. Bradley-Terry fit, with bootstrap to estimate P(best). If the top two are
   too close, recommend running both cheap tests rather than planning both.
"""

from __future__ import annotations

import json
import math
import random
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from . import prompts
from .config import CouncilConfig
from .council import UI, slugify
from .llm import LLM, CallSpec
from .models import Comparison, IdeaCard, IdeaList


@dataclass
class Game:
    a: int
    b: int
    score: float  # 1 = a wins, 0 = b wins, 0.5 = tie
    reasons: tuple[str, str] = ("", "")


@dataclass
class TriageResult:
    out_dir: Path
    cards: list[IdeaCard]
    ranking: list[int]  # indices into cards, best first (candidates only)
    strengths: dict[int, float]
    p_best: dict[int, float]
    reuse: list[int] = field(default_factory=list)
    parked: list[int] = field(default_factory=list)
    games: list[Game] = field(default_factory=list)
    too_close: bool = False
    cost_usd: float = 0.0


def parse_ideas(text: str) -> list[str]:
    """Ideas as '## heading' blocks, or else as bullet/numbered lines."""
    if re.search(r"^##\s+", text, re.M):
        blocks = re.split(r"^##\s+", text, flags=re.M)[1:]
        return [b.strip() for b in blocks if b.strip()]
    ideas = []
    for line in text.splitlines():
        m = re.match(r"^\s*(?:[-*+]|\d+[.)])\s+(.*\S)", line)
        if m:
            ideas.append(m.group(1))
    return ideas


def load_decisions(path: Path, limit: int) -> list[dict]:
    if not path.exists():
        return []
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    return rows[-limit:] if limit else rows


def record_decision(path: Path, picked: str, over: list[str], reason: str, source: str = "") -> None:
    row = {"date": datetime.now().isoformat(timespec="seconds"), "picked": picked, "over": over,
           "reason": reason, "source": source}
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")


# ---------------------------------------------------------------- ranking math


def bradley_terry(n: int, games: list[Game], iters: int = 300, prior: float = 0.5) -> list[float]:
    """Strengths by the MM algorithm. Ties count half a win each. Every item also
    plays a virtual tie of weight `prior` against an average opponent (strength 1),
    which keeps strengths finite for unbeaten or winless items."""
    wins = [prior] * n
    for g in games:
        wins[g.a] += g.score
        wins[g.b] += 1 - g.score
    p = [1.0] * n
    for _ in range(iters):
        new = []
        for i in range(n):
            denom = 2 * prior / (p[i] + 1.0)
            for g in games:
                if g.a == i:
                    denom += 1 / (p[i] + p[g.b])
                elif g.b == i:
                    denom += 1 / (p[i] + p[g.a])
            new.append(wins[i] / denom)
        gm = math.exp(sum(math.log(x) for x in new) / n)
        p = [x / gm for x in new]
    return p


def bootstrap_p_best(n: int, games: list[Game], samples: int = 200, seed: int = 0) -> list[float]:
    if not games:
        return [1.0 / n] * n
    rng = random.Random(seed)
    tops = [0] * n
    for _ in range(samples):
        sample = [games[rng.randrange(len(games))] for _ in games]
        p = bradley_terry(n, sample, iters=100)
        best = max(p)
        leaders = [i for i in range(n) if p[i] >= best * (1 - 1e-6)]
        for i in leaders:  # share credit on ties instead of favouring the first index
            tops[i] += 1 / len(leaders)
    return [t / samples for t in tops]


def swiss_pairs(order: list[int], points: dict[int, float], played: set[frozenset], rng: random.Random) -> list[tuple[int, int]]:
    """Pair items with similar points, avoiding rematches where possible."""
    pool = sorted(order, key=lambda i: (-points[i], rng.random()))
    pairs = []
    while len(pool) > 1:
        a = pool.pop(0)
        partner = next((b for b in pool if frozenset((a, b)) not in played), pool[0])
        pool.remove(partner)
        pairs.append((a, partner))
    return pairs


# ---------------------------------------------------------------- run


class TriageRun:
    def __init__(self, ideas: list[str], cfg: CouncilConfig, llm: LLM, ui: UI | None = None,
                 profile: str = "", decisions_path: Path | None = None, out_dir: Path | None = None,
                 label: str = "ideas"):
        self.ideas = ideas
        self.cfg = cfg
        self.llm = llm
        self.ui = ui or UI()
        self.profile = profile
        self.decisions_path = Path(decisions_path or "decisions.jsonl")
        base = Path(out_dir or cfg.output_dir)
        self.out_dir = base / f"{datetime.now():%Y-%m-%d-%H%M}-triage-{slugify(label)}"
        n = 2
        while self.out_dir.exists():
            self.out_dir = base / f"{datetime.now():%Y-%m-%d-%H%M}-triage-{slugify(label)}-{n}"
            n += 1
        self.cost = 0.0

    @classmethod
    def generate_ideas(cls, problem: str, n: int, cfg: CouncilConfig, llm: LLM, profile: str = "") -> tuple[list[str], float]:
        system = prompts.triage_system(profile, [], cfg.cache_ttl)
        spec = CallSpec("generate", cfg.triage.card, system, [{"type": "text", "text": prompts.generate_task(problem, n)}],
                        IdeaList, meta={"role": "generate"})
        res = llm.run([spec])["generate"]
        ideas = [f"{i.title}\n{i.description}\n(Problem: {problem})" for i in res.output.ideas]  # type: ignore[attr-defined]
        return ideas, res.usage.cost_usd

    def _run(self, specs: list[CallSpec]):
        results = self.llm.run(specs)
        self.cost += sum(r.usage.cost_usd for r in results.values())
        return results

    def run(self) -> TriageResult:
        cfg, tcfg = self.cfg, self.cfg.triage
        if not self.ideas:
            raise ValueError("No ideas to triage.")
        decisions = load_decisions(self.decisions_path, tcfg.recent_decisions)
        system = prompts.triage_system(self.profile, decisions, cfg.cache_ttl)

        self.ui.info(f"[triage] assessing {len(self.ideas)} idea(s)...")
        tools = ("web_search",) if cfg.web else ()
        specs = [CallSpec(f"card-{i}", tcfg.card, system, [{"type": "text", "text": prompts.card_task(idea, cfg.web)}],
                          IdeaCard, tools=tools, meta={"role": "card", "index": i, "idea": idea})
                 for i, idea in enumerate(self.ideas)]
        results = self._run(specs)
        cards: list[IdeaCard] = [results[f"card-{i}"].output for i in range(len(self.ideas))]  # type: ignore[misc]

        reuse = [i for i, c in enumerate(cards) if any(t.coverage == "full" for t in c.existing_tools)]
        parked = [i for i, c in enumerate(cards) if i not in reuse and tcfg.max_build_days and c.build_days > tcfg.max_build_days]
        cands = [i for i in range(len(cards)) if i not in reuse and i not in parked]

        games: list[Game] = []
        if len(cands) >= 2:
            games = self._tournament(cards, cands, system)
        local = {c: k for k, c in enumerate(cands)}
        local_games = [Game(local[g.a], local[g.b], g.score, g.reasons) for g in games]
        if cands:
            strengths_l = bradley_terry(len(cands), local_games)
            p_best_l = bootstrap_p_best(len(cands), local_games)
        else:
            strengths_l, p_best_l = [], []
        strengths = {c: strengths_l[k] for c, k in local.items()}
        p_best = {c: p_best_l[k] for c, k in local.items()}
        ranking = sorted(cands, key=lambda i: -strengths[i])
        too_close = len(ranking) >= 2 and p_best[ranking[0]] < 0.6 and p_best[ranking[1]] >= 0.25

        result = TriageResult(self.out_dir, cards, ranking, strengths, p_best, reuse, parked, games, too_close, self.cost)
        self._write(result)
        self._maybe_decide(result)
        self.ui.info(f"\n[triage] done: {self.out_dir / 'TRIAGE.md'} (cost ${self.cost:.2f}, estimate)")
        return result

    def _tournament(self, cards: list[IdeaCard], cands: list[int], system) -> list[Game]:
        tcfg = self.cfg.triage
        rounds = tcfg.swiss_rounds or min(len(cands) - 1, math.ceil(math.log2(len(cands))) + 1)
        rng = random.Random(0)
        points = {i: 0.0 for i in cands}
        played: set[frozenset] = set()
        games: list[Game] = []
        for r in range(rounds):
            pairs = [p for p in swiss_pairs(cands, points, played, rng) if frozenset(p) not in played]
            if not pairs:
                break
            self.ui.info(f"[triage] comparison round {r + 1}/{rounds}: {len(pairs)} pair(s), judged both ways")
            specs = []
            for a, b in pairs:
                for first, second, tag in ((a, b, "ab"), (b, a, "ba")):
                    specs.append(CallSpec(f"cmp-{r}-{a}-{b}-{tag}", tcfg.judge, system,
                                          [{"type": "text", "text": prompts.compare_task(_card_text(cards[first]), _card_text(cards[second]))}],
                                          Comparison, meta={"role": "judge", "first": first, "second": second}))
            results = self._run(specs)
            for a, b in pairs:
                ab: Comparison = results[f"cmp-{r}-{a}-{b}-ab"].output  # type: ignore[assignment]
                ba: Comparison = results[f"cmp-{r}-{a}-{b}-ba"].output  # type: ignore[assignment]
                a_votes = (ab.winner == "first") + (ba.winner == "second")
                b_votes = (ab.winner == "second") + (ba.winner == "first")
                score = 1.0 if a_votes == 2 else 0.0 if b_votes == 2 else 0.5
                games.append(Game(a, b, score, (ab.reasoning, ba.reasoning)))
                points[a] += score
                points[b] += 1 - score
                played.add(frozenset((a, b)))
        return games

    # ------------------------------------------------------------ output

    def _write(self, res: TriageResult) -> None:
        out = self.out_dir
        (out / "picks").mkdir(parents=True, exist_ok=True)
        (out / "cards.json").write_text(json.dumps([c.model_dump() for c in res.cards], indent=2))
        for rank, i in enumerate(res.ranking, 1):
            (out / "picks" / f"{rank}-{slugify(res.cards[i].title)}.md").write_text(pick_problem(res.cards[i], self.ideas[i]))
        (out / "TRIAGE.md").write_text(render_triage(res, self.ideas))
        (out / "state.json").write_text(json.dumps({
            "ideas": self.ideas, "ranking": res.ranking, "reuse": res.reuse, "parked": res.parked,
            "strengths": {str(k): v for k, v in res.strengths.items()}, "p_best": {str(k): v for k, v in res.p_best.items()},
            "games": [g.__dict__ for g in res.games], "too_close": res.too_close, "cost_usd": res.cost_usd,
            "titles": [c.title for c in res.cards],
        }, indent=2))

    def _maybe_decide(self, res: TriageResult) -> None:
        if not self.ui.interactive or not res.ranking:
            return
        self.ui.info("\nShortlist:")
        for rank, i in enumerate(res.ranking, 1):
            self.ui.info(f"  {rank}. {res.cards[i].title}  (P(best) {res.p_best[i]:.0%})")
        choice = self.ui.ask("Which do you pick? Give the number, then optionally ' - your reason'. Enter = skip.")
        if not choice:
            return
        m = re.match(r"\s*(\d+)\s*(?:[-:,]\s*(.*))?$", choice)
        if not m or not (1 <= int(m.group(1)) <= len(res.ranking)):
            self.ui.info("Not recognised; no decision recorded.")
            return
        rank = int(m.group(1))
        picked = res.cards[res.ranking[rank - 1]].title
        over = [res.cards[i].title for i in res.ranking if i != res.ranking[rank - 1]]
        record_decision(self.decisions_path, picked, over, (m.group(2) or "").strip(), str(self.out_dir))
        self.ui.info(f"Recorded. Next: council plan --problem-file \"{next((self.out_dir / 'picks').glob(f'{rank}-*.md'))}\"")


def _card_text(c: IdeaCard) -> str:
    tools = "; ".join(f"{t.name} ({t.coverage})" for t in c.existing_tools) or "none found"
    return (f"**{c.title}**: {c.summary}\nBottleneck removed: {c.bottleneck}\nUsage: {c.usage}\n"
            f"Build: ~{c.build_days:g} days; first useful result: ~{c.first_result_days:g} days; P(success) {c.p_success:.0%}\n"
            f"Riskiest assumption: {c.riskiest_assumption}\nCheapest test: {c.cheapest_test}\n"
            f"Existing tools: {tools}\nReuse: {c.reuse}")


def pick_problem(card: IdeaCard, idea: str) -> str:
    """A problem file for `council plan`, carrying the triage findings forward."""
    tools = "\n".join(f"- {t.name} ({t.coverage}): {t.url}" for t in card.existing_tools) or "- none found"
    return (f"# {card.title}\n\n{idea}\n\n## From idea triage\n- Bottleneck: {card.bottleneck}\n"
            f"- Riskiest assumption (Step 1 must test it): {card.riskiest_assumption}\n"
            f"- Cheapest test: {card.cheapest_test}\n- Estimated build: ~{card.build_days:g} days\n\n"
            f"## Existing tools to consider reusing\n{tools}\n")


def render_triage(res: TriageResult, ideas: list[str]) -> str:
    cards = res.cards
    out = ["# Idea triage"]
    if res.ranking:
        top = cards[res.ranking[0]]
        if res.too_close:
            second = cards[res.ranking[1]]
            rec = (f"**Too close to call** between **{top.title}** (P(best) {res.p_best[res.ranking[0]]:.0%}) and "
                   f"**{second.title}** (P(best) {res.p_best[res.ranking[1]]:.0%}). Don't plan both: run each one's "
                   f"cheapest test first.\n- {top.title}: {top.cheapest_test}\n- {second.title}: {second.cheapest_test}")
        else:
            rec = (f"**Pursue: {top.title}** (P(best) {res.p_best[res.ranking[0]]:.0%}). Start with its cheapest test: "
                   f"{top.cheapest_test}")
        out.append("## Recommendation\n" + rec)
        rows = []
        for rank, i in enumerate(res.ranking, 1):
            c = cards[i]
            w = sum(1 for g in res.games if (g.a == i and g.score == 1) or (g.b == i and g.score == 0))
            l = sum(1 for g in res.games if (g.a == i and g.score == 0) or (g.b == i and g.score == 1))
            t = sum(1 for g in res.games if i in (g.a, g.b) and g.score == 0.5)
            rows.append(f"| {rank} | {c.title} | {res.strengths[i]:.2f} | {res.p_best[i]:.0%} | {w}-{t}-{l} | "
                        f"{c.build_days:g} | {c.first_result_days:g} | {c.p_success:.0%} |")
        out.append("## Ranking\nStrength is a Bradley-Terry score from pairwise comparisons (each judged both ways). "
                   "P(best) comes from bootstrap resampling of those comparisons.\n\n"
                   "| # | Idea | Strength | P(best) | W-T-L | Build days | Days to first result | P(success) |\n"
                   "|---|---|---|---|---|---|---|---|\n" + "\n".join(rows))
        details = []
        for rank, i in enumerate(res.ranking[:3], 1):
            details.append(f"### {rank}. {cards[i].title}\n{_card_text(cards[i])}\n\n"
                           f"Plan it: `council plan --problem-file picks/{rank}-{slugify(cards[i].title)}.md`")
        out.append("## Top ideas\n" + "\n\n".join(details))
    if res.reuse:
        out.append("## Use an existing tool instead\n" + "\n".join(
            f"- **{cards[i].title}**: " + "; ".join(f"[{t.name}]({t.url})" for t in cards[i].existing_tools if t.coverage == "full")
            for i in res.reuse))
    if res.parked:
        out.append("## Parked (over the time budget)\n" + "\n".join(f"- **{cards[i].title}**: ~{cards[i].build_days:g} days" for i in res.parked))
    if res.games:
        lines = [f"- {cards[g.a].title} vs {cards[g.b].title}: "
                 + ("first wins" if g.score == 1 else "second wins" if g.score == 0 else "tie")
                 + f". {g.reasons[0]}" for g in res.games]
        out.append("<details><summary>All comparisons</summary>\n\n" + "\n".join(lines) + "\n</details>")
    out.append(f"*Estimated cost: ${res.cost_usd:.2f}. Record your choice with `council decide {res.out_dir} --pick N --reason \"...\"` "
               "so future triage learns your taste.*")
    return "\n\n".join(out) + "\n"
