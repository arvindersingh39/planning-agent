# Planning Agent

**A council of AI agents that debates a build plan until no blocking flaw survives, with the stopping rules enforced in code rather than left to the LLMs.**

[![tests](https://github.com/arvindersingh39/planning-agent/actions/workflows/tests.yml/badge.svg)](https://github.com/arvindersingh39/planning-agent/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.11%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)
![tests](https://img.shields.io/badge/tests-57%20offline-brightgreen)

You describe a research tool you want built. A planner drafts the plan, three critics attack it from different angles, and an arbiter settles disputes. Code tracks every issue and decides when the plan is done. The output is a single `PLAN.md` that a coding agent can build from step by step: architecture, data schemas, numbered build steps with runnable acceptance checks, and the pitfalls the debate uncovered.

It works with any model: Claude directly, anything on [OpenRouter](https://openrouter.ai/models) (GPT, Gemini, Grok, Qwen, DeepSeek, ...), or a local OpenAI-compatible server. One council can mix model families.

---

## Why

A single LLM writes plans that are fluent and confidently incomplete. Debate between agents helps, but naive debate loops either **stop too early** (someone says "looks good") or **never stop** (critics keep finding something to say, and plans grow with every round).

Planning Agent treats this as a control problem. **LLMs do the creative work; deterministic code owns the state and the decision to stop.**

## How it works

```mermaid
flowchart LR
    A[Problem +<br/>your files] --> R[Recon<br/><i>code profiles data</i>]
    R --> W[Prior-art<br/>web search]
    W --> B[Brief<br/>requirements · risks]
    B --> P[Planner<br/>edits plan]
    P --> C[3 Critics in parallel<br/>engineering · validity · math]
    C --> J[Arbiter<br/><i>only on disputes</i>]
    J --> S{Code:<br/>done?}
    S -- no --> P
    S -- yes --> O[PLAN.md]
```

- **Separation of powers.** Only the planner changes the plan. Only the critic who raised an issue, or the arbiter, can close it. Nobody grades their own work.
- **It can't quit early.**
  - Round 1 opens with a pre-mortem: each critic imagines the tool has failed six months on and explains why.
  - Code checks that every requirement is linked to a build step and an acceptance test.
  - Code profiles your data files, so agents work from facts instead of guesses.
- **It can't loop forever.**
  - Each issue gets two strikes before the arbiter must settle it.
  - After round 1, a new blocking issue must quote text that just changed, and code verifies the quote. The surface open to critique shrinks as the plan stabilises.
  - Round and cost caps stop runaway runs.
- **It asks you only what only you can answer.** Agents don't debate unknowable facts (your data, hardware, preferences). These become explicit assumptions at the top of the plan.

The full design and its trade-offs are in **[docs/DESIGN.md](docs/DESIGN.md)**.

## A real run

**[examples/synthetic-financial-ts/](examples/synthetic-financial-ts/)** is an unedited run on one of my own research problems: a generator for synthetic financial time series that reproduces the stylized facts of real markets (heavy tails, volatility clustering, long memory, leverage effect, microstructure) consistently across timeframes.

| Rounds | Cost | Blocking issues raised → resolved | Build steps | Models |
|---|---|---|---|---|
| 2 | $2.83 | 13 → 13 | 8, each with runnable "Done when" checks | GPT-6.3 Astra (planner, critics), Gemini 4 Neon (arbiter) |

Flaws a single-pass plan would likely have shipped:

- **Long-memory statistics were impossible to measure as designed.** Block-bootstrap intervals for lag-60 autocorrelation would have contained no lag-60 pairs at all. All three critics caught it independently.
- **Confidence intervals targeted the wrong number:** single draws instead of the reported ensemble median.
- **The audit meant to catch copied training data had a blind spot:** non-overlapping windows missed copies starting at other offsets.

## Engineering highlights

- **Code-enforced termination with a convergence argument.** See the strike-based issue lifecycle, diff-anchored late issues and requirement traceability ([`council.py`](planning_council/council.py), [`plan_doc.py`](planning_council/plan_doc.py)).
- **Plans as edits, not rewrites.** Anchored sections and unified diffs prevent silent regressions and cut output tokens, the most expensive kind.
- **Structured output from any model.** Each agent's reply is validated against a pydantic-derived strict JSON Schema. Depending on the model's capabilities, the tool uses native structured output, a strict `submit` tool, or JSON-in-text, with precise repair prompts and fallbacks ([`llm.py`](planning_council/llm.py), [`chat_backend.py`](planning_council/chat_backend.py)).
- **Multi-provider routing.** Each agent's calls go to its own provider, and calls to different providers run in parallel. Mixed councils are configuration, not code ([`routing.py`](planning_council/routing.py)).
- **Cost engineering.**
  - A shared prompt-cache prefix across all agents
  - Critics that skip rounds where nothing in their area changed
  - An arbiter that runs only on disputes
  - Message Batches economy mode at half price
  - Reports rendered by code instead of by an LLM
- **Idea triage.** A Swiss-style tournament of pairwise LLM judgements, with each pair judged in both orders to cancel position bias. Results feed a Bradley–Terry ranking with bootstrap P(best), and the judge learns from your past picks ([`triage.py`](planning_council/triage.py)).
- **Deterministic recon.** Attached CSV, JSON and code files are profiled by code before any model sees them ([`recon.py`](planning_council/recon.py)).
- **Tested without an API key.** 57 offline tests in about 3 seconds. A scripted fake model drives the debate loop, and local HTTP mock servers exercise the real Anthropic streaming and OpenRouter code paths. Schema regression tests caught a real bug that fake-model tests couldn't.

## Quick start

```bash
git clone https://github.com/arvindersingh39/planning-agent && cd planning-agent
uv sync                                    # Python 3.11+, https://docs.astral.sh/uv/
echo "OPENROUTER_API_KEY=sk-or-..." > .env # or ANTHROPIC_API_KEY for Claude directly
uv run council init                        # writes models.toml, council.toml, research_profile.md
uv run council doctor                      # shows each role's model and checks your key
uv run council plan "A tool that ..." -c notes.md -c data/sample.csv -i --max-cost 10
```

Choose a model for each of the three roles in `models.toml`:

```toml
planner = "anthropic/claude-opus-5.5"
critic  = "google/gemini-helium"
judge   = "openai/gpt-6.3-astra"
```

Full command reference, configuration and Python API: **[docs/USAGE.md](docs/USAGE.md)**.

## Project structure

```
planning_council/
  council.py       debate loop, issue lifecycle, stopping rules
  plan_doc.py      anchored sections, edits, diffs, traceability checks
  models.py        ledger + agent output schemas (pydantic)
  prompts.py       role prompts, cache-friendly request layout, domain presets
  llm.py           Anthropic backend: streaming, structured output, batch, cost
  chat_backend.py  OpenRouter / OpenAI-compatible backend
  routing.py       per-agent provider routing, `council doctor`
  triage.py        idea cards, Swiss tournament, Bradley–Terry ranking
  recon.py         deterministic file profiling
  report.py        PLAN.md / report.md / transcript.md rendering
  config.py, api.py, cli.py
tests/             57 offline tests (fake model + local HTTP mock servers)
examples/          worked example, config templates, sample data
research/          cited survey of free financial data sources
docs/              DESIGN.md, USAGE.md
```

## Why I built this

I build my own tools for my research. The slow, error-prone part was never the coding: it was the plan, which kept turning out to have gaps once the build had started. This project produces plans that have already been attacked from engineering, research-validity and mathematical angles, so a coding agent can build from them directly.

## License

[MIT](LICENSE)
