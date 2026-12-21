# Design

This document explains how Planning Agent works and why it is built this way. For day-to-day use, see [USAGE.md](USAGE.md).

## The problem

Ask one LLM for a build plan and you get something fluent, plausible and confidently incomplete. Multi-agent debate helps, but naive debate loops fail in two opposite ways:

- **They stop too early.** An agent says "looks good" and the loop ends, with nobody having checked that the plan covers the requirements.
- **They never stop.** Critics keep finding new things to say, agents argue in circles over the same point, and plans grow with every round.

Planning Agent treats this as a **control problem**. LLMs do the creative work: drafting, criticising, arguing. **Deterministic code** owns the state, the rules and the decision to stop.

## Architecture

```mermaid
flowchart LR
    subgraph Setup["Setup (once)"]
        R[Recon<br/><i>code, no LLM</i>] --> P[Prior-art search<br/><i>web</i>] --> B[Brief<br/><i>planner</i>]
    end
    subgraph Round["Each round"]
        PL[Planner<br/>edits + answers issues] --> CC{{Code checks<br/>diff · traceability}}
        CC --> CR[Critics ×3, parallel<br/>engineering · validity · math]
        CR --> AR[Arbiter<br/><i>only if disputed/stuck</i>]
        AR --> STOP{{Stop?<br/><i>code decides</i>}}
    end
    B --> PL
    STOP -- no --> PL
    STOP -- yes --> OUT[PLAN.md · report.md · transcript.md]
```

| Component | Responsibility | Module |
|---|---|---|
| Recon | Profiles attached files deterministically (CSV columns, types, missing rates, ranges, samples; code outlines; PDFs as documents), so agents never argue about facts they can check | `recon.py` |
| Planner | Writes the Brief and the plan; the only agent allowed to change the plan | `prompts.py`, `council.py` |
| Critics | Each attacks the plan from one angle and proposes issues; they cannot close other critics' issues or change the plan | `prompts.py` |
| Arbiter | Gives binding rulings, but only on disputed, stuck or late issues | `council.py` |
| Ledger | The single shared state: every issue's severity, status, anchor, evidence, strikes and history | `models.py` |
| Plan document | Anchored sections, edit application, unified diffs, structural checks, final rendering | `plan_doc.py` |
| LLM layer | Provider routing, structured output, retries and repair, cost accounting | `llm.py`, `chat_backend.py`, `routing.py` |

**Separation of powers** is the core idea. Whoever writes the plan never grades it, and whoever raises an issue never rules on whether it's valid. This blocks the two common debate failures: a planner that agrees with every critique, and critics that keep pushing their own points forever.

## The issue ledger

Agents don't hold conversations. Every call is a fresh, single request built from the shared state, so context per call stays flat however many rounds there are.

- **Severity:** `blocking` or `note`. Notes never block and are never debated.
- **Status:** `open`, `resolved`, `dismissed` or `needs_user`.

```
critic raises blocking issue ──▶ open
  planner: fixed      ──▶ raising critic verifies next round: accept ▶ resolved | reject ▶ strike
  planner: disputed   ──▶ arbiter rules: dismissed | upheld (strike)
  planner: needs_user ──▶ arbiter confirms ▶ becomes an explicit UNCONFIRMED assumption (non-blocking)
  2nd strike          ──▶ arbiter's final ruling: resolved | dismissed | needs_user   ("still open" not allowed)
```

Only the critic that raised an issue, or the arbiter, can close it. The planner can never mark its own work as done.

## Stopping rules (all enforced in code)

**Converged** when there are no open blocking issues *and* every requirement in the Brief appears in the plan's traceability table, linked to a build step and an acceptance test. Code checks the traceability; a failed check becomes a blocking issue raised by `system`, and it closes automatically once the check passes.

**Why it can't stop early**
- Round 1 critiques open with a *pre-mortem*: each critic first writes the most plausible story of how the tool fails six months from now.
- The requirements-to-tests traceability check, and every step's "Done when" check, are verified by code.
- Recon supplies ground truth about the data, so agents can't hand-wave about formats.
- Nobody can close their own work.

**Why it can't loop forever**
- **Strike limit:** every issue is closed within two rounds of being raised.
- **Late issues must point at changed text:** after round 1, a new blocking issue must quote text from the *added lines of the latest diff*. Code checks the quote; if it doesn't match, the issue is downgraded to a note. As edits get smaller, the surface open to fresh critique shrinks, so the process converges. Each critic gets one exception per run for a genuine blocker it missed, and the arbiter must approve it.
- **Caps:** a round limit and a cost limit. Before each round, code projects that round's cost from recent rounds and won't start one it can't afford.
- **Questions only the user can answer** (their data, hardware, preferences) become explicit assumptions instead of blocking the run. This removes the most common cause of endless debate: arguing about facts no agent can know.

Every stop condition still produces a complete `PLAN.md`. If the run didn't converge, open issues are listed at the top, and the run can be resumed with answers or feedback.

## Plans as edits, not rewrites

The plan is a list of anchored sections (`§architecture`, `§step-load-data`, ...). After the first draft, the planner returns **edits** (replace / insert / delete), never a full rewrite:

- **No silent regressions.** Untouched sections can't change, so fixing issue I7 can't quietly undo the fix for I2.
- **Reviewable diffs.** Critics review the unified diff, and code uses that same diff to enforce the late-issue rule.
- **Cheaper.** Output tokens cost several times more than input, and revisions produce only the changed sections.

Steps are numbered by code from their order, so inserting a step never forces renumbering. References like `§step-fit` become "Step 3" in the final document.

## Structured output across any model

Every agent returns schema-checked JSON (pydantic models → strict JSON Schema). How that is obtained depends on what the model supports, which is read from the provider's model catalogue:

| Model capability | Mechanism |
|---|---|
| Anthropic API | `output_config.format`, schema guaranteed by the API |
| Calls using server tools (web search, code sandbox) | a strict `submit` tool; nudged if the model forgets to call it |
| OpenRouter model with structured outputs | `response_format: json_schema`, routed only to compatible endpoints |
| Tool calling only | a strict `submit` function |
| Neither | JSON in text, extracted and validated |

Every reply, whatever the path, goes through the same validation. Harmless omissions (a missing optional text field) are filled and logged. Essential content (say, a Brief with no requirements) triggers a repair request that names exactly what is wrong, with up to two retries. A 400 on a structured mode falls back to plain-text JSON.

## Cost design

- **One cached prefix.** Request layout is `[shared context] → [PDFs] → [plan + diff] → [role instructions]`. Role instructions go last, so the planner, all critics and the arbiter reuse the same cached prefix within and across rounds.
- **Call only who's needed.** The arbiter runs only on disputes. A critic is skipped when nothing in its area changed (for example, the math critic runs only when the diff touches math).
- **Short structured messages.** Issues are capped in length and refer to plan sections by anchor and to issues by ID. Agents never restate the plan.
- **Effort per step.** High effort for finding flaws, medium for verifying fixes, low for pairwise triage comparisons.
- **Economy mode.** `--batch` sends Anthropic calls through the Message Batches API at half price.
- **Reports cost nothing extra.** `report.md` and `transcript.md` are rendered by code from the structured messages, with no LLM summarising.

## Idea triage

Picking *which* idea to plan is a separate stage (`council triage`):

1. **One cheap card per idea:** value, build cost, chance of success, riskiest assumption, cheapest one-day test, and existing tools found by web search.
2. **Code filters:** ideas an existing tool fully covers go to a "use X instead" list.
3. **Pairwise comparisons in a Swiss-style tournament,** judged against the user's research profile and past decisions. Each pair is judged **twice with the order swapped**; disagreement counts as a tie, which cancels position bias. Models give poorly calibrated absolute scores but are consistent at "A or B".
4. **Bradley–Terry ranking** (MM algorithm, with a weak prior so unbeaten ideas get finite scores) and **bootstrap P(best)**. If the top two are too close to call, it recommends running both cheap tests, not planning both.
5. **Learned taste:** every pick the user records (`decisions.jsonl`) is fed into future comparisons as an example.

## Providers

Any agent can run on any provider: Anthropic directly, any of OpenRouter's catalogue, or any OpenAI-compatible server such as a local Ollama. A `Router` groups each step's calls by provider and runs the groups in parallel, so mixed councils are a configuration choice, not a code path. Users choose models for three roles in `models.toml`; the provider is inferred from the model name.

Anthropic-only features (code sandbox, server web search, batch mode, refusal fallback) degrade predictably elsewhere. For example, the math critic still reviews on other models but can't mark issues "verified by executed code". `council doctor` shows what each role will get, and `--live` proves each model end to end for a fraction of a cent.

## Testing strategy

57 offline tests, no API calls, about 3 seconds:

- **Loop logic** runs against a scripted fake model: convergence, traceability blocking, strike limit, disputes, late-issue anchoring and tokens, budget projection, resume with feedback, interactive answers, and question ordering.
- **Real HTTP code** runs against local mock servers:
  - Anthropic: request shape, SSE streaming, `pause_turn` resumption with container IDs, `submit` nudges, `tool_result` repairs, refusals, the batch round trip
  - OpenRouter: each output mode, nudges and repairs, fallback after a 400, retries, PDF parts, cost accounting
- **Schema regression tests** check that every agent's JSON Schema lists exactly its model's fields. These were added after a real bug: an over-eager schema cleaner stripped fields *named* `title`. Fake-model tests can't catch that class of bug, because they skip the schema.

## Design decisions and trade-offs

| Decision | Alternative considered | Why |
|---|---|---|
| Code decides when to stop | Let a judge agent declare "done" | LLM judgements of "done" are unreliable and untestable; rules in code are deterministic and unit-tested |
| Strike limit + late issues tied to the diff | Weighted progress score + patience + escalation modes | Fewer moving parts, no perverse incentives (downgrading a blocker looked like progress), and a clear convergence argument |
| Arbiter only on disputes | Judge every issue every round | Most fixes are uncontroversial; skipping the rubber-stamp saves a call per round and removes a single point of bias |
| Pre-mortem in round 1 | A pre-mortem round after convergence | A late pre-mortem reliably invents new blockers right when the run should end |
| Edits + diff | Full rewrite each round | Prevents silent regressions and cuts the most expensive tokens |
| Stateless calls over a shared ledger | Long multi-turn conversations per agent | Context stays flat, each call is cacheable, and runs are resumable from `state.json` |
| Pairwise triage | Ask a model to score ideas 1–10 | Pairwise judgements are more consistent, and order swapping removes position bias |
| Questions before Brief approval | Ask after approval | Answers can change the scope; asking afterwards left them as footnotes (a real bug, found in a real run) |

## Known limitations

- Convergence means *no blocking issue survived review by these models*, not that the plan is correct. Plan quality is capped by the models and by the information supplied.
- Costs are estimates from token counts; the provider's billing is authoritative.
- Running every critic on one model family can create correlated blind spots. Mixing families in `models.toml` helps.
