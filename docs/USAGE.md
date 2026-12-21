# Usage guide

Everything you need to run Planning Agent day to day. For how it works inside, see [DESIGN.md](DESIGN.md).

## Setup

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

### API keys

Keys never go in `council.toml`. Put them in your environment, or in a `.env` file in the folder you run from (it's git-ignored, and existing environment variables take precedence):

```bash
# .env
OPENROUTER_API_KEY=sk-or-...     # for any model on openrouter.ai
ANTHROPIC_API_KEY=sk-ant-...     # for Claude directly (or run: ant auth login)
```

You only need the key(s) for the providers your agents use.

Optional, to profile Excel/Parquet files: `uv sync --extra data`.

## Quick start (Claude directly)

```bash
uv run council init                      # writes models.toml, council.toml and research_profile.md here
uv run council plan "A tool that fits dose-response curves to my plate-reader CSVs and flags bad wells" \
    -c data/sample_plate.csv -c notes.md --domain wet-lab
```

### Quick start (any model, through OpenRouter)

```bash
uv run council doctor --provider openrouter --model openai/gpt-6.3-astra          # what each agent will use
uv run council plan "your problem" -c notes.md --provider openrouter --model openai/gpt-6.3-astra
```

### Choosing models: `models.toml`

There are three roles. Type a model name for each in `models.toml`:

```toml
planner = "anthropic/claude-opus-5.5"   # writes and revises the plan
critic  = "google/gemini-helium"        # finds flaws (engineering, research validity, math)
judge   = "openai/gpt-6.3-astra"        # settles disputes between planner and critics
```

- **Leave a line empty** to keep the default, `claude-opus-5-5`.
- **The provider comes from the name:** `vendor/model` runs on OpenRouter, and `claude-...` runs on Anthropic directly.
- **Helper steps reuse these models:**
  - the planner's model also does the prior-art search and the triage idea cards
  - the judge's model also does the triage comparisons
- **Precedence:** this file overrides `council.toml`, and the `--provider`/`--model` flags override both.
- **Fine-grained control** is there if you ever want it: `critic_math`, `researcher`, `triage_judge`, etc. are also accepted as overrides.

Model ids come from [openrouter.ai/models](https://openrouter.ai/models). Run `uv run council doctor` after editing: it shows each agent's provider, model, how its structured replies will be obtained, whether its key is set, and catches unknown model ids. `--live` sends one tiny request per model (fractions of a cent) to prove it works end to end. Other OpenAI-style servers (such as a local Ollama or vLLM) can be added as `kind = "openai_compatible"` providers; see [`examples/council.example.toml`](../examples/council.example.toml).

**What differs off Anthropic.** Any model works, and every reply is checked against the same schema. Some features exist only on Anthropic's API:

| Feature | Agents on Anthropic | Agents on OpenRouter / other servers |
|---|---|---|
| Structured replies | guaranteed schema | json schema where the model supports it, else a `submit` function, else JSON in text; always validated, one repair attempt |
| Thinking / effort | adaptive thinking + effort | `reasoning.effort` where the model supports it |
| Web search | Anthropic web search | OpenRouter `web` plugin |
| Math critic's code sandbox | yes | **no**: it still reviews but can't mark issues "verified" (keep the math critic on Anthropic if you want this) |
| Prompt caching | shared 1-hour cache | passed through for Anthropic and Google models on OpenRouter |
| `--batch` economy mode | yes | no (those agents run at normal price) |
| Refusal fallback | yes | no |
| Cost | estimated from list prices | as reported by OpenRouter; for other servers set `price_in`/`price_out` |

When it finishes you get a run folder, `runs/<date>-<slug>/`:

| File | For | Contents |
|---|---|---|
| `PLAN.md` | the coding agent | Unconfirmed assumptions at the top; then goal, inputs, architecture, requirements→steps→tests, guardrails, numbered build steps (each with Math spec, Done-when checks, Caveats), validation, out-of-scope |
| `report.md` | you | How it ended and why, estimated cost, questions for you, every issue and its fate, approaches considered |
| `transcript.md` | you, if curious | The whole debate, rendered from the agents' structured messages |
| `state.json` | the tool | Everything needed to resume |

## Commands

```bash
# Check your setup
uv run council doctor [--live]                                  # which model each agent uses; --live tests each

# Plan
uv run council plan "problem text" -c file_or_folder ...       # -c is repeatable; PDFs are attached as documents
uv run council plan ... --provider openrouter --model vendor/model   # every agent on one model
uv run council plan --problem-file idea.md -i                   # -i: approve the Brief, answer questions as they come up
uv run council plan ... --batch                                 # economy mode: 50% price, takes hours instead of minutes

# Continue a run (adds a fresh allowance of rounds and spend)
uv run council resume runs/<run> -i                             # answer the questions the council left for you
uv run council resume runs/<run> --feedback "Use R, not Python" # your correction becomes a blocking issue

# Choose between ideas
uv run council triage examples/ideas.example.md -i              # rank, then record your pick
uv run council triage --generate 8 --problem "my bottleneck..." # let it brainstorm candidates first
uv run council decide runs/<triage> --pick 2 --reason "..."     # record a pick later; triage learns your taste
uv run council plan --problem-file runs/<triage>/picks/1-<slug>.md
```

Exit codes: `0` converged, `3` stopped at a limit (the plan is still written), `1` error (progress saved; resume after fixing the cause), `2` bad arguments.

## How a run works

1. **Recon** (code only, no cost): profiles attached files (columns, types, missing values, ranges, sample rows), outlines code, attaches PDFs.
2. **Prior-art search** (web): finds existing tools and methods, so you don't rebuild what exists.
3. **Brief**: goal, non-goals, complexity budget, requirements with acceptance checks, approaches considered, and the riskiest assumption (Step 1 of the plan must test it).
4. **Rounds**: the Planner edits the plan and answers each blocking issue (`fixed` / `disputed` / `needs_user`). The Critics verify fixes to their own issues and raise new ones. The Arbiter runs **only** on disputes, stuck issues and late issues.
5. **Stopping**, all decided by code:
   - **Converged** when no blocking issue is open. Code-checked requirement traceability counts as an issue.
   - Each issue gets **2 strikes**, then the Arbiter must settle it. "Still open" isn't an option, and anything the council can't settle becomes a question for you.
   - After round 1, a new blocking issue must **quote changed text** (code checks this). Each critic gets one exception per run, and the Arbiter must approve it.
   - Safety caps: 5 rounds and $10 (estimated) by default. A run stopped by a cap still writes `PLAN.md`, with the open issues listed at the top.

## Cost

Agents exchange short, schema-checked JSON. The planner sends edits, not rewrites. All agents share one cached context prefix (1-hour cache). Critics skip rounds when nothing relevant changed, and reports are rendered by code. Costs shown are **estimates** from token counts at list prices; check your Console for actual billing. Web searches and the math critic's code-execution sandbox are billed separately by the API.

With no `council.toml`, defaults use `claude-opus-5-5` (Anthropic) for every agent, with effort set per step (high for finding flaws, medium for checking fixes, low for triage comparisons). Change models, effort, critics, caps and the domain preset in `council.toml`.

**Refusal fallback is on** (`fallbacks = true`): if the model declines a request, which can happen on some biology topics, the API retries it on Anthropic's recommended fallback model instead of failing the round. Set `fallbacks = false` to turn it off.

## Python API

```python
from planning_council import Council, load_config

council = Council(load_config("council.toml"), interactive=False)
result = council.plan("A tool that ...", context=["notes.md", "data/"])
print(result.status, result.cost_usd, result.plan_path)

ranking = council.triage(ideas_file="ideas.md", profile="research_profile.md")
```
