"""Starter files written by `council init`."""

COUNCIL_TOML = '''# Planning Council configuration. Every value shown is the built-in default;
# delete anything you don't want to change.
#
# API keys never go in this file. Put them in your environment or in a .env
# file next to this one (it's git-ignored):
#   ANTHROPIC_API_KEY=...        (or run `ant auth login`)
#   OPENROUTER_API_KEY=...
# Check your setup with:  council doctor   (add --live to send one tiny test request per model)

[council]
provider = "anthropic"      # default provider for agents that don't name one
# default_model = "openai/gpt-6.3-astra"   # default model for agents that don't name one
max_rounds = 5              # safety cap; most runs converge earlier
max_cost_usd = 10.0         # estimated spend cap per run (a resume adds a fresh allowance)
max_strikes = 2             # failed fix attempts before the arbiter must settle an issue
late_issues_per_critic = 1  # blocking issues a critic may raise later without quoting changed text
web = true                  # prior-art search at setup, and web search in triage cards
web_max_uses = 5
batch = false               # economy mode: Message Batches API, 50% price, much slower
batch_poll_seconds = 30
fallbacks = true            # retry declined requests on a fallback model (server-side)
cache_ttl = "1h"            # "5m" or "1h"
domain = ""                 # "bioinformatics", "wet-lab", "ml-eval", or "" for none
output_dir = "runs"

# ---- Providers. "anthropic" and "openrouter" are built in; add others here.
[providers.openrouter]
kind = "openrouter"
base_url = "https://openrouter.ai/api/v1"
api_key_env = "OPENROUTER_API_KEY"

# Any other OpenAI-style server, e.g. a local Ollama:
# [providers.local]
# kind = "openai_compatible"
# base_url = "http://localhost:11434/v1"
# output_mode = "json_schema"   # auto | json_schema | tools | text

# ---- Agents. Each can set: provider, model, effort, max_tokens,
# price_in / price_out (USD per million tokens; only needed where the provider
# doesn't report cost; OpenRouter does).
# OpenRouter model ids look like "vendor/model": see https://openrouter.ai/models
[agents.planner]
# model = "claude-opus-5-5"   # unset = default_model, else claude-opus-5-5
effort = "high"
max_tokens = 64000

[agents.arbiter]
# model = "claude-opus-5-5"   # unset = default_model, else claude-opus-5-5
effort = "high"
max_tokens = 32000

[agents.researcher]          # prior-art search
# model = "claude-opus-5-5"   # unset = default_model, else claude-opus-5-5
effort = "medium"
max_tokens = 32000

# Critics. Listing any [[critics]] replaces the defaults; an entry whose name
# matches a default (engineering, validity, math) inherits that default's lens.
[[critics]]
name = "engineering"
effort = "high"             # round 1, finding flaws
verify_effort = "medium"    # later rounds, checking fixes

[[critics]]
name = "validity"

[[critics]]
name = "math"
tools = ["code_execution"]
gate = "math"               # after round 1, runs only when math in the plan changed

# Example: a critic on a different model family through OpenRouter
# (mixing model families catches more blind spots):
# [[critics]]
# name = "validity"
# provider = "openrouter"
# model = "google/gemini-helium"

# Example of an extra critic:
# [[critics]]
# name = "usability"
# lens = "Will the researcher actually use this day to day? Inputs, outputs, error messages, docs."

[triage]
max_build_days = 0          # ideas estimated above this are parked; 0 = no limit
swiss_rounds = 0            # 0 = automatic (about log2(n) + 1)
recent_decisions = 15       # how many of your past picks the judge sees

[agents.triage_card]
# model = "claude-opus-5-5"   # unset = default_model, else claude-opus-5-5
effort = "medium"
max_tokens = 16000

[agents.triage_judge]
# model = "claude-opus-5-5"   # unset = default_model, else claude-opus-5-5
effort = "low"
max_tokens = 8000
'''

MODELS_TOML = '''# Pick a model for each of the three roles. Leave a line empty to keep the built-in default (claude-opus-5-5).
#
#   "vendor/model"   -> runs on OpenRouter (e.g. "openai/gpt-6.3-astra"; ids at https://openrouter.ai/models)
#   "claude-..."     -> runs on Anthropic directly (e.g. "claude-opus-5-5"; needs ANTHROPIC_API_KEY)
#
# Check it with:  uv run council doctor

planner = ""   # writes and revises the plan (also does the prior-art search and triage cards); your strongest model
critic = ""    # finds flaws: engineering, research validity, math; best from a different model family than the planner
judge = ""     # settles disputes between planner and critics (also compares ideas in triage); careful reasoning

# Note: the math checks can only run code (and mark issues "verified") when critic is a claude-... model.
'''

RESEARCH_PROFILE = '''# Research profile

Used by idea triage to judge ideas the way you would. Short answers are fine;
specific beats general. Update it when your priorities change.

## Field and current project
<!-- e.g. "Computational biology PhD, year 3; studying X in Y using Z data." -->

## What I'm trying to achieve in the next 3-6 months
<!-- papers, thesis chapters, experiments, a grant, a lab pipeline... -->

## My biggest bottlenecks right now
<!-- the recurring, slow, error-prone or blocking parts of my work -->

## What "valuable" means to me
<!-- saves hours every week? enables an analysis I can't do now? publishable
     method? reusable by my lab? reduces errors in results? -->

## Skills and tools I'm comfortable with
<!-- languages, frameworks, HPC/cloud, lab equipment, statistics background -->

## Time and resources
<!-- hours per week for tool building; compute; budget; collaborators -->

## Things I don't want
<!-- e.g. "no web apps", "nothing I have to maintain long-term", "must run offline" -->

## Past tools: what paid off, what didn't, and why
<!-- this teaches the judge your taste faster than anything else -->
'''
