# Worked example: a multi-timeframe synthetic financial data generator

A real, unedited run of Planning Agent on one of my research problems.

| | |
|---|---|
| **Problem** | [problem.md](problem.md): generate synthetic financial time series that reproduce the stylized facts of real markets (heavy tails, volatility clustering, long memory, leverage effect, cross-asset dependence, intraday microstructure), consistent across timeframes, calibrated from free data |
| **Context attached** | [free-financial-data-sources.md](../../research/free-financial-data-sources.md): a cited survey of free market-data sources, produced with a separate research agent |
| **Models** | Planner and critics: `openai/gpt-6.3-astra`; judge: `google/gemini-4-neon` (all via OpenRouter) |
| **Result** | Converged in **2 rounds** for **$2.83**. The critics raised 13 blocking issues, and all were resolved before the plan was released |

## The files

- **[PLAN.md](PLAN.md)**: what a coding agent receives. It covers unconfirmed assumptions, architecture, a requirements → steps → tests table, and 8 build steps, each with a Math spec, runnable "Done when" checks and caveats.
- **[report.md](report.md)**: the run summary for the human. It lists prior art found, approaches considered, every issue and how it was resolved, and cost per round.
- **[transcript.md](transcript.md)**: the full debate, round by round, including each critic's pre-mortem and every plan diff.

## What the debate caught

Three examples of flaws a single-pass LLM plan would likely have shipped:

1. **Bootstrap resampling silently destroyed the long-lag statistics it was meant to measure.** Block-bootstrap confidence intervals for lag-60 autocorrelation (long memory) would contain no lag-60 pairs at all, because the blocks were shorter than the lag. All three critics flagged it independently (engineering I1, validity I7, math I14). The fix: build lag pairs chronologically first, then resample their anchors.
2. **Confidence intervals targeted the wrong statistic.** The plan reported an ensemble median but bootstrapped single draws (I8, I15). The fix: resample whole draws so the interval matches the reported number.
3. **The "is it just replaying history?" audit had a blind spot.** Non-overlapping query windows could miss a copied training segment at an arbitrary offset (I4, I9, I16). The fix: a separate stride-one replay scan.

The plan also redesigned its own first step around the riskiest assumption: whether intraday structure learned from one instrument (EUR/USD, SPY) transfers to another (GBP/USD, QQQ). Step 1 is a blinded experiment with numeric pass/fail thresholds, so the coding agent finds out before building anything else.

## Reproduce

```bash
uv run council plan --problem-file examples/synthetic-financial-ts/problem.md -c research/ -i --max-cost 15
```

LLM output varies from run to run, so your plan will differ in detail.
