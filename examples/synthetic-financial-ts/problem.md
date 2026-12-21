# Multi-timeframe synthetic financial time-series generator

## Why I want this
Good financial data is hard to get and expensive, and I only need it for research. I want a generator that produces synthetic data as close to the real thing as possible, so I don't have to buy data for every asset and timeframe I study.

## What I want
A tool that generates realistic synthetic financial time series at several timeframes at once:
- **Large timeframes** (e.g. daily, weekly) carry the overall trend, regimes and long-horizon behaviour.
- **Small timeframes** (e.g. 1-minute, tick) carry market microstructure.

The timeframes must be consistent: aggregating the fine-grained synthetic series up to a coarse timeframe must reproduce the coarse series.

## Data strategy (how to get "close to real" without paying)
Use the free sources in `research/free-financial-data-sources.md` (attached). A promising design, which the council should evaluate rather than assume:
1. **Learn the hard-to-get structure from rich free data:** memory, leverage, volatility clustering, tails, intraday seasonality, microstructure and cross-asset dependence. Sources: crypto exchange trade and order-book archives (Binance, Bybit), FX ticks (Dukascopy), US 1-minute bars (Alpaca), Cboe volatility indices, Risk Lab realized volatility, and Ken French and FRED dailies.
2. **Fit that structure to the target asset using whatever is cheap for it:** free daily closes, a return distribution or summary statistics, or values read off a chart (e.g. a TradingView screenshot). Screenshot reading is a nice-to-have. A chart or a distribution alone can't reveal memory, leverage or microstructure. The tool should state which stylized facts come from the target's own data and which are borrowed from the reference data.

Licences matter: several free sources are non-commercial research only and can't be redistributed. The tool must keep raw data local and record its provenance.

## Series types and outputs (as on/off switches)
- **Core:** prices and returns at any set of timeframes, for a single asset or a basket.
- **Optional, switchable:** OHLCV bars, volume, ticks, quotes and bid-ask spreads, volatility series (e.g. VIX-like indices, realized volatility), and options data (chains and implied-volatility surfaces).
- Resolutions, date ranges, columns and price conventions are **inputs**, not hard-coded.
- The council should propose a sensible order of delivery if everything can't be built well at once. For example, options surfaces need their own no-arbitrage treatment and may belong in a later phase.

## Intended uses
All of these, so the design must say how it serves each one:
- **Backtesting and statistical research:** representative paths
- **ML training data / augmentation:** novelty, plus checks that it isn't just replaying history
- **Stress testing:** realistic tail and crisis scenarios, including some beyond the observed history

## The synthetic data must reproduce the stylized facts of financial time series
- **Heavy tails / tail events:** excess kurtosis, power-law-like tails, realistic frequency and size of crashes and jumps
- **No linear autocorrelation in returns**, beyond very short lags at high frequency
- **Volatility clustering:** large moves follow large moves
- **Long memory:** slowly decaying autocorrelation of absolute and squared returns
- **Leverage effect:** negative correlation between returns and future volatility, validated per asset class (it is weaker or inverted at times in crypto)
- **Gain/loss asymmetry:** large drawdowns without equally large up-moves
- **Aggregational Gaussianity:** returns look more Gaussian at longer horizons
- **Correlations:** cross-asset correlations, including correlations that rise in stress periods, and tail dependence
- **Volume-volatility relationship**, when volume is generated
- **Microstructure at small timeframes:** intraday seasonality (U-shaped volatility), bid-ask bounce (negative lag-1 autocorrelation), price discreteness / tick size, and the Epps effect for cross-asset correlation at high frequency
- **Options-implied facts, when options are switched on:** volatility smile/skew and term structure

## How I'd know it works
A validation suite that measures each stylized fact on real and synthetic data side by side at every timeframe, with uncertainty, plus a test that a classifier can't easily tell real from synthetic. Where free data can't validate a fact (e.g. dense index-option surfaces over time), the tool should say so rather than claim fidelity.

## My setup
- Language: Python
- Compute: a laptop CPU by default. Note anything that would need a GPU and make it optional.
- Budget: free data only by default. A one-off paid month (e.g. Alpha Vantage premium for options history, ~$50) is acceptable if the plan shows it is necessary.
- Preferences: interpretable models first. Deep generative models are acceptable where they clearly add something the statistical models can't.
