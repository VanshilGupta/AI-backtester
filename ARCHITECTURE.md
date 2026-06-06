# AI Strategy Backtester — Technical Architecture

> A complete map of every module, every data structure, and the exact order in
> which they are called. Read top-to-bottom for the full picture; jump to any
> section for a deep dive.

---

## Table of Contents

1. [High-level picture](#1-high-level-picture)
2. [Execution order — one full run](#2-execution-order--one-full-run)
3. [Module-by-module reference](#3-module-by-module-reference)
   - [constants.py](#31-constantspy)
   - [data.py](#32-datapy)
   - [indicators.py](#33-indicatorspy)
   - [llm.py](#34-llmpy)
   - [strategy_generator.py](#35-strategy_generatorpy)
   - [verification.py](#36-verificationpy)
   - [overlays.py](#37-overlayspy)
   - [engine.py](#38-enginepy)
   - [benchmark.py](#39-benchmarkpy)
   - [metrics.py](#310-metricspy)
   - [evaluator.py](#311-evaluatorpy)
   - [analysis.py](#312-analysispy)
   - [validation.py](#313-validationpy)
   - [pipeline.py](#314-pipelinepy)
   - [improve.py](#315-improvepy)
   - [history.py](#316-historypy)
4. [Key data structures](#4-key-data-structures)
5. [The sandbox — how generated code is safely executed](#5-the-sandbox)
6. [Cost model — how charges are calculated](#6-cost-model)
7. [Finance methodology](#7-finance-methodology)
8. [The improvement loop](#8-the-improvement-loop)
9. [Configuration & customisation points](#9-configuration--customisation-points)

---

## 1. High-level picture

```
User (browser)
     │
     ▼
app.py  ◄──── Streamlit UI: collects data, settings, strategy idea
     │
     ├── core/data.py          ← load CSV  OR  fetch via yfinance
     │
     ├── core/llm.py           ← talk to Claude or Gemini
     │       └── core/strategy_generator.py  ← turn idea → StrategySpec + code
     │
     └── core/pipeline.py      ← run_full(): the single source of truth
             │
             ├── strategy_generator.compile_strategy()   ← AST sandbox
             ├── verification.verify_strategy()          ← behavioural checks
             ├── overlays.apply_overlays()               ← vol-target / DD-breaker
             ├── engine.run_backtest()  ×2               ← strategy + benchmark
             ├── metrics.compute_metrics()  ×2
             ├── evaluator.evaluate()  ×2
             ├── analysis.*                              ← post-backtest analytics
             └── validation.*                            ← OOS / PSR / Monte Carlo
```

Everything the UI renders comes out of `pipeline.RunResult` — a single
dataclass that carries every intermediate and final result. The initial run and
every improve-loop iteration call the same `run_full`, so they are measured
identically.

---

## 2. Execution order — one full run

This is the exact call sequence from clicking **"Generate & Backtest"** to the
result appearing on screen.

```
Step  Who calls it                What happens
────  ─────────────────────────── ──────────────────────────────────────────────
 1    app.py                      Collect sidebar settings (CostModel, overlay,
                                  train_frac, benchmark, provider, model, api_key)

 2    app.py → data.py            load_ohlcv(file)  OR  fetch_ohlcv(ticker, ...)
                                  Returns a clean DataFrame: index=DatetimeIndex,
                                  columns = open/high/low/close/volume (all float)

 3    app.py → verification.py    verify_data(df, source)
                                  8 structural checks on the OHLCV.
                                  Any "fail" stops the run and shows the checklist.

 4    app.py → llm.py             generate_json(provider, model, system, user,
                   └─► Claude or    schema, api_key)
                       Gemini API  Returns a dict matching STRATEGY_SCHEMA

 4b   [OR, paste-my-own path]     User pastes code; StrategySpec built directly.

 5    pipeline.run_full(df, spec, config, ...)
      │
      ├─ 5a  strategy_generator.compile_strategy(spec.code)
      │       • _validate_ast()   ← AST walk: blocks imports, dunders, forbidden names
      │       • exec() in sandboxed namespace (safe builtins + pd/np + indicators)
      │       Returns: fn  (the callable generate_signals)
      │
      ├─ 5b  verification.verify_strategy(spec, fn, df)
      │       • Runs fn(df) once to get raw positions
      │       • Checks: output finite, in [-1,1], actually trades, direction vs spec,
      │                 no negative .shift()
      │       Returns: (clean_positions: pd.Series, checks: list[Check])
      │       If any check is "fail" → RunResult(ok=False) returned immediately.
      │
      ├─ 5c  engine._infer_periods_per_year(df.index)
      │       → float (252 for daily, ~52 for weekly, ~8760 for hourly, etc.)
      │
      ├─ 5d  overlays.apply_overlays(positions, df, overlay_cfg, ppy)
      │       If overlays are OFF (default): positions returned unchanged.
      │       If vol-targeting ON:
      │         realised_vol = rolling(lookback).std().shift(1) * sqrt(ppy)
      │         scale = target_vol / realised_vol  [clipped 0–10, warmup=1]
      │         positions *= scale, clipped to max_leverage
      │       If DD-breaker ON (applied after vol-target):
      │         Sequential loop: track synthetic equity bar-by-bar.
      │         When drawdown > dd_limit → set positions=0 (halted).
      │         Resume when drawdown recovers to dd_limit * dd_resume_frac.
      │       Returns: (adjusted_positions, notes: list[str])
      │
      ├─ 5e  engine.run_backtest(df, adjusted_positions, config)   ← strategy
      │       • held = target.shift(execution_lag)   ← 1-bar lag prevents lookahead
      │       • gross = held × close.pct_change()
      │       • turnover = |held.diff()|
      │       • costs = turnover × cost_model.cost_rate()
      │       • net = gross − costs
      │       • equity = initial_capital × (1+net).cumprod()
      │       • drawdown = equity / equity.cummax() − 1
      │       • trades = _extract_trades()  ← groups consecutive same-position bars
      │       Returns: BacktestResult
      │
      ├─ 5f  engine.run_backtest(df, BENCHMARKS[name](df), config)  ← benchmark
      │       Same engine + same cost model = fair comparison.
      │
      ├─ 5g  metrics.compute_metrics(strategy_result, risk_free_rate)
      │       metrics.compute_metrics(bench_result,    risk_free_rate)
      │       Computes: CAGR, Sharpe, Sortino, MaxDD, Calmar, win-rate,
      │                 profit factor, exposure, avg win/loss, excess CAGR.
      │       All Sharpe/Sortino use excess returns (net minus per-period rf).
      │
      ├─ 5h  evaluator.evaluate(metrics)  ×2
      │       Deterministic 0–10 score. 7 components, each scored on a
      │       piecewise-linear scale, weighted, then shrunk by a confidence
      │       multiplier if fewer than 30 trades.
      │
      ├─ 5i  analysis.benchmark_comparison(strategy, bench, name, rf)
      │       Computes: alpha (Jensen's, annualised), beta (CAPM), IR,
      │                 correlation, tracking error, up/down capture,
      │                 % of periods strategy beat benchmark.
      │
      ├─ 5j  analysis.trade_stats(result)
      │       Per-trade: expectancy, payoff ratio, t-stat, Kelly fraction,
      │                  max win/loss streak, avg bars held.
      │
      ├─ 5k  analysis.quality_report(metrics, tstats, comp)
      │       Colour-coded (good/warn/bad) calls on Sharpe, alpha, t-stat,
      │       sample size, drawdown, and overfitting signals.
      │
      ├─ 5l  analysis.monthly_returns_table(net_returns)
      │       Pivot table: rows = years, columns = months, values = monthly %.
      │
      ├─ 5m  analysis.drawdown_table(equity)
      │       Top-N worst drawdown episodes: peak/trough/recovery/depth/duration.
      │
      ├─ 5n  validation.train_test_split(result, rf, train_frac=0.70)
      │       Slices the result at bar k = round(n × train_frac).
      │       Re-computes equity from sliced net returns (so both windows start
      │       at initial_capital). Trades filtered by entry_time.
      │       Returns: SplitMetrics (IS metrics, OOS metrics, degradation ratio)
      │
      ├─ 5o  validation.sharpe_confidence(result, rf)
      │       Probabilistic Sharpe Ratio (Bailey & López de Prado).
      │       Adjusts observed Sharpe for sample size, skew, kurtosis.
      │       Returns: SharpeConfidence.psr  (0–1, interpret as %)
      │
      └─ 5p  validation.monte_carlo(result, rf, n_sims=500)
              Block-bootstrap: resamples return path 500 times in contiguous
              blocks (~1 trading week). For each sim: Sharpe, CAGR, MaxDD.
              Returns: MonteCarlo (p5/p50/p95 bands, P(profit), P(beat bench))

 6    app.py → evaluator.attach_llm_assessment(verdict, spec, metrics, ...)
              Optional qualitative narrative. Calls generate_text(). Never
              raises — verdict is shown without it if the API call fails.

 7    app.py → analysis.format_llm_report(...)
              Compact text dump of settings + code + metrics + diagnostics.
              Used by the "Hand this run to your LLM" expander.

 8    app.py → history.make_record(rr, ...)
              Compact dict (key numbers + code). Appended to session history.

 9    app.py renders:
              • Quick read strip (score, CAGR, Sharpe, MaxDD, alpha,
                OOS Sharpe, PSR %, MC P(profit))
              • Verification accordion (data checks + strategy checks)
              • Performance accordion (equity chart, metrics table)
              • Verdict accordion (score breakdown, risk flags, LLM narrative)
              • Post-backtest analysis (benchmark comparison, trade stats,
                monthly heatmap, rolling Sharpe, distribution, worst drawdowns)
              • Robustness accordion (IS/OOS comparison, PSR, MC bands)
              • Improve accordion  (auto + copy-paste)
              • History accordion  (table, download, upload)
```

---

## 3. Module-by-module reference

### 3.1 `constants.py`

**The single configuration file.** All defaults live here. Edit this file to
change what the app starts with; nothing else needs touching.

| Symbol | What it controls |
|---|---|
| `CostModel` | Per-side charges (bps): brokerage, STT, exchange, SEBI, stamp duty, GST %, slippage |
| `CostModel.effective_bps_per_turnover()` | Sum of all components including GST; what the engine actually multiplies |
| `CostModel.cost_rate()` | Same value as a fraction (÷ 10000); plugged into the engine |
| `CostModel.round_trip_pct()` | 2 × effective_bps / 100; shown in the sidebar |
| `EngineDefaults` | initial_capital (₹1,00,000), execution_lag (1 bar), risk_free_rate (6% p.a.) |
| `DEFAULTS` | Singleton `EngineDefaults` used everywhere as the default |
| `DEFAULT_BENCHMARK` | `"Buy & Hold"` — key into `benchmark.BENCHMARKS` |
| `EXAMPLE_STRATEGIES` | 4-tuple list: (label, prompt, data_hint, code). Shown in the UI dropdown. |

---

### 3.2 `data.py`

**OHLCV ingestion.** Two entry points, one output shape.

**`load_ohlcv(source)`** — reads a CSV (file path, BytesIO, or StringIO).
- Column detection via `_COLUMN_ALIASES`: recognises "Date", "Datetime",
  "Adj Close", "Price", etc.
- Coerces everything to float, drops rows missing date/OHLC, sorts, deduplicates.
- Raises `ValueError` if fewer than 30 valid rows survive.

**`fetch_ohlcv(ticker, start, end, interval)`** — downloads via `yfinance`.
- Handles yfinance's MultiIndex column format.
- Maps Yahoo's columns to the canonical lowercase names.
- Same `_finalise()` cleanup as the CSV path.

**Output shape** (both paths):
```
DataFrame with DatetimeIndex, columns: open  high  low  close  volume
                                       float float float float  float
```

---

### 3.3 `indicators.py`

**Pre-built indicator helpers** injected into every strategy's execution
namespace. Strategies call them directly by name — no import needed.

| Function | Returns | Notes |
|---|---|---|
| `sma(series, n)` | Series | Simple rolling mean; NaN for first n-1 bars |
| `ema(series, n)` | Series | span=n, adjust=False, min_periods=n |
| `wma(series, n)` | Series | Linearly weighted |
| `stdev(series, n)` | Series | Rolling sample stdev |
| `zscore(series, n)` | Series | (value - mean) / stdev over trailing n bars |
| `roc(series, n)` | Series | `pct_change(n)` |
| `rsi(series, n=14)` | Series | Wilder's smoothing, 0–100 |
| `macd(series, fast, slow, signal)` | (macd, signal, hist) | 3-tuple of Series |
| `bollinger(series, n, k)` | (mid, upper, lower) | 3-tuple of Series |
| `atr(high, low, close, n)` | Series | Wilder's ATR |
| `rolling_high(series, n)` | Series | Trailing n-bar max |
| `rolling_low(series, n)` | Series | Trailing n-bar min |
| `crossover(a, b)` | Series[bool] | a crosses above b |
| `crossunder(a, b)` | Series[bool] | a crosses below b |
| `slope(series, n)` | Series | Linear-regression slope over trailing n bars |

`INDICATOR_NAMESPACE` — the dict injected into strategy exec.
`INDICATOR_DOCS` — the human-readable signature block embedded in the system
prompt so the LLM knows exactly what to call.

---

### 3.4 `llm.py`

**Provider-agnostic LLM gateway.** Two public functions; everything else is
private.

**`generate_json(provider, model, system, user, schema, api_key) → dict`**
- Anthropic path: uses the `anthropic` SDK with adaptive thinking
  (`thinking={type:"adaptive"}`), `output_config.format = json_schema`, and
  `cache_control: ephemeral` on the system block so the stable system prompt is
  cached across calls.
- Gemini path: uses the `google-genai` SDK with `response_mime_type=
  "application/json"`. Appends a key-envelope hint to the system prompt (built
  from the schema) because Gemini doesn't support a native JSON schema output
  mode the same way Claude does.
- Both paths: if the response is wrapped in markdown fences or extra prose,
  `_loads_lenient()` strips the noise before parsing.

**`generate_text(provider, model, system, user, api_key, max_tokens) → str`**
- Used by `evaluator.attach_llm_assessment()` for the qualitative narrative.
- Same provider dispatch; text/plain mode for Gemini.

**Constants exposed for the UI:**
- `PROVIDER_MODELS` — which models each provider offers (sidebar dropdown reads this).
- `PROVIDER_ENV_KEYS` — which env var to read for auto-filling the API key box.

---

### 3.5 `strategy_generator.py`

**Turns a plain-English idea into an executable strategy.**

**`generate_strategy(prompt, df, provider, model, api_key) → StrategySpec`**
1. Builds a user message: strategy idea + `_data_context(df)` (first 3 rows +
   describe statistics so the LLM knows the data shape).
2. Calls `llm.generate_json()` with `SYSTEM_PROMPT` (the stable contract block,
   cached) and `STRATEGY_SCHEMA` (7-field JSON object).
3. Parses the returned dict into a `StrategySpec` dataclass.
4. Calls `_validate_ast()` immediately — fails fast before ever reaching the
   backtest.

**`compile_strategy(code: str) → callable`**
1. `_validate_ast(code)` — AST walk, blocks: imports, dunder attributes,
   forbidden names (`eval`, `exec`, `open`, `exit`, ...), missing entrypoint.
2. `exec(code, namespace)` — in a restricted namespace:
   `__builtins__` = safe builtins only, plus `pd`, `np`, `INDICATOR_NAMESPACE`.
3. Returns the `generate_signals` callable.

**`StrategySpec`** — the canonical strategy description:
```python
name: str          # short display name
description: str   # what it does
rationale: str     # why it should work
market_regime: str # trending / mean-reverting / any
direction: str     # long_only | long_short | short_only
indicators_used: list[str]
code: str          # the generate_signals function source
```

**`USER_LLM_PROMPT`** — the copy-paste template for external LLMs, built by
appending instructions to `SYSTEM_PROMPT`. Ensures external-LLM output drops
straight into the "Paste my own code" box.

---

### 3.6 `verification.py`

**The transparency layer.** Two independent checklists shown before any metric.
Neither raises — everything comes back as a `Check(name, status, detail)` so
the UI can render green/amber/red rows.

**`verify_data(df, source) → list[Check]`** — 8 checks:

| Check | Fail condition |
|---|---|
| Source | Always passes (just labels where data came from) |
| Coverage | Always passes (reports bar count and date span) |
| Date index | Fails if not strictly increasing or has duplicates |
| No missing OHLC | Fails if any NaN in open/high/low/close |
| Positive prices | Fails if any value ≤ 0 |
| OHLC consistency | Fails (or warns if < 1%) if high < max(O,C,L) or low > min(O,C,H) |
| Volume | Warns if all zero |
| Outlier scan | Warns if any single-bar move > 50% |

**`verify_strategy(spec, fn, df) → (positions, list[Check])`** — 6 checks:

| Check | What it tests |
|---|---|
| Sandbox validation | Always passes (compile_strategy already checked this) |
| Executes on data | Runs fn(df); fails if it raises |
| Output values | Warns if any NaN/inf or out-of-range values (they are sanitised) |
| Trading activity | Warns if position never changes |
| Direction vs spec | Warns if long_only spec emits shorts, or vice versa |
| Lookahead guard | Warns if code contains `.shift(-` (negative shift = lookahead) |

**`summarize(checks) → str`** — "N passed | N warning(s) | N failed"

---

### 3.7 `overlays.py`

**Post-signal risk filters.** Applied after verification, before the engine.
Both overlays are off by default (`OverlayConfig.active == False`).

**`OverlayConfig`** fields:
```
vol_target_enabled  False    toggle
target_ann_vol      0.15     target 15% annualised volatility
vol_lookback        20       bars for realised-vol estimate
max_leverage        1.0      cap on |position| after vol scaling

dd_breaker_enabled  False    toggle
dd_limit            0.20     flatten at 20% drawdown
dd_resume_frac      0.5      re-enter when recovered to 10% (limit × frac)
```

**`_vol_target(pos, df, cfg, ppy)`**
```
realised = rolling(lookback).std().shift(1) × sqrt(ppy)   ← causal: prior bar
scale    = target_vol / realised   [clipped 0–10, warmup=1.0]
return (pos × scale).clip(-max_leverage, +max_leverage)
```

**`_dd_breaker(pos, df, cfg)`**
Sequential Python loop (can't be vectorised because each bar depends on the
prior bar's state):
```
For each bar t:
  eq  = eq × (1 + held × close_return[t])
  peak = max(peak, eq)
  dd  = eq/peak - 1
  if dd < -dd_limit  → halted = True   (go flat)
  if halted and dd > -dd_limit × dd_resume_frac → halted = False (resume)
  out[t] = 0 if halted else tgt[t]
  held = out[t]
```

**`apply_overlays(pos, df, cfg, ppy) → (adjusted_pos, notes)`**
Applies vol-target first (resizes), then DD-breaker (gates). Returns human-
readable notes for the UI caption.

---

### 3.8 `engine.py`

**The backtest engine.** Fully vectorized — no Python loops.

**`BacktestConfig`**: `initial_capital`, `execution_lag` (default 1),
`cost_model`.

**`run_backtest(df, target_positions, config) → BacktestResult`**

```
target  = positions.reindex(df.index).fillna(0).clip(-1, 1)
held    = target.shift(execution_lag).fillna(0)   ← 1-bar lag

asset_returns = close.pct_change().fillna(0)
gross   = held × asset_returns                    ← position × return

turnover = |held.diff()|                          ← fraction of capital moved
costs   = turnover × cost_model.cost_rate()       ← bps × fraction

net     = gross − costs
equity  = initial_capital × (1 + net).cumprod()
benchmark_equity = initial_capital × (1 + asset_returns).cumprod()
drawdown = equity / equity.cummax() − 1
```

**`_extract_trades(held, net_returns, price) → DataFrame`**
Groups consecutive bars with the same non-zero position into one trade record:
entry_time, exit_time, direction, size, bars_held, return (compounded), entry_
price, exit_price.

**`_infer_periods_per_year(index)`** — estimates trading frequency from the
calendar span vs bar count. Returns ~252 for daily, ~52 for weekly, ~8760 for
hourly.

**`BacktestResult`** carries:
```
equity, benchmark_equity, net_returns, gross_returns,
drawdown, positions (held after lag), trades (DataFrame),
periods_per_year, total_costs, config
```

---

### 3.9 `benchmark.py`

**Three built-in baselines**, each a function `(df) → pd.Series` with the same
contract as `generate_signals`. Passed directly to `run_backtest()` so they pay
the same costs as the strategy.

| Key | Logic |
|---|---|
| `"Buy & Hold"` | `Series(1.0, index=df.index)` — always fully long |
| `"SMA 200 Trend"` | 1.0 when close > SMA(200), else 0.0 |
| `"50% Invested"` | `Series(0.5, index=df.index)` — constant half-exposure |

---

### 3.10 `metrics.py`

**Annualised performance metrics from a `BacktestResult`.**

Key formulas (risk_free_rate = 6% p.a. default):

```
rf_period  = (1 + rf_annual)^(1/ppy) - 1       ← per-bar risk-free rate
excess     = net_returns - rf_period             ← excess return per bar

CAGR       = (end / start)^(1/years) - 1
volatility = std(net_returns) × sqrt(ppy)        ← annualised

Sharpe     = mean(excess) / std(excess) × sqrt(ppy)
           = mean(excess) / std(net)   × sqrt(ppy)   [stdev unchanged by constant]

# Textbook Sortino & Price (1994) — downside deviation over ALL periods:
shortfall  = min(excess, 0)                      ← 0 on good bars
downside   = sqrt(mean(shortfall²))              ← RMS, not std of negatives only
Sortino    = mean(excess) / downside × sqrt(ppy)

MaxDD      = min(equity / equity.cummax() - 1)
Calmar     = CAGR / |MaxDD|
excess_CAGR = strategy_CAGR - benchmark_CAGR
```

---

### 3.11 `evaluator.py`

**Deterministic 0–10 verdict.**

Seven components, each mapped through a piecewise-linear scale to a 0–10
sub-score, then weighted and summed:

| Component | Weight | Good threshold → score 10 |
|---|---|---|
| Sharpe | 28% | ≥ 3.0 |
| CAGR | 15% | ≥ 30% p.a. |
| MaxDD | 17% | 0% (no drawdown) |
| Calmar | 12% | ≥ 3.0 |
| Profit factor | 10% | ≥ 3.0 |
| Excess CAGR | 13% | ≥ 20% above benchmark |
| Win rate | 5% | ≥ 65% |

**Confidence multiplier** — shrinks the score when the trade count is low:
- ≤ 2 trades → 0.35×
- ≥ 30 trades → 1.0×
- Linear interpolation in between

**Recommendation** thresholds: ≥ 7.5 → Implement, ≥ 6.0 → Implement with
caution, ≥ 4.0 → Needs work, else Do not implement.

**`attach_llm_assessment(verdict, spec, metrics, ...)`** — best-effort: calls
`generate_text()` with a skeptical buy-side-reviewer system prompt. Never
raises; if it fails the verdict is returned unchanged.

---

### 3.12 `analysis.py`

**Post-backtest analytics** — all the "is the edge real?" detail.

**`benchmark_comparison(strategy_result, bench_result, name, rf)`**
- **Alpha** (Jensen's): `alpha_period = mean(strategy_excess) - beta × mean(bench_excess)`, then `alpha_annual = alpha_period × ppy` (arithmetic, not compounded).
- **Beta**: `cov(strategy_returns, bench_returns) / var(bench_returns)`
- **Information Ratio**: `mean(active_return) / stdev(active_return) × sqrt(ppy)`
- **Up/down capture**: strategy return / benchmark return in periods where
  benchmark was positive / negative.

**`trade_stats(result) → TradeStats`**
- Expectancy = mean return per trade
- Payoff ratio = avg_win / |avg_loss|
- T-stat = expectancy / (stdev(trade_returns) / sqrt(n_trades))
- Kelly fraction = win_rate - (1 - win_rate) / payoff_ratio

**`quality_report(metrics, tstats, comp) → list[(status, msg)]`**
Colour-coded signals (green = good / warn / bad). Checks Sharpe, alpha, t-stat,
trade count, drawdown, and suspicious profit factor.

**`monthly_returns_table(net_returns) → DataFrame`**
Pivot table of compounded monthly returns. Rows = years, columns = month names,
last column = annual total.

**`drawdown_table(equity, top=10) → DataFrame`**
Finds all drawdown episodes (peak → trough → recovery), sorts by depth, returns
top-N. Safe when there are no drawdown episodes (returns empty DataFrame).

**`rolling_sharpe(net_returns, ppy, window=52) → Series`**
Rolling Sharpe ratio over a trailing window. Shows whether the edge is
persistent or a one-stretch artefact.

**`return_distribution(net_returns) → dict`**
Skew, excess kurtosis, VaR(95%), CVaR(95%), best/worst bar.

**`format_llm_report(...) → str`**
Compact text dump (no price series) in sections: STRATEGY METRICS / VS
BENCHMARK / TRADE STATS / QUALITY REPORT / ROBUSTNESS (if split/PSR/MC
provided). Designed to be pasted into any LLM for a second opinion.

---

### 3.13 `validation.py`

**"Is the edge real?" statistical layer.**

**`train_test_split(result, rf, train_frac=0.70) → SplitMetrics`**

Slices the already-run `BacktestResult` at bar `k = round(n × train_frac)`:
- IS window: bars 0 → k; OOS window: bars k → n.
- `_sub_result()` re-builds a self-consistent `BacktestResult` for each window
  by recompounding equity from the sliced net returns (both windows start at
  `initial_capital`). Trades are filtered by `entry_time`.
- Runs `compute_metrics()` on each window.
- `degradation = OOS_sharpe / IS_sharpe`; `holds_up = OOS_sharpe > 0 and degradation >= 0.5`.

**`sharpe_confidence(result, rf) → SharpeConfidence`**

Probabilistic Sharpe Ratio (Bailey & López de Prado, 2012):
```
sr_hat = per-period observed Sharpe (de-annualised)
skew   = third standardised moment of excess returns
kurt   = fourth standardised moment (non-excess)

denom  = 1 - skew × sr_hat + ((kurt-1)/4) × sr_hat²
z      = (sr_hat - sr*) × sqrt(n-1) / sqrt(denom)
PSR    = Φ(z)  where Φ is the standard normal CDF
```
`PSR` is the probability the true Sharpe exceeds the benchmark Sharpe (default
0). High Sharpe on short or fat-tailed samples gets heavily discounted.

**`monte_carlo(result, rf, n_sims=500, block=None) → MonteCarlo`**

Block bootstrap (seed fixed for reproducibility):
```
block  = max(5, round(ppy/52))       ← ~1 trading week of bars
For each sim:
  - Draw n_blocks random start indices
  - Concatenate the blocks to form a n-length simulated return path
  - Compute Sharpe, CAGR, MaxDD on that path
Report p5/p50/p95 across all sims + P(CAGR > 0) + P(CAGR > benchmark CAGR)
```
Preserves short-term autocorrelation (momentum, volatility clustering) better
than i.i.d. bootstrap.

---

### 3.14 `pipeline.py`

**The single source of truth for a complete backtest run.**

`run_full(df, spec, config, *, benchmark_name, risk_free_rate, overlay_cfg,
train_frac) → RunResult`

Calls steps 5a–5p in the order described in section 2. Both the initial button
click and the improve-loop use this function, so they are measured identically.

**`RunResult`** — the single object the UI unpacks:
```python
spec          StrategySpec
strat_checks  list[Check]
ok            bool      # False if any strat check failed
positions     pd.Series
overlay_notes list[str]
result        BacktestResult   # strategy
bench_result  BacktestResult   # benchmark
bench_name    str
metrics       Metrics
bench_metrics Metrics
verdict       Verdict
bench_verdict Verdict
comp          BenchmarkComparison
tstats        TradeStats
monthly_table pd.DataFrame
dd_table      pd.DataFrame
quality       list[(status, msg)]
split         SplitMetrics
sharpe_conf   SharpeConfidence
mc            MonteCarlo
```

---

### 3.15 `improve.py`

**The strategy improvement loop.**

**`improve_strategy(spec, rr, *, provider, model, api_key) → StrategySpec`**
1. `_context(spec, rr)` — builds a ~1.7 KB prompt: original idea + current code
   + decisive numbers (CAGR, Sharpe, OOS Sharpe, MaxDD, alpha, trades, PSR,
   t-stat) + top weaknesses from the quality report.
2. `generate_json(provider, model, IMPROVE_SYSTEM, context, STRATEGY_SCHEMA)` —
   same schema as the initial generation, so the output is a full `StrategySpec`.
3. `_validate_ast()` — fail fast if the returned code is invalid.
4. Returns the improved `StrategySpec`. The caller then runs it through
   `run_full()` — the same pipeline, identical measurement.

**`improve_prompt_text(spec, rr) → str`**
Same context, but formatted as a copy-paste string asking for code only (no
JSON). User pastes the reply into the "Paste my own code" box.

**`IMPROVE_SYSTEM`** — the system prompt for improvement. Shorter than the
generation system: focuses on "fix these weaknesses, don't overfit, one version
only."

---

### 3.16 `history.py`

**Portable research journal.**

**`make_record(rr, *, source_desc, settings) → dict`**
Compact snapshot: timestamp, name, direction, score, CAGR, Sharpe, OOS Sharpe,
PSR, MaxDD, alpha, num_trades, benchmark, bench_score, bench_cagr, MC
P(profit), all settings, and the strategy code. No equity series (keeps the
file small).

**`to_json(records) → str`** — `{"schema": 1, "runs": [...]}`.

**`from_json(text) → list[dict]`** — handles both the envelope format and bare
list format (forward/backward compatible).

**`TABLE_COLUMNS`** — the ordered list of columns shown in the UI history table.

---

## 4. Key data structures

```
Input OHLCV DataFrame
─────────────────────
index:  DatetimeIndex (sorted, unique)
open:   float64
high:   float64
low:    float64
close:  float64
volume: float64

StrategySpec (from LLM or user paste)
──────────────────────────────────────
name, description, rationale, market_regime: str
direction: "long_only" | "long_short" | "short_only"
indicators_used: list[str]
code: str   ← the generate_signals function source

BacktestResult (from engine.run_backtest)
──────────────────────────────────────────
equity:           pd.Series  [n bars, starts at initial_capital]
benchmark_equity: pd.Series  [n bars]
net_returns:      pd.Series  [n bars, net of costs]
gross_returns:    pd.Series  [n bars, before costs]
drawdown:         pd.Series  [n bars, 0 to -1]
positions:        pd.Series  [n bars, -1 to 1, after execution lag]
trades:           pd.DataFrame  [one row per trade]
periods_per_year: float
total_costs:      float
config:           BacktestConfig

Metrics (from metrics.compute_metrics)
───────────────────────────────────────
total_return, cagr, benchmark_cagr, excess_cagr,
volatility, sharpe, sortino, max_drawdown, calmar,
win_rate, profit_factor, num_trades,
avg_trade_return, avg_win, avg_loss,
exposure, best_trade, worst_trade

Verdict (from evaluator.evaluate)
───────────────────────────────────
score:          float   0–10 (confidence-adjusted)
raw_score:      float   0–10 (before confidence)
confidence:     float   0–1
recommendation: str
components:     dict    per-component score + weight
risk_flags:     list[str]
llm_assessment: str | None
```

---

## 5. The Sandbox

Generated strategy code runs **in the same process** as the app. The sandbox is
defence-in-depth, not a true OS-level isolation. Three layers:

**Layer 1 — AST validation** (`_validate_ast`):
- Walks the AST before execution.
- Blocks: `import` / `from ... import`, dunder attribute access (`.`+`__`),
  names in `_FORBIDDEN_NAMES` (eval, exec, compile, open, exit, quit, getattr,
  setattr, ...).
- Requires `generate_signals` to be a top-level function definition.

**Layer 2 — Restricted exec namespace**:
```python
{
  "__builtins__": {abs, min, max, sum, round, len, range, enumerate, zip,
                   float, int, bool, str, list, dict, tuple, set, sorted,
                   map, filter, any, all, isinstance, print(→noop)},
  "pd": pandas,
  "np": numpy,
  **INDICATOR_NAMESPACE   # the 15 indicator helpers
}
```
No `os`, no `sys`, no `subprocess`, no file access.

**Layer 3 — Runtime verification** (`verify_strategy`):
- Executes the compiled function once on the actual data.
- Checks output shape, value range, trading activity, direction consistency.

---

## 6. Cost model

Costs are charged **on turnover** (the fraction of capital whose position
changed), not on gross notional. This is the correct treatment: if you go from
0 to fully long, turnover = 1.0; if you stay fully long, turnover = 0.

```
Δ[t]          = held[t] - held[t-1]            ← signed position change
buy_turnover  = max(Δ, 0)                       ← exposure increased (a buy)
sell_turnover = max(-Δ, 0)                      ← exposure decreased (a sell)
costs[t]      = buy_turnover × buy_rate  +  sell_turnover × sell_rate
net[t]        = gross[t] - costs[t]
```

For the **equity** `CostModel`, `buy_rate == sell_rate == cost_rate`, so this is
algebraically identical to the old single-rate `turnover × cost_rate` (the
equity backtest is byte-for-byte unchanged). The split exists so the **crypto**
`CryptoCostModel` can charge the **1% TDS on sells only** — an asymmetry no
symmetric per-side number can express:

```
equity cost_rate = (brokerage + STT + exchange + SEBI + stamp + GST + slippage) / 10000
crypto buy_rate  = (fee + GST_on_fee + slippage) / 10000
crypto sell_rate = (fee + GST_on_fee + slippage) / 10000  +  TDS%      ← +1% on every exit
```

GST is charged only on the statutory fees (brokerage + exchange + SEBI), not on
STT or stamp duty — matching how Indian brokers bill it.

`total_costs` is in rupees (not bps): `sum(costs[t] × equity[t-1])`.

---

## 7. Finance methodology

| Metric | Formula / notes |
|---|---|
| CAGR | `(end/start)^(1/years) - 1` |
| Sharpe | `mean(excess) / std(net) × sqrt(ppy)` — excess return over per-period rf |
| Sortino | `mean(excess) / RMS(min(excess,0)) × sqrt(ppy)` — denominator is RMS over ALL bars (Sortino & Price 1994), not std of only-negative bars |
| MaxDD | `min(equity / cummax(equity) - 1)` |
| Calmar | `CAGR / |MaxDD|` |
| Beta | `cov(strat_ret, bench_ret) / var(bench_ret)` — CAPM |
| Alpha | `(mean(strat_excess) - beta × mean(bench_excess)) × ppy` — annualised arithmetically |
| Info Ratio | `mean(active_ret) / std(active_ret) × sqrt(ppy)` |
| PSR | `Φ((SR - SR*) × sqrt(n-1) / sqrt(1 - skew×SR + ((kurt-1)/4)×SR²))` |
| Execution lag | 1 bar: signal at bar t executes at bar t+1 (no lookahead) |
| Cash return | 0 (idle cash earns nothing — deliberately conservative) |

---

## 8. The improvement loop

```
Current RunResult (rr)
        │
        ▼
improve.py._context()        ← compact prompt: idea + code + numbers + weaknesses
        │
        ▼
llm.generate_json()          ← same STRATEGY_SCHEMA, same provider/model
        │
        ▼
New StrategySpec
        │
        ▼
pipeline.run_full()          ← same pipeline as the original run
        │
        ▼
New RunResult                ← stored as current; old pushed to history
```

The copy-paste path follows the same `_context()` but asks for raw code instead
of JSON, so the user can use any LLM (ChatGPT, local model, etc.) and paste the
reply into the "Paste my own code" box.

---

## 9. Configuration & customisation points

| What you want to change | Where to change it |
|---|---|
| Default Indian charges (brokerage, STT, etc.) | `core/constants.py` → `CostModel` field defaults |
| Initial capital | `core/constants.py` → `EngineDefaults.initial_capital` |
| Risk-free rate | `core/constants.py` → `EngineDefaults.risk_free_rate` |
| Default benchmark | `core/constants.py` → `DEFAULT_BENCHMARK` |
| Add/remove provider models | `core/llm.py` → `PROVIDER_MODELS` |
| Add a new benchmark | `core/benchmark.py` → add a function + entry in `BENCHMARKS` |
| Add a new indicator | `core/indicators.py` → add function, add to `INDICATOR_NAMESPACE` and `INDICATOR_DOCS` |
| Add a bundled example strategy | `core/constants.py` → `EXAMPLE_STRATEGIES` 4-tuple list |
| Scoring weights | `core/evaluator.py` → `_WEIGHTS` dict (must sum to 1.0) |
| Score thresholds | `core/evaluator.py` → `_score_*` functions |
| Dark theme colours / font | `.streamlit/config.toml` |
| Monte Carlo simulation count | `core/pipeline.py` → `monte_carlo(..., n_sims=500)` |
| Default train/test split fraction | `core/constants.py` or sidebar slider |
| Crypto fees / GST / slippage / TDS | `core/constants.py` → `CryptoCostModel` field defaults |
| Crypto pairs / intervals | `core/crypto_data.py` → `COINDCX_PAIRS`, `SUPPORTED_INTERVALS` |
| Crypto min order notional | `core/constants.py` → `CRYPTO_MIN_NOTIONAL_INR` |
| Crypto benchmarks | `core/benchmark.py` → `CRYPTO_BENCHMARKS` |
| Crypto example strategies | `core/constants.py` → `CRYPTO_EXAMPLE_STRATEGIES` |

---

## 10. Crypto expansion (CoinDCX)

The crypto capability is layered onto the same engine/metrics/robustness so the
two markets can never drift apart. A `market="crypto"` flag through
`pipeline.run_full` selects crypto behaviour; equity is the default and is
unchanged.

**New / changed modules**

| Module | Role |
|---|---|
| `constants.CryptoCostModel` | TDS-aware cost model. `buy_cost_rate()` = fee+GST+slippage; `sell_cost_rate()` = that **+ 1% TDS**. `CostModel` gained matching `buy_cost_rate()/sell_cost_rate()` (both == `cost_rate()`) so the engine can treat both uniformly. |
| `engine.run_backtest` | Splits turnover into `buy_turnover`/`sell_turnover` and charges them separately (see §6). Stores both plus the per-bar `costs` series on `BacktestResult` for the drag breakdown. |
| `crypto_data` | CoinDCX public-candle fetch → cache (CSV) → gap report → clean tz-naive UTC frame (reuses `data._finalise`). Honest depth note when the ~1000-bar window can't reach the requested start. |
| `crypto_analytics` | `cost_drag` (fees/slippage/TDS in INR, reconciles to `total_costs`), `regime_split` (bull/bear/chop), `walk_forward` (k time-folds), `timing_sensitivity` (Sharpe vs execution lag). |
| `execution` | `apply_execution`: causal min-notional / size-step overlay. Off by default (equity untouched). |
| `benchmark.CRYPTO_BENCHMARKS` | HODL / 200-bar SMA trend / 50% invested, timeframe-agnostic. |
| `bot/` | Paper-trade-capable runner that reuses the **same** compiled strategy and min-notional rule. `config.py`, `exchange.py`, `strategy_runtime.py`, `runner.py`, `README.md`. |

**Annualisation** is unchanged code: `_infer_periods_per_year` reads the real
calendar span, so 24×7 daily data yields ppy ≈ 365 (√365 Sharpe) and 4h ≈ 2190
— correct for crypto with no special-casing.

**`pipeline.run_full` new keyword args:** `benchmarks` (registry), `exec_cfg`
(execution overlay), `market` (`"equity"`|`"crypto"`). In crypto mode it also
attaches `cost_drag`, `regimes`, `walk_fwd`, `timing` and `exec_notes` to
`RunResult` (all `None` in equity mode).

**Parity guarantee (backtest ↔ bot):** the bot compiles the exported
`generate_signals` through the same AST sandbox, reads the signal off the last
*closed* UTC candle (the live equivalent of the 1-bar execution lag), and skips
sub-minimum orders with the same rule the backtest modelled.
