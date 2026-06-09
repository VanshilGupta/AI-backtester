"""Exercises the whole pipeline except the Anthropic call, using a hand-written
strategy string fed through the same sandbox the LLM output goes through."""
import numpy as np
import pandas as pd

from core.analysis import (
    benchmark_comparison,
    drawdown_table,
    format_llm_report,
    monthly_returns_table,
    quality_report,
    return_distribution,
    rolling_sharpe,
    trade_stats,
)
from core.benchmark import BENCHMARKS
from core.constants import DEFAULTS, EXAMPLE_STRATEGIES, CostModel
from core.engine import BacktestConfig, run_backtest
from core.evaluator import evaluate
from core.metrics import compute_metrics
from core.strategy_generator import (
    StrategyError,
    StrategySpec,
    compile_strategy,
)
from core.verification import summarize, verify_data, verify_strategy

# --- synthetic OHLCV: trending random walk -----------------------------------
rng = np.random.default_rng(42)
n = 1200
idx = pd.date_range("2018-01-01", periods=n, freq="B")
ret = rng.normal(0.0004, 0.012, n)
close = 100 * np.exp(np.cumsum(ret))
open_ = close * (1 + rng.normal(0, 0.001, n))
hi_base = np.maximum(open_, close)
lo_base = np.minimum(open_, close)
df = pd.DataFrame(
    {
        "open": open_,
        "high": hi_base * (1 + abs(rng.normal(0, 0.004, n))),
        "low": lo_base * (1 - abs(rng.normal(0, 0.004, n))),
        "close": close,
        "volume": rng.integers(1e5, 1e6, n).astype(float),
    },
    index=idx,
)

STRAT = """
def generate_signals(df):
    fast = sma(df['close'], 20)
    slow = sma(df['close'], 50)
    pos = pd.Series(0.0, index=df.index)
    pos[fast > slow] = 1.0
    return pos.fillna(0.0)
"""

print("compiling strategy via sandbox...")
fn = compile_strategy(STRAT)

print("\n--- data verification ---")
data_checks = verify_data(df, "Synthetic OHLCV (smoke test)")
for c in data_checks:
    print(f"  [{c.status}] {c.name}: {c.detail}")
print(f"  => {summarize(data_checks)}")

spec = StrategySpec(
    name="SMA 20/50 crossover",
    description="Long when SMA20 > SMA50.",
    rationale="trend following",
    market_regime="trending",
    direction="long_only",
    indicators_used=["sma"],
    code=STRAT.strip(),
)
print("\n--- strategy code verification ---")
positions, strat_checks = verify_strategy(spec, fn, df)
for c in strat_checks:
    print(f"  [{c.status}] {c.name}: {c.detail}")
print(f"  => {summarize(strat_checks)}")
print(f"  positions: long {(positions == 1).mean():.0%} of bars")

cfg = BacktestConfig(cost_model=CostModel())
result = run_backtest(df, positions, cfg)
metrics = compute_metrics(result, risk_free_rate=DEFAULTS.risk_free_rate)
verdict = evaluate(metrics)

print("\n--- cost model ---")
print(f"  effective {cfg.cost_model.effective_bps_per_turnover():.2f} bps/side, "
      f"round trip {cfg.cost_model.round_trip_pct():.3f}%, "
      f"total paid {result.total_costs:,.0f}")

print("\n--- metrics ---")
for k, v in metrics.as_dict().items():
    print(f"  {k:20s} {v:.4f}" if isinstance(v, float) else f"  {k:20s} {v}")

print("\n--- verdict ---")
print(f"  score        {verdict.score}/10  (raw {verdict.raw_score}, "
      f"conf {verdict.confidence})")
print(f"  recommend    {verdict.recommendation}")
for f in verdict.risk_flags:
    print(f"  risk: {f}")

# --- post-backtest analytics -------------------------------------------------
bench_name = "Buy & Hold"
bench_result = run_backtest(df, BENCHMARKS[bench_name](df), cfg)
comp = benchmark_comparison(result, bench_result, bench_name, DEFAULTS.risk_free_rate)
tstats = trade_stats(result)
m_table = monthly_returns_table(result.net_returns)
dd_table = drawdown_table(result.equity)
rs = rolling_sharpe(result.net_returns, result.periods_per_year)
dist = return_distribution(result.net_returns)

bench_metrics = compute_metrics(bench_result, risk_free_rate=DEFAULTS.risk_free_rate)
bench_verdict = evaluate(bench_metrics)
quality = quality_report(metrics, tstats, comp)

print("\n--- benchmark standalone ---")
print(f"  CAGR {bench_metrics.cagr:+.2%}  Sharpe {bench_metrics.sharpe:.2f}  "
      f"MaxDD {bench_metrics.max_drawdown:.1%}  Score {bench_verdict.score}/10")

print("\n--- benchmark comparison ---")
print(f"  alpha {comp.alpha_annual:+.2%}/yr  beta {comp.beta:.2f}  "
      f"IR {comp.information_ratio:.2f}  corr {comp.correlation:.2f}")
print(f"  up-capture {comp.up_capture:.0%}  down-capture {comp.down_capture:.0%}")

print("\n--- trade stats ---")
print(f"  expectancy {tstats.expectancy:.3%}  payoff {tstats.payoff_ratio:.2f}  "
      f"t-stat {tstats.t_stat:.2f}  kelly {tstats.kelly_fraction:.0%}")

print("\n--- quality report ---")
for status, msg in quality_report(metrics, tstats, comp):
    print(f"  [{status}] {msg}")

print("\n--- analytics shapes ---")
print(f"  monthly table {m_table.shape}, drawdown episodes {len(dd_table)}, "
      f"rolling-sharpe pts {rs.notna().sum()}, dist keys {len(dist)}")

report = format_llm_report(
    spec=spec, config=cfg, source_desc="Synthetic OHLCV (smoke test)",
    df=df, metrics=metrics, bench_metrics=bench_metrics,
    benchmark_name=bench_name, verdict=verdict, comp=comp,
    tstats=tstats, dd_table=dd_table, monthly_table=m_table, quality=quality,
)
print("\n--- llm report (head) ---")
print("\n".join(report.splitlines()[:6]))
print(f"  ... report length {len(report)} chars")

# --- robustness, overlays, pipeline, history, improve ------------------------
from core.history import from_json, make_record, to_json
from core.improve import improve_prompt_text
from core.overlays import OverlayConfig, apply_overlays
from core.pipeline import run_full
from core.validation import monte_carlo, sharpe_confidence, train_test_split

split = train_test_split(result, DEFAULTS.risk_free_rate, 0.70)
psr = sharpe_confidence(result, DEFAULTS.risk_free_rate)
mc = monte_carlo(result, DEFAULTS.risk_free_rate, n_sims=300)
print("\n--- robustness ---")
print(f"  OOS Sharpe {split.oos_metrics.sharpe:.2f} vs IS "
      f"{split.is_metrics.sharpe:.2f} (degradation {split.degradation:.2f}, "
      f"holds_up={split.holds_up})")
print(f"  PSR {psr.psr:.1%} on {psr.n_obs} bars")
print(f"  MC Sharpe p5/p50/p95 {mc.sharpe[0]:.2f}/{mc.sharpe[1]:.2f}/"
      f"{mc.sharpe[2]:.2f}; P(profit) {mc.prob_profit:.0%}")

ov = OverlayConfig(vol_target_enabled=True, target_ann_vol=0.15,
                   dd_breaker_enabled=True, dd_limit=0.20)
adj, notes = apply_overlays(positions, df, ov, result.periods_per_year)
print("\n--- overlays ---")
for nte in notes:
    print(f"  {nte}")

rr = run_full(df, spec, cfg, benchmark_name=bench_name,
              risk_free_rate=DEFAULTS.risk_free_rate, overlay_cfg=ov,
              train_frac=0.70)
print("\n--- pipeline run_full ---")
print(f"  ok={rr.ok}  score {rr.verdict.score}/10  "
      f"OOS Sharpe {rr.split.oos_metrics.sharpe:.2f}  PSR {rr.sharpe_conf.psr:.0%}")

rec = make_record(rr, source_desc="smoke", settings={"x": 1})
roundtrip = from_json(to_json([rec, rec]))
print("\n--- history ---")
print(f"  record keys {len(rec)}, roundtrip runs {len(roundtrip)}")

improve_text = improve_prompt_text(rr.spec, rr)
print("\n--- improve prompt ---")
print(f"  improve prompt length {len(improve_text)} chars")

print("\n--- bundled example strategies ---")
example_ok = True
for _label, _prompt, _hint, _code in EXAMPLE_STRATEGIES:
    try:
        _fn = compile_strategy(_code)
        _spec = StrategySpec(
            name=_label, description=_prompt, rationale="bundled example",
            market_regime="n/a", direction="long_only",
            indicators_used=[], code=_code,
        )
        _pos, _checks = verify_strategy(_spec, _fn, df)
        _fails = [c for c in _checks if c.status == "fail"]
        _res = run_backtest(df, _pos, cfg)
        status = "ok" if not _fails and _res.equity.notna().all() else "FAIL"
        if _fails or not _res.equity.notna().all():
            example_ok = False
        print(f"  [{status}] {_label}: {summarize(_checks)}, "
              f"trades {len(_res.trades)}")
    except Exception as e:
        example_ok = False
        print(f"  [FAIL] {_label}: {e}")

print("\n--- sandbox rejection checks ---")
for bad, why in [
    ("def generate_signals(df):\n import os\n return df['close']*0", "import"),
    ("def generate_signals(df):\n open('x'); return df['close']*0", "open()"),
    ("def f(df): return df", "no entrypoint"),
]:
    try:
        compile_strategy(bad)
        print(f"  FAIL: {why} was not blocked")
    except StrategyError as e:
        print(f"  ok: blocked {why} -> {str(e)[:60]}")

assert result.equity.notna().all(), "equity has NaNs"
assert len(result.trades) > 0, "no trades extracted"
assert 0 <= verdict.score <= 10, "score out of range"
assert not m_table.empty, "monthly table empty"
assert tstats is not None, "trade stats missing"
assert result.total_costs > 0, "no costs charged"
assert not any(c.status == "fail" for c in data_checks), "data verification failed"
assert not any(c.status == "fail" for c in strat_checks), "strategy verification failed"
assert len(data_checks) >= 7 and len(strat_checks) >= 5, "missing checks"
assert bench_metrics.num_trades >= 1, "benchmark produced no trade"
assert 0 <= bench_verdict.score <= 10, "benchmark score out of range"
assert "STRATEGY METRICS" in report and "VS BENCHMARK" in report, "report incomplete"
assert len(report) > 500, "llm report suspiciously short"
# Sortino downside-deviation must be RMS over ALL periods (textbook), so for a
# series with any losses |sortino| should not exceed |sharpe| by an absurd
# factor; sanity-check it is finite and not the old only-negatives variant.
assert abs(metrics.sortino) < 1e3 and metrics.sortino == metrics.sortino, "sortino broken"
assert example_ok, "a bundled example strategy failed to compile/verify/run"
# robustness / pipeline / history / improve
assert 0.0 <= psr.psr <= 1.0, "PSR out of [0,1]"
assert mc.sharpe[0] <= mc.sharpe[2], "MC percentiles unordered"
assert 0.0 <= mc.prob_profit <= 1.0, "MC prob out of range"
assert split.is_metrics.num_trades + split.oos_metrics.num_trades >= 1, "split lost trades"
assert rr.ok and rr.split is not None and rr.mc is not None, "run_full incomplete"
assert len(roundtrip) == 2 and roundtrip[0]["name"] == rec["name"], "history roundtrip failed"
assert "ROBUSTNESS" in format_llm_report(
    spec=spec, config=cfg, source_desc="x", df=df, metrics=metrics,
    bench_metrics=bench_metrics, benchmark_name=bench_name, verdict=verdict,
    comp=comp, tstats=tstats, dd_table=dd_table, monthly_table=m_table,
    quality=quality, split=split, sharpe_conf=psr, mc=mc,
), "report missing robustness section"
assert len(improve_text) > 200, "improve prompt too short"

# === CRYPTO EXPANSION =======================================================
print("\n=== CRYPTO ===")
from core.constants import (
    CRYPTO_EXAMPLE_STRATEGIES,
    CRYPTO_MIN_NOTIONAL_INR,
    CryptoCostModel,
)
from core.benchmark import CRYPTO_BENCHMARKS
from core.execution import ExecutionConfig, apply_execution
from core.crypto_analytics import cost_drag

# Synthetic 4h UTC crypto series (24x7, no weekend skips).
crng = np.random.default_rng(11)
cn = 4000
cidx = pd.date_range("2021-06-01", periods=cn, freq="4h")  # tz-naive UTC
cret = crng.normal(0.0003, 0.022, cn)
cclose = 30000 * np.exp(np.cumsum(cret))
copen = cclose * (1 + crng.normal(0, 0.001, cn))
cdf = pd.DataFrame(
    {
        "open": copen,
        "high": np.maximum(copen, cclose) * (1 + abs(crng.normal(0, 0.004, cn))),
        "low": np.minimum(copen, cclose) * (1 - abs(crng.normal(0, 0.004, cn))),
        "close": cclose,
        "volume": crng.uniform(1, 500, cn),
    },
    index=cidx,
)

# (1) Equity invariance: a symmetric CostModel must produce IDENTICAL costs to
#     the original single-rate turnover formula after the buy/sell split.
eq_cm = CostModel()
eq_res = run_backtest(cdf, positions.reindex(cdf.index).fillna(0.0)
                      if len(positions) else pd.Series(0.0, index=cdf.index), cfg)
held_chk = eq_res.positions
turn_chk = held_chk.diff().abs()
turn_chk.iloc[0] = abs(held_chk.iloc[0])
ref_costs = turn_chk * cfg.cost_model.cost_rate()
assert np.allclose(eq_res.costs.values, ref_costs.values, atol=1e-15), \
    "equity cost split diverged from single-rate formula"
print("  equity invariance: buy/sell split == single-rate formula  [ok]")

# (2) TDS asymmetry: sell turnover costs exactly tds_rate more than buy turnover.
ccm = CryptoCostModel()
assert np.isclose(ccm.sell_cost_rate() - ccm.buy_cost_rate(), ccm.tds_rate()), \
    "sell rate must exceed buy rate by exactly the TDS rate"
tds_pos = pd.Series(0.0, index=cidx)
tds_pos.iloc[10:30] = 1.0  # one buy, one sell
tds_cfg = BacktestConfig(initial_capital=50000.0, cost_model=ccm)
tds_res = run_backtest(cdf, tds_pos, tds_cfg)
buy_bar = tds_res.buy_turnover[tds_res.buy_turnover > 0].index[0]
sell_bar = tds_res.sell_turnover[tds_res.sell_turnover > 0].index[0]
assert np.isclose(tds_res.costs.loc[buy_bar], ccm.fee_rate()), "buy cost wrong"
assert np.isclose(tds_res.costs.loc[sell_bar], ccm.fee_rate() + ccm.tds_rate()), \
    "sell cost must include TDS"
print(f"  TDS asymmetry: buy {tds_res.costs.loc[buy_bar]:.4f} vs "
      f"sell {tds_res.costs.loc[sell_bar]:.4f} (+{ccm.tds_rate():.4f} TDS)  [ok]")

# (3) Full crypto pipeline on a bundled crypto example.
clabel, cprompt, chint, ccode = CRYPTO_EXAMPLE_STRATEGIES[0]
cspec = StrategySpec(
    name=clabel, description=cprompt, rationale="bundled crypto example",
    market_regime="trend", direction="long_only",
    indicators_used=["ema"], code=ccode,
)
cbt_cfg = BacktestConfig(initial_capital=50000.0, execution_lag=1, cost_model=ccm)
cexec = ExecutionConfig(enabled=True, min_notional=CRYPTO_MIN_NOTIONAL_INR,
                        initial_capital=50000.0)
crr = run_full(
    cdf, cspec, cbt_cfg, benchmark_name="Buy & Hold (HODL)",
    risk_free_rate=0.06, benchmarks=CRYPTO_BENCHMARKS, exec_cfg=cexec,
    market="crypto",
)
print(f"  crypto run_full: ok={crr.ok} score {crr.verdict.score}/10 "
      f"trades {crr.metrics.num_trades} CAGR {crr.metrics.cagr:+.1%}")

# (4) Cost drag reconciles to the engine's total_costs to the rupee.
cd = crr.cost_drag
assert cd is not None, "cost_drag missing in crypto mode"
assert np.isclose(cd.total_inr, crr.result.total_costs, atol=1e-6), \
    "cost drag fees+slippage+tds must reconcile to total_costs"
assert cd.tds_inr > 0, "TDS should be charged on a long-only strategy that exits"
assert np.isclose(cd.fees_inr + cd.slippage_inr + cd.tds_inr, cd.total_inr), \
    "cost components must sum to total"
print(f"  cost drag: total INR {cd.total_inr:,.0f} = fees {cd.fees_inr:,.0f} + "
      f"slip {cd.slippage_inr:,.0f} + TDS {cd.tds_inr:,.0f} "
      f"(TDS {cd.tds_share_of_total:.0%})  [reconciles]")

# (5) Crypto-only diagnostics present and well-formed.
assert crr.regimes and len(crr.regimes) == 3, "expected bull/bear/chop regimes"
assert crr.walk_fwd is not None and crr.walk_fwd.n_folds >= 2, "walk-forward missing"
assert crr.timing is not None and len(crr.timing.rows) == 3, "timing missing"
assert 0.0 <= crr.walk_fwd.pct_folds_profitable <= 1.0, "fold pct out of range"
print(f"  regimes {[r.regime for r in crr.regimes]}, "
      f"walk-forward {crr.walk_fwd.n_folds} folds "
      f"({crr.walk_fwd.pct_folds_profitable:.0%} profitable), "
      f"timing lags {[r['lag'] for r in crr.timing.rows]}  [ok]")

# (6) Crypto annualization uses ~365 (24x7), not 252 — engine infers from data.
assert crr.result.periods_per_year > 1500, \
    f"4h crypto ppy should be ~2190, got {crr.result.periods_per_year:.0f}"
print(f"  periods/year (4h, 24x7) = {crr.result.periods_per_year:.0f}  [~365*6]")

# (7) Min-notional execution overlay skips sub-minimum rebalances.
tiny = pd.Series(0.5, index=cidx)
tiny.iloc[100:] = 0.5001  # micro rebalance, well below any sane min notional
ex_big = ExecutionConfig(enabled=True, min_notional=1e9, initial_capital=50000.0)
adj, exnotes = apply_execution(tiny, cdf, ex_big)
assert (adj == adj.iloc[0]).all(), "huge min-notional should freeze all rebalances"
assert exnotes, "execution should report skipped trades"
print(f"  execution: {exnotes[0]}  [ok]")

# (8) Crypto example strategies all compile/verify/run.
crypto_examples_ok = True
for _l, _p, _h, _c in CRYPTO_EXAMPLE_STRATEGIES:
    try:
        _fn = compile_strategy(_c)
        _sp = StrategySpec(name=_l, description=_p, rationale="x",
                           market_regime="n/a", direction="long_only",
                           indicators_used=[], code=_c)
        _pos, _chk = verify_strategy(_sp, _fn, cdf)
        _r = run_backtest(cdf, _pos, cbt_cfg)
        ok = not [c for c in _chk if c.status == "fail"] and _r.equity.notna().all()
        crypto_examples_ok = crypto_examples_ok and ok
        print(f"  [{'ok' if ok else 'FAIL'}] {_l}: trades {len(_r.trades)}")
    except Exception as e:
        crypto_examples_ok = False
        print(f"  [FAIL] {_l}: {e}")
assert crypto_examples_ok, "a crypto example failed"

# (9) Bot config round-trips and the runtime reproduces the backtest's signal.
from bot.config import BotConfig
from bot.strategy_runtime import StrategyRuntime
bc = BotConfig(strategy_name=cspec.name, strategy_code=cspec.code,
               direction="long_only", pair="BTC/INR", pair_code="I-BTC_INR",
               interval="4h", capital_inr=50000.0)
bc2 = BotConfig.from_dict({"schema": 1, **__import__("json").loads(bc.to_json())})
assert bc2.strategy_code == cspec.code, "bot config round-trip lost code"
rtime = StrategyRuntime(cspec.code)
live_sig = rtime.latest_signal(cdf)
# The bot's latest signal must equal the strategy's target on the last bar.
fn_pos = compile_strategy(cspec.code)(cdf)
from core.strategy_generator import normalize_positions as _np
expected_last = float(_np(fn_pos, cdf.index).iloc[-1])
assert np.isclose(live_sig.target, expected_last), \
    "bot runtime signal must match backtest target on the last bar (parity)"
print(f"  bot parity: live signal {live_sig.target:.2f} == backtest "
      f"target {expected_last:.2f}  [ok]")

# (10) Crypto data cache: force_refresh preserves accumulated deep history, and
#      a network failure falls back to the local cache instead of crashing.
#      Both are exercised offline by monkeypatching the network fetch.
import tempfile
import pathlib
import core.crypto_data as cdata


def _mk_candles(start, periods, freq="1d", base=100.0):
    idx = pd.date_range(start, periods=periods, freq=freq)  # tz-naive UTC
    px = base + np.arange(periods, dtype=float)
    return pd.DataFrame({
        "date": idx, "open": px, "high": px + 1.0, "low": px - 1.0,
        "close": px, "volume": np.full(periods, 10.0),
    })


with tempfile.TemporaryDirectory() as _tmp:
    _orig_dir, _orig_fetch = cdata._CACHE_DIR, cdata._fetch_history
    try:
        cdata._CACHE_DIR = pathlib.Path(_tmp)
        # Seed deep history on disk (old bars CoinDCX would no longer serve).
        cdata._save_cache("I-BTC_INR", "1d", _mk_candles("2020-01-01", 600))

        # force_refresh: the network returns only a recent tail; the saved cache
        # must still contain the full union (deep history must NOT be wiped).
        tail = _mk_candles("2021-08-20", 50, base=700.0)  # overlaps deep tail
        cdata._fetch_history = lambda *a, **k: tail.copy()
        res = cdata.fetch_crypto_ohlcv("BTC/INR", interval="1d",
                                       force_refresh=True)
        saved = cdata._load_cache("I-BTC_INR", "1d")
        assert len(saved) >= 600, \
            f"force_refresh wiped history: {len(saved)} rows saved (want >=600)"
        assert pd.Timestamp(saved["date"].min()) == pd.Timestamp("2020-01-01"), \
            "force_refresh lost the earliest cached bar"
        print(f"  data: force_refresh preserved {len(saved)} cached bars "
              f"(deep history kept)  [ok]")

        # Offline: the network raises, but a full cache exists -> serve cache.
        def _boom(*a, **k):
            raise ValueError("simulated network outage")
        cdata._fetch_history = _boom
        off = cdata.fetch_crypto_ohlcv("BTC/INR", interval="1d")
        assert off.rows >= 600, "offline fallback should serve cached history"
        assert any("cache" in n.lower() for n in off.notes), \
            "offline fallback must note that data came from cache"
        print(f"  data: offline fallback served {off.rows} cached bars, "
              f"no crash  [ok]")

        # Offline with NO cache must still raise (honest failure, no fabrication).
        cdata._CACHE_DIR = pathlib.Path(_tmp) / "empty"
        raised = False
        try:
            cdata.fetch_crypto_ohlcv("ETH/INR", interval="1d")
        except ValueError:
            raised = True
        assert raised, "offline with no cache must raise, not fabricate data"
        print("  data: offline + no cache raises honestly  [ok]")
    finally:
        cdata._CACHE_DIR, cdata._fetch_history = _orig_dir, _orig_fetch

# === BINANCE ROUTE ==========================================================
print("\n=== BINANCE ===")
from core.constants import CRYPTO_MIN_NOTIONAL_USDT
from bot.exchange import BinanceClient, CoinDCXClient, make_client

# (B1) Binance preset: cheaper round trip than CoinDCX, no GST, USDT quote,
#      but the TDS asymmetry (sell > buy by exactly the TDS rate) is preserved.
bcm = CryptoCostModel.binance()
assert bcm.venue == "Binance" and bcm.quote_ccy == "USDT", "binance preset metadata"
assert bcm.gst_pct == 0.0, "Binance levies no Indian GST on the fee"
assert np.isclose(bcm.fee_bps(), 10.0), "Binance standard fee is 0.1% (10 bps)"
assert bcm.round_trip_pct() < ccm.round_trip_pct(), \
    "Binance round trip must be cheaper than CoinDCX"
assert np.isclose(bcm.sell_cost_rate() - bcm.buy_cost_rate(), bcm.tds_rate()), \
    "TDS asymmetry must hold on Binance too"
print(f"  binance preset: fee {bcm.fee_bps():.1f} bps, GST {bcm.gst_pct:.0f}%, "
      f"round trip {bcm.round_trip_pct():.3f}% (< CoinDCX "
      f"{ccm.round_trip_pct():.3f}%)  [ok]")

# (B2) BNB discount reduces the effective fee 25% (0.1% -> 0.075%).
bcm_bnb = CryptoCostModel.binance(fee_discount_pct=25.0)
assert np.isclose(bcm_bnb.fee_bps(), 7.5), "BNB 25% discount -> 7.5 bps fee"
assert bcm_bnb.round_trip_pct() < bcm.round_trip_pct(), "BNB makes it cheaper still"
print(f"  BNB discount: fee {bcm_bnb.fee_bps():.2f} bps "
      f"(round trip {bcm_bnb.round_trip_pct():.3f}%)  [ok]")

# (B3) Full pipeline on the Binance cost model: cost drag still reconciles, and
#      because there is no GST + lower fees, total cost is below the CoinDCX run.
bbt_cfg = BacktestConfig(initial_capital=600.0, execution_lag=1, cost_model=bcm)
bexec = ExecutionConfig(enabled=True, min_notional=CRYPTO_MIN_NOTIONAL_USDT,
                        initial_capital=600.0)
brr = run_full(
    cdf, cspec, bbt_cfg, benchmark_name="Buy & Hold (HODL)",
    risk_free_rate=0.06, benchmarks=CRYPTO_BENCHMARKS, exec_cfg=bexec,
    market="crypto",
)
bcd = brr.cost_drag
assert brr.ok and bcd is not None, "binance run_full / cost_drag missing"
assert np.isclose(bcd.total_inr, brr.result.total_costs, atol=1e-6), \
    "binance cost drag must reconcile to total_costs"
assert np.isclose(bcd.fees_inr + bcd.slippage_inr + bcd.tds_inr, bcd.total_inr), \
    "binance cost components must sum to total"
assert bcd.tds_inr > 0, "TDS still modelled on Binance by default"
print(f"  binance run_full: ok={brr.ok} score {brr.verdict.score}/10 "
      f"trades {brr.metrics.num_trades}; cost drag reconciles "
      f"(TDS {bcd.tds_share_of_total:.0%})  [ok]")

# (B4) Bot config round-trips with the Binance venue and the runner picks the
#      BinanceClient for it (CoinDCX otherwise).
bbc = BotConfig(strategy_name=cspec.name, strategy_code=cspec.code,
                direction="long_only", venue="Binance", quote_ccy="USDT",
                pair="BTC/USDT", pair_code="BTCUSDT", interval="4h",
                capital_inr=600.0, min_notional_inr=10.0,
                taker_fee_bps=10.0, maker_fee_bps=10.0, gst_pct=0.0,
                slippage_bps=10.0, tds_pct=1.0)
bbc2 = BotConfig.from_dict({"schema": 1, **__import__("json").loads(bbc.to_json())})
assert bbc2.venue == "Binance" and bbc2.pair_code == "BTCUSDT", \
    "binance bot config round-trip lost venue/pair"
assert isinstance(make_client("Binance", dry_run=True), BinanceClient), \
    "make_client must return BinanceClient for the Binance venue"
assert isinstance(make_client("CoinDCX", dry_run=True), CoinDCXClient), \
    "make_client must return CoinDCXClient for the CoinDCX venue"
print("  bot: Binance config round-trips, make_client routes by venue  [ok]")

print("\nALL CHECKS PASSED")
