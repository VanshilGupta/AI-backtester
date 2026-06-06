"""One backtest, end to end.

`run_full` is the single source of truth for turning a StrategySpec + data into
a fully analysed result: compile -> verify -> (optional risk overlay) ->
backtest -> benchmark -> metrics -> robustness (OOS / PSR / Monte Carlo) ->
diagnostics. Both the initial run and the improvement loop call it, so they can
never drift apart.

The LLM verdict narrative is intentionally *not* here — it needs API
credentials and is best-effort, so the UI layer attaches it.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .analysis import (
    BenchmarkComparison,
    TradeStats,
    benchmark_comparison,
    drawdown_table,
    monthly_returns_table,
    quality_report,
    trade_stats,
)
from .benchmark import BENCHMARKS
from .crypto_analytics import (
    CostDrag,
    TimingSensitivity,
    WalkForward,
    cost_drag,
    regime_split,
    timing_sensitivity,
    walk_forward,
)
from .engine import BacktestConfig, BacktestResult, run_backtest
from .engine import _infer_periods_per_year
from .evaluator import Verdict, evaluate
from .execution import ExecutionConfig, apply_execution
from .metrics import Metrics, compute_metrics
from .overlays import OverlayConfig, apply_overlays
from .strategy_generator import StrategySpec, compile_strategy
from .validation import (
    MonteCarlo,
    SharpeConfidence,
    SplitMetrics,
    monte_carlo,
    sharpe_confidence,
    train_test_split,
)
from .verification import Check, verify_strategy


@dataclass
class RunResult:
    spec: StrategySpec
    strat_checks: list[Check]
    ok: bool                            # False if a verification check FAILED
    positions: pd.Series | None = None
    overlay_notes: list[str] | None = None
    result: BacktestResult | None = None
    bench_result: BacktestResult | None = None
    bench_name: str | None = None
    metrics: Metrics | None = None
    bench_metrics: Metrics | None = None
    verdict: Verdict | None = None
    bench_verdict: Verdict | None = None
    comp: BenchmarkComparison | None = None
    tstats: TradeStats | None = None
    monthly_table: pd.DataFrame | None = None
    dd_table: pd.DataFrame | None = None
    quality: list[tuple[str, str]] | None = None
    split: SplitMetrics | None = None
    sharpe_conf: SharpeConfidence | None = None
    mc: MonteCarlo | None = None
    # Crypto-only analytics (None in equity mode).
    market: str = "equity"
    exec_notes: list[str] | None = None
    cost_drag: CostDrag | None = None
    regimes: list | None = None
    walk_fwd: WalkForward | None = None
    timing: TimingSensitivity | None = None


def run_full(
    df: pd.DataFrame,
    spec: StrategySpec,
    config: BacktestConfig,
    *,
    benchmark_name: str,
    risk_free_rate: float,
    overlay_cfg: OverlayConfig | None = None,
    train_frac: float = 0.70,
    benchmarks: dict | None = None,
    exec_cfg: ExecutionConfig | None = None,
    market: str = "equity",
) -> RunResult:
    """Compile, verify and fully analyse `spec` on `df`. Raises StrategyError
    only if the code won't compile; verification *failures* come back as
    `ok=False` so the caller can show the checklist.

    `market="crypto"` additionally computes the cost/TDS drag, regime split,
    walk-forward folds and timing-sensitivity diagnostics. `benchmarks` selects
    the benchmark registry (equity vs crypto); `exec_cfg` applies execution
    constraints (min order notional). Both default to the equity behaviour, so
    an equity run is byte-for-byte unchanged."""
    overlay_cfg = overlay_cfg or OverlayConfig()
    exec_cfg = exec_cfg or ExecutionConfig()
    benchmarks = benchmarks or BENCHMARKS
    fn = compile_strategy(spec.code)  # raises StrategyError on bad code
    positions, checks = verify_strategy(spec, fn, df)
    if any(c.status == "fail" for c in checks):
        return RunResult(spec=spec, strat_checks=checks, ok=False)

    ppy = _infer_periods_per_year(df.index)
    positions, overlay_notes = apply_overlays(positions, df, overlay_cfg, ppy)
    positions, exec_notes = apply_execution(positions, df, exec_cfg)

    result = run_backtest(df, positions, config)
    bench_result = run_backtest(df, benchmarks[benchmark_name](df), config)

    metrics = compute_metrics(result, risk_free_rate=risk_free_rate)
    bench_metrics = compute_metrics(bench_result, risk_free_rate=risk_free_rate)
    verdict = evaluate(metrics)
    bench_verdict = evaluate(bench_metrics)

    comp = benchmark_comparison(result, bench_result, benchmark_name, risk_free_rate)
    tstats = trade_stats(result)
    quality = quality_report(metrics, tstats, comp)

    # Crypto-only diagnostics: cost/TDS drag, regime split, walk-forward and
    # timing robustness. Computed only in crypto mode so equity is untouched.
    cd = rg = wf = ts = None
    if market == "crypto":
        cd = cost_drag(result, config.cost_model)
        rg = regime_split(result, df)
        wf = walk_forward(result, risk_free_rate)
        ts = timing_sensitivity(df, positions, config, risk_free_rate)

    return RunResult(
        spec=spec,
        strat_checks=checks,
        ok=True,
        positions=positions,
        overlay_notes=overlay_notes,
        result=result,
        bench_result=bench_result,
        bench_name=benchmark_name,
        metrics=metrics,
        bench_metrics=bench_metrics,
        verdict=verdict,
        bench_verdict=bench_verdict,
        comp=comp,
        tstats=tstats,
        monthly_table=monthly_returns_table(result.net_returns),
        dd_table=drawdown_table(result.equity),
        quality=quality,
        split=train_test_split(result, risk_free_rate, train_frac),
        sharpe_conf=sharpe_confidence(result, risk_free_rate),
        mc=monte_carlo(result, risk_free_rate),
        market=market,
        exec_notes=exec_notes,
        cost_drag=cd,
        regimes=rg,
        walk_fwd=wf,
        timing=ts,
    )
