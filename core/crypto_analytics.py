"""Crypto-specific analytics layered on top of the shared engine/metrics.

Three things matter far more in crypto than in equities, and each has a module
section here:

1. Cost / TDS drag  — the 1% TDS-on-every-sell plus ~0.5% fees make turnover
   brutally expensive. This decomposes exactly how much of the gross edge the
   exchange and the taxman ate, reconciling to the engine's `total_costs` to the
   rupee.
2. Regime split     — crypto edges are usually concentrated in bull trends and
   bleed in bear/chop. This shows where the strategy actually made its money.
3. Walk-forward & timing robustness — crypto overfits badly. Walk-forward folds
   test consistency across time; timing sensitivity tests fragility to a 1-bar
   shift in execution.

All functions are pure and reuse the existing engine/metrics so every number is
consistent with the headline backtest.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .engine import BacktestConfig, BacktestResult, run_backtest
from .indicators import sma
from .metrics import compute_metrics


# --- 1. Cost / TDS drag -----------------------------------------------------
@dataclass
class CostDrag:
    fees_inr: float            # exchange fee + GST, in currency
    slippage_inr: float        # modelled slippage, in currency
    tds_inr: float             # 1% TDS on sells, in currency
    total_inr: float           # == result.total_costs (reconciliation target)
    gross_pnl_inr: float       # PnL before costs
    net_pnl_inr: float         # PnL after costs
    cost_pct_of_capital: float # total costs / initial capital
    cost_pct_of_gross: float   # share of gross profit eaten by costs (if >0)
    tds_share_of_total: float  # TDS / total costs
    round_trip_pct: float      # modelled cost of one full entry+exit
    cost_per_trade_inr: float  # total costs / number of round-trip trades
    notes: list[str] = field(default_factory=list)


def cost_drag(result: BacktestResult, cost_model) -> CostDrag:
    """Decompose realised trading costs into fees, slippage and TDS (INR).

    Reconciles to `result.total_costs` exactly: fees+slippage+tds == total.
    Requires a crypto-style cost model exposing fee_bps/gst_bps/slippage_bps/
    tds_rate; falls back to a single 'fees' bucket for symmetric models.
    """
    cap = result.config.initial_capital
    equity_prev = result.equity.shift(1).fillna(cap)
    buy_t = result.buy_turnover if result.buy_turnover is not None else \
        result.positions.diff().clip(lower=0.0).fillna(0.0)
    sell_t = result.sell_turnover if result.sell_turnover is not None else \
        (-result.positions.diff()).clip(lower=0.0).fillna(0.0)
    turnover = buy_t + sell_t

    notes: list[str] = []
    if hasattr(cost_model, "tds_rate") and hasattr(cost_model, "fee_bps"):
        fee_component_rate = (cost_model.fee_bps() + cost_model.gst_bps()) / 1e4
        slippage_rate = cost_model.slippage_bps / 1e4
        tds_rate = cost_model.tds_rate()
        round_trip = cost_model.round_trip_pct()
    else:  # symmetric model: everything sits in the 'fees' bucket
        fee_component_rate = cost_model.cost_rate()
        slippage_rate = 0.0
        tds_rate = 0.0
        round_trip = cost_model.round_trip_pct()
        notes.append("Symmetric cost model — no separate TDS/slippage split.")

    fees_inr = float((turnover * fee_component_rate * equity_prev).sum())
    slippage_inr = float((turnover * slippage_rate * equity_prev).sum())
    tds_inr = float((sell_t * tds_rate * equity_prev).sum())
    total_inr = fees_inr + slippage_inr + tds_inr

    gross_equity = cap * (1.0 + result.gross_returns).cumprod()
    gross_pnl = float(gross_equity.iloc[-1] - cap)
    net_pnl = float(result.equity.iloc[-1] - cap)

    n_trades = int(len(result.trades))
    return CostDrag(
        fees_inr=fees_inr,
        slippage_inr=slippage_inr,
        tds_inr=tds_inr,
        total_inr=total_inr,
        gross_pnl_inr=gross_pnl,
        net_pnl_inr=net_pnl,
        cost_pct_of_capital=total_inr / cap if cap > 0 else 0.0,
        cost_pct_of_gross=(total_inr / gross_pnl) if gross_pnl > 0 else float("nan"),
        tds_share_of_total=(tds_inr / total_inr) if total_inr > 0 else 0.0,
        round_trip_pct=round_trip,
        cost_per_trade_inr=(total_inr / n_trades) if n_trades else 0.0,
        notes=notes,
    )


# --- 2. Regime split --------------------------------------------------------
@dataclass
class RegimeStats:
    regime: str                # bull | bear | chop
    pct_of_period: float       # share of bars in this regime
    strategy_return: float     # compounded net return over those bars
    market_return: float       # compounded buy&hold return over those bars
    exposure: float            # share of regime bars the strategy was in market


def regime_split(
    result: BacktestResult, df: pd.DataFrame, lookback: int = 200
) -> list[RegimeStats]:
    """Classify each bar as bull / bear / chop (200-bar SMA + its slope) and
    report how the strategy did in each. Crypto edges that live only in bull
    regimes are fragile — this makes that explicit."""
    n = len(df)
    lb = min(lookback, max(20, n // 4))
    close = df["close"]
    ma = sma(close, lb)
    ma_slope = ma.diff()

    regime = pd.Series("chop", index=df.index, dtype="object")
    regime[(close > ma) & (ma_slope > 0)] = "bull"
    regime[(close < ma) & (ma_slope < 0)] = "bear"
    regime[ma.isna()] = "warmup"

    net = result.net_returns
    mkt = df["close"].pct_change().fillna(0.0)
    in_mkt = (result.positions != 0)

    out: list[RegimeStats] = []
    for name in ("bull", "bear", "chop"):
        mask = (regime == name).reindex(net.index).fillna(False)
        bars = int(mask.sum())
        if bars == 0:
            out.append(RegimeStats(name, 0.0, 0.0, 0.0, 0.0))
            continue
        s_ret = float((1.0 + net[mask]).prod() - 1.0)
        m_ret = float((1.0 + mkt[mask]).prod() - 1.0)
        out.append(
            RegimeStats(
                regime=name,
                pct_of_period=bars / n,
                strategy_return=s_ret,
                market_return=m_ret,
                exposure=float(in_mkt[mask].mean()),
            )
        )
    return out


# --- 3. Walk-forward folds --------------------------------------------------
@dataclass
class Fold:
    index: int
    start: pd.Timestamp
    end: pd.Timestamp
    cagr: float
    sharpe: float
    max_drawdown: float
    num_trades: int


@dataclass
class WalkForward:
    n_folds: int
    folds: list[Fold]
    pct_folds_profitable: float
    pct_folds_positive_sharpe: float
    worst_fold_sharpe: float
    consistent: bool           # majority of folds profitable AND positive Sharpe


def _fold_result(result: BacktestResult, lo: int, hi: int) -> BacktestResult:
    """Self-consistent sub-result over bars [lo, hi) (recompounded from net)."""
    cap = result.config.initial_capital
    net = result.net_returns.iloc[lo:hi]
    gross = result.gross_returns.iloc[lo:hi]
    bench_net = result.benchmark_equity.pct_change().iloc[lo:hi].fillna(0.0)
    equity = cap * (1.0 + net).cumprod()
    bench_equity = cap * (1.0 + bench_net).cumprod()
    drawdown = equity / equity.cummax() - 1.0
    positions = result.positions.iloc[lo:hi]
    idx = result.equity.index
    trades = result.trades
    if len(trades):
        mask = (trades["entry_time"] >= idx[lo]) & (trades["entry_time"] <= idx[hi - 1])
        trades = trades[mask].reset_index(drop=True)
    from .engine import _infer_periods_per_year
    return BacktestResult(
        equity=equity, benchmark_equity=bench_equity, net_returns=net,
        gross_returns=gross, drawdown=drawdown, positions=positions,
        trades=trades, periods_per_year=_infer_periods_per_year(equity.index),
        total_costs=0.0, config=result.config,
    )


def walk_forward(
    result: BacktestResult, risk_free_rate: float, n_folds: int = 5
) -> WalkForward:
    """Split the realised path into `n_folds` contiguous, equal time-folds and
    measure each independently. A genuine edge shows up across most folds; a
    curve-fit one is carried by one lucky stretch."""
    n = len(result.equity)
    n_folds = max(2, min(n_folds, n // 20)) if n >= 40 else 2
    edges = np.linspace(0, n, n_folds + 1).round().astype(int)
    idx = result.equity.index

    folds: list[Fold] = []
    profitable = pos_sharpe = 0
    worst = float("inf")
    for i in range(n_folds):
        lo, hi = int(edges[i]), int(edges[i + 1])
        if hi - lo < 2:
            continue
        m = compute_metrics(_fold_result(result, lo, hi), risk_free_rate)
        folds.append(
            Fold(
                index=i + 1, start=idx[lo], end=idx[hi - 1],
                cagr=m.cagr, sharpe=m.sharpe, max_drawdown=m.max_drawdown,
                num_trades=m.num_trades,
            )
        )
        if m.total_return > 0:
            profitable += 1
        if m.sharpe > 0:
            pos_sharpe += 1
        worst = min(worst, m.sharpe)

    k = len(folds) or 1
    pct_profit = profitable / k
    pct_sharpe = pos_sharpe / k
    return WalkForward(
        n_folds=len(folds),
        folds=folds,
        pct_folds_profitable=pct_profit,
        pct_folds_positive_sharpe=pct_sharpe,
        worst_fold_sharpe=(worst if worst != float("inf") else 0.0),
        consistent=(pct_profit >= 0.6 and pct_sharpe >= 0.6),
    )


# --- 4. Timing sensitivity --------------------------------------------------
@dataclass
class TimingSensitivity:
    base_lag: int
    rows: list[dict]           # [{lag, sharpe, cagr, max_drawdown}, ...]
    sharpe_spread: float       # max - min Sharpe across lags
    robust: bool               # spread small enough to trust


def timing_sensitivity(
    df: pd.DataFrame,
    positions: pd.Series,
    config: BacktestConfig,
    risk_free_rate: float,
    lags: tuple[int, ...] = (1, 2, 3),
) -> TimingSensitivity:
    """Re-run the backtest at several execution lags. A strategy whose Sharpe
    survives a 1-2 bar delay is robust; one that collapses was relying on
    getting filled at an unrealistically precise moment (fragile / overfit)."""
    rows: list[dict] = []
    sharpes: list[float] = []
    for lag in lags:
        cfg = BacktestConfig(
            initial_capital=config.initial_capital,
            execution_lag=int(lag),
            cost_model=config.cost_model,
        )
        res = run_backtest(df, positions, cfg)
        m = compute_metrics(res, risk_free_rate)
        rows.append(
            {"lag": int(lag), "sharpe": m.sharpe, "cagr": m.cagr,
             "max_drawdown": m.max_drawdown}
        )
        sharpes.append(m.sharpe)
    spread = (max(sharpes) - min(sharpes)) if sharpes else 0.0
    base = max(abs(s) for s in sharpes) if sharpes else 0.0
    robust = spread <= 0.5 or (base > 0 and spread / base <= 0.5)
    return TimingSensitivity(
        base_lag=int(config.execution_lag),
        rows=rows,
        sharpe_spread=spread,
        robust=robust,
    )
