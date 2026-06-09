"""Streamlit UI: prompt + data (upload or ticker) -> AI strategy -> backtest
-> verdict + post-backtest analysis."""
from __future__ import annotations

import datetime as dt
import os

import plotly.graph_objects as go
import streamlit as st

from core import history
from core.analysis import (
    format_llm_report,
    return_distribution,
    rolling_sharpe,
)
from core.benchmark import BENCHMARKS, CRYPTO_BENCHMARKS
from core.constants import (
    CRYPTO_EXAMPLE_STRATEGIES,
    CRYPTO_INITIAL_CAPITAL,
    CRYPTO_INITIAL_CAPITAL_USDT,
    CRYPTO_MIN_NOTIONAL_INR,
    CRYPTO_MIN_NOTIONAL_USDT,
    CRYPTO_RISK_FREE_RATE,
    CRYPTO_VENUE_BINANCE,
    CRYPTO_VENUES,
    DEFAULT_BENCHMARK,
    DEFAULT_CRYPTO_BENCHMARK,
    DEFAULT_CRYPTO_VENUE,
    DEFAULTS,
    EXAMPLE_STRATEGIES,
    CostModel,
    CryptoCostModel,
)
from core.crypto_data import (
    BINANCE_PAIRS,
    COINDCX_PAIRS,
    fetch_binance_ohlcv,
    fetch_crypto_ohlcv,
)
from core.data import fetch_ohlcv, load_ohlcv
from core.engine import BacktestConfig
from core.evaluator import attach_llm_assessment
from core.execution import ExecutionConfig
from core.improve import improve_prompt_text, improve_strategy
from core.llm import DEFAULT_PROVIDER, PROVIDER_ENV_KEYS, PROVIDER_MODELS
from core.overlays import OverlayConfig
from core.pipeline import run_full
from core.strategy_generator import (
    USER_LLM_PROMPT,
    StrategyError,
    StrategySpec,
    generate_strategy,
)
from core.verification import Check, summarize, verify_data

st.set_page_config(
    page_title="AI Strategy Backtester", page_icon="📈", layout="wide"
)

st.markdown(
    """
    <style>
      /* Dark theme aligned with .streamlit/config.toml
         (bg #1d293d, panel #0f172b, border #314158, primary #615fff). */
      .block-container {padding-top: 2.2rem; max-width: 1320px;}
      h1, h2, h3 {letter-spacing: -0.02em;}
      [data-testid="stMetric"] {
        background: #0f172b; border: 1px solid #314158;
        padding: 14px 16px; border-radius: 14px;
      }
      [data-testid="stMetricLabel"] p {color:#94a3b8; font-size:.78rem;}
      .verdict-badge {
        display:inline-block; padding:6px 16px; border-radius:999px;
        font-weight:600; font-size:.95rem;
      }
      .pill {background:#0f172b; color:#cbd5e1; border:1px solid #314158;
             border-radius:999px; padding:3px 10px; font-size:.78rem;
             margin-right:6px;}
      .qa {padding:8px 12px; border-radius:10px; margin-bottom:6px;
           font-size:.9rem; border:1px solid transparent;}
      .qa-good {background:rgba(34,197,94,.14); color:#4ade80;
                border-color:rgba(34,197,94,.35);}
      .qa-warn {background:rgba(234,179,8,.14); color:#fbbf24;
                border-color:rgba(234,179,8,.35);}
      .qa-bad  {background:rgba(239,68,68,.14); color:#f87171;
                border-color:rgba(239,68,68,.35);}
      footer {visibility:hidden;}
    </style>
    """,
    unsafe_allow_html=True,
)


# Plain-English, semi-technical explanations shown as ⓘ tooltips next to terms.
GLOSSARY: dict[str, str] = {
    "CAGR": "Compound Annual Growth Rate — the steady yearly % the strategy "
    "would have grown at. 15% means it effectively grew 15%/yr.",
    "Total return": "Total % gain/loss over the whole period (not annualised).",
    "Sharpe": "Return earned per unit of total risk, above the risk-free rate. "
    ">1 is good, >2 strong, <0.5 weak. Higher = smoother gains.",
    "Sortino": "Like Sharpe but only penalises *downside* volatility — upside "
    "swings don't count as 'risk'. >2 is strong.",
    "Max drawdown": "Worst peak-to-trough drop in equity. -30% means at some "
    "point you'd have been down 30% from your high — could you hold through it?",
    "Calmar": "CAGR divided by max drawdown. Return per unit of worst-case "
    "pain. >1 decent, >3 excellent.",
    "Volatility": "Annualised standard deviation of returns — how bumpy the "
    "ride is. Lower is calmer.",
    "Profit factor": "Gross profit ÷ gross loss across trades. >1 makes money; "
    "1.5+ is healthy; ∞ means no losing trades (suspicious — likely overfit).",
    "Win rate": "% of trades that were profitable. Note: a low win rate can "
    "still be very profitable if winners are much bigger than losers.",
    "Trades": "Number of completed round-trip trades. <30 means the stats are "
    "a small, noisy sample — treat with caution.",
    "Exposure": "% of bars the strategy was actually in the market (vs flat in "
    "cash). Very low exposure = a fragile, rarely-triggered edge.",
    "Total costs paid": "Cumulative commissions, taxes and slippage paid, in "
    "currency. High turnover strategies bleed here.",
    "vs benchmark": "Strategy CAGR minus the benchmark's CAGR. Positive = it "
    "added value over simply holding the benchmark.",
    "Alpha": "Annualised return the strategy adds *beyond* what its market "
    "exposure (beta) explains. Positive alpha = genuine skill, not just risk.",
    "Beta": "Sensitivity to the benchmark. 1.0 moves with it, 0.5 half as "
    "much, 0 uncorrelated, <0 moves opposite.",
    "Information ratio": "Consistency of out-performance: excess return ÷ how "
    "much it deviates from the benchmark. >0.5 good, >1 excellent.",
    "Correlation": "How tightly strategy returns track the benchmark "
    "(-1 to +1). Lower = better diversification.",
    "Tracking error": "Annualised volatility of the strategy's return "
    "*difference* vs the benchmark.",
    "Up capture": "Of the benchmark's gains in up periods, what % the strategy "
    "captured. >100% = beats it when markets rise.",
    "Down capture": "Of the benchmark's losses in down periods, what % the "
    "strategy took. <100% = loses less when markets fall (good).",
    "Periods outperformed": "Share of bars where the strategy beat the "
    "benchmark. ~50% is coin-flip; higher is persistent edge.",
    "Expectancy / trade": "Average % outcome per trade (the long-run edge per "
    "bet). Must be positive after costs to be worth trading.",
    "Payoff ratio": "Average winning trade ÷ average losing trade (absolute). "
    ">1 means winners are bigger than losers.",
    "t-stat (edge)": "Statistical significance of the average trade being "
    "non-zero. |t| ≥ 2 ≈ 95% confidence it's real, not luck.",
    "Kelly fraction": "Theoretically optimal capital to risk per trade given "
    "the edge. A rough sizing guide — most use a fraction of it.",
    "Max win streak": "Longest run of consecutive winning trades.",
    "Max loss streak": "Longest run of consecutive losing trades — the "
    "psychological worst case you'd have had to sit through.",
    "Avg bars held": "Average holding period of a trade, in bars.",
    "Score": "Deterministic 0–10 quality score = a weighted blend of Sharpe, "
    "CAGR, drawdown, Calmar, profit factor, excess return and win rate, then "
    "multiplied by a confidence factor for low trade counts.",
    "Confidence": "0–1 multiplier that shrinks the score when there are too "
    "few trades for the statistics to be trustworthy.",
}


def _help(term: str) -> str | None:
    return GLOSSARY.get(term)


def _render_checks(checks) -> None:
    icon = {"pass": "✓", "warn": "!", "bad": "✕", "fail": "✕"}
    cls = {"pass": "good", "warn": "warn", "fail": "bad"}
    for c in checks:
        st.markdown(
            f'<div class="qa qa-{cls[c.status]}">'
            f'<b>{icon[c.status]} {c.name}</b> — {c.detail}</div>',
            unsafe_allow_html=True,
        )


def _badge(rec: str) -> str:
    palette = {
        "Implement": ("#067647", "#ecfdf3"),
        "Implement with caution": ("#b54708", "#fffaeb"),
        "Needs work": ("#b42318", "#fef3f2"),
        "Do not implement": ("#912018", "#fee4e2"),
    }
    fg, bg = palette.get(rec, ("#344054", "#f2f4f7"))
    return (
        f'<span class="verdict-badge" style="color:{fg};background:{bg};">'
        f"{rec}</span>"
    )


_GRID = "#314158"
_AXISLINE = "#475569"


def _dark(fig: go.Figure, **extra) -> go.Figure:
    """Apply the dark theme (transparent bg so the panel shows through,
    light font, subtle slate gridlines) to a Plotly figure."""
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e2e8f0", family="Space Grotesk, sans-serif"),
        **extra,
    )
    fig.update_xaxes(gridcolor=_GRID, zerolinecolor=_GRID, linecolor=_AXISLINE)
    fig.update_yaxes(gridcolor=_GRID, zerolinecolor=_GRID, linecolor=_AXISLINE)
    return fig


def _gauge(score: float) -> go.Figure:
    color = (
        "#067647" if score >= 7.5
        else "#dc6803" if score >= 6.0
        else "#b42318" if score >= 4.0
        else "#912018"
    )
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={"suffix": " / 10", "font": {"size": 34,
                    "color": "#e2e8f0"}},
            gauge={
                "axis": {"range": [0, 10], "tickwidth": 1,
                         "tickcolor": "#94a3b8"},
                "bar": {"color": color, "thickness": 0.28},
                "bgcolor": "rgba(0,0,0,0)",
                "bordercolor": _GRID,
                "steps": [
                    {"range": [0, 4], "color": "rgba(239,68,68,.20)"},
                    {"range": [4, 6], "color": "rgba(234,179,8,.20)"},
                    {"range": [6, 7.5], "color": "rgba(234,179,8,.20)"},
                    {"range": [7.5, 10], "color": "rgba(34,197,94,.22)"},
                ],
            },
        )
    )
    return _dark(fig, height=240, margin=dict(l=20, r=20, t=10, b=10))


def _equity_chart(result, bench_result, bench_name: str) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=result.equity.index, y=result.equity.values,
            name="Strategy", line=dict(color="#615fff", width=2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=bench_result.equity.index, y=bench_result.equity.values,
            name=bench_name, line=dict(color="#98a2b3", width=1.5, dash="dot"),
        )
    )
    return _dark(
        fig,
        height=380, margin=dict(l=10, r=10, t=30, b=10),
        legend=dict(orientation="h", y=1.12, x=0),
        yaxis_title="Equity", hovermode="x unified",
    )


def _drawdown_chart(result) -> go.Figure:
    fig = go.Figure(
        go.Scatter(
            x=result.drawdown.index, y=result.drawdown.values * 100,
            fill="tozeroy", line=dict(color="#f04438", width=1),
            name="Drawdown",
        )
    )
    return _dark(
        fig,
        height=240, margin=dict(l=10, r=10, t=30, b=10),
        yaxis_title="Drawdown %", hovermode="x unified",
    )


def _rolling_sharpe_chart(series) -> go.Figure:
    fig = go.Figure(
        go.Scatter(
            x=series.index, y=series.values,
            line=dict(color="#7a5af8", width=1.5), name="Rolling Sharpe",
        )
    )
    fig.add_hline(y=1.0, line_dash="dot", line_color="#64748b")
    fig.add_hline(y=0.0, line_color="#475569")
    return _dark(
        fig,
        height=240, margin=dict(l=10, r=10, t=30, b=10),
        yaxis_title="Rolling Sharpe", hovermode="x unified",
    )


def _returns_hist(net_returns) -> go.Figure:
    nz = net_returns[net_returns != 0.0] * 100.0
    fig = go.Figure(go.Histogram(x=nz.values, nbinsx=60, marker_color="#615fff"))
    return _dark(
        fig,
        height=240, margin=dict(l=10, r=10, t=30, b=10),
        xaxis_title="Per-bar return %", yaxis_title="Count",
    )


def _monthly_heatmap(table) -> go.Figure:
    months = [c for c in table.columns if c != "Year"]
    z = table[months].values
    fig = go.Figure(
        go.Heatmap(
            z=z, x=months, y=[str(i) for i in table.index],
            colorscale="RdYlGn", zmid=0,
            text=z, texttemplate="%{text:.1f}", textfont={"size": 9},
            colorbar=dict(title="%"),
        )
    )
    return _dark(
        fig,
        height=max(220, 26 * len(table) + 90),
        margin=dict(l=10, r=10, t=30, b=10),
        yaxis_autorange="reversed",
    )


def _store_run(rr, *, df, cfg, overlay_cfg, source_desc, fetched_at,
               data_checks, settings, risk_free, benchmark_name,
               exec_cfg=None, market="equity", benchmarks=None):
    """Build the LLM report, append to history, and persist the run. Shared by
    the initial backtest and the improvement loop."""
    report = format_llm_report(
        spec=rr.spec, config=cfg, source_desc=source_desc, df=df,
        metrics=rr.metrics, bench_metrics=rr.bench_metrics,
        benchmark_name=rr.bench_name, verdict=rr.verdict, comp=rr.comp,
        tstats=rr.tstats, dd_table=rr.dd_table, monthly_table=rr.monthly_table,
        quality=rr.quality, split=rr.split, sharpe_conf=rr.sharpe_conf,
        mc=rr.mc, overlay_notes=rr.overlay_notes,
    )
    record = history.make_record(rr, source_desc=source_desc, settings=settings)
    st.session_state["history"] = st.session_state.get("history", []) + [record]
    st.session_state["result"] = {
        "rr": rr, "df": df, "cfg": cfg, "overlay_cfg": overlay_cfg,
        "exec_cfg": exec_cfg, "market": market,
        "benchmarks": benchmarks,
        "data_checks": data_checks, "source_desc": source_desc,
        "fetched_at": fetched_at, "analyzed_at": dt.datetime.now(),
        "n_bars": len(df), "date_span": (df.index[0].date(), df.index[-1].date()),
        "llm_report": report, "rf_used": risk_free, "settings": settings,
    }


st.title("📈 AI Strategy Backtester")
st.caption(
    "Describe a trading idea, give it data (upload a CSV or fetch by ticker). "
    "Claude or Gemini writes the strategy, it's backtested with realistic "
    "costs, scored out of 10, benchmarked, and analysed."
)

# --- Sidebar ----------------------------------------------------------------
with st.sidebar:
    st.header("Settings")
    market = st.radio(
        "Market",
        ["Equity (NSE / US)", "Crypto"],
        help="Equity uses Yahoo Finance data and the Indian-equity cost model. "
        "Crypto adds a TDS-aware cost model, 24x7/UTC handling and intraday "
        "timeframes, with a choice of venue (CoinDCX INR or Binance USDT).",
    )
    is_crypto = market.startswith("Crypto")
    venue = DEFAULT_CRYPTO_VENUE
    if is_crypto:
        venue = st.radio(
            "Crypto venue", CRYPTO_VENUES,
            help="CoinDCX (INR): Indian exchange — 0.5% fee + 18% GST + 1% TDS "
            "withheld on every sell; the tax/compliance route. Binance (USDT): "
            "global exchange — 0.1% fee (0.075% with BNB), no GST, far deeper "
            "history; the 1% TDS is still legally owed but not withheld.",
            horizontal=True,
        )
    is_binance = is_crypto and venue == CRYPTO_VENUE_BINANCE
    quote_ccy = "USDT" if is_binance else "INR"
    ccy = "$" if is_binance else "₹"
    provider = st.selectbox(
        "Provider",
        list(PROVIDER_MODELS.keys()),
        index=list(PROVIDER_MODELS.keys()).index(DEFAULT_PROVIDER),
        help="Which LLM writes and reviews the strategy.",
    )
    model = st.selectbox(
        "Model",
        PROVIDER_MODELS[provider],
        index=0,
        help="First option is the strongest; the second is faster/cheaper.",
    )
    _env_default = next(
        (os.environ.get(k, "") for k in PROVIDER_ENV_KEYS[provider]
         if os.environ.get(k)),
        "",
    )
    api_key = st.text_input(
        f"{provider} API key",
        value=_env_default,
        type="password",
        help="Used only for this session. Defaults to the provider's env var "
        "(ANTHROPIC_API_KEY, or GEMINI_API_KEY / GOOGLE_API_KEY).",
    )
    st.divider()
    if is_binance:
        _cap_default, _cap_min, _cap_step = CRYPTO_INITIAL_CAPITAL_USDT, 50.0, 50.0
    elif is_crypto:
        _cap_default, _cap_min, _cap_step = CRYPTO_INITIAL_CAPITAL, 1000.0, 1000.0
    else:
        _cap_default, _cap_min, _cap_step = DEFAULTS.initial_capital, 1000.0, 1000.0
    capital = st.number_input(
        "Initial capital" + (f" ({ccy})" if is_crypto else ""),
        min_value=_cap_min, value=float(_cap_default), step=_cap_step,
        help="Crypto: start small and scale on proven performance."
        if is_crypto else None,
    )
    lag = st.number_input(
        "Execution lag (bars)", min_value=0, max_value=5,
        value=int(DEFAULTS.execution_lag),
        help="Bars between signal and fill. 1 = no lookahead.",
    )
    _rf_default = (CRYPTO_RISK_FREE_RATE if is_crypto else DEFAULTS.risk_free_rate)
    risk_free = st.number_input(
        "Risk-free rate (annual %)", min_value=0.0, max_value=20.0,
        value=float(_rf_default * 100), step=0.25,
        help="Used for excess-return Sharpe/Sortino and CAPM alpha. Crypto is "
        "often judged vs 0; the INR cash rate is the honest opportunity cost."
        if is_crypto else "Used for excess-return Sharpe/Sortino and CAPM alpha.",
    ) / 100.0

    _bench_dict = CRYPTO_BENCHMARKS if is_crypto else BENCHMARKS
    _bench_default = DEFAULT_CRYPTO_BENCHMARK if is_crypto else DEFAULT_BENCHMARK
    benchmark_name = st.selectbox(
        "Benchmark", list(_bench_dict.keys()),
        index=list(_bench_dict.keys()).index(_bench_default),
        help="Your strategy is compared against this, run through the same "
        "engine and costs for a fair comparison."
        + (" HODL only pays one sell (at the end), so beating it after the 1% "
           "TDS is a genuinely hard bar." if is_crypto else ""),
    )

    st.divider()
    if is_crypto:
        st.subheader(f"Crypto charges · {venue}")
        if is_binance:
            st.caption(
                "Defaults ≈ Binance spot. 0.1% fee per side (0.075% with BNB), "
                "**no** Indian GST on the fee. The 1% TDS is not withheld by "
                "Binance but is still legally owed by an Indian resident — kept "
                "on by default; set it to 0 to model the exchange-only cost."
            )
            cd = CryptoCostModel.binance()
        else:
            st.caption(
                "Defaults ≈ CoinDCX. The 1% TDS is charged on **every sell** — "
                "this is the single biggest reason to trade rarely."
            )
            cd = CryptoCostModel.coindcx()
        _use_maker = st.toggle(
            "Assume maker fills (else taker)", value=cd.use_maker,
            help="Taker is the conservative default. Maker only if your orders "
            "rest on the book.",
        )
        _bnb = False
        if is_binance:
            _bnb = st.toggle(
                "Pay fees in BNB (25% discount)", value=False,
                help="Binance discounts spot trading fees 25% when paid in BNB "
                "(0.10% → 0.075% per side).",
            )
        cost_model = CryptoCostModel(
            taker_fee_bps=st.number_input(
                "Taker fee (bps)", 0.0, value=cd.taker_fee_bps, step=1.0,
                help="Binance standard ≈ 10 bps (0.1%)." if is_binance
                else "CoinDCX standard ≈ 50 bps (0.5%).",
            ),
            maker_fee_bps=st.number_input(
                "Maker fee (bps)", 0.0, value=cd.maker_fee_bps, step=1.0,
            ),
            use_maker=_use_maker,
            fee_discount_pct=25.0 if _bnb else 0.0,
            gst_pct=st.number_input(
                "GST % (on fee)", 0.0, value=cd.gst_pct, step=1.0,
                help="18% on CoinDCX; Binance does not levy Indian GST (0).",
            ),
            slippage_bps=st.number_input(
                "Slippage (bps/side)", 0.0, value=cd.slippage_bps, step=1.0,
                help="Tighter on Binance USDT books (deeper liquidity)."
                if is_binance else None,
            ),
            tds_pct=st.number_input(
                "TDS % (on every sell)", 0.0, value=cd.tds_pct, step=0.1,
                format="%.2f",
                help="Indian VDA TDS, 1% of every sell. On CoinDCX it is "
                "withheld automatically; on Binance it is not withheld but you "
                "remain liable — set 0 to model the exchange-only cost."
                if is_binance else "Indian VDA TDS. 1% withheld on the sale "
                "value of every exit. Charged on sells only.",
            ),
            venue="Binance" if is_binance else "CoinDCX",
            quote_ccy=quote_ccy,
        )
        _disc = (f" (after −{cost_model.fee_discount_pct:.0f}% BNB)"
                 if cost_model.fee_discount_pct else "")
        st.info(
            f"Fee/side **{cost_model.fee_bps():.2f} bps**{_disc} · per side "
            f"ex-TDS **{cost_model.per_side_bps():.1f} bps** · TDS on sell "
            f"**{cost_model.tds_bps():.0f} bps** → round trip ≈ "
            f"**{cost_model.round_trip_pct():.3f}%** of notional."
        )
        st.subheader("Execution realism")
        _min_def = (CRYPTO_MIN_NOTIONAL_USDT if is_binance
                    else CRYPTO_MIN_NOTIONAL_INR)
        min_notional = st.number_input(
            f"Min order notional ({ccy})", 0.0, value=float(_min_def),
            step=1.0 if is_binance else 50.0,
            help="Trades whose value is below this can't be placed live, so the "
            "backtest skips them too (matches the bot). Binance spot floor ≈ 10 "
            "USDT; CoinDCX ≈ ₹200.",
        )
        exec_cfg = ExecutionConfig(
            enabled=min_notional > 0, min_notional=min_notional,
            initial_capital=capital,
        )
    else:
        st.subheader("Charges (per side, bps)")
        st.caption("Defaults = realistic NSE delivery. Edit for your market/segment.")
        d = DEFAULTS.cost_model
        cost_model = CostModel(
            brokerage_bps=st.number_input("Brokerage", 0.0, value=d.brokerage_bps, step=0.5),
            stt_bps=st.number_input("STT / CTT", 0.0, value=d.stt_bps, step=0.5),
            exchange_txn_bps=st.number_input(
                "Exchange txn", 0.0, value=d.exchange_txn_bps, step=0.01, format="%.4f"
            ),
            sebi_bps=st.number_input(
                "SEBI", 0.0, value=d.sebi_bps, step=0.01, format="%.4f"
            ),
            stamp_duty_bps=st.number_input("Stamp duty", 0.0, value=d.stamp_duty_bps, step=0.1),
            gst_pct=st.number_input("GST %", 0.0, value=d.gst_pct, step=1.0),
            slippage_bps=st.number_input("Slippage", 0.0, value=d.slippage_bps, step=0.5),
        )
        exec_cfg = ExecutionConfig()  # disabled; equity path unchanged
        st.info(
            f"Effective **{cost_model.effective_bps_per_turnover():.2f} bps/side** "
            f"→ round trip ≈ **{cost_model.round_trip_pct():.3f}%** of notional."
        )

    st.divider()
    with st.expander("🛡️ Risk overlay (optional)"):
        st.caption(
            "Applied on top of any strategy's signal, without touching its "
            "code. Off by default."
        )
        vol_on = st.toggle("Volatility targeting", value=False)
        target_vol = st.number_input(
            "Target volatility (annual %)", 1.0, 60.0, 15.0, 1.0,
            disabled=not vol_on,
            help="Scale exposure so realised vol tracks this — trims size in "
            "turbulent regimes, adds it in calm ones.",
        ) / 100.0
        vol_lb = st.number_input(
            "Vol lookback (bars)", 5, 120, 20, disabled=not vol_on
        )
        dd_on = st.toggle("Max-drawdown circuit breaker", value=False)
        dd_limit = st.number_input(
            "Drawdown limit (%)", 5.0, 80.0, 20.0, 1.0, disabled=not dd_on,
            help="Force flat once the run's drawdown breaches this; re-enter "
            "after recovering halfway back.",
        ) / 100.0
        overlay_cfg = OverlayConfig(
            vol_target_enabled=vol_on, target_ann_vol=target_vol,
            vol_lookback=int(vol_lb),
            dd_breaker_enabled=dd_on, dd_limit=dd_limit,
        )

    with st.expander("🔬 Validation (advanced)"):
        train_frac = st.slider(
            "Train / test split", 0.50, 0.90, 0.70, 0.05,
            help="Fraction used as in-sample (train). The rest is held out as "
            "out-of-sample (test) — the honest read of whether the edge "
            "survives on unseen data.",
        )

# --- Data source ------------------------------------------------------------
st.markdown("#### 1 · Data")
data_args: dict = {}
if is_crypto:
    _venue_label = "Binance" if is_binance else "CoinDCX"
    src = st.radio(
        "Data source", [f"Fetch from {_venue_label}", "Upload CSV"],
        horizontal=True, label_visibility="collapsed",
    )
    if src == "Upload CSV":
        uploaded = st.file_uploader(
            "OHLCV dataset (CSV, UTC timestamps)", type=["csv"]
        )
        data_args = {"mode": "csv", "uploaded": uploaded}
    else:
        _pairs = list(BINANCE_PAIRS.keys()) if is_binance else ["BTC/INR", "ETH/INR"]
        c = st.columns([1.2, 1, 1, 1])
        pair = c[0].selectbox("Pair", _pairs, index=0)
        cinterval = c[1].selectbox(
            "Interval", ["1d", "4h", "1h", "2h", "6h", "8h", "1w"], index=0,
            help="Low frequency (1d / 4h) suits the 1% TDS — fewer, bigger moves.",
        )
        _days_back = 365 * (5 if is_binance else 3)
        cstart = c[2].date_input(
            "Start", value=dt.date.today() - dt.timedelta(days=_days_back),
            key="cstart",
        )
        cend = c[3].date_input("End", value=dt.date.today(), key="cend")
        st.caption(
            "Candles pulled from Binance (public klines) and cached locally "
            "(UTC, 24×7). Binance serves full listing history, so deep "
            "backtests work immediately; gaps are reported, never fabricated."
            if is_binance else
            "Candles pulled from CoinDCX and cached locally (UTC, 24×7). INR "
            "pairs may have limited early history; gaps are reported, never "
            "fabricated."
        )
        data_args = {
            "mode": "crypto", "pair": pair, "interval": cinterval,
            "start": cstart, "end": cend,
            "venue": "binance" if is_binance else "coindcx",
        }
else:
    src = st.radio(
        "Data source", ["Upload CSV", "Fetch by ticker"],
        horizontal=True, label_visibility="collapsed",
    )
    if src == "Upload CSV":
        uploaded = st.file_uploader("OHLCV dataset (CSV)", type=["csv"])
        data_args = {"mode": "csv", "uploaded": uploaded}
    else:
        c = st.columns([1.2, 1, 1, 1])
        ticker = c[0].text_input("Ticker", placeholder="RELIANCE.NS / AAPL / BTC-USD")
        start = c[1].date_input("Start", value=dt.date.today() - dt.timedelta(days=365 * 8))
        end = c[2].date_input("End", value=dt.date.today())
        interval = c[3].selectbox("Interval", ["1d", "1wk", "1h", "1mo"], index=0)
        st.caption(
            "NSE needs a `.NS` suffix (RELIANCE.NS), indices use `^` (^NSEI, ^GSPC), "
            "crypto is `BTC-USD`. Data via Yahoo Finance."
        )
        data_args = {
            "mode": "ticker", "ticker": ticker,
            "start": start, "end": end, "interval": interval,
        }

# --- Strategy idea ----------------------------------------------------------
st.markdown("#### 2 · Strategy")
strat_mode = st.radio(
    "Strategy source",
    ["Describe it (AI writes the code)", "Paste my own code"],
    horizontal=True, label_visibility="collapsed",
)

prompt = ""
pasted_code = ""
custom_name = "Custom strategy"
custom_direction = "long_only"

examples = CRYPTO_EXAMPLE_STRATEGIES if is_crypto else EXAMPLE_STRATEGIES

if strat_mode == "Describe it (AI writes the code)":
    labels = ["— write my own —"] + [e[0] for e in examples]
    choice = st.selectbox("Start from an example", labels)
    preset = ""
    if choice != labels[0]:
        ex = next(e for e in examples if e[0] == choice)
        preset = ex[1]
        st.caption(f"📂 Suggested data: {ex[2]}")
    prompt = st.text_area(
        "Describe the strategy",
        value=preset,
        height=120,
        placeholder="e.g. Go long when the 50-day SMA crosses above the "
        "200-day SMA and RSI(14) is below 70; exit on the reverse cross.",
    )
else:
    ex_labels = ["— blank / my own —"] + [e[0] for e in examples]
    ex_choice = st.selectbox(
        "Prefill with an example strategy's code",
        ex_labels,
        help="Pick one to auto-fill its working code below — edit it freely, "
        "then backtest. Choosing an example also sets the name & direction.",
    )
    seed_code, seed_name, dir_idx = "", "Custom strategy", 0
    if ex_choice != ex_labels[0]:
        ex = next(e for e in examples if e[0] == ex_choice)
        seed_code, seed_name = ex[3], ex[0]
        st.caption(f"📂 Suggested data: {ex[2]}")

    with st.expander(
        "📋 Prompt for your own LLM — copy this, fill in your idea, paste the "
        "code back below"
    ):
        st.caption(
            "Send this to ChatGPT / your local model. It returns code in the "
            "exact format the sandbox expects."
        )
        st.code(USER_LLM_PROMPT, language="text")
    cc = st.columns([2, 1])
    custom_name = cc[0].text_input("Strategy name", value=seed_name)
    custom_direction = cc[1].selectbox(
        "Direction", ["long_only", "long_short", "short_only"],
        index=dir_idx,
        help="Used by the direction-vs-code verification check.",
    )
    pasted_code = st.text_area(
        "Paste your generate_signals(df) code",
        value=seed_code,
        height=300,
        key=f"code_{ex_choice}",
        placeholder=(
            "def generate_signals(df):\n"
            "    fast = sma(df['close'], 50)\n"
            "    slow = sma(df['close'], 200)\n"
            "    pos = pd.Series(0.0, index=df.index)\n"
            "    pos[fast > slow] = 1.0\n"
            "    return pos.fillna(0.0)"
        ),
    )

_btn = (
    "Generate & Backtest"
    if strat_mode == "Describe it (AI writes the code)"
    else "Backtest my code"
)
run = st.button(_btn, type="primary", use_container_width=True)

if run:
    use_ai = strat_mode == "Describe it (AI writes the code)"
    if use_ai:
        if not prompt.strip():
            st.error("Describe the strategy idea.")
            st.stop()
        if not api_key.strip():
            st.error(f"Provide a {provider} API key in the sidebar.")
            st.stop()
    else:
        if not pasted_code.strip():
            st.error("Paste your generate_signals(df) code.")
            st.stop()

    crypto_data_notes: list[str] = []
    try:
        if data_args["mode"] == "csv":
            if data_args["uploaded"] is None:
                st.error("Upload a CSV dataset first.")
                st.stop()
            df = load_ohlcv(data_args["uploaded"])
            source_desc = f"Uploaded CSV · {data_args['uploaded'].name}"
        elif data_args["mode"] == "crypto":
            _v = data_args.get("venue", "coindcx")
            _fetch = fetch_binance_ohlcv if _v == "binance" else fetch_crypto_ohlcv
            _vlabel = "Binance" if _v == "binance" else "CoinDCX"
            with st.spinner(
                f"Fetching {data_args['pair']} {data_args['interval']} "
                f"from {_vlabel}…"
            ):
                fr = _fetch(
                    data_args["pair"], interval=data_args["interval"],
                    start=data_args["start"], end=data_args["end"],
                )
            df = fr.df
            source_desc = fr.source
            crypto_data_notes = fr.notes
        else:
            if not data_args["ticker"].strip():
                st.error("Enter a ticker symbol.")
                st.stop()
            with st.spinner(f"Fetching {data_args['ticker']}…"):
                df = fetch_ohlcv(
                    data_args["ticker"], data_args["start"],
                    data_args["end"], data_args["interval"],
                )
            source_desc = (
                f"Yahoo Finance · {data_args['ticker'].strip().upper()} · "
                f"{data_args['interval']} · requested "
                f"{data_args['start']} → {data_args['end']}"
            )
        fetched_at = dt.datetime.now()
    except ValueError as exc:
        st.error(f"Dataset problem: {exc}")
        st.stop()

    data_checks = verify_data(df, source_desc)
    for _note in crypto_data_notes:  # CoinDCX gap report -> visible WARN check
        data_checks.append(Check("Data gaps (UTC grid)", "warn", _note))
    if any(c.status == "fail" for c in data_checks):
        st.markdown("#### Data verification")
        _render_checks(data_checks)
        st.error("Data failed verification — fix the dataset and retry.")
        st.stop()

    cfg = BacktestConfig(
        initial_capital=capital,
        execution_lag=int(lag),
        cost_model=cost_model,
    )
    settings = {
        "market": "crypto" if is_crypto else "equity",
        "initial_capital": capital,
        "execution_lag": int(lag),
        "risk_free": risk_free,
        "benchmark": benchmark_name,
        "cost_bps_per_side": round(cost_model.effective_bps_per_turnover(), 2),
        "train_frac": train_frac,
        "min_notional": exec_cfg.min_notional if exec_cfg.active else None,
        "overlay": {
            "vol_target": overlay_cfg.target_ann_vol if overlay_cfg.vol_target_enabled else None,
            "dd_breaker": overlay_cfg.dd_limit if overlay_cfg.dd_breaker_enabled else None,
        },
    }
    if is_crypto:
        settings["venue"] = "binance" if is_binance else "coindcx"
        settings["quote_ccy"] = quote_ccy
        settings["ccy"] = ccy
    if is_crypto and data_args["mode"] == "crypto":
        settings["pair"] = data_args["pair"]
        _pair_map = BINANCE_PAIRS if is_binance else COINDCX_PAIRS
        settings["pair_code"] = _pair_map.get(data_args["pair"], data_args["pair"])
        settings["interval"] = data_args["interval"]
    elif is_crypto and is_binance:
        settings["pair"], settings["pair_code"], settings["interval"] = (
            "BTC/USDT", "BTCUSDT", "4h"
        )
    elif is_crypto:
        settings["pair"], settings["pair_code"], settings["interval"] = (
            "BTC/INR", "I-BTC_INR", "4h"
        )
    try:
        if use_ai:
            with st.spinner(f"{provider} is designing the strategy…"):
                spec = generate_strategy(
                    prompt, df, provider=provider, model=model, api_key=api_key
                )
        else:
            spec = StrategySpec(
                name=custom_name.strip() or "Custom strategy",
                description="User-supplied strategy code (own LLM).",
                rationale="Code pasted by the user; not generated here.",
                market_regime="unspecified",
                direction=custom_direction,
                indicators_used=[],
                code=pasted_code.strip(),
            )
        with st.spinner("Verifying, backtesting & stress-testing…"):
            rr = run_full(
                df, spec, cfg, benchmark_name=benchmark_name,
                risk_free_rate=risk_free, overlay_cfg=overlay_cfg,
                train_frac=train_frac, benchmarks=_bench_dict,
                exec_cfg=exec_cfg, market="crypto" if is_crypto else "equity",
            )
        if not rr.ok:
            st.markdown("#### Strategy code verification")
            _render_checks(rr.strat_checks)
            st.error(
                "The code failed verification — "
                + ("rephrase the idea or regenerate."
                   if use_ai else "fix your pasted code and retry.")
            )
            st.stop()
        if api_key.strip():
            with st.spinner("Writing the verdict…"):
                rr.verdict = attach_llm_assessment(
                    rr.verdict, spec, rr.metrics,
                    provider=provider, model=model, api_key=api_key,
                )
    except StrategyError as exc:
        st.error(f"Strategy generation/execution failed: {exc}")
        st.stop()

    _store_run(
        rr, df=df, cfg=cfg, overlay_cfg=overlay_cfg, source_desc=source_desc,
        fetched_at=fetched_at, data_checks=data_checks, settings=settings,
        risk_free=risk_free, benchmark_name=benchmark_name,
        exec_cfg=exec_cfg, market="crypto" if is_crypto else "equity",
        benchmarks=_bench_dict,
    )

if "result" in st.session_state:
    R = st.session_state["result"]
    rr = R["rr"]
    spec, result, bench_result = rr.spec, rr.result, rr.bench_result
    bench_name, metrics, verdict = rr.bench_name, rr.metrics, rr.verdict
    bench_metrics, bench_verdict = rr.bench_metrics, rr.bench_verdict
    comp, tstats = rr.comp, rr.tstats
    m_table, dd_table, quality = rr.monthly_table, rr.dd_table, rr.quality
    split, sharpe_conf, mc = rr.split, rr.sharpe_conf, rr.mc
    rf_used, data_checks, strat_checks = R["rf_used"], R["data_checks"], rr.strat_checks
    _ccy = R["settings"].get("ccy", "₹")  # ₹ for CoinDCX/INR, $ for Binance/USDT

    st.divider()
    _f = R["fetched_at"].strftime("%Y-%m-%d %H:%M:%S")
    _a = R["analyzed_at"].strftime("%Y-%m-%d %H:%M:%S")
    _d0, _d1 = R["date_span"]

    # --- Always-visible snapshot: decide at a glance -----------------------
    st.subheader(spec.name)
    st.write(spec.description)
    st.markdown(
        f'<span class="pill">{spec.direction}</span>'
        f'<span class="pill">regime: {spec.market_regime}</span>'
        + "".join(f'<span class="pill">{i}</span>' for i in spec.indicators_used),
        unsafe_allow_html=True,
    )

    st.markdown("##### 🎯 Quick read — the deciding numbers")
    st.markdown(_badge(verdict.recommendation), unsafe_allow_html=True)
    q = st.columns(5)
    q[0].metric(
        "Score", f"{verdict.score}/10",
        delta=f"{verdict.score - bench_verdict.score:+.1f} vs bench",
        help=_help("Score"),
    )
    q[1].metric(
        "CAGR", f"{metrics.cagr:.1%}",
        delta=f"{metrics.excess_cagr:+.1%} vs bench", help=_help("CAGR"),
    )
    q[2].metric(
        "Sharpe", f"{metrics.sharpe:.2f}",
        delta=f"{metrics.sharpe - bench_metrics.sharpe:+.2f} vs bench",
        help=_help("Sharpe"),
    )
    q[3].metric(
        "Max drawdown", f"{metrics.max_drawdown:.1%}",
        delta=f"{metrics.max_drawdown - bench_metrics.max_drawdown:+.1%} vs bench",
        help=_help("Max drawdown"),
    )
    q[4].metric(
        "Alpha (annual)", f"{comp.alpha_annual:+.1%}",
        delta=f"t-stat {tstats.t_stat:.1f}" if tstats else None,
        delta_color="off", help=_help("Alpha"),
    )
    st.caption(
        f"**Benchmark — {bench_name}** (same costs & period): "
        f"Score {bench_verdict.score}/10 · CAGR {bench_metrics.cagr:.1%} · "
        f"Sharpe {bench_metrics.sharpe:.2f} · "
        f"Max DD {bench_metrics.max_drawdown:.1%}."
    )

    # Robustness — is the edge real on unseen data / by luck?
    r = st.columns(3)
    _oos = split.oos_metrics.sharpe
    r[0].metric(
        "Out-of-sample Sharpe", f"{_oos:.2f}",
        delta=f"{_oos - split.is_metrics.sharpe:+.2f} vs in-sample",
        help="Sharpe on the held-out test window. If it collapses vs "
        "in-sample, the strategy is curve-fit.",
    )
    r[1].metric(
        "Sharpe confidence", f"{sharpe_conf.psr:.0%}",
        help="Probabilistic Sharpe Ratio: probability the true Sharpe is "
        "above 0, given sample size, skew and fat tails. >95% is strong.",
    )
    r[2].metric(
        "Monte-Carlo P(profit)", f"{mc.prob_profit:.0%}",
        delta=f"beats bench {mc.prob_beat_benchmark:.0%}", delta_color="off",
        help="Across bootstrapped resamples of the return path, how often the "
        "strategy ends profitable (and beats the benchmark).",
    )
    if rr.overlay_notes:
        st.caption("🛡️ Risk overlay active — " + " ".join(rr.overlay_notes))
    st.caption(
        f"→ *Recommendation: {verdict.recommendation}.* If it's not decent or "
        f"the edge vanishes out-of-sample, stop here; otherwise expand the "
        f"sections below."
    )

    st.divider()
    st.caption(
        "All details are collapsed — expand only what you need. Verification "
        "and analysis are optional reading."
    )

    # --- Everything else: sibling, collapsible accordions ------------------
    with st.expander("🟢 Run status — data fetched & analysis timestamps"):
        st.success(
            f"✅ **Data fetched successfully** — {R['source_desc']} · "
            f"{R['n_bars']:,} bars ({_d0} → {_d1}) · at **{_f}**\n\n"
            f"✅ **Analysis completed successfully** — at **{_a}**"
        )
        st.caption(
            "Every click of the button re-fetches data with the current "
            "sidebar/ticker settings, so these timestamps always reflect "
            "this run."
        )

    with st.expander("🔍 Verification — data & code checks (optional)"):
        vc1, vc2 = st.columns(2, gap="large")
        with vc1:
            st.markdown(f"**Data** · {summarize(data_checks)}")
            _render_checks(data_checks)
        with vc2:
            st.markdown(f"**Strategy code** · {summarize(strat_checks)}")
            _render_checks(strat_checks)

    with st.expander("📊 Performance — full metrics & charts"):
        st.caption("Hover the ⓘ on any metric for a plain-English explanation.")
        c = st.columns(4)
        c[0].metric("CAGR", f"{metrics.cagr:.1%}", help=_help("CAGR"))
        c[1].metric("Total return", f"{metrics.total_return:.1%}",
                    help=_help("Total return"))
        c[2].metric("Sharpe", f"{metrics.sharpe:.2f}", help=_help("Sharpe"))
        c[3].metric("Sortino", f"{metrics.sortino:.2f}", help=_help("Sortino"))
        c = st.columns(4)
        c[0].metric("Max drawdown", f"{metrics.max_drawdown:.1%}",
                    help=_help("Max drawdown"))
        c[1].metric("Calmar", f"{metrics.calmar:.2f}", help=_help("Calmar"))
        c[2].metric("Volatility", f"{metrics.volatility:.1%}",
                    help=_help("Volatility"))
        c[3].metric(f"vs {bench_name}", f"{metrics.excess_cagr:+.1%}",
                    help=_help("vs benchmark"))
        c = st.columns(4)
        pf = metrics.profit_factor
        c[0].metric("Win rate", f"{metrics.win_rate:.0%}",
                    help=_help("Win rate"))
        c[1].metric("Profit factor",
                    "∞" if pf == float("inf") else f"{pf:.2f}",
                    help=_help("Profit factor"))
        c[2].metric("Trades", f"{metrics.num_trades}", help=_help("Trades"))
        c[3].metric("Total costs paid", f"{result.total_costs:,.0f}",
                    help=_help("Total costs paid"))

        bpf = bench_metrics.profit_factor
        st.markdown(
            f'<div style="color:#98a2b3;font-size:.82rem;margin-top:6px;">'
            f'<b>Benchmark — {bench_name}</b> (same costs &amp; period): '
            f'CAGR {bench_metrics.cagr:.1%} · '
            f'Sharpe {bench_metrics.sharpe:.2f} · '
            f'Sortino {bench_metrics.sortino:.2f} · '
            f'Max DD {bench_metrics.max_drawdown:.1%} · '
            f'Calmar {bench_metrics.calmar:.2f} · '
            f'Vol {bench_metrics.volatility:.1%} · '
            f'Win {bench_metrics.win_rate:.0%} · '
            f'PF {"∞" if bpf == float("inf") else f"{bpf:.2f}"} · '
            f'Trades {bench_metrics.num_trades} · '
            f'Score <b>{bench_verdict.score}/10</b> '
            f'({bench_verdict.recommendation})</div>',
            unsafe_allow_html=True,
        )
        st.plotly_chart(
            _equity_chart(result, bench_result, bench_name),
            use_container_width=True,
        )
        st.plotly_chart(_drawdown_chart(result), use_container_width=True)

    with st.expander("⚖️ Verdict — score gauge, narrative & risk flags"):
        v1, v2 = st.columns([1, 1.6], gap="large")
        with v1:
            st.plotly_chart(_gauge(verdict.score), use_container_width=True)
            st.markdown(_badge(verdict.recommendation),
                        unsafe_allow_html=True)
            st.caption(
                f"Raw {verdict.raw_score}/10 × confidence "
                f"{verdict.confidence:.0%} (trade-count adjusted) = "
                f"{verdict.score}/10"
            )
        with v2:
            if verdict.llm_assessment:
                st.write(verdict.llm_assessment)
            if verdict.risk_flags:
                st.markdown("**Risk flags**")
                for flag in verdict.risk_flags:
                    st.markdown(f"- {flag}")

    with st.expander("🧪 Post-backtest analysis — is the edge real?"):
        st.markdown("**Is this strategy actually good?**")
        for status, msg in quality:
            st.markdown(
                f'<div class="qa qa-{status}">{msg}</div>',
                unsafe_allow_html=True,
            )

        st.markdown(f"**Versus {bench_name} (fair, same costs)**")
        bc = st.columns(4)
        bc[0].metric("Alpha (annual)", f"{comp.alpha_annual:+.1%}",
                     help=_help("Alpha"))
        bc[1].metric("Beta", f"{comp.beta:.2f}", help=_help("Beta"))
        bc[2].metric("Information ratio", f"{comp.information_ratio:.2f}",
                     help=_help("Information ratio"))
        bc[3].metric("Correlation", f"{comp.correlation:.2f}",
                     help=_help("Correlation"))
        bc = st.columns(4)
        bc[0].metric("Tracking error", f"{comp.tracking_error:.1%}",
                     help=_help("Tracking error"))
        bc[1].metric("Up capture", f"{comp.up_capture:.0%}",
                     help=_help("Up capture"))
        bc[2].metric("Down capture", f"{comp.down_capture:.0%}",
                     help=_help("Down capture"))
        bc[3].metric("Periods outperformed",
                     f"{comp.pct_periods_outperformed:.0%}",
                     help=_help("Periods outperformed"))

        if tstats is not None:
            st.markdown("**Trade statistics**")
            tc = st.columns(4)
            tc[0].metric("Expectancy / trade", f"{tstats.expectancy:.2%}",
                         help=_help("Expectancy / trade"))
            tc[1].metric(
                "Payoff ratio",
                "∞" if tstats.payoff_ratio == float("inf")
                else f"{tstats.payoff_ratio:.2f}",
                help=_help("Payoff ratio"),
            )
            tc[2].metric("t-stat (edge)", f"{tstats.t_stat:.2f}",
                         help=_help("t-stat (edge)"))
            tc[3].metric("Kelly fraction", f"{tstats.kelly_fraction:.0%}",
                         help=_help("Kelly fraction"))
            tc = st.columns(4)
            tc[0].metric("Max win streak", f"{tstats.max_win_streak}",
                         help=_help("Max win streak"))
            tc[1].metric("Max loss streak", f"{tstats.max_loss_streak}",
                         help=_help("Max loss streak"))
            tc[2].metric("Avg bars held", f"{tstats.avg_bars_held:.1f}",
                         help=_help("Avg bars held"))
            tc[3].metric(
                "Profit factor",
                "∞" if tstats.profit_factor == float("inf")
                else f"{tstats.profit_factor:.2f}",
                help=_help("Profit factor"),
            )

        g1, g2 = st.columns([1.4, 1], gap="large")
        with g1:
            st.markdown("**Monthly returns (%)**")
            st.plotly_chart(_monthly_heatmap(m_table),
                            use_container_width=True)
        with g2:
            st.markdown("**Rolling Sharpe**")
            st.plotly_chart(
                _rolling_sharpe_chart(
                    rolling_sharpe(result.net_returns,
                                   result.periods_per_year)
                ),
                use_container_width=True,
            )

        g1, g2 = st.columns([1, 1], gap="large")
        with g1:
            st.markdown("**Return distribution**")
            st.plotly_chart(_returns_hist(result.net_returns),
                            use_container_width=True)
            dist = return_distribution(result.net_returns)
            if dist:
                st.caption(
                    f"skew {dist['skew']} · excess kurtosis "
                    f"{dist['excess_kurtosis']} · 95% VaR {dist['var_95_%']}% "
                    f"· 95% CVaR {dist['cvar_95_%']}% per bar"
                )
        with g2:
            st.markdown("**Worst drawdowns**")
            st.dataframe(dd_table, use_container_width=True, hide_index=True)

    with st.expander("🔬 Robustness — out-of-sample, confidence & Monte Carlo"):
        st.caption(
            "The honest tests: does the edge survive on unseen data, is the "
            "Sharpe statistically real, and how wide is the range of outcomes?"
        )
        oos_status = "good" if split.holds_up else (
            "warn" if split.oos_metrics.sharpe > 0 else "bad"
        )
        verdict_txt = (
            "holds up out-of-sample" if split.holds_up
            else "edge weakens out-of-sample" if split.oos_metrics.sharpe > 0
            else "edge disappears out-of-sample"
        )
        st.markdown(
            f'<div class="qa qa-{oos_status}"><b>Train/test ('
            f'{split.train_frac:.0%}/{1 - split.train_frac:.0%}, split '
            f'{split.split_date.date()})</b> — {verdict_txt} '
            f'(OOS Sharpe {split.oos_metrics.sharpe:.2f} vs in-sample '
            f'{split.is_metrics.sharpe:.2f}).</div>',
            unsafe_allow_html=True,
        )
        st.dataframe(
            {
                "Window": ["In-sample (train)", "Out-of-sample (test)"],
                "CAGR": [f"{split.is_metrics.cagr:.1%}",
                         f"{split.oos_metrics.cagr:.1%}"],
                "Sharpe": [f"{split.is_metrics.sharpe:.2f}",
                           f"{split.oos_metrics.sharpe:.2f}"],
                "Sortino": [f"{split.is_metrics.sortino:.2f}",
                            f"{split.oos_metrics.sortino:.2f}"],
                "Max DD": [f"{split.is_metrics.max_drawdown:.1%}",
                           f"{split.oos_metrics.max_drawdown:.1%}"],
                "Trades": [split.is_metrics.num_trades,
                           split.oos_metrics.num_trades],
            },
            use_container_width=True, hide_index=True,
        )

        st.markdown("**Sharpe confidence & Monte Carlo**")
        rc = st.columns(3)
        rc[0].metric("Sharpe confidence (PSR)", f"{sharpe_conf.psr:.0%}",
                     help="P(true Sharpe > 0) on {n} bars, skew/kurtosis "
                     "adjusted.".format(n=sharpe_conf.n_obs))
        rc[1].metric("MC P(profit)", f"{mc.prob_profit:.0%}")
        rc[2].metric("MC P(beat benchmark)", f"{mc.prob_beat_benchmark:.0%}")
        st.caption(
            f"Monte Carlo — {mc.n_sims} block-bootstrap resamples "
            f"(block {mc.block} bars), 5th / 50th / 95th percentile:"
        )
        st.dataframe(
            {
                "Metric": ["Sharpe", "CAGR", "Max drawdown"],
                "Pessimistic (p5)": [f"{mc.sharpe[0]:.2f}",
                                     f"{mc.cagr[0]:.1%}",
                                     f"{mc.max_drawdown[0]:.1%}"],
                "Median (p50)": [f"{mc.sharpe[1]:.2f}",
                                 f"{mc.cagr[1]:.1%}",
                                 f"{mc.max_drawdown[1]:.1%}"],
                "Optimistic (p95)": [f"{mc.sharpe[2]:.2f}",
                                     f"{mc.cagr[2]:.1%}",
                                     f"{mc.max_drawdown[2]:.1%}"],
            },
            use_container_width=True, hide_index=True,
        )

    # --- Crypto-only analytics --------------------------------------------
    if rr.market == "crypto" and rr.cost_drag is not None:
        cd = rr.cost_drag
        with st.expander("💸 Cost & TDS drag — what the exchange and taxman took",
                         expanded=True):
            st.caption(
                "The single most important crypto check. The 1% TDS is charged "
                "on every sell; with fees and slippage it is why a strategy that "
                "trades often almost always loses to simply holding."
            )
            cc1 = st.columns(4)
            cc1[0].metric("Total costs", f"{_ccy}{cd.total_inr:,.0f}",
                          help="Fees + GST + slippage + TDS, in the quote "
                          "currency. Reconciles exactly to the engine's cost "
                          "total.")
            cc1[1].metric("of which TDS", f"{_ccy}{cd.tds_inr:,.0f}",
                          delta=f"{cd.tds_share_of_total:.0%} of costs",
                          delta_color="off",
                          help="1% on every sell's proceeds (withheld on "
                          "CoinDCX; self-deposited on Binance).")
            cc1[2].metric("Fees + GST", f"{_ccy}{cd.fees_inr:,.0f}")
            cc1[3].metric("Slippage", f"{_ccy}{cd.slippage_inr:,.0f}")
            cc2 = st.columns(4)
            cc2[0].metric("Cost / capital", f"{cd.cost_pct_of_capital:.1%}",
                          help="Total costs as a share of starting capital.")
            _gross_eaten = (f"{cd.cost_pct_of_gross:.0%}"
                            if cd.cost_pct_of_gross == cd.cost_pct_of_gross
                            else "n/a (no gross profit)")
            cc2[1].metric("Gross edge eaten", _gross_eaten,
                          help="Share of pre-cost profit consumed by costs. "
                          "Over 100% means costs turned a gross gain into a net "
                          "loss.")
            cc2[2].metric("Round-trip cost", f"{cd.round_trip_pct:.2f}%",
                          help="Modelled cost of one full buy+sell.")
            cc2[3].metric("Cost / trade", f"{_ccy}{cd.cost_per_trade_inr:,.0f}")
            st.caption(
                f"Gross PnL {_ccy}{cd.gross_pnl_inr:,.0f} → after costs "
                f"{_ccy}{cd.net_pnl_inr:,.0f}. "
                + ("Costs reconcile to the engine total exactly."
                   if abs(cd.total_inr - result.total_costs) < 1.0 else "")
            )
            if rr.exec_notes:
                for n in rr.exec_notes:
                    st.caption("⚙️ " + n)

    if rr.market == "crypto" and rr.regimes is not None:
        with st.expander("🌐 Crypto robustness — regime, walk-forward & timing"):
            st.markdown("**Where the money was made (market regime)**")
            st.caption(
                "Crypto edges often live only in bull trends. A strategy that "
                "only works in one regime is fragile."
            )
            st.dataframe(
                {
                    "Regime": [r.regime for r in rr.regimes],
                    "% of period": [f"{r.pct_of_period:.0%}" for r in rr.regimes],
                    "Strategy return": [f"{r.strategy_return:+.1%}" for r in rr.regimes],
                    "Market (HODL)": [f"{r.market_return:+.1%}" for r in rr.regimes],
                    "Exposure": [f"{r.exposure:.0%}" for r in rr.regimes],
                },
                use_container_width=True, hide_index=True,
            )

            if rr.walk_fwd is not None:
                wf = rr.walk_fwd
                wf_status = "good" if wf.consistent else "warn"
                st.markdown("**Walk-forward folds (consistency over time)**")
                st.markdown(
                    f'<div class="qa qa-{wf_status}">'
                    f'{wf.pct_folds_profitable:.0%} of {wf.n_folds} folds '
                    f'profitable, {wf.pct_folds_positive_sharpe:.0%} with '
                    f'positive Sharpe (worst fold Sharpe '
                    f'{wf.worst_fold_sharpe:.2f}). '
                    f'{"Consistent across time." if wf.consistent else "Edge is concentrated in some periods — treat with caution."}'
                    f'</div>',
                    unsafe_allow_html=True,
                )
                st.dataframe(
                    {
                        "Fold": [f.index for f in wf.folds],
                        "From": [f.start.date() for f in wf.folds],
                        "To": [f.end.date() for f in wf.folds],
                        "CAGR": [f"{f.cagr:+.1%}" for f in wf.folds],
                        "Sharpe": [f"{f.sharpe:.2f}" for f in wf.folds],
                        "Max DD": [f"{f.max_drawdown:.1%}" for f in wf.folds],
                        "Trades": [f.num_trades for f in wf.folds],
                    },
                    use_container_width=True, hide_index=True,
                )

            if rr.timing is not None:
                tm = rr.timing
                tm_status = "good" if tm.robust else "warn"
                st.markdown("**Timing sensitivity (fragility to a 1–2 bar delay)**")
                st.markdown(
                    f'<div class="qa qa-{tm_status}">'
                    f'Sharpe spread across execution lags '
                    f'{tm.sharpe_spread:.2f}. '
                    f'{"Robust to a slightly later fill." if tm.robust else "Sharpe swings a lot with timing — likely relying on a precise fill (fragile)."}'
                    f'</div>',
                    unsafe_allow_html=True,
                )
                st.dataframe(
                    {
                        "Execution lag (bars)": [r["lag"] for r in tm.rows],
                        "Sharpe": [f"{r['sharpe']:.2f}" for r in tm.rows],
                        "CAGR": [f"{r['cagr']:+.1%}" for r in tm.rows],
                        "Max DD": [f"{r['max_drawdown']:.1%}" for r in tm.rows],
                    },
                    use_container_width=True, hide_index=True,
                )

    if rr.market == "crypto":
        _st = R["settings"]
        _is_binance_run = _st.get("venue") == "binance"
        _venue_name = "Binance" if _is_binance_run else "CoinDCX"
        with st.expander("📦 Export to bot — run this strategy live / paper 24×7"):
            st.caption(
                f"Download a config the bot reads to trade this exact strategy "
                f"on {_venue_name} (paper by default). The bot uses the same "
                f"code, the same min-notional rule, and the same TDS-aware "
                f"sizing. See bot/README.md."
            )
            _cm = R["cfg"].cost_model
            _def_min = 10.0 if _is_binance_run else 200.0
            bot_payload = {
                "schema": 1,
                "created": dt.datetime.now(dt.timezone.utc).isoformat(),
                "strategy_name": spec.name,
                "strategy_code": spec.code,
                "direction": spec.direction,
                "venue": _venue_name,
                "quote_ccy": _st.get("quote_ccy", "INR"),
                "pair": _st.get("pair", "BTC/USDT" if _is_binance_run else "BTC/INR"),
                "pair_code": _st.get(
                    "pair_code", "BTCUSDT" if _is_binance_run else "I-BTC_INR"
                ),
                "interval": _st.get("interval", "4h"),
                "capital_inr": float(R["cfg"].initial_capital),
                "min_notional_inr": float(
                    R["settings"].get("min_notional") or _def_min
                ),
                "warmup_bars": 400,
                "max_position_fraction": 1.0,
                "taker_fee_bps": getattr(_cm, "taker_fee_bps", 50.0),
                "maker_fee_bps": getattr(_cm, "maker_fee_bps", 50.0),
                "use_maker": getattr(_cm, "use_maker", False),
                "fee_discount_pct": getattr(_cm, "fee_discount_pct", 0.0),
                "gst_pct": getattr(_cm, "gst_pct", 18.0),
                "slippage_bps": getattr(_cm, "slippage_bps", 15.0),
                "tds_pct": getattr(_cm, "tds_pct", 1.0),
                "risk_free_rate": R["rf_used"],
                "dry_run": True,
            }
            import json as _json
            st.download_button(
                "⬇️ Download bot_config.json",
                data=_json.dumps(bot_payload, indent=2),
                file_name="bot_config.json",
                mime="application/json",
                use_container_width=True,
            )
            st.caption(
                "Then: `python -m bot.runner --config bot_config.json` "
                "(paper). Set `dry_run:false` + API keys to go live."
            )

    with st.expander("📖 Glossary — what every term means (plain English)"):
        for term, desc in GLOSSARY.items():
            st.markdown(f"- **{term}** — {desc}")

    with st.expander("🧮 Score breakdown — how the 0–10 was built"):
        st.dataframe(
            {
                "Component": list(verdict.components.keys()),
                "Score /10": [v["score"] for v in verdict.components.values()],
                "Weight": [v["weight"] for v in verdict.components.values()],
            },
            use_container_width=True,
            hide_index=True,
        )

    with st.expander("🧾 Generated strategy code"):
        st.code(spec.code, language="python")
        st.caption(f"Rationale: {spec.rationale}")

    if len(result.trades):
        with st.expander(f"📒 Trade log ({len(result.trades)} trades)"):
            st.dataframe(result.trades, use_container_width=True,
                         hide_index=True)

    with st.expander("📤 Hand this run to your LLM (copy-paste)"):
        st.caption(
            "A compact summary of this run (settings, strategy code, metrics, "
            "benchmark, verdict, diagnostics — no raw price series). Paste it "
            "into any LLM and ask it to critique and improve the strategy."
        )
        st.code(R["llm_report"], language="text")

    with st.expander("🔁 Improve this strategy — iterate on the results"):
        st.caption(
            "Feed this run's code + decisive numbers + weaknesses back to an "
            "LLM and get a refined version, re-tested through the same "
            "pipeline. Auto (uses your API key) or copy-paste to your own LLM."
        )
        if st.button(f"⚡ Auto-improve with {provider}",
                     use_container_width=True, key="improve_btn"):
            if not api_key.strip():
                st.error(f"Provide a {provider} API key in the sidebar to "
                         f"auto-improve, or use the copy-paste prompt below.")
            else:
                try:
                    with st.spinner(f"{provider} is refining the strategy…"):
                        new_spec = improve_strategy(
                            rr.spec, rr, provider=provider, model=model,
                            api_key=api_key,
                        )
                    _mkt = R.get("market", "equity")
                    with st.spinner("Re-verifying & stress-testing…"):
                        rr2 = run_full(
                            R["df"], new_spec, R["cfg"],
                            benchmark_name=bench_name, risk_free_rate=rf_used,
                            overlay_cfg=R["overlay_cfg"],
                            train_frac=R["settings"]["train_frac"],
                            benchmarks=R.get("benchmarks"),
                            exec_cfg=R.get("exec_cfg"), market=_mkt,
                        )
                    if not rr2.ok:
                        st.markdown("**Improved code failed verification:**")
                        _render_checks(rr2.strat_checks)
                    else:
                        if api_key.strip():
                            rr2.verdict = attach_llm_assessment(
                                rr2.verdict, new_spec, rr2.metrics,
                                provider=provider, model=model, api_key=api_key,
                            )
                        _store_run(
                            rr2, df=R["df"], cfg=R["cfg"],
                            overlay_cfg=R["overlay_cfg"],
                            source_desc=R["source_desc"],
                            fetched_at=R["fetched_at"], data_checks=data_checks,
                            settings=R["settings"], risk_free=rf_used,
                            benchmark_name=bench_name,
                            exec_cfg=R.get("exec_cfg"), market=_mkt,
                            benchmarks=R.get("benchmarks"),
                        )
                        st.success("Improved strategy backtested — showing the "
                                   "new run. Previous run saved to history.")
                        st.rerun()
                except StrategyError as exc:
                    st.error(f"Auto-improve failed: {exc}")
        st.markdown("**Or copy this prompt to your own LLM:**")
        st.code(improve_prompt_text(rr.spec, rr), language="text")

    with st.expander(
        f"🗂️ Strategy history ({len(st.session_state.get('history', []))} runs)"
    ):
        hist = st.session_state.get("history", [])
        st.caption(
            "Every run this session is logged here. Download to keep a record, "
            "or upload a previous file to review past experiments."
        )
        if hist:
            st.dataframe(
                [{c: rec.get(c) for c in history.TABLE_COLUMNS} for rec in hist],
                use_container_width=True, hide_index=True,
            )
            st.download_button(
                "⬇️ Download history (JSON)",
                data=history.to_json(hist),
                file_name="strategy_history.json",
                mime="application/json",
                use_container_width=True,
            )
        up = st.file_uploader("Load a history file", type=["json"],
                              key="hist_upload")
        if up is not None:
            try:
                loaded = history.from_json(up.read())
                st.caption(f"File has {len(loaded)} run(s).")
                cols = st.columns(2)
                if cols[0].button("Replace session history",
                                  use_container_width=True):
                    st.session_state["history"] = loaded
                    st.rerun()
                if cols[1].button("Append to session history",
                                  use_container_width=True):
                    st.session_state["history"] = hist + loaded
                    st.rerun()
            except Exception as exc:  # noqa: BLE001
                st.error(f"Could not read history file: {exc}")
