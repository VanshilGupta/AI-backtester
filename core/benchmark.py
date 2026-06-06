"""Default benchmark strategies the user's strategy is compared against.

Each benchmark is just a position generator with the same contract as a
generated strategy, so it runs through the *same* engine and pays the *same*
costs — a fair, apples-to-apples comparison rather than a costless ideal.
"""
from __future__ import annotations

import pandas as pd

from .indicators import sma


def buy_and_hold(df: pd.DataFrame) -> pd.Series:
    """Fully invested the entire period (the classic benchmark)."""
    return pd.Series(1.0, index=df.index)


def sma_200_trend(df: pd.DataFrame) -> pd.Series:
    """Long while close is above its 200-day SMA, else flat (trend filter)."""
    ma = sma(df["close"], 200)
    return (df["close"] > ma).astype("float64").fillna(0.0)


def half_invested(df: pd.DataFrame) -> pd.Series:
    """Constant 50% exposure — a simple lower-risk passive baseline."""
    return pd.Series(0.5, index=df.index)


def sma_200_trend_generic(df: pd.DataFrame) -> pd.Series:
    """Long while close is above its 200-*bar* SMA, else flat.

    Timeframe-agnostic version for crypto: on 4h data 200 bars is ~33 days, on
    1d it is ~200 days. A fair, low-turnover trend baseline on any interval."""
    ma = sma(df["close"], 200)
    return (df["close"] > ma).astype("float64").fillna(0.0)


BENCHMARKS: dict[str, callable] = {
    "Buy & Hold": buy_and_hold,
    "SMA 200 Trend": sma_200_trend,
    "50% Invested": half_invested,
}

# Crypto baselines. "Buy & Hold (HODL)" is the benchmark every crypto strategy
# must beat *after* its 1% TDS and fees — HODL only pays one sell (at the very
# end), so an active strategy carries a real, structural cost handicap. That is
# the honest bar to clear.
CRYPTO_BENCHMARKS: dict[str, callable] = {
    "Buy & Hold (HODL)": buy_and_hold,
    "200-bar SMA trend": sma_200_trend_generic,
    "50% Invested": half_invested,
}
