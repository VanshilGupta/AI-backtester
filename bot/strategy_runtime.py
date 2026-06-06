"""Run the backtested strategy code live — through the SAME sandbox.

This is what guarantees parity: the bot does not re-implement the strategy. It
loads the exported `generate_signals` source and compiles it with the identical
AST sandbox (`core.strategy_generator.compile_strategy`), then evaluates it on
freshly-fetched closed candles and reads off the latest target position.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from core.strategy_generator import compile_strategy, normalize_positions


@dataclass
class Signal:
    target: float              # desired position fraction at the last closed bar
    bar_time: pd.Timestamp     # timestamp of the bar the signal is based on
    close: float               # close of that bar


class StrategyRuntime:
    def __init__(self, code: str, max_position_fraction: float = 1.0):
        self._fn = compile_strategy(code)   # raises StrategyError on bad code
        self._cap = float(max_position_fraction)

    def latest_signal(self, df: pd.DataFrame) -> Signal:
        """Compute positions on `df` and return the signal for the last bar.

        The last row of `df` must be a *closed* candle. We act on it now — this
        is the live equivalent of the backtest's 1-bar execution lag (the
        backtest computes a target at bar t and fills at t+1; live we compute on
        the just-closed bar t and place the order immediately)."""
        raw = self._fn(df)
        pos = normalize_positions(raw, df.index)
        target = float(pos.iloc[-1])
        target = max(-self._cap, min(self._cap, target))
        return Signal(
            target=target,
            bar_time=df.index[-1],
            close=float(df["close"].iloc[-1]),
        )
