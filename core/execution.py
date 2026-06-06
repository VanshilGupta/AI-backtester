"""Execution-realism constraints for crypto (and any fractional market).

Backtests silently assume every position change can be executed. On a real
exchange a trade below the **minimum order notional** simply cannot be placed,
so tiny rebalances (especially from volatility targeting) would never happen
live. Modelling this keeps the backtest honest and the live bot in parity with
what was tested.

Crypto allows fractional quantities (0.0001 BTC), so the binding constraint is
the *value* of the order, not a whole-share lot. This layer:

  * drops a position change whose INR value is below `min_notional` (the trade
    is skipped; the previous position is carried), and
  * optionally rounds target sizes to a step so the bot and backtest agree.

It is causal (each bar only uses prior-bar equity) and **off by default**, so
the default equity and crypto backtests are unchanged unless explicitly enabled.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class ExecutionConfig:
    enabled: bool = False
    min_notional: float = 0.0     # INR; trades below this value are skipped
    initial_capital: float = 100_000.0
    size_step: float = 0.0        # round |target| to this step (0 = no rounding)

    @property
    def active(self) -> bool:
        return self.enabled and (self.min_notional > 0 or self.size_step > 0)


def _round_step(x: float, step: float) -> float:
    if step <= 0:
        return x
    sign = 1.0 if x >= 0 else -1.0
    return sign * round(abs(x) / step) * step


def apply_execution(
    pos: pd.Series, df: pd.DataFrame, cfg: ExecutionConfig
) -> tuple[pd.Series, list[str]]:
    """Return (executable_positions, notes). No-op when inactive.

    Walks the target series bar-by-bar, tracking a gross equity estimate (the
    same compounding the engine will see, lagged by construction since we react
    to the *previous* accepted position). A target change worth less than
    `min_notional` is rejected and the prior position is held instead.
    """
    if not cfg.active:
        return pos, []

    ret = df["close"].pct_change().fillna(0.0).to_numpy()
    tgt = pos.to_numpy(dtype="float64")
    out = np.empty_like(tgt)
    eq = float(cfg.initial_capital)
    held = 0.0
    skipped = 0

    for t in range(tgt.size):
        eq *= 1.0 + held * ret[t]          # mark current holding to this bar
        desired = _round_step(tgt[t], cfg.size_step)
        delta = desired - held
        notional = abs(delta) * eq
        if cfg.min_notional > 0 and 0.0 < notional < cfg.min_notional:
            desired = held                  # too small to execute -> skip trade
            skipped += 1
        out[t] = desired
        held = desired

    notes: list[str] = []
    if cfg.min_notional > 0:
        notes.append(
            f"Min order notional INR {cfg.min_notional:,.0f}: {skipped} "
            f"sub-minimum rebalance(s) skipped (modelled as 'order too small "
            f"to place')."
        )
    if cfg.size_step > 0:
        notes.append(f"Target sizes rounded to a {cfg.size_step:g} step.")
    return pd.Series(out, index=pos.index), notes
