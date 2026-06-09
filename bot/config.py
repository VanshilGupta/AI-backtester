"""Bot configuration — the single artifact that links backtest to live trading.

The Streamlit app exports a JSON config (the "📦 Export to bot" button) that
captures everything needed to run the strategy live with identical assumptions:
the strategy code, the pair/interval, capital, the crypto cost model and the
min-notional rule. The bot loads it here, validates it, and never silently
diverges from what was tested.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

SCHEMA_VERSION = 1


@dataclass
class BotConfig:
    # --- strategy (verbatim from the backtest) ---
    strategy_name: str
    strategy_code: str            # the generate_signals(df) source, sandboxed
    direction: str = "long_only"

    # --- venue / market / data ---
    venue: str = "CoinDCX"        # "CoinDCX" (INR) | "Binance" (USDT)
    quote_ccy: str = "INR"        # settlement currency: "INR" | "USDT"
    pair: str = "BTC/INR"         # friendly name (e.g. BTC/INR or BTC/USDT)
    pair_code: str = "I-BTC_INR"  # venue symbol (CoinDCX I-BTC_INR / Binance BTCUSDT)
    interval: str = "4h"          # 1h | 4h | 1d ...

    # --- capital & execution (amounts are in the quote currency) ---
    capital_inr: float = 50_000.0       # quote-ccy capital (INR or USDT)
    min_notional_inr: float = 200.0     # quote-ccy min order value
    warmup_bars: int = 400        # candles pulled each tick for indicator warmup
    max_position_fraction: float = 1.0  # cap on |target| the bot will hold

    # --- costs (for logging / expected-cost estimate; informational live) ---
    taker_fee_bps: float = 50.0
    maker_fee_bps: float = 50.0
    use_maker: bool = False
    fee_discount_pct: float = 0.0  # e.g. Binance BNB 25% discount
    gst_pct: float = 18.0
    slippage_bps: float = 15.0
    tds_pct: float = 1.0
    risk_free_rate: float = 0.06

    # --- safety ---
    dry_run: bool = True          # MUST be explicitly set False to trade live

    # --- bookkeeping paths (resolved relative to the config file if relative) ---
    state_path: str = "bot_state.json"
    journal_path: str = "bot_journal.csv"

    meta: dict = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(
            {"schema": SCHEMA_VERSION, **asdict(self)}, indent=2, default=str
        )

    @classmethod
    def from_dict(cls, data: dict) -> "BotConfig":
        d = {k: v for k, v in data.items() if k != "schema"}
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        unknown = set(d) - known
        for k in unknown:
            d.pop(k)
        missing = {"strategy_name", "strategy_code"} - set(d)
        if missing:
            raise ValueError(f"Bot config missing required fields: {missing}")
        return cls(**d)

    @classmethod
    def load(cls, path: str | Path) -> "BotConfig":
        text = Path(path).read_text(encoding="utf-8")
        return cls.from_dict(json.loads(text))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.to_json(), encoding="utf-8")
