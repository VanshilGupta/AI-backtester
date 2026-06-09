"""Single source of truth for trading costs, charges and engine defaults.

Everything a user is likely to want to tweak lives here. The values are also
surfaced (and editable) in the app sidebar — these are just the defaults the
sidebar is seeded with.

Cost model
----------
All charges are expressed in **basis points (bps) of traded notional**, where
1 bps = 0.01% = 0.0001. The backtest charges costs on *turnover*: the fraction
of capital whose position changed on a bar. A full entry then a full exit is
two units of turnover, so a per-side bps value is charged twice over a round
trip — which is the correct, conservative treatment.

The defaults below are a realistic Indian-equity *delivery* profile (NSE, 2024-25
schedule). They are deliberately on the conservative side: in backtesting it is
far safer to over-estimate frictions than to discover them live. Change them
freely for intraday, F&O, US equities, crypto, etc.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class CostModel:
    """Per-side transaction costs, in basis points of traded notional.

    `gst_pct` is a percentage (18 = 18%) applied to the statutory-fee subset
    (brokerage + exchange + SEBI), mirroring how Indian brokers bill GST.
    """

    brokerage_bps: float = 3.0        # broker fee per side
    stt_bps: float = 10.0             # securities transaction tax (delivery ~0.1%/side)
    exchange_txn_bps: float = 0.32    # exchange transaction charge (NSE ~0.00322%)
    sebi_bps: float = 0.01            # SEBI turnover fee (~0.0001%)
    stamp_duty_bps: float = 1.5       # stamp duty (buy side ~0.015%)
    gst_pct: float = 18.0             # GST on (brokerage + exchange + SEBI)
    slippage_bps: float = 2.0         # modelled execution slippage per side

    def gst_bps(self) -> float:
        base = self.brokerage_bps + self.exchange_txn_bps + self.sebi_bps
        return base * self.gst_pct / 100.0

    def effective_bps_per_turnover(self) -> float:
        """Total cost charged on one unit of turnover (one side), in bps."""
        return (
            self.brokerage_bps
            + self.stt_bps
            + self.exchange_txn_bps
            + self.sebi_bps
            + self.stamp_duty_bps
            + self.gst_bps()
            + self.slippage_bps
        )

    def cost_rate(self) -> float:
        """Effective per-turnover cost as a fraction (what the engine multiplies)."""
        return self.effective_bps_per_turnover() / 1e4

    def buy_cost_rate(self) -> float:
        """Cost charged on one unit of *buy* turnover, as a fraction.

        Equity costs are symmetric, so this equals `cost_rate()`. The engine
        calls buy/sell rates separately; keeping them equal here makes the
        equity backtest byte-for-byte identical to the single-rate version."""
        return self.cost_rate()

    def sell_cost_rate(self) -> float:
        """Cost charged on one unit of *sell* turnover, as a fraction (== buy)."""
        return self.cost_rate()

    def round_trip_pct(self) -> float:
        """Approx cost of a full entry+exit, as a percent of notional."""
        return 2.0 * self.effective_bps_per_turnover() / 100.0

    def breakdown(self) -> dict[str, float]:
        """Per-side cost components in bps, for transparent display."""
        return {
            "Brokerage": self.brokerage_bps,
            "STT / CTT": self.stt_bps,
            "Exchange txn": self.exchange_txn_bps,
            "SEBI": self.sebi_bps,
            "Stamp duty": self.stamp_duty_bps,
            "GST": round(self.gst_bps(), 4),
            "Slippage": self.slippage_bps,
            "Total / side": round(self.effective_bps_per_turnover(), 4),
        }


@dataclass
class CryptoCostModel:
    """Per-trade crypto trading costs. One model, two venue presets.

    The single most important difference from equities is **TDS asymmetry**.
    Under Indian VDA rules a flat 1% TDS applies to the *sale value* of every
    crypto sell (the exit) and is **not** charged on buys. Treating it as a
    symmetric per-side cost would misprice every entry and exit — so the engine
    charges buy and sell turnover at separate rates, and only the sell rate
    carries TDS.

    The same model serves both supported venues; build it with the `coindcx()`
    or `binance()` factory for the right preset:

      * **CoinDCX (INR)** — Indian exchange. ~0.5% spot fee, 18% GST on the fee,
        1% TDS *withheld* by the exchange on every sell. Quote = INR. This is
        the tax/compliance-friendly route.
      * **Binance (USDT)** — global exchange. 0.1% spot fee (0.075% if fees are
        paid in BNB), **no** Indian GST levied by the venue, deep USDT-pair
        liquidity (so tighter slippage). Quote = USDT. The 1% TDS is *not*
        withheld by Binance, but an Indian resident is still legally liable for
        it, so it is modelled by default (set `tds_pct=0` to see the
        exchange-only cost) — over-estimating friction is the safe default.

    All fee/slippage values are per side, in basis points (1 bps = 0.01%):
      * `taker_fee_bps` / `maker_fee_bps` — exchange trading fee per side.
      * `fee_discount_pct` — reduction applied to the exchange fee (e.g. Binance
        gives 25% off when fees are paid in BNB). 0 for CoinDCX.
      * `gst_pct` — GST levied on the exchange fee (18% on CoinDCX, 0 on Binance).
      * `slippage_bps` — modelled execution slippage per side.
      * `tds_pct` — 1% TDS, applied to the proceeds of every SELL only.

    Round trip cost = buy side (fee+GST+slippage) + sell side (fee+GST+slippage
    +1% TDS). CoinDCX defaults ≈ 2.5%/round trip; Binance ≈ 1.3% — which is why
    the venue choice materially changes how often a strategy can afford to trade.
    """

    taker_fee_bps: float = 50.0       # CoinDCX standard taker (~0.5%)
    maker_fee_bps: float = 50.0       # CoinDCX standard maker (~0.5%)
    use_maker: bool = False           # taker is the safe/conservative default
    fee_discount_pct: float = 0.0     # fee reduction (e.g. Binance BNB = 25%)
    gst_pct: float = 18.0             # GST on the exchange fee
    slippage_bps: float = 15.0        # modelled slippage per side
    tds_pct: float = 1.0              # 1% TDS on every sell's proceeds
    venue: str = "CoinDCX"            # "CoinDCX" | "Binance" (label only)
    quote_ccy: str = "INR"            # settlement currency: "INR" | "USDT"

    # --- venue presets ------------------------------------------------------
    @classmethod
    def coindcx(cls, **overrides) -> "CryptoCostModel":
        """CoinDCX INR preset: 0.5% fee, 18% GST, 1% TDS withheld, INR quote."""
        base = dict(
            taker_fee_bps=50.0, maker_fee_bps=50.0, use_maker=False,
            fee_discount_pct=0.0, gst_pct=18.0, slippage_bps=15.0, tds_pct=1.0,
            venue="CoinDCX", quote_ccy="INR",
        )
        base.update(overrides)
        return cls(**base)

    @classmethod
    def binance(cls, **overrides) -> "CryptoCostModel":
        """Binance USDT preset: 0.1% fee (BNB→0.075%), no GST, USDT quote.

        TDS defaults to 1% (legally owed by an Indian resident, though Binance
        does not withhold it). Slippage is tighter than CoinDCX thanks to the
        deeper global USDT order books."""
        base = dict(
            taker_fee_bps=10.0, maker_fee_bps=10.0, use_maker=False,
            fee_discount_pct=0.0, gst_pct=0.0, slippage_bps=10.0, tds_pct=1.0,
            venue="Binance", quote_ccy="USDT",
        )
        base.update(overrides)
        return cls(**base)

    # --- building blocks (all in bps unless noted) ---
    def base_fee_bps(self) -> float:
        """The selected exchange fee (maker or taker) before any discount, bps."""
        return self.maker_fee_bps if self.use_maker else self.taker_fee_bps

    def fee_bps(self) -> float:
        """Effective exchange fee per side after any discount (e.g. BNB), in bps."""
        return self.base_fee_bps() * (1.0 - self.fee_discount_pct / 100.0)

    def gst_bps(self) -> float:
        """GST charged on the exchange fee, in bps."""
        return self.fee_bps() * self.gst_pct / 100.0

    def per_side_bps(self) -> float:
        """Symmetric per-side cost (fee + GST + slippage), in bps. Excludes TDS."""
        return self.fee_bps() + self.gst_bps() + self.slippage_bps

    def tds_bps(self) -> float:
        """TDS as bps of trade value (1% = 100 bps). Sell side only."""
        return self.tds_pct * 100.0

    # --- rates the engine multiplies turnover by (fractions) ---
    def fee_rate(self) -> float:
        """Symmetric per-side rate (fee + GST + slippage) as a fraction."""
        return self.per_side_bps() / 1e4

    def tds_rate(self) -> float:
        """TDS as a fraction of sell value (0.01 for 1%)."""
        return self.tds_pct / 100.0

    def buy_cost_rate(self) -> float:
        """Cost on one unit of buy turnover: fee + GST + slippage (no TDS)."""
        return self.fee_rate()

    def sell_cost_rate(self) -> float:
        """Cost on one unit of sell turnover: fee + GST + slippage + 1% TDS."""
        return self.fee_rate() + self.tds_rate()

    def cost_rate(self) -> float:
        """Symmetric portion only (fee+GST+slippage), for display compatibility."""
        return self.fee_rate()

    # --- display helpers (mirror CostModel's interface) ---
    def effective_bps_per_turnover(self) -> float:
        """Average cost per unit of turnover over a round trip, in bps.

        A round trip is one buy + one sell; TDS hits only the sell, so the
        average per-turnover cost is per_side + half the TDS."""
        return self.per_side_bps() + self.tds_bps() / 2.0

    def round_trip_pct(self) -> float:
        """Cost of a full entry+exit (buy then sell), as a percent of notional."""
        return (self.buy_cost_rate() + self.sell_cost_rate()) * 100.0

    def breakdown(self) -> dict[str, float]:
        """Per-component bps, for transparent display. TDS is sell-side only."""
        return {
            "Exchange fee / side": self.fee_bps(),
            "GST on fee / side": round(self.gst_bps(), 4),
            "Slippage / side": self.slippage_bps,
            "Per side (ex-TDS)": round(self.per_side_bps(), 4),
            "TDS (sell only)": round(self.tds_bps(), 4),
            "Round trip total": round(self.round_trip_pct() * 100.0, 4),
        }


@dataclass
class EngineDefaults:
    initial_capital: float = 100_000.0
    execution_lag: int = 1            # bars between signal and fill (1 => no lookahead)
    risk_free_rate: float = 0.06      # annualised, for Sharpe/Sortino excess return
    cost_model: CostModel = field(default_factory=CostModel)


DEFAULTS = EngineDefaults()

# --- Crypto defaults --------------------------------------------------------
# Small fixed start (the user's "play safe" premise). INR.
CRYPTO_INITIAL_CAPITAL = 50_000.0
# Binance settles in USDT; a comparable small starting stake (~₹50k ≈ $600).
CRYPTO_INITIAL_CAPITAL_USDT = 600.0
# Risk-free rate for crypto Sharpe/Sortino. Crypto is most often judged vs 0,
# but an INR cash rate is the honest opportunity cost; kept editable in the UI.
CRYPTO_RISK_FREE_RATE = 0.06
# CoinDCX min order value (INR). Trades whose INR notional falls below this
# cannot be placed live, so the execution layer can drop them in the backtest.
CRYPTO_MIN_NOTIONAL_INR = 200.0
# Binance min order value (USDT). Spot pairs enforce a NOTIONAL filter ~5-10
# USDT; 10 is a safe, conservative floor matching most BTC/ETH USDT pairs.
CRYPTO_MIN_NOTIONAL_USDT = 10.0
DEFAULT_CRYPTO_BENCHMARK = "Buy & Hold (HODL)"

# The two supported crypto venues, surfaced as a toggle in the app. Each maps to
# a cost preset (CryptoCostModel.coindcx / .binance), a data source and a quote
# currency. CoinDCX = INR (tax/compliance route); Binance = USDT (lower fees,
# deeper history).
CRYPTO_VENUE_COINDCX = "CoinDCX (INR)"
CRYPTO_VENUE_BINANCE = "Binance (USDT)"
CRYPTO_VENUES = [CRYPTO_VENUE_COINDCX, CRYPTO_VENUE_BINANCE]
DEFAULT_CRYPTO_VENUE = CRYPTO_VENUE_COINDCX

# Default benchmark the strategy is judged against. Keys map to
# core.benchmark.BENCHMARKS.
DEFAULT_BENCHMARK = "Buy & Hold"

# Ready-made starters surfaced in the UI. Each is
# (label, prompt, data_hint, code). `code` is a working `generate_signals`
# implementation so the "Paste my own code" path can auto-fill it. The code
# only uses the built-in indicator helpers + pd/np and passes the sandbox.
EXAMPLE_STRATEGIES: list[tuple[str, str, str, str]] = [
    (
        "SMA golden cross (trend following)",
        "Go long when the 50-day SMA crosses above the 200-day SMA and stay "
        "long until the 50-day SMA crosses back below the 200-day SMA. "
        "Long only, fully invested when in the trade.",
        "Daily OHLCV of a trending index/large-cap, 8+ years "
        "(e.g. NIFTY 50, RELIANCE.NS, SPY, AAPL).",
        '''def generate_signals(df):
    fast = sma(df['close'], 50)
    slow = sma(df['close'], 200)
    pos = pd.Series(0.0, index=df.index)
    pos[fast > slow] = 1.0
    return pos.fillna(0.0)''',
    ),
    (
        "RSI(2) mean reversion",
        "On daily bars, go long when RSI(2) closes below 10 while price is "
        "above its 200-day SMA (long-term uptrend filter); exit when RSI(2) "
        "closes above 60 or price closes below the 200-day SMA. Long only.",
        "Daily OHLCV of a liquid large-cap or index ETF, 10+ years "
        "(e.g. SPY, QQQ, NIFTYBEES.NS).",
        '''def generate_signals(df):
    r = rsi(df['close'], 2)
    uptrend = df['close'] > sma(df['close'], 200)
    enter = (r < 10) & uptrend
    leave = (r > 60) | (~uptrend)
    pos = pd.Series(np.nan, index=df.index)
    pos[enter] = 1.0
    pos[leave] = 0.0
    return pos.ffill().fillna(0.0).clip(0.0, 1.0)''',
    ),
    (
        "Bollinger Band breakout",
        "Go long when close breaks above the upper Bollinger Band (20, 2.0) "
        "and exit when close falls back below the 20-period middle band. "
        "Long only; size 1.0 when in the trade.",
        "Daily or hourly OHLCV of a volatile, trending instrument, 5+ years "
        "(e.g. BTC-USD, TSLA, ADANIENT.NS).",
        '''def generate_signals(df):
    mid, upper, lower = bollinger(df['close'], 20, 2.0)
    enter = df['close'] > upper
    leave = df['close'] < mid
    pos = pd.Series(np.nan, index=df.index)
    pos[enter] = 1.0
    pos[leave] = 0.0
    return pos.ffill().fillna(0.0).clip(0.0, 1.0)''',
    ),
    (
        "Dual-momentum 12-1",
        "Compute 12-month price momentum skipping the most recent month. "
        "Go fully long when that momentum is positive, otherwise stay flat. "
        "Long only, evaluated on daily data.",
        "Daily OHLCV of a broad index over 15+ years "
        "(e.g. ^GSPC / SPY, ^NSEI / NIFTYBEES.NS).",
        '''def generate_signals(df):
    c = df['close']
    # price 1 month ago vs 12 months ago (~21 / ~252 trading days)
    momentum = c.shift(21) / c.shift(252) - 1.0
    pos = pd.Series(0.0, index=df.index)
    pos[momentum > 0] = 1.0
    return pos.fillna(0.0)''',
    ),
]


# Crypto starters — all long-only (spot, no shorting), low-frequency, and built
# for the 1% TDS reality: trade rarely, ride trends, sit out chop. Bar counts
# are timeframe-agnostic (work on 1d, 4h or 1h). Surfaced when Market = Crypto.
CRYPTO_EXAMPLE_STRATEGIES: list[tuple[str, str, str, str]] = [
    (
        "EMA 50/200 trend (crypto golden cross)",
        "Go long BTC/ETH when the 50-period EMA is above the 200-period EMA "
        "(established uptrend) and stay long until it crosses back below. "
        "Long only, fully invested in the trade. A slow, low-turnover trend "
        "filter — ideal under the 1% TDS, which punishes frequent exits.",
        "1d or 4h OHLCV of BTC/INR or ETH/INR, 3+ years (CoinDCX).",
        '''def generate_signals(df):
    fast = ema(df['close'], 50)
    slow = ema(df['close'], 200)
    pos = pd.Series(0.0, index=df.index)
    pos[fast > slow] = 1.0
    return pos.fillna(0.0)''',
    ),
    (
        "Donchian breakout + trend filter",
        "Go long when close makes a new 55-period high (breakout) while above "
        "the 200-period SMA (long-term uptrend); exit when close drops below "
        "the 20-period low (trailing stop). Long only. Classic turtle-style "
        "trend following — few, high-conviction trades.",
        "1d or 4h OHLCV of BTC/INR or ETH/INR, 3+ years (CoinDCX).",
        '''def generate_signals(df):
    c = df['close']
    upper = rolling_high(c, 55).shift(1)
    lower = rolling_low(c, 20).shift(1)
    uptrend = c > sma(c, 200)
    enter = (c > upper) & uptrend
    leave = c < lower
    pos = pd.Series(np.nan, index=df.index)
    pos[enter] = 1.0
    pos[leave] = 0.0
    return pos.ffill().fillna(0.0).clip(0.0, 1.0)''',
    ),
    (
        "Absolute momentum (time-series)",
        "Go long when price is above where it was 100 periods ago (positive "
        "absolute momentum) AND above its 100-period SMA; otherwise sit in "
        "cash. Long only. A simple, robust regime filter that keeps you out "
        "of bear markets — where most crypto drawdowns happen.",
        "1d or 4h OHLCV of BTC/INR or ETH/INR, 3+ years (CoinDCX).",
        '''def generate_signals(df):
    c = df['close']
    mom = c / c.shift(100) - 1.0
    trend = c > sma(c, 100)
    pos = pd.Series(0.0, index=df.index)
    pos[(mom > 0) & trend] = 1.0
    return pos.fillna(0.0)''',
    ),
    (
        "MACD trend ride (long only)",
        "Go long when the MACD line is above its signal line AND price is "
        "above the 200-period SMA; flat otherwise. Long only. Rides sustained "
        "up-moves and steps aside in downtrends, with naturally low turnover.",
        "4h or 1d OHLCV of BTC/INR or ETH/INR, 3+ years (CoinDCX).",
        '''def generate_signals(df):
    c = df['close']
    macd_line, signal_line, _ = macd(c, 12, 26, 9)
    uptrend = c > sma(c, 200)
    pos = pd.Series(0.0, index=df.index)
    pos[(macd_line > signal_line) & uptrend] = 1.0
    return pos.fillna(0.0)''',
    ),
]
