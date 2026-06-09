"""Thin CoinDCX client for the bot.

Public market data (candles, ticker) needs no auth and reuses core.crypto_data.
Private actions (balance, place order) require HMAC-SHA256 signing with API
keys taken from the environment. Every order goes through `place_market_order`,
which is a **no-op that only logs** unless `dry_run` is False AND keys are set —
so paper trading is the default and live trading is an explicit, deliberate
choice.

This intentionally avoids a hard `ccxt` dependency (CoinDCX's INR-pair candle
history via ccxt is patchy); it speaks CoinDCX's REST API directly. If you
prefer ccxt for execution, swap `place_market_order` for a ccxt call — the rest
of the bot is unchanged.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import time
import urllib.request
from dataclasses import dataclass

from core.crypto_data import fetch_binance_ohlcv, fetch_crypto_ohlcv

_BASE = "https://api.coindcx.com"
_TIMEOUT = 30

API_KEY_ENV = "COINDCX_API_KEY"
API_SECRET_ENV = "COINDCX_API_SECRET"

_BINANCE_BASE = "https://api.binance.com"
BINANCE_API_KEY_ENV = "BINANCE_API_KEY"
BINANCE_API_SECRET_ENV = "BINANCE_API_SECRET"


@dataclass
class OrderIntent:
    side: str          # "buy" | "sell"
    pair_code: str
    quote_amount_inr: float   # how much INR to deploy (buy) / proceeds (sell)
    reason: str


def has_live_keys() -> bool:
    return bool(os.environ.get(API_KEY_ENV) and os.environ.get(API_SECRET_ENV))


class CoinDCXClient:
    def __init__(self, dry_run: bool = True):
        self.dry_run = dry_run
        self._key = os.environ.get(API_KEY_ENV, "")
        self._secret = os.environ.get(API_SECRET_ENV, "")

    # --- public ---
    def fetch_candles(self, pair: str, interval: str, warmup_bars: int):
        """Return a clean OHLCV DataFrame ending at the latest candle."""
        res = fetch_crypto_ohlcv(pair, interval=interval)
        df = res.df
        if warmup_bars and len(df) > warmup_bars:
            df = df.iloc[-warmup_bars:]
        return df, res

    # --- private (signed) ---
    def _signed_post(self, path: str, body: dict) -> dict:
        if not (self._key and self._secret):
            raise RuntimeError(
                f"Live action requested but {API_KEY_ENV}/{API_SECRET_ENV} are "
                f"not set in the environment."
            )
        payload = json.dumps(body, separators=(",", ":")).encode("utf-8")
        signature = hmac.new(
            self._secret.encode("utf-8"), payload, hashlib.sha256
        ).hexdigest()
        req = urllib.request.Request(
            _BASE + path,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "X-AUTH-APIKEY": self._key,
                "X-AUTH-SIGNATURE": signature,
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=_TIMEOUT) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def get_balances(self) -> dict:
        body = {"timestamp": int(time.time() * 1000)}
        return self._signed_post("/exchange/v1/users/balances", body)

    def place_market_order(self, intent: OrderIntent) -> dict:
        """Place (or simulate) a market order moving the position.

        In dry-run, returns a simulated acknowledgement and places NOTHING.
        In live mode, submits a market order for the given INR notional.
        """
        if self.dry_run or not has_live_keys():
            return {
                "status": "DRY_RUN",
                "intent": intent.__dict__,
                "note": "No order placed (paper mode).",
            }
        # Live order. CoinDCX market orders are specified by quantity; converting
        # an INR notional to base quantity needs the latest price — fetch ticker
        # or pass through the order-value endpoint per CoinDCX docs. Kept as a
        # clearly-marked integration point so going live is a conscious edit.
        raise NotImplementedError(
            "Live order placement is intentionally left as an explicit "
            "integration step. Implement the CoinDCX /orders/create call here "
            "(market order, INR notional -> base qty) only when you are ready "
            "to trade real money, and test with a tiny min-notional first."
        )


def has_binance_keys() -> bool:
    return bool(
        os.environ.get(BINANCE_API_KEY_ENV)
        and os.environ.get(BINANCE_API_SECRET_ENV)
    )


class BinanceClient:
    """Thin Binance spot client — the direct-Binance route.

    Public candles come from `core.crypto_data.fetch_binance_ohlcv` (USDT
    pairs, deep history). Private actions are HMAC-SHA256 signed with keys from
    the environment (`BINANCE_API_KEY` / `BINANCE_API_SECRET`). As with the
    CoinDCX client, `place_market_order` is a logged no-op in dry-run and a
    clearly-marked integration point for live trading, so paper is the default.

    Note: Binance settles in USDT and does **not** withhold the 1% Indian VDA
    TDS — the bot still logs a TDS estimate on sells so you can self-deposit it,
    matching the cost the backtest charged."""

    def __init__(self, dry_run: bool = True):
        self.dry_run = dry_run
        self._key = os.environ.get(BINANCE_API_KEY_ENV, "")
        self._secret = os.environ.get(BINANCE_API_SECRET_ENV, "")

    # --- public ---
    def fetch_candles(self, pair: str, interval: str, warmup_bars: int):
        """Return a clean OHLCV DataFrame ending at the latest candle."""
        res = fetch_binance_ohlcv(pair, interval=interval)
        df = res.df
        if warmup_bars and len(df) > warmup_bars:
            df = df.iloc[-warmup_bars:]
        return df, res

    # --- private (signed) ---
    def _signed_get(self, path: str, params: dict) -> dict:
        if not (self._key and self._secret):
            raise RuntimeError(
                f"Live action requested but {BINANCE_API_KEY_ENV}/"
                f"{BINANCE_API_SECRET_ENV} are not set in the environment."
            )
        params = {**params, "timestamp": int(time.time() * 1000)}
        query = "&".join(f"{k}={v}" for k, v in params.items())
        signature = hmac.new(
            self._secret.encode("utf-8"), query.encode("utf-8"), hashlib.sha256
        ).hexdigest()
        url = f"{_BINANCE_BASE}{path}?{query}&signature={signature}"
        req = urllib.request.Request(
            url, headers={"X-MBX-APIKEY": self._key}, method="GET"
        )
        with urllib.request.urlopen(req, timeout=_TIMEOUT) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def get_balances(self) -> dict:
        return self._signed_get("/api/v3/account", {})

    def place_market_order(self, intent: OrderIntent) -> dict:
        """Place (or simulate) a Binance spot market order moving the position.

        In dry-run, returns a simulated acknowledgement and places NOTHING.
        In live mode, submits a market order for the given USDT notional.
        """
        if self.dry_run or not has_binance_keys():
            return {
                "status": "DRY_RUN",
                "intent": intent.__dict__,
                "note": "No order placed (paper mode).",
            }
        # Live order. Binance spot market BUYs can use quoteOrderQty (spend an
        # exact USDT amount); SELLs need base quantity = notional / last price.
        # Kept as a clearly-marked integration point so going live is a
        # conscious edit.
        raise NotImplementedError(
            "Live order placement is intentionally left as an explicit "
            "integration step. Implement the Binance POST /api/v3/order call "
            "here (market order; BUY via quoteOrderQty, SELL via computed base "
            "qty) only when you are ready to trade real money, and test with a "
            "tiny min-notional first."
        )


def make_client(venue: str, dry_run: bool = True):
    """Return the right exchange client for the configured venue."""
    if (venue or "").strip().lower().startswith("binance"):
        return BinanceClient(dry_run=dry_run)
    return CoinDCXClient(dry_run=dry_run)
