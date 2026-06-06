"""Crypto OHLCV ingestion from CoinDCX - the same venue you'll trade on.

Why this exists (the user's premise): a crypto backtest is only honest if the
prices come from the exchange you actually execute on, in the quote currency
you settle in. So this pulls candles straight from CoinDCX's public market-data
API for INR pairs (BTC/INR, ETH/INR), caches them locally, fills/identifies
gaps, and hands back the *exact same clean shape* the rest of the platform
expects (a tz-naive UTC DatetimeIndex with float open/high/low/close/volume).

Design points
-------------
* **24x7 / UTC.** Crypto never closes. All timestamps are converted to UTC and
  stored tz-naive (so they compare/resample identically to the equity path).
  There is no session logic and no weekend skipping.
* **Caching.** Candles are cached as CSV under a local cache dir. Re-fetching
  only pulls the missing recent tail and merges - fast and offline-friendly.
* **Gap handling.** After assembly we check the bars against the expected UTC
  grid for the interval and report any holes (exchange outages, listing gaps).
  Prices are never forward-filled - a reported gap is honest; a fabricated bar
  is not.
* **No hard new dependency.** Uses urllib from the standard library for the
  public GET, so the platform still installs with the existing requirements.
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd

from .data import _finalise

# CoinDCX public candle endpoint. `pair` is the exchange "pair" code (see
# COINDCX_PAIRS), `interval` is one of SUPPORTED_INTERVALS.
_CANDLES_URL = "https://public.coindcx.com/market_data/candles"

# Friendly name -> CoinDCX pair code. "I-" is the INR (Indian) market; "B-" is
# the Binance-sourced USDT market (deeper history, but a USDT quote - use only
# if you accept the venue/quote mismatch vs trading INR on CoinDCX).
COINDCX_PAIRS: dict[str, str] = {
    "BTC/INR": "I-BTC_INR",
    "ETH/INR": "I-ETH_INR",
    "BTC/USDT": "B-BTC_USDT",
    "ETH/USDT": "B-ETH_USDT",
}

# CoinDCX candle intervals we expose. The platform focuses on 1h / 4h / 1d.
SUPPORTED_INTERVALS: list[str] = ["1h", "2h", "4h", "6h", "8h", "1d", "3d", "1w"]

# Approx pandas offset + bar length in minutes, per interval (for the gap grid).
_INTERVAL_MINUTES: dict[str, int] = {
    "1h": 60, "2h": 120, "4h": 240, "6h": 360, "8h": 480,
    "1d": 1440, "3d": 4320, "1w": 10080,
}

_CACHE_DIR = Path.home() / ".backtester_cache" / "crypto"
_HTTP_TIMEOUT = 30
_MAX_RETRIES = 3


@dataclass
class CryptoFetchResult:
    """The fetched frame plus an honest provenance/quality report."""

    df: pd.DataFrame
    pair_code: str
    interval: str
    source: str                      # human-readable provenance string
    rows: int
    span: tuple[pd.Timestamp, pd.Timestamp]
    expected_bars: int
    missing_bars: int                # holes vs the expected UTC grid
    from_cache: int                  # bars served from local cache
    fetched: int                     # bars pulled from the network this call
    notes: list[str] = field(default_factory=list)


# --- helpers ----------------------------------------------------------------
def resolve_pair(pair: str) -> str:
    """Map a friendly name (BTC/INR) to a CoinDCX pair code, or pass a code
    through unchanged (so power users can supply e.g. 'I-XRP_INR')."""
    p = pair.strip()
    if p in COINDCX_PAIRS:
        return COINDCX_PAIRS[p]
    # Accept "BTC-INR" / "btc/inr" style too.
    key = p.upper().replace("-", "/")
    if key in COINDCX_PAIRS:
        return COINDCX_PAIRS[key]
    return p  # assume it's already a CoinDCX pair code


def _cache_path(pair_code: str, interval: str) -> Path:
    safe = pair_code.replace("/", "_").replace("\\", "_")
    return _CACHE_DIR / f"{safe}__{interval}.csv"


def _to_ms(d: str | date | datetime | None) -> int | None:
    if d is None:
        return None
    if isinstance(d, datetime):
        dt = d if d.tzinfo else d.replace(tzinfo=timezone.utc)
        return int(dt.timestamp() * 1000)
    if isinstance(d, date):
        dt = datetime(d.year, d.month, d.day, tzinfo=timezone.utc)
        return int(dt.timestamp() * 1000)
    # string
    ts = pd.Timestamp(d)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    return int(ts.timestamp() * 1000)


def _http_get_json(url: str) -> list | dict:
    last_exc: Exception | None = None
    for attempt in range(_MAX_RETRIES):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "ai-strategy-backtester/1.0"}
            )
            with urllib.request.urlopen(req, timeout=_HTTP_TIMEOUT) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_exc = exc
            time.sleep(1.0 + attempt)  # simple backoff
    raise ValueError(
        f"CoinDCX request failed after {_MAX_RETRIES} tries: {last_exc}"
    )


def _candles_to_frame(rows: list[dict]) -> pd.DataFrame:
    """CoinDCX returns a list of {open,high,low,close,volume,time(ms)}."""
    if not rows:
        return pd.DataFrame(
            columns=["date", "open", "high", "low", "close", "volume"]
        )
    out = pd.DataFrame(rows)
    out["date"] = pd.to_datetime(out["time"], unit="ms", utc=True).dt.tz_convert(
        "UTC"
    ).dt.tz_localize(None)  # store tz-naive UTC, matching the equity path
    for col in ("open", "high", "low", "close", "volume"):
        out[col] = pd.to_numeric(out.get(col), errors="coerce")
    return out[["date", "open", "high", "low", "close", "volume"]]


_PAGE_LIMIT = 1000      # CoinDCX max candles per request
_MAX_PAGES = 60         # safety cap -> up to ~60k bars of history


def _fetch_window(pair_code: str, interval: str,
                  start_ms: int | None, end_ms: int | None,
                  limit: int = _PAGE_LIMIT) -> pd.DataFrame:
    url = f"{_CANDLES_URL}?pair={pair_code}&interval={interval}&limit={limit}"
    if start_ms is not None:
        url += f"&startTime={start_ms}"
    if end_ms is not None:
        url += f"&endTime={end_ms}"
    data = _http_get_json(url)
    if isinstance(data, dict):  # CoinDCX returns {"message": ...} on error
        raise ValueError(
            f"CoinDCX returned an error for pair '{pair_code}', interval "
            f"'{interval}': {data.get('message', data)}. Check the pair code "
            f"(INR pairs look like 'I-BTC_INR') and interval."
        )
    return _candles_to_frame(data)


def _fetch_history(pair_code: str, interval: str,
                   start_ms: int | None, end_ms: int | None) -> pd.DataFrame:
    """Fetch up to ~1000 most-recent candles up to `end`, paging backward while
    the window keeps moving.

    Note: CoinDCX's public candle endpoint serves only the most recent ~1000
    bars and (currently) ignores `endTime` for going further back, so this
    usually makes a single effective call. The loop is kept so that (a) it is
    future-proof if the endpoint starts honouring `endTime`, and (b) it stops
    cleanly (strictly-decreasing earliest timestamp) instead of looping. Deeper
    history is built over time by the local cache, which retains bars from
    earlier fetches as the live window rolls forward."""
    target_start = start_ms if start_ms is not None else 0
    cursor_end = end_ms  # None => most recent
    pages: list[pd.DataFrame] = []
    prev_earliest = None
    for _ in range(_MAX_PAGES):
        frame = _fetch_window(pair_code, interval, None, cursor_end)
        if frame.empty:
            break
        pages.append(frame)
        earliest_ms = int(pd.Timestamp(frame["date"].min()).timestamp() * 1000)
        if earliest_ms <= target_start:
            break                      # covered the requested range
        if prev_earliest is not None and earliest_ms >= prev_earliest:
            break                      # window didn't move back -> no more data
        prev_earliest = earliest_ms
        cursor_end = earliest_ms - 1
    if not pages:
        return pd.DataFrame(
            columns=["date", "open", "high", "low", "close", "volume"]
        )
    return pd.concat(pages, ignore_index=True)


def _load_cache(pair_code: str, interval: str) -> pd.DataFrame:
    path = _cache_path(pair_code, interval)
    if not path.exists():
        return pd.DataFrame(
            columns=["date", "open", "high", "low", "close", "volume"]
        )
    raw = pd.read_csv(path, parse_dates=["date"])
    return raw


def _save_cache(pair_code: str, interval: str, frame: pd.DataFrame) -> None:
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    frame.to_csv(_cache_path(pair_code, interval), index=False)


def _count_gaps(index: pd.DatetimeIndex, interval: str) -> tuple[int, int]:
    """Return (expected_bars, missing_bars) on the regular UTC grid."""
    step = _INTERVAL_MINUTES.get(interval)
    if step is None or len(index) < 2:
        return len(index), 0
    expected = pd.date_range(index[0], index[-1], freq=f"{step}min")
    expected_n = len(expected)
    missing = int(max(0, expected_n - len(index)))
    return expected_n, missing


# --- public entry point -----------------------------------------------------
def fetch_crypto_ohlcv(
    pair: str,
    interval: str = "1d",
    start: str | date | None = None,
    end: str | date | None = None,
    *,
    use_cache: bool = True,
    force_refresh: bool = False,
) -> CryptoFetchResult:
    """Fetch OHLCV for a CoinDCX `pair` over [start, end] at `interval`.

    Pulls from the local cache first (if enabled), fetches whatever is missing
    from CoinDCX, merges, dedupes, sorts, and reports gaps. The returned frame
    is the canonical clean shape (tz-naive UTC index, float OHLCV).
    """
    if interval not in SUPPORTED_INTERVALS:
        raise ValueError(
            f"Unsupported interval '{interval}'. Use one of: "
            f"{', '.join(SUPPORTED_INTERVALS)}."
        )
    pair_code = resolve_pair(pair)
    start_ms, end_ms = _to_ms(start), _to_ms(end)
    notes: list[str] = []

    cached = pd.DataFrame()
    if use_cache and not force_refresh:
        cached = _load_cache(pair_code, interval)

    cache_rows = len(cached)

    # Paginate backward from `end` to `start` (CoinDCX caps each call at ~1000
    # candles). Merged with any cache, this builds deep history for long
    # backtests.
    fresh = _fetch_history(pair_code, interval, start_ms, end_ms)
    fetched_rows = len(fresh)

    combined = pd.concat([cached, fresh], ignore_index=True)
    if combined.empty:
        raise ValueError(
            f"No candles returned for '{pair}' ({pair_code}) at {interval}. "
            f"The INR pair may be young or the pair code may be wrong."
        )

    # Concatenating with an empty cached frame can leave `date` as object dtype;
    # coerce back to datetime so the final index is a proper DatetimeIndex.
    combined["date"] = pd.to_datetime(combined["date"], errors="coerce")
    combined = (
        combined.dropna(subset=["date"])
        .sort_values("date")
        .drop_duplicates(subset="date", keep="last")
        .reset_index(drop=True)
    )

    # Persist the merged superset back to cache (full history, ignoring the
    # requested window) so future runs are faster.
    if use_cache:
        _save_cache(pair_code, interval, combined)

    # Now clip to the requested window for the returned frame.
    win = combined.copy()
    if start is not None:
        win = win[win["date"] >= pd.Timestamp(start_ms, unit="ms")]
    if end is not None:
        win = win[win["date"] <= pd.Timestamp(end_ms, unit="ms")]

    df = _finalise(win)  # shared cleaner: index, float coercion, >=30 rows

    expected_n, missing = _count_gaps(df.index, interval)
    if missing > 0:
        pct = missing / max(expected_n, 1)
        notes.append(
            f"{missing} missing bar(s) ({pct:.2%}) vs the expected {interval} "
            f"UTC grid - exchange outage or thin early history. Prices are NOT "
            f"fabricated; metrics use only the bars that exist."
        )

    # Honest history-depth warning: CoinDCX's public endpoint serves only the
    # most recent ~1000 bars per pair, so a long requested window may be
    # truncated at the front. The local cache grows this over time.
    step_min = _INTERVAL_MINUTES.get(interval)
    if start is not None and step_min:
        want_start = pd.Timestamp(start_ms, unit="ms")
        shortfall_bars = int((df.index[0] - want_start).total_seconds()
                             // (step_min * 60))
        if shortfall_bars > 1:
            notes.append(
                f"Available history starts {df.index[0].date()} - about "
                f"{shortfall_bars} {interval} bars later than requested. "
                f"CoinDCX serves only the most recent ~1000 bars per pair; the "
                f"local cache extends this as you re-fetch over time. For deeper "
                f"history now, use a USDT pair (e.g. BTC/USDT) or import a CSV."
            )

    served_from_cache = max(0, len(df) - fetched_rows) if cache_rows else 0
    source = (
        f"CoinDCX · {pair} ({pair_code}) · {interval} · "
        f"{df.index[0]} -> {df.index[-1]} UTC"
    )
    return CryptoFetchResult(
        df=df,
        pair_code=pair_code,
        interval=interval,
        source=source,
        rows=len(df),
        span=(df.index[0], df.index[-1]),
        expected_bars=expected_n,
        missing_bars=missing,
        from_cache=served_from_cache,
        fetched=fetched_rows,
        notes=notes,
    )
