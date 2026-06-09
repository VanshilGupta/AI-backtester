"""The 24x7 bot loop: closed-candle → signal → order → journal.

One tick does exactly this:
  1. Fetch recent closed candles for the pair/interval (UTC).
  2. Compute the strategy's target position for the latest closed bar.
  3. Diff against the position we currently hold (persisted state).
  4. Translate the delta into an INR order, enforcing the min-notional rule
     (the same one the backtest modelled). Apply the 1% TDS awareness on sells
     when estimating proceeds.
  5. Place the order (or simulate it in dry-run) and append to the journal.

Run it once per closed candle from cron/systemd (recommended — simplest and
crash-safe), or as a long-lived loop with `--loop`. See bot/README.md.

Usage:
    python -m bot.runner --config path/to/bot_config.json          # one tick
    python -m bot.runner --config path/to/bot_config.json --loop   # forever
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import time
from pathlib import Path

from .config import BotConfig
from .exchange import OrderIntent, make_client
from .strategy_runtime import StrategyRuntime

_INTERVAL_SECONDS = {
    "1h": 3600, "2h": 7200, "4h": 14400, "6h": 21600, "8h": 28800,
    "1d": 86400, "3d": 259200, "1w": 604800,
}

_JOURNAL_COLS = [
    "ts_utc", "bar_time", "close", "current_pos", "target_pos", "delta",
    "action", "notional_inr", "tds_estimate_inr", "status", "note",
]


def _resolve(base: Path, p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else base / path


def _load_state(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"position_fraction": 0.0, "last_bar_time": None}


def _save_state(path: Path, state: dict) -> None:
    path.write_text(json.dumps(state, indent=2, default=str), encoding="utf-8")


def _append_journal(path: Path, row: dict) -> None:
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=_JOURNAL_COLS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k) for k in _JOURNAL_COLS})


def tick(cfg: BotConfig, base_dir: Path) -> dict:
    """Run one decision cycle. Returns a journal row dict (also persisted)."""
    state_path = _resolve(base_dir, cfg.state_path)
    journal_path = _resolve(base_dir, cfg.journal_path)
    state = _load_state(state_path)

    client = make_client(cfg.venue, dry_run=cfg.dry_run)
    df, fetch = client.fetch_candles(cfg.pair, cfg.interval, cfg.warmup_bars)
    runtime = StrategyRuntime(cfg.strategy_code, cfg.max_position_fraction)
    sig = runtime.latest_signal(df)

    current = float(state.get("position_fraction", 0.0))
    target = sig.target
    delta = target - current

    # Estimate the order notional in INR. We deploy a fixed `capital_inr`, so a
    # fraction change of `delta` corresponds to |delta| * capital of trade value.
    notional = abs(delta) * cfg.capital_inr
    action = "hold"
    status = "skipped"
    note = ""
    tds_est = 0.0

    already_acted = state.get("last_bar_time") == str(sig.bar_time)
    if already_acted:
        note = "Already acted on this bar."
    elif delta == 0.0:
        note = "Target equals current position."
        status = "flat"
        state["last_bar_time"] = str(sig.bar_time)
    elif cfg.min_notional_inr > 0 and notional < cfg.min_notional_inr:
        note = (
            f"Order notional INR {notional:,.0f} below min "
            f"INR {cfg.min_notional_inr:,.0f} — skipped (same rule as backtest)."
        )
        status = "below_min"
        state["last_bar_time"] = str(sig.bar_time)
    else:
        side = "buy" if delta > 0 else "sell"
        action = side
        if side == "sell":
            tds_est = notional * cfg.tds_pct / 100.0  # 1% TDS on sale value
        intent = OrderIntent(
            side=side, pair_code=cfg.pair_code, quote_amount_inr=notional,
            reason=f"move {current:+.2f} -> {target:+.2f}",
        )
        ack = client.place_market_order(intent)
        status = ack.get("status", "UNKNOWN")
        note = ack.get("note", "")
        # On a successful (or simulated) fill, advance our state.
        state["position_fraction"] = target
        state["last_bar_time"] = str(sig.bar_time)

    _save_state(state_path, state)
    row = {
        "ts_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "bar_time": str(sig.bar_time),
        "close": round(sig.close, 4),
        "current_pos": round(current, 4),
        "target_pos": round(target, 4),
        "delta": round(delta, 4),
        "action": action,
        "notional_inr": round(notional, 2),
        "tds_estimate_inr": round(tds_est, 2),
        "status": status,
        "note": note,
    }
    _append_journal(journal_path, row)
    if fetch.notes:
        for n in fetch.notes:
            print(f"[data] {n}")
    _q = cfg.quote_ccy or "INR"
    print(
        f"[{row['ts_utc']}] bar {row['bar_time']} close {row['close']} | "
        f"{current:+.2f} -> {target:+.2f} | {action} {status} "
        f"(notional {_q} {row['notional_inr']:,.0f}, TDS est {_q} "
        f"{row['tds_estimate_inr']:,.0f}) {note}"
    )
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description="Crypto strategy bot (CoinDCX).")
    ap.add_argument("--config", required=True, help="Path to bot_config.json")
    ap.add_argument("--loop", action="store_true",
                    help="Run forever, sleeping one interval between ticks.")
    args = ap.parse_args()

    cfg_path = Path(args.config).resolve()
    cfg = BotConfig.load(cfg_path)
    base_dir = cfg_path.parent

    mode = "DRY-RUN (paper)" if cfg.dry_run else "LIVE"
    print(f"=== Bot start | {cfg.strategy_name} | {cfg.venue} | "
          f"{cfg.pair} {cfg.interval} | {mode} ===")
    if not cfg.dry_run:
        print("!! LIVE MODE — real orders will be attempted. Ctrl+C to abort. !!")

    if not args.loop:
        tick(cfg, base_dir)
        return

    period = _INTERVAL_SECONDS.get(cfg.interval, 14400)
    while True:
        try:
            tick(cfg, base_dir)
        except Exception as exc:  # keep the loop alive across transient errors
            print(f"[error] tick failed: {exc}")
        time.sleep(period)


if __name__ == "__main__":
    main()
