# Crypto Trading Bot (CoinDCX / Binance)

Runs a strategy you backtested in the app, live or on paper, 24×7. It is built
around one principle: **parity** — the bot uses the exact same `generate_signals`
code, the same closed-candle data from the same exchange, and the same
min-notional rule that the backtest used. What you tested is what trades.

**Two venues, one bot.** The exported config carries a `venue` field and the
runner routes automatically:

| Venue | Quote | Fees | GST | TDS | Data | Min notional |
|---|---|---|---|---|---|---|
| **CoinDCX** | INR | 0.5% / side | 18% on fee | 1% withheld on every sell | INR pairs, ~1000-bar history | ~₹200 |
| **Binance** | USDT | 0.1% / side (0.075% with BNB) | none | 1% owed but **not** withheld — self-deposit | USDT pairs, full history | ~10 USDT |

> **Default is paper (dry-run).** No real order is ever placed unless you set
> `"dry_run": false` in the config **and** provide API keys in the environment.
> Start in paper mode for at least a few weeks.

---

## 1. Export a strategy from the app

In the Streamlit app, switch **Market → Crypto**, pick the **venue** (CoinDCX
INR or Binance USDT), build and backtest a strategy you're happy with, then open
**"📦 Export to bot"** and download `bot_config.json`. It contains the venue,
strategy code, pair, interval, capital, the crypto cost model, and the
min-notional rule — everything the bot needs.

## 2. Run it (paper mode)

From the project root:

```bash
# one decision cycle (recommended: drive from cron, see below)
python -m bot.runner --config /path/to/bot_config.json

# or a long-lived loop (sleeps one interval between ticks)
python -m bot.runner --config /path/to/bot_config.json --loop
```

Each tick prints what it decided and appends a row to `bot_journal.csv`
(next to the config). It also writes `bot_state.json` so it remembers the
current position across restarts and never double-acts on the same candle.

## 3. Going live (only after paper works)

1. Create API keys (trading enabled) for your venue. **Never commit them.**
2. Export them in the bot's environment:
   ```bash
   # CoinDCX route
   export COINDCX_API_KEY="..."
   export COINDCX_API_SECRET="..."
   # Binance route
   export BINANCE_API_KEY="..."
   export BINANCE_API_SECRET="..."
   ```
3. Set `"dry_run": false` in `bot_config.json`.
4. Implement the marked integration point in `bot/exchange.py`
   (`place_market_order`): for CoinDCX, the `/orders/create` call (INR notional
   → base quantity at the latest price); for Binance, `POST /api/v3/order`
   (market BUY via `quoteOrderQty`, SELL via computed base qty). Both are
   intentionally left as explicit edits so going live is a conscious act, not an
   accident.
5. Start with a **tiny** `capital_inr` (the quote-currency amount — INR or USDT)
   and a realistic `min_notional_inr`.

## 4. Deploy on a cheap VPS (24×7)

Crypto trades around the clock, so the bot should too. The crash-safe pattern is
**cron driving one tick per closed candle** (no long-lived process to babysit):

```cron
# 4h candles close at 00:00, 04:00, 08:00, ... UTC. Fire a minute after close
# so the candle is final. (Set the server clock to UTC.)
1 0,4,8,12,16,20 * * *  cd /opt/backtester && /usr/bin/python -m bot.runner --config /opt/backtester/bot_config.json >> /opt/backtester/bot.log 2>&1
```

For 1d, fire once a day a minute after 00:00 UTC. For a long-lived alternative,
use a `systemd` service running `--loop` with `Restart=always`.

## 5. Parity checklist (live == backtest)

- **Same code** — the bot compiles the exported `generate_signals` in the same
  AST sandbox; it does not re-implement anything. ✓ (automatic)
- **Same data venue & quote** — the venue and quote currency from the backtest
  (CoinDCX/INR or Binance/USDT), UTC candles. ✓
- **Closed candles only** — the bot reads the signal off the last *closed* bar
  and acts immediately, the live equivalent of the backtest's 1-bar lag. ✓
- **Same min-notional** — sub-minimum rebalances are skipped, exactly as in the
  backtest's execution layer. ✓
- **TDS** — the journal logs an estimated 1% TDS on every sell so your live
  cost drag is visible and comparable to the backtest's cost report.
- **Costs you must still watch live:** real fills include real slippage and the
  exact fee tier of your account. Compare the journal's realised fills against
  the backtest's modelled costs periodically and re-tune the cost model if they
  drift.

## 6. Files

| File | Purpose |
|---|---|
| `config.py` | `BotConfig` dataclass + JSON load/save (the app exports this). |
| `exchange.py` | CoinDCX **and** Binance clients (`make_client` routes by venue): public candles (reuse `core.crypto_data`), signed order placement (guarded; paper by default). |
| `strategy_runtime.py` | Loads & sandboxes the strategy code, returns the latest closed-bar signal. |
| `runner.py` | The tick loop: signal → diff → min-notional → order → journal. |

## 7. Safety notes

- The bot will refuse to place live orders without keys, even if `dry_run` is
  false (it falls back to a logged dry-run acknowledgement).
- Keep `capital_inr` small until you have weeks of paper/live parity.
- This is software for your own authorized account. Test thoroughly; markets and
  exchanges fail in ways backtests don't model.
