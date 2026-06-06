"""Crypto trading bot — runs a backtested strategy live (or paper) 24x7.

Parity is the whole point: the bot loads the *exact same* `generate_signals`
code you backtested, computes the signal on closed UTC candles from the *same*
exchange (CoinDCX), and sizes orders with the *same* min-notional rule. What
you tested is what runs.

Safety: the bot defaults to **dry-run (paper)**. It will not place a real order
unless you explicitly set `dry_run: false` in the config AND provide API keys
via environment variables. See bot/README.md.
"""
