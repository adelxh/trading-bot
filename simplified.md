# Paper Trading Bot — Simplified Guide

A beginner-friendly explanation of how this project works. No finance background needed.

## What This App Actually Is

- A **Streamlit** web dashboard that runs locally in your browser
- Simulates buying and selling a stock/ETF (default: `XIU.TO`) with **fake money** (starts at $100,000)
- No real trades ever happen — it's a sandbox for testing a trading strategy
- Can run fully automatically ("auto-trading") or you can click buy/sell yourself

## The Three Main Files

- **`app.py`** — the whole dashboard: fetches prices, draws charts, decides buy/sell signals, executes trades
- **`train_model.py`** — a separate script you run occasionally to train the ML model used by `app.py`
- **`portfolio.json`** — where your fake cash, open positions, and trade history are saved between runs

## Where the Data Comes From

- All prices come from **Yahoo Finance**, via the `yfinance` Python library
- Two kinds of candles (bars of price data) are pulled:
  - **1-minute candles** — for today's session, used to generate live buy/sell signals
  - **1-hour candles** (last 60 days) — used as input to the ML model
- Prices are cached for 15 seconds so the app doesn't spam Yahoo Finance on every refresh
- The whole page auto-refreshes every 30 seconds while it's open

## The Indicators (the "vocabulary" the bot uses to read price)

- **VWAP** — Volume Weighted Average Price. The "fair value" for the day so far.
- **EMA9** — a fast-moving average (9 periods) that shows short-term trend direction.
- **RSI (14)** — a 0–100 score. Below ~30–40 = "oversold" (maybe due to bounce). Above ~70–75 = "overbought" (maybe due to drop).
- **ATR (14)** — Average True Range. Measures how much the price *typically* moves in a day. Used to size stop-losses/take-profits so they scale with volatility instead of being a fixed dollar amount.

## How a BUY Signal Is Decided

1. **Reversal scan** — looks at the last 20 one-minute candles for at least **2 of these 4** clues:
   - RSI dropped low and is now climbing back up
   - Price dipped below EMA9 for a few candles, then reclaimed it
   - A "swing low" formed and price has made higher lows since
   - Several red candles followed by one strong green candle
2. **Fallback: classic dip-bounce** — simpler backup check: RSI was oversold and turning up, price is near VWAP or EMA9 is turning up, and the current candle is green
3. **ML model double-check** — before actually buying, the bot asks the trained model: *"given these exact indicator values, what's the probability this trade is profitable?"*
   - If the model says **less than 50%**, the buy is blocked — even if the pattern looked good
4. **Chart pattern bonus** — if a bullish chart pattern (see below) is also present, it gets added to the trade's logged reason, just for context

> Think of it like three independent checks stacked on top of each other: rules → ML sanity check → optional pattern confirmation.

## The Machine Learning Model (`train_model.py`)

- This is a separate script — **you run it manually**, it's not run automatically by the app
- What it does, step by step:
  1. Downloads ~2 years of hourly price history
  2. Calculates ~17 features from it (RSI, EMA slope, distance from VWAP, volume spikes, candle shape, etc.)
  3. Labels every historical candle: was it a **good buy**? (price rose ≥0.3% within the next 3 candles → label = BUY)
  4. Trains a **Random Forest classifier** (a common, beginner-friendly ML model made of many decision trees)
  5. Saves everything (model + scaler + feature list) into `model.pkl`
- `app.py` loads that `model.pkl` file at startup and uses it purely as a **filter**, not the primary decision-maker
- **Re-run `train_model.py` periodically** (e.g. weekly) to keep the model up to date with recent price behavior

## Chart Patterns It Looks For

The bot scans recent candles for 5 classic chart patterns and draws them right on the chart:

| Pattern | Type | Meaning |
|---|---|---|
| Head & Shoulders | Bearish reversal | Buyers running out of steam |
| Double Bottom | Bullish reversal | Strong support, buyers stepping in |
| Cup & Handle | Bullish continuation | Healthy pause before continuing up |
| Bull Flag | Bullish continuation | Quick breather after a sharp rally |
| Symmetrical Triangle | Indecision | Market coiling, breakout direction unknown |

These are supporting evidence shown in the UI — they don't override the core signal logic.

## How Selling Works (Automatic Exit Rules)

Once a position is open, exits are fully rule-based:

- **Take profit** — exit when price is up `1.5 × ATR` from entry
- **Trailing stop** — only turns on once price is up a full `1 × ATR` from entry; then it follows the highest price seen, staying `0.5 × ATR` behind it, but **never drops below your entry price** (so a winner can't turn into a loser)
- **Hard stop-loss** — exit if price falls `0.5 × ATR` below entry (this is the safety net before the trailing stop activates)
- **Overbought exhaustion exit** — if RSI is above 75 *and* the EMA9 is rolling over while you're in profit, exit early even if no price target was hit

After any sell, there's a **5-minute cooldown** before the bot will buy that same ticker again — this avoids immediately re-entering on noisy signals right after closing a trade.

## How the Program Starts Up

1. You run it from the terminal: `streamlit run app.py`
2. On startup it:
   - Loads your saved portfolio from `portfolio.json` (or starts fresh with $100,000 if the file doesn't exist)
   - Loads `model.pkl` if it exists (skips ML filtering if it doesn't)
   - Reads a `.env` file for a Telegram bot token + chat ID (optional — used to send you push notifications)
3. In the sidebar you can:
   - Type in a ticker symbol and pick a chart timeframe
   - See the live price, current signal (BUY/SELL/HOLD), and ML confidence %
   - Flip on **Auto-Trading** to let the bot manage a whole watchlist by itself
   - Adjust position size (% of cash risked per trade)

## Notifications

- If a `.env` file with Telegram credentials is present, the bot sends you a Telegram message on every:
  - Auto buy
  - Auto sell
  - Limit order trigger
- If no `.env`/Telegram config is set up, this silently does nothing — no errors, no crash

## TL;DR

```
Yahoo Finance (data)
   → VWAP + EMA9 + RSI + ATR (core rules)
   → Random Forest ML model (sanity-check filter)
   → Chart pattern detector (supporting evidence)
   → ATR-based stops (risk management)
   → Streamlit dashboard (the UI you actually see)
```

All of this trades **fake money only** — it's a strategy sandbox, not a live trading system.
