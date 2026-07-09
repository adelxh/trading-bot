import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json
import os
import time
import pickle
import requests
from datetime import datetime, timedelta
import pytz

# ── ML Model (loaded once at startup) ────────────────────────────────────────
_MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.pkl")

@st.cache_resource
def load_ml_model():
    if not os.path.exists(_MODEL_PATH):
        return None
    with open(_MODEL_PATH, "rb") as f:
        return pickle.load(f)

def ml_confidence(df_hourly, payload):
    """
    Given recent hourly candles and the model payload, return BUY probability (0–1).
    Returns None if model unavailable or features can't be computed.
    """
    if payload is None or len(df_hourly) < 25:
        return None
    try:
        d = df_hourly.copy()
        if isinstance(d.columns, pd.MultiIndex):
            d.columns = d.columns.get_level_values(0)

        def _rsi(s, p=14):
            delta = s.diff()
            gain = delta.clip(lower=0).rolling(p).mean()
            loss = (-delta.clip(upper=0)).rolling(p).mean()
            return 100 - (100 / (1 + gain / loss))

        d["EMA9"]  = d["Close"].ewm(span=9,  adjust=False).mean()
        d["EMA21"] = d["Close"].ewm(span=21, adjust=False).mean()
        d["RSI"]   = _rsi(d["Close"])
        tr = pd.concat([d["High"]-d["Low"],
                        (d["High"]-d["Close"].shift()).abs(),
                        (d["Low"] -d["Close"].shift()).abs()], axis=1).max(axis=1)
        d["ATR"]   = tr.rolling(14).mean()
        date_col   = d.index.date
        d["VWAP"]  = ((d["Close"] * d["Volume"]).groupby(date_col).cumsum()
                      / d["Volume"].groupby(date_col).cumsum())

        d["RSI_prev"]       = d["RSI"].shift(1)
        d["RSI_delta"]      = d["RSI"] - d["RSI_prev"]
        d["EMA9_slope"]     = d["EMA9"] - d["EMA9"].shift(1)
        d["price_vs_vwap"]  = (d["Close"] - d["VWAP"]) / d["VWAP"]
        d["price_vs_ema9"]  = (d["Close"] - d["EMA9"]) / d["EMA9"]
        d["vol_ratio"]      = d["Volume"] / d["Volume"].rolling(20).mean()
        d["candle_body"]    = (d["Close"] - d["Open"]) / d["ATR"]
        d["high_low_range"] = (d["High"] - d["Low"]) / d["ATR"]
        d["ema_cross"]      = (d["EMA9"] > d["EMA21"]).astype(int)
        d["above_vwap"]     = (d["Close"] > d["VWAP"]).astype(int)
        for lag in [1, 2]:
            d[f"RSI_lag{lag}"]         = d["RSI"].shift(lag)
            d[f"candle_body_lag{lag}"] = d["candle_body"].shift(lag)
            d[f"vol_ratio_lag{lag}"]   = d["vol_ratio"].shift(lag)

        d.dropna(inplace=True)
        if len(d) == 0:
            return None

        row = d[payload["features"]].iloc[[-1]].values
        row_scaled = payload["scaler"].transform(row)
        prob = payload["model"].predict_proba(row_scaled)[0][1]  # P(BUY)
        return round(float(prob), 3)
    except Exception:
        return None

# ── Telegram alerts ───────────────────────────────────────────────────────────
def _load_env():
    env = {}
    env_path = os.path.join(os.path.dirname(__file__), ".env")
    if os.path.exists(env_path):
        for line in open(env_path):
            line = line.strip()
            if line and "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip()
    return env

_ENV = _load_env()
TELEGRAM_TOKEN   = _ENV.get("TELEGRAM_TOKEN", "")
TELEGRAM_CHAT_ID = _ENV.get("TELEGRAM_CHAT_ID", "")

def send_telegram(message: str):
    """Fire-and-forget Telegram message. Silently fails if not configured."""
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        return
    try:
        url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
        requests.post(url, json={
            "chat_id": TELEGRAM_CHAT_ID,
            "text": message,
            "parse_mode": "HTML"
        }, timeout=5)
    except Exception:
        pass

REFRESH_INTERVAL = 30  # seconds
PORTFOLIO_FILE = "portfolio.json"
STARTING_CASH = 100_000.0
DEFAULT_TICKER = "XIU.TO"

# Market hours (ET)
MARKET_OPEN_HOUR  = 9
MARKET_OPEN_MIN   = 30
MARKET_CLOSE_HOUR = 16
MARKET_CLOSE_MIN  = 0

# ── Portfolio persistence ─────────────────────────────────────────────────────

def load_portfolio():
    if os.path.exists(PORTFOLIO_FILE):
        with open(PORTFOLIO_FILE) as f:
            return json.load(f)
    return {"cash": STARTING_CASH, "positions": {}, "trades": []}

def save_portfolio(p):
    with open(PORTFOLIO_FILE, "w") as f:
        json.dump(p, f, indent=2)

# ── Price helpers ─────────────────────────────────────────────────────────────

@st.cache_data(ttl=15)
def get_quote(ticker):
    t = yf.Ticker(ticker)
    info = t.fast_info
    return round(float(info.last_price), 2)

@st.cache_data(ttl=15)
def get_history(ticker, period, interval):
    t = yf.Ticker(ticker)
    return t.history(period=period, interval=interval)

# ── Market hours check ────────────────────────────────────────────────────────

def is_market_open():
    et = pytz.timezone("America/New_York")
    now = datetime.now(et)
    if now.weekday() >= 5:  # Saturday=5, Sunday=6
        return False
    t = now.time()
    open_t  = now.replace(hour=MARKET_OPEN_HOUR,  minute=MARKET_OPEN_MIN,  second=0).time()
    close_t = now.replace(hour=MARKET_CLOSE_HOUR, minute=MARKET_CLOSE_MIN, second=0).time()
    return open_t <= t < close_t

def market_status_str():
    et = pytz.timezone("America/New_York")
    now = datetime.now(et)
    if is_market_open():
        return "🟢 Market Open"
    if now.weekday() >= 5:
        return "🔴 Market Closed (Weekend)"
    t = now.time()
    open_t = now.replace(hour=MARKET_OPEN_HOUR, minute=MARKET_OPEN_MIN, second=0).time()
    if t < open_t:
        return f"🟡 Pre-Market (opens 9:30 ET)"
    return "🔴 After Hours"

# ── Strategy: VWAP + EMA 9 + RSI (day trading) ───────────────────────────────

def compute_indicators(df):
    df = df.copy()
    # EMA 9
    df["EMA9"] = df["Close"].ewm(span=9, adjust=False).mean()
    # VWAP (cumulative intraday)
    df["TP"]   = (df["High"] + df["Low"] + df["Close"]) / 3
    df["TPV"]  = df["TP"] * df["Volume"]
    df["VWAP"] = df["TPV"].cumsum() / df["Volume"].cumsum()
    # RSI 14
    delta = df["Close"].diff()
    gain  = delta.clip(lower=0).rolling(14).mean()
    loss  = (-delta.clip(upper=0)).rolling(14).mean()
    rs    = gain / loss.replace(0, 1e-9)
    df["RSI"] = 100 - (100 / (1 + rs))
    return df

SL_ATR_MULT = 0.5    # stop loss  = 0.5 × ATR
TP_ATR_MULT = 1.5    # take profit = 1.5 × ATR  (3:1 reward/risk)
ATR_PERIOD  = 14     # standard ATR period

def compute_atr(df, period=ATR_PERIOD):
    """True Range ATR on whatever candles are passed in."""
    high  = df["High"]
    low   = df["Low"]
    close = df["Close"].shift(1)
    tr    = pd.concat([
        high - low,
        (high - close).abs(),
        (low  - close).abs()
    ], axis=1).max(axis=1)
    return round(float(tr.rolling(period).mean().iloc[-1]), 4)

@st.cache_data(ttl=60)
def get_atr(ticker):
    """
    ATR from daily candles over 1 month — gives the true daily range,
    not intraday noise. Used to set TP and SL levels.
    """
    df = yf.Ticker(ticker).history(period="1mo", interval="1d")
    if len(df) < ATR_PERIOD + 1:
        return None
    return compute_atr(df)

def detect_realtime_reversal(df):
    """
    Scans the last 20 candles to catch a reversal as it forms.
    Needs 2 of 4 conditions — checks the SETUP (dip phase) and CONFIRMATION (bounce start).
    Returns (True, reason_str) or (False, None).
    """
    if len(df) < 20:
        return False, None

    w  = df.iloc[-20:]   # 20-candle context window
    c0 = w.iloc[-1]      # current candle
    c1 = w.iloc[-2]
    c2 = w.iloc[-3]

    signals = 0
    reasons = []

    # A. RSI dipped low in the last 20 bars and is now rising off the bottom
    rsi_vals   = w["RSI"].values
    rsi_min    = np.min(rsi_vals[:-2])          # lowest RSI in the dip
    rsi_min_i  = int(np.argmin(rsi_vals[:-2]))  # where the dip was
    rsi_rising = c0["RSI"] > c1["RSI"] and c1["RSI"] >= rsi_vals[rsi_min_i]
    if rsi_min < 45 and rsi_rising and c0["RSI"] - rsi_min >= 3:
        signals += 1
        reasons.append(f"RSI bouncing off {rsi_min:.0f} → {c0['RSI']:.0f}")

    # B. Price dipped below EMA9 for multiple candles, now back above
    dip_bars = sum(1 for i in range(len(w) - 5, len(w) - 1)
                   if w.iloc[i]["Close"] < w.iloc[i]["EMA9"])
    now_above = c0["Close"] > c0["EMA9"]
    if dip_bars >= 2 and now_above:
        signals += 1
        reasons.append(f"Price back above EMA9 after {dip_bars}-bar dip")

    # C. Swing low formed: price made a low then started higher lows
    lows = w["Low"].values
    swing_low_i = int(np.argmin(lows[:-3]))     # lowest point in last 20 (excluding last 3)
    higher_lows = lows[-2] > lows[-3] and lows[-1] > lows[-2]
    if swing_low_i < len(lows) - 4 and higher_lows:
        signals += 1
        reasons.append(f"Swing low @ ${lows[swing_low_i]:.2f}, higher lows forming")

    # D. Candle color shift: majority red in dip → current green with decent body
    recent_reds = sum(1 for i in range(-6, -1)
                      if w.iloc[i]["Close"] < w.iloc[i]["Open"])
    body_size   = abs(c0["Close"] - c0["Open"])
    avg_body    = w["Close"].std() * 0.3
    c0_green    = c0["Close"] > c0["Open"] and body_size >= avg_body
    if recent_reds >= 3 and c0_green:
        signals += 1
        reasons.append(f"{recent_reds} red candles → strong green candle")

    if signals >= 2:
        return True, " + ".join(reasons)
    return False, None


def get_signal(ticker, avg_cost=None):
    """
    Buy the dip on 1-minute candles.
    BUY  — realtime reversal (2 of 3 conditions) OR classic dip bounce,
            confirmed by EMA9 not still falling hard
    SELL — TP +$0.90, SL -$0.20, or overbought+fading
    """
    if not is_market_open():
        return None, None, None, None
    try:
        df = get_history(ticker, "1d", "1m")
        if len(df) < 20:
            return None, None, None, None
        df = compute_indicators(df)

        curr  = df.iloc[-1]
        prev  = df.iloc[-2]
        prev2 = df.iloc[-3]

        rsi   = curr["RSI"]
        price = curr["Close"]

        # ── Dynamic levels from ATR ───────────────────────────────────────
        atr         = get_atr(ticker)
        take_profit = round(TP_ATR_MULT * atr, 4) if atr else 1.50
        trail_dist  = round(SL_ATR_MULT  * atr, 4) if atr else 0.50
        # Trailing only activates once price is 1×ATR above entry (solidly in profit)
        trail_activation = round(atr, 4) if atr else 1.00

        # ── Sell logic if holding ─────────────────────────────────────────
        if avg_cost is not None:
            if isinstance(avg_cost, (list, tuple)):
                avg_cost, peak = avg_cost
            else:
                peak = avg_cost

            pnl_per_share = price - avg_cost

            # 1. Take profit — 1.5× ATR above entry
            if pnl_per_share >= take_profit:
                return "SELL", rsi, price, None

            # 2. Trailing stop — only activates after price clears 1× ATR above entry
            #    Once active, trail stop = peak − trail_dist, floor = entry (breakeven)
            if pnl_per_share >= trail_activation:
                raw_trail  = peak - trail_dist
                trail_stop = max(raw_trail, avg_cost)  # never below entry
                if price <= trail_stop:
                    return "SELL", rsi, price, None

            # 3. Hard stop — only fires if price drops 0.5× ATR below entry
            #    This is the only exit allowed before trailing activates
            if pnl_per_share <= -trail_dist:
                return "SELL", rsi, price, None

            # 4. Overbought + momentum fading (only if already in profit)
            if pnl_per_share > 0:
                ema_rolling_over = curr["EMA9"] < prev["EMA9"] and prev["EMA9"] < prev2["EMA9"]
                if rsi > 75 and ema_rolling_over:
                    return "SELL", rsi, price, None

        # ── ML model confidence check (hourly candles for context) ──────────
        ml_payload = load_ml_model()
        ml_conf = None
        if ml_payload:
            try:
                df_h = get_history(ticker, "60d", "1h")
                ml_conf = ml_confidence(df_h, ml_payload)
            except Exception:
                ml_conf = None
        ML_THRESHOLD = 0.50  # model must give ≥50% BUY probability

        # ── Real-time reversal (catches what's happening NOW) ─────────────
        reversal, rev_reason = detect_realtime_reversal(df)
        ema_not_crashing = curr["EMA9"] >= prev2["EMA9"]  # EMA not in freefall
        if reversal and ema_not_crashing:
            if ml_conf is None or ml_conf >= ML_THRESHOLD:
                conf_str = f" | ML {ml_conf*100:.0f}%" if ml_conf is not None else ""
                return "BUY", rsi, price, f"Reversal: {rev_reason}{conf_str}"

        # ── Classic dip bounce (original, kept as fallback) ───────────────
        rsi_bouncing   = prev["RSI"] < 38 and curr["RSI"] > prev["RSI"]
        near_vwap      = price <= curr["VWAP"] * 1.003
        ema_turning_up = curr["EMA9"] > prev["EMA9"]
        green_candle   = curr["Close"] > curr["Open"]
        if rsi_bouncing and (near_vwap or ema_turning_up) and green_candle:
            if ml_conf is None or ml_conf >= ML_THRESHOLD:
                dip_parts = []
                if near_vwap:
                    dip_parts.append("near VWAP")
                if ema_turning_up:
                    dip_parts.append("EMA9 turning up")
                dip_parts.append(f"RSI {prev['RSI']:.0f}→{curr['RSI']:.0f}")
                conf_str = f" | ML {ml_conf*100:.0f}%" if ml_conf is not None else ""
                return "BUY", rsi, price, "Dip bounce: " + " + ".join(dip_parts) + conf_str

        return None, rsi, price, None
    except Exception:
        return None, None, None, None

# ── Auto-trade runner ─────────────────────────────────────────────────────────

COOLDOWN_SECONDS = 5 * 60  # 5 minutes

def run_auto_trade(portfolio, ticker, position_pct=0.20):
    """
    position_pct: fraction of cash to deploy per buy signal (default 20%)
    Returns a log message or None.
    """
    pos = portfolio["positions"]

    # ── Limit sell check — fires before anything else ────────────────────
    limit_orders = st.session_state.get("limit_orders", {})
    if ticker in pos and ticker in limit_orders:
        lo = limit_orders[ticker]
        current_quote = get_quote(ticker)
        if current_quote >= lo["price"]:
            shares_to_sell = min(lo["shares"], pos[ticker]["shares"])
            ok, msg = execute_sell(portfolio, ticker, shares_to_sell, current_quote)
            if ok:
                st.session_state.limit_orders.pop(ticker, None)
                send_telegram(
                    f"<b>📌 LIMIT SELL TRIGGERED — {ticker}</b>\n"
                    f"Shares: {shares_to_sell}  @  <b>${current_quote:.2f}</b>\n"
                    f"Limit target was: ${lo['price']:.2f}\n"
                    f"Cash: ${portfolio['cash']:,.2f}"
                )
                return f"📌 Limit sell triggered: {shares_to_sell}x {ticker} @ ${current_quote:.2f}"

    # ── Cooldown check — block re-entry for 5 min after any sell ─────────
    cooldowns = st.session_state.get("cooldowns", {})
    if ticker not in pos and ticker in cooldowns:
        elapsed_since_sell = time.time() - cooldowns[ticker]
        if elapsed_since_sell < COOLDOWN_SECONDS:
            remaining = int((COOLDOWN_SECONDS - elapsed_since_sell) / 60)
            secs = int((COOLDOWN_SECONDS - elapsed_since_sell) % 60)
            return f"⏳ {ticker} cooldown — {remaining}m {secs}s remaining"

    # Update peak price for trailing stop
    if ticker in pos:
        current_quote = get_quote(ticker)
        peak = pos[ticker].get("peak_price", pos[ticker]["avg_cost"])
        if current_quote > peak:
            pos[ticker]["peak_price"] = current_quote
            save_portfolio(portfolio)

    avg_cost = (pos[ticker]["avg_cost"], pos[ticker].get("peak_price", pos[ticker]["avg_cost"])) \
               if ticker in pos else None
    signal, rsi, price, buy_reason = get_signal(ticker, avg_cost)

    if signal is None or price is None:
        return None

    if signal == "BUY" and ticker not in pos:
        budget = portfolio["cash"] * position_pct
        shares = int(budget // price)
        if shares < 1:
            return f"⚠️ {ticker}: BUY signal but not enough cash."
        cost = shares * price
        portfolio["cash"] -= cost
        pos[ticker] = {"shares": shares, "avg_cost": round(price, 4), "peak_price": round(price, 4)}
        # Check if a pattern contributed, append to buy_reason
        try:
            pdf  = get_history(ticker, "1d", "1m")
            pats = detect_patterns(pdf)
            bull = [p["name"] for p in pats if p["signal"] == "BUY"]
            pat_str = f" | {bull[0]}" if bull else ""
        except Exception:
            pat_str = ""
            bull = []
        if bull:
            buy_reason = (buy_reason + f" + {bull[0]}") if buy_reason else bull[0]
        final_reason = buy_reason or "dip bounce"
        portfolio["trades"].append({
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "action": "BUY", "ticker": ticker,
            "shares": shares, "price": price,
            "total": round(cost, 2), "auto": True,
            "buy_reason": final_reason,
            "pattern": bull[0] if bull else (buy_reason or "dip bounce")
        })
        save_portfolio(portfolio)
        log_msg = f"🤖 BUY {shares}x {ticker} @ ${price:.2f} | RSI {rsi:.1f} | {final_reason}"
        total_val = portfolio["cash"] + sum(
            pos[t]["shares"] * price for t in pos
        )
        send_telegram(
            f"<b>🟢 AUTO BUY — {ticker}</b>\n"
            f"Shares: {shares}  @  <b>${price:.2f}</b>\n"
            f"RSI: {rsi:.1f}\n"
            f"Reason: {final_reason}\n"
            f"Cost: ${cost:,.2f}\n"
            f"Cash left: ${portfolio['cash']:,.2f}"
        )
        return log_msg

    if signal == "SELL" and ticker in pos:
        shares     = pos[ticker]["shares"]
        entry      = pos[ticker]["avg_cost"]
        peak       = pos[ticker].get("peak_price", entry)
        pnl_share  = round(price - entry, 2)
        proceeds   = shares * price
        portfolio["cash"] += proceeds
        del pos[ticker]
        atr        = get_atr(ticker)
        tp_level   = round(TP_ATR_MULT * atr, 2) if atr else 1.50
        trail_dist = round(SL_ATR_MULT * atr, 2) if atr else 0.50
        trail_stop = round(max(peak - trail_dist, entry), 2)
        if pnl_share >= tp_level:
            reason = f"TP +${tp_level:.2f} (1.5×ATR)"
        elif price <= trail_stop and pnl_share >= 0:
            reason = f"Trail SL ${trail_stop:.2f} — locked ${pnl_share:+.2f}/share"
        elif pnl_share <= -trail_dist:
            reason = f"Hard SL −${trail_dist:.2f} (0.5×ATR)"
        else:
            reason = "signal"
        pnl_total = round(pnl_share * shares, 2)
        portfolio["trades"].append({
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "action": "SELL", "ticker": ticker,
            "shares": shares, "price": price,
            "total": round(proceeds, 2), "auto": True,
            "pnl": pnl_total, "reason": reason
        })
        save_portfolio(portfolio)
        # Start cooldown for this ticker
        if "cooldowns" not in st.session_state:
            st.session_state.cooldowns = {}
        st.session_state.cooldowns[ticker] = time.time()
        log_msg = f"🤖 SELL {shares}x {ticker} @ ${price:.2f} | {reason} | P&L ${pnl_total:+.2f}"
        emoji = "✅" if pnl_total >= 0 else "🛑"
        send_telegram(
            f"<b>{emoji} AUTO SELL — {ticker}</b>\n"
            f"Shares: {shares}  @  <b>${price:.2f}</b>\n"
            f"Reason: {reason}\n"
            f"Trade P&L: <b>${pnl_total:+,.2f}</b>\n"
            f"Cash: ${portfolio['cash']:,.2f}\n"
            f"⏳ Bot cooling down 5 min before re-entry"
        )
        return log_msg

    return None

# ── Pattern detection ────────────────────────────────────────────────────────

def detect_patterns(df):
    """
    Detects 5 chart patterns on the last ~60 candles.
    Returns list of dicts: {name, type, signal, reason, start_idx, end_idx, key_points}
    key_points: list of (timestamp, price, label) tuples for chart annotation
    """
    patterns = []
    if len(df) < 30:
        return patterns

    close  = df["Close"].values
    high   = df["High"].values
    low    = df["Low"].values
    idx    = df.index
    n      = len(df)
    window = min(60, n)
    seg    = slice(n - window, n)
    c, h, l = close[seg], high[seg], low[seg]
    ix       = idx[seg]

    def local_max(arr, w=5):
        peaks = []
        for i in range(w, len(arr) - w):
            if arr[i] == max(arr[i-w:i+w+1]):
                peaks.append(i)
        return peaks

    def local_min(arr, w=5):
        troughs = []
        for i in range(w, len(arr) - w):
            if arr[i] == min(arr[i-w:i+w+1]):
                troughs.append(i)
        return troughs

    peaks   = local_max(h)
    troughs = local_min(l)

    # ── 1. Head & Shoulders (Reversal — bearish) ──────────────────────────────
    if len(peaks) >= 3:
        for i in range(len(peaks) - 2):
            p1, p2, p3 = peaks[i], peaks[i+1], peaks[i+2]
            h1, h2, h3 = h[p1], h[p2], h[p3]
            # Head higher than both shoulders; shoulders roughly equal (±3%)
            if h2 > h1 and h2 > h3 and abs(h1 - h3) / h2 < 0.03:
                # Neckline: avg of troughs between shoulders
                mid_troughs = [t for t in troughs if p1 < t < p3]
                if mid_troughs:
                    neck = np.mean([l[t] for t in mid_troughs])
                    patterns.append({
                        "name": "Head & Shoulders",
                        "type": "Reversal",
                        "signal": "SELL",
                        "reason": "Exhaustion of buyers — head higher than both shoulders with neckline support",
                        "key_points": [
                            (ix[p1], h[p1], "L Shoulder"),
                            (ix[p2], h[p2], "Head"),
                            (ix[p3], h[p3], "R Shoulder"),
                        ],
                        "neckline": neck,
                        "start_idx": p1, "end_idx": p3,
                        "color": "#FF5252",
                    })
                    break

    # ── 2. Double Bottom (Reversal — bullish) ─────────────────────────────────
    if len(troughs) >= 2:
        for i in range(len(troughs) - 1):
            t1, t2 = troughs[i], troughs[i+1]
            l1, l2 = l[t1], l[t2]
            # Two lows roughly equal (±2%), separated by at least 8 bars
            if abs(l1 - l2) / ((l1 + l2) / 2) < 0.02 and (t2 - t1) >= 8:
                peak_between = [p for p in peaks if t1 < p < t2]
                if peak_between:
                    resistance = max(h[p] for p in peak_between)
                    patterns.append({
                        "name": "Double Bottom",
                        "type": "Reversal",
                        "signal": "BUY",
                        "reason": "Strong support found — two equal lows signal buyers absorbing sellers",
                        "key_points": [
                            (ix[t1], l[t1], "Bottom 1"),
                            (ix[t2], l[t2], "Bottom 2"),
                        ],
                        "resistance": resistance,
                        "start_idx": t1, "end_idx": t2,
                        "color": "#00C48C",
                    })
                    break

    # ── 3. Cup & Handle (Continuation — bullish) ──────────────────────────────
    if len(c) >= 40:
        left_rim  = max(c[:10])
        cup_floor = min(c[10:30])
        right_rim = max(c[30:40])
        depth     = left_rim - cup_floor
        # Rims roughly equal, floor at least 3% below
        if (abs(left_rim - right_rim) / left_rim < 0.03
                and depth / left_rim > 0.03
                and len(c) > 40):
            handle_low = min(c[40:])
            # Handle pulls back no more than 50% of cup depth
            if (right_rim - handle_low) < depth * 0.5:
                li = int(np.argmax(c[:10]))
                fi = int(np.argmin(c[10:30])) + 10
                ri = int(np.argmax(c[30:40])) + 30
                patterns.append({
                    "name": "Cup & Handle",
                    "type": "Continuation",
                    "signal": "BUY",
                    "reason": "Healthy consolidation — rounded base with shallow handle suggests continuation",
                    "key_points": [
                        (ix[li], c[li], "Left Rim"),
                        (ix[fi], c[fi], "Cup Floor"),
                        (ix[ri], c[ri], "Right Rim"),
                    ],
                    "start_idx": li, "end_idx": min(ri + 10, len(ix) - 1),
                    "color": "#00BFFF",
                })

    # ── 4. Bull Flag (Continuation — bullish) ────────────────────────────────
    if len(c) >= 20:
        # Pole: sharp rally in first half
        pole_gain = (max(c[:10]) - c[0]) / c[0]
        # Flag: tight downward channel in second half
        flag_high = max(c[10:20])
        flag_low  = min(c[10:20])
        flag_range = (flag_high - flag_low) / flag_high
        flag_drift = (c[19] - c[10]) / c[10]   # slight negative drift
        if pole_gain > 0.005 and flag_range < 0.015 and -0.01 < flag_drift < 0.002:
            pole_end = int(np.argmax(c[:10]))
            patterns.append({
                "name": "Bull Flag",
                "type": "Continuation",
                "signal": "BUY",
                "reason": "Brief pause in a rally — tight flag after strong pole suggests breakout coming",
                "key_points": [
                    (ix[0],        c[0],        "Pole Start"),
                    (ix[pole_end], c[pole_end], "Pole Top"),
                    (ix[19],       c[19],       "Flag End"),
                ],
                "flag_high": flag_high,
                "flag_low":  flag_low,
                "start_idx": 0, "end_idx": 19,
                "color": "#FFD700",
            })

    # ── 5. Symmetrical Triangle (Bilateral) ───────────────────────────────────
    if len(c) >= 20:
        # Fit lines to highs and lows over last 20 bars
        x20  = np.arange(20)
        hi20 = h[-20:]
        lo20 = l[-20:]
        m_h, _ = np.polyfit(x20, hi20, 1)
        m_l, _ = np.polyfit(x20, lo20, 1)
        # Converging: highs falling, lows rising
        if m_h < -0.02 and m_l > 0.02:
            tip_idx = min(n - 1, n - 20 + int(-(_ - _) / (m_h - m_l)) if (m_h - m_l) != 0 else n)
            patterns.append({
                "name": "Symmetrical Triangle",
                "type": "Bilateral",
                "signal": "WATCH",
                "reason": "Market indecision — converging highs and lows; breakout direction TBD",
                "key_points": [
                    (ix[-20], hi20[0],  "High Start"),
                    (ix[-1],  hi20[-1], "High End"),
                    (ix[-20], lo20[0],  "Low Start"),
                    (ix[-1],  lo20[-1], "Low End"),
                ],
                "upper_slope": (float(m_h), float(hi20[0])),
                "lower_slope": (float(m_l), float(lo20[0])),
                "start_idx": n - 20, "end_idx": n - 1,
                "color": "#FFA500",
            })

    return patterns


def draw_patterns(fig, df, patterns):
    """Annotate detected patterns onto the chart (row 1)."""
    if not patterns:
        return fig

    ix = df.index

    for pat in patterns:
        color = pat["color"]
        name  = pat["name"]
        si    = pat["start_idx"]
        ei    = pat["end_idx"]

        # Shaded region over the pattern span
        fig.add_vrect(
            x0=ix[si], x1=ix[min(ei, len(ix)-1)],
            fillcolor=color, opacity=0.07,
            line_width=0,
            row=1, col=1,
        )

        # Key-point markers + labels
        for (ts, price, label) in pat["key_points"]:
            fig.add_trace(go.Scatter(
                x=[ts], y=[price],
                mode="markers+text",
                marker=dict(color=color, size=10, symbol="diamond"),
                text=[label],
                textposition="top center",
                textfont=dict(color=color, size=10),
                name=name,
                showlegend=False,
                hovertemplate=f"<b>{name}</b><br>{label}: ${price:.2f}<extra></extra>",
            ), row=1, col=1)

        # Pattern-specific overlays
        if name == "Head & Shoulders" and "neckline" in pat:
            fig.add_hline(
                y=pat["neckline"], line_dash="dash", line_color=color,
                annotation_text="Neckline", annotation_position="right",
                row=1, col=1,
            )

        if name == "Double Bottom" and "resistance" in pat:
            fig.add_hline(
                y=pat["resistance"], line_dash="dash", line_color=color,
                annotation_text="Resistance", annotation_position="right",
                row=1, col=1,
            )

        if name == "Bull Flag":
            n_ix = len(ix)
            end  = min(ei, n_ix - 1)
            fig.add_shape(type="rect",
                x0=ix[si], x1=ix[end],
                y0=pat["flag_low"], y1=pat["flag_high"],
                line=dict(color=color, width=1, dash="dot"),
                fillcolor=color, opacity=0.08,
                row=1, col=1,
            )

        if name == "Symmetrical Triangle":
            m_h, b_h = pat["upper_slope"]
            m_l, b_l = pat["lower_slope"]
            n_pts = ei - si + 1
            xs = ix[si:ei+1]
            upper_line = [b_h + m_h * i for i in range(n_pts)]
            lower_line = [b_l + m_l * i for i in range(n_pts)]
            fig.add_trace(go.Scatter(
                x=list(xs) + list(xs[::-1]),
                y=upper_line + lower_line[::-1],
                fill="toself", fillcolor=f"rgba(255,165,0,0.07)",
                line=dict(color=color, width=1),
                name="Sym. Triangle", showlegend=False,
            ), row=1, col=1)

        # Pattern label at top of shaded region
        mid_x = ix[si + (ei - si) // 2]
        label_y = max(df["High"].iloc[si:ei+1]) * 1.002
        fig.add_annotation(
            x=mid_x, y=label_y,
            text=f"<b>{name}</b><br><i>{pat['type']}</i>",
            showarrow=False,
            font=dict(color=color, size=10),
            bgcolor="rgba(14,17,23,0.75)",
            bordercolor=color,
            borderwidth=1,
            row=1, col=1,
        )

    return fig

# ── Price forecast ───────────────────────────────────────────────────────────

def build_forecast(df, n_future, interval):
    """
    Three-layer forecast:
      1. Linear regression trend on last 30 candles
      2. Momentum adjustment from recent price velocity
      3. ±1 std-dev confidence band
    Returns (future_times, forecast_prices, upper_band, lower_band)
    """
    close = df["Close"].values
    lookback = min(30, len(close))
    recent = close[-lookback:]
    x = np.arange(lookback)

    # Linear regression
    coeffs = np.polyfit(x, recent, 1)
    slope, intercept = coeffs

    # Momentum: average candle-to-candle change over last 5 bars
    momentum = np.mean(np.diff(close[-6:])) if len(close) >= 6 else 0

    # Blend: 70% regression slope, 30% momentum
    blended_slope = 0.7 * slope + 0.3 * momentum

    # Residuals → std dev for confidence band
    fitted   = slope * x + intercept
    residuals = recent - fitted
    std_dev  = np.std(residuals)

    # Project forward
    last_price = close[-1]
    forecast   = [last_price + blended_slope * i for i in range(1, n_future + 1)]
    upper      = [p + 1.5 * std_dev for p in forecast]
    lower      = [p - 1.5 * std_dev for p in forecast]

    # Build future timestamps matching the chart interval
    interval_map = {
        "1m": timedelta(minutes=1),  "2m": timedelta(minutes=2),
        "5m": timedelta(minutes=5),  "15m": timedelta(minutes=15),
        "30m": timedelta(minutes=30),"1h": timedelta(hours=1),
        "1d": timedelta(days=1),
    }
    step = interval_map.get(interval, timedelta(minutes=1))
    last_ts = df.index[-1]
    # Strip timezone for arithmetic then re-attach
    if hasattr(last_ts, "tzinfo") and last_ts.tzinfo:
        tz = last_ts.tzinfo
        future_times = [last_ts + step * i for i in range(1, n_future + 1)]
    else:
        future_times = [last_ts + step * i for i in range(1, n_future + 1)]

    return future_times, forecast, upper, lower

# ── Chart ─────────────────────────────────────────────────────────────────────

def build_chart(ticker, period, interval, show_forecast=True, forecast_bars=30, entry_price=None, patterns=None, peak_price=None):
    df = get_history(ticker, period, interval)
    if df.empty:
        return None

    df = compute_indicators(df)

    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True,
        row_heights=[0.60, 0.20, 0.20],
        vertical_spacing=0.03,
        subplot_titles=("", "Volume", "RSI")
    )

    # Candlestick
    fig.add_trace(go.Candlestick(
        x=df.index, open=df["Open"], high=df["High"],
        low=df["Low"], close=df["Close"], name="Price",
        increasing_line_color="#00C48C", decreasing_line_color="#FF5252"
    ), row=1, col=1)

    # VWAP
    fig.add_trace(go.Scatter(
        x=df.index, y=df["VWAP"], name="VWAP",
        line=dict(color="#FFA500", width=2, dash="dot")
    ), row=1, col=1)

    # EMA 9
    fig.add_trace(go.Scatter(
        x=df.index, y=df["EMA9"], name="EMA 9",
        line=dict(color="#00BFFF", width=1.5)
    ), row=1, col=1)

    # ── TP / SL lines if holding ──────────────────────────────────────────────
    if entry_price is not None:
        _atr        = get_atr(ticker)
        _tp_off     = round(TP_ATR_MULT * _atr, 2) if _atr else 1.50
        _trail      = round(SL_ATR_MULT  * _atr, 2) if _atr else 0.50
        _activation = round(_atr, 2) if _atr else 1.00
        _peak       = peak_price if peak_price else entry_price
        _current    = df["Close"].iloc[-1]
        tp_level    = entry_price + _tp_off
        hard_sl     = entry_price - _trail
        trail_stop  = max(_peak - _trail, entry_price)

        # Take profit line — always shown
        fig.add_hline(y=tp_level, line_dash="dash", line_color="#00C48C",
                      annotation_text=f"TP ${tp_level:.2f} (+{_tp_off:.2f})",
                      annotation_position="right", row=1, col=1)

        # Entry line
        fig.add_hline(y=entry_price, line_dash="dot", line_color="#FFFFFF",
                      annotation_text=f"Entry ${entry_price:.2f}",
                      annotation_position="right", opacity=0.5, row=1, col=1)

        # Trailing stop — orange, only shown once activation threshold crossed
        if _current >= entry_price + _activation:
            fig.add_hline(y=trail_stop, line_dash="dash", line_color="#FF8C00",
                          annotation_text=f"Trail SL ${trail_stop:.2f}",
                          annotation_position="right", row=1, col=1)
        else:
            # Still waiting — show hard stop and activation target
            fig.add_hline(y=hard_sl, line_dash="dash", line_color="#FF5252",
                          annotation_text=f"Hard SL ${hard_sl:.2f} (-{_trail:.2f})",
                          annotation_position="right", row=1, col=1)
            fig.add_hline(y=entry_price + _activation, line_dash="dot", line_color="#FF8C00",
                          annotation_text=f"Trail activates @ ${entry_price + _activation:.2f}",
                          annotation_position="right", opacity=0.7, row=1, col=1)

    # ── Forecast ──────────────────────────────────────────────────────────────
    if show_forecast and len(df) >= 15:
        ft, fc, upper, lower = build_forecast(df, forecast_bars, interval)

        # Anchor the forecast line to the last real close
        anchor_x = [df.index[-1]] + ft
        anchor_fc = [df["Close"].iloc[-1]] + fc
        anchor_up = [df["Close"].iloc[-1]] + upper
        anchor_lo = [df["Close"].iloc[-1]] + lower

        # Confidence band (filled)
        fig.add_trace(go.Scatter(
            x=anchor_x + anchor_x[::-1],
            y=anchor_up + anchor_lo[::-1],
            fill="toself",
            fillcolor="rgba(160,82,255,0.12)",
            line=dict(color="rgba(0,0,0,0)"),
            name="Forecast Band",
            showlegend=True,
            hoverinfo="skip",
        ), row=1, col=1)

        # Forecast center line
        trend_color = "#00C48C" if fc[-1] >= df["Close"].iloc[-1] else "#FF5252"
        fig.add_trace(go.Scatter(
            x=anchor_x, y=anchor_fc,
            name="Forecast",
            line=dict(color=trend_color, width=2, dash="dash"),
        ), row=1, col=1)

        # Vertical divider at forecast start
        fig.add_vline(
            x=df.index[-1], line_dash="dot",
            line_color="rgba(255,255,255,0.25)", row=1, col=1
        )

    # Volume
    colors = ["#00C48C" if c >= o else "#FF5252"
              for c, o in zip(df["Close"], df["Open"])]
    fig.add_trace(go.Bar(
        x=df.index, y=df["Volume"], name="Volume",
        marker_color=colors, opacity=0.6, showlegend=False
    ), row=2, col=1)

    # RSI
    fig.add_trace(go.Scatter(
        x=df.index, y=df["RSI"], name="RSI",
        line=dict(color="#BB86FC", width=1.5), showlegend=False
    ), row=3, col=1)
    fig.add_hline(y=70, line_dash="dash", line_color="#FF5252", opacity=0.5, row=3, col=1)
    fig.add_hline(y=40, line_dash="dash", line_color="#888888", opacity=0.4, row=3, col=1)
    fig.add_hline(y=60, line_dash="dash", line_color="#888888", opacity=0.4, row=3, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color="#00C48C", opacity=0.5, row=3, col=1)

    # ── Pattern overlays ──────────────────────────────────────────────────────
    if patterns:
        fig = draw_patterns(fig, df, patterns)

    fig.update_layout(
        title=f"{ticker} — {period} | VWAP + EMA 9 + RSI + Patterns + Forecast",
        xaxis_rangeslider_visible=False,
        template="plotly_dark",
        height=620,
        margin=dict(l=10, r=10, t=50, b=10),
        legend=dict(orientation="h", y=1.06),
        paper_bgcolor="#0E1117",
        plot_bgcolor="#0E1117",
    )
    fig.update_yaxes(gridcolor="#1E2530")
    fig.update_yaxes(range=[0, 100], row=3, col=1)
    return fig

# ── Trade execution (manual) ──────────────────────────────────────────────────

def execute_buy(portfolio, ticker, shares, price):
    cost = shares * price
    if cost > portfolio["cash"]:
        return False, f"Insufficient cash. Need ${cost:,.2f}, have ${portfolio['cash']:,.2f}"
    portfolio["cash"] -= cost
    pos = portfolio["positions"]
    if ticker in pos:
        total_shares = pos[ticker]["shares"] + shares
        avg = (pos[ticker]["avg_cost"] * pos[ticker]["shares"] + cost) / total_shares
        pos[ticker] = {"shares": total_shares, "avg_cost": round(avg, 4)}
    else:
        pos[ticker] = {"shares": shares, "avg_cost": price}
    portfolio["trades"].append({
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "action": "BUY", "ticker": ticker,
        "shares": shares, "price": price, "total": round(cost, 2), "auto": False,
        "buy_reason": "Manual buy"
    })
    save_portfolio(portfolio)
    send_telegram(
        f"<b>🟢 MANUAL BUY — {ticker}</b>\n"
        f"Shares: {shares}  @  <b>${price:,.2f}</b>\n"
        f"Cost: ${cost:,.2f}\n"
        f"Cash left: ${portfolio['cash']:,.2f}"
    )
    return True, f"Bought {shares} share(s) of {ticker} @ ${price:,.2f}"

def execute_sell(portfolio, ticker, shares, price):
    pos = portfolio["positions"]
    if ticker not in pos or pos[ticker]["shares"] < shares:
        held = pos.get(ticker, {}).get("shares", 0)
        return False, f"Not enough shares. Holding {held}, tried to sell {shares}"
    entry     = pos[ticker]["avg_cost"]
    proceeds  = shares * price
    pnl_total = round((price - entry) * shares, 2)
    portfolio["cash"] += proceeds
    pos[ticker]["shares"] -= shares
    if pos[ticker]["shares"] == 0:
        del pos[ticker]
    portfolio["trades"].append({
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "action": "SELL", "ticker": ticker,
        "shares": shares, "price": price, "total": round(proceeds, 2),
        "auto": False, "pnl": pnl_total, "reason": "manual"
    })
    save_portfolio(portfolio)
    # Start 5-min cooldown on manual sell too
    if "cooldowns" not in st.session_state:
        st.session_state.cooldowns = {}
    st.session_state.cooldowns[ticker] = time.time()
    emoji = "✅" if pnl_total >= 0 else "🛑"
    send_telegram(
        f"<b>{emoji} MANUAL SELL — {ticker}</b>\n"
        f"Shares: {shares}  @  <b>${price:,.2f}</b>\n"
        f"Trade P&L: <b>${pnl_total:+,.2f}</b>\n"
        f"Cash: ${portfolio['cash']:,.2f}\n"
        f"⏳ Bot cooling down 5 min before re-entry"
    )
    return True, f"Sold {shares} share(s) of {ticker} @ ${price:,.2f}"

# ── Portfolio value ───────────────────────────────────────────────────────────

def get_portfolio_value(portfolio):
    total = portfolio["cash"]
    rows = []
    for ticker, data in portfolio["positions"].items():
        try:
            price = get_quote(ticker)
            mkt_val = price * data["shares"]
            cost_basis = data["avg_cost"] * data["shares"]
            pnl = mkt_val - cost_basis
            pnl_pct = (pnl / cost_basis * 100) if cost_basis else 0
            total += mkt_val
            rows.append({
                "Ticker": ticker,
                "Shares": data["shares"],
                "Avg Cost": f"${data['avg_cost']:,.2f}",
                "Current": f"${price:,.2f}",
                "Mkt Value": f"${mkt_val:,.2f}",
                "P&L": f"${pnl:+,.2f}",
                "P&L %": f"{pnl_pct:+.2f}%",
                "_pnl": pnl,
            })
        except Exception:
            rows.append({"Ticker": ticker, "Shares": data["shares"],
                         "Avg Cost": "–", "Current": "–",
                         "Mkt Value": "–", "P&L": "–", "P&L %": "–", "_pnl": 0})
    return total, rows

# ── App layout ────────────────────────────────────────────────────────────────

st.set_page_config(page_title="Paper Trading", page_icon="📈", layout="wide")

st.markdown("""
<style>
  .stButton>button { width:100%; border-radius:8px; font-weight:600; }
  .signal-buy  { color:#00C48C; font-weight:700; font-size:1.1em; }
  .signal-sell { color:#FF5252; font-weight:700; font-size:1.1em; }
  .signal-none { color:#888;    font-weight:600; }
</style>
""", unsafe_allow_html=True)

st.title("📈 Paper Trading Simulator")

# ── Auto-refresh countdown ────────────────────────────────────────────────────
if "last_refresh" not in st.session_state:
    st.session_state.last_refresh = time.time()
if "auto_trade_enabled" not in st.session_state:
    st.session_state.auto_trade_enabled = False
if "auto_log" not in st.session_state:
    st.session_state.auto_log = []
if "cooldowns" not in st.session_state:
    st.session_state.cooldowns = {}  # ticker -> timestamp of last sell

elapsed   = time.time() - st.session_state.last_refresh
remaining = max(0, REFRESH_INTERVAL - int(elapsed))

refresh_col, toggle_col = st.columns([3, 1])
with refresh_col:
    st.progress(
        int((elapsed % REFRESH_INTERVAL) / REFRESH_INTERVAL * 100),
        text=f"Auto-refreshing in {remaining}s"
    )
with toggle_col:
    if st.button("🔄 Refresh Now"):
        st.session_state.last_refresh = time.time()
        st.cache_data.clear()
        st.rerun()

# ── Load portfolio ────────────────────────────────────────────────────────────
if "portfolio" not in st.session_state:
    st.session_state.portfolio = load_portfolio()

portfolio = st.session_state.portfolio

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Trade")

    st.markdown(f"**{market_status_str()}**")

    ticker_input = st.text_input("Ticker Symbol", value=DEFAULT_TICKER).upper().strip()
    period_opts  = {"1D": ("1d","1m"), "5D": ("5d","5m"), "1M": ("1mo","1h"),
                    "3M": ("3mo","1d"), "6M": ("6mo","1d"), "1Y": ("1y","1d")}
    period_label = st.selectbox("Chart Period", list(period_opts.keys()), index=0)
    period, interval = period_opts[period_label]

    st.divider()

    # Live quote + current signal
    live_price = None
    if ticker_input:
        try:
            live_price = get_quote(ticker_input)
            st.metric("Live Price", f"${live_price:,.2f}")
            _atr = get_atr(ticker_input)
            if _atr:
                _tp = round(TP_ATR_MULT * _atr, 2)
                _sl = round(SL_ATR_MULT * _atr, 2)
                st.caption(f"ATR(14): ${_atr:.2f}  |  TP: +${_tp:.2f}  |  SL: -${_sl:.2f}")
        except Exception:
            st.error("Could not fetch price.")

        held_avg = portfolio["positions"].get(ticker_input, {}).get("avg_cost")
        sig, rsi_val, _, _buy_reason = get_signal(ticker_input, held_avg)
        rsi_str = f"{rsi_val:.1f}" if rsi_val else "–"

        # ML confidence (sidebar display)
        _ml_payload = load_ml_model()
        _ml_conf = None
        if _ml_payload:
            try:
                _df_h = get_history(ticker_input, "60d", "1h")
                _ml_conf = ml_confidence(_df_h, _ml_payload)
            except Exception:
                _ml_conf = None
        if _ml_conf is not None:
            bar_color = "#00C48C" if _ml_conf >= 0.55 else "#FFB300" if _ml_conf >= 0.45 else "#FF5252"
            st.markdown(
                f'<div style="background:#1a1f2e;border-left:3px solid {bar_color};padding:6px 10px;'
                f'border-radius:4px;font-size:0.85em;margin-bottom:4px">'
                f'🤖 ML Confidence: <b style="color:{bar_color}">{_ml_conf*100:.0f}%</b> BUY probability'
                f'</div>',
                unsafe_allow_html=True
            )
        elif _ml_payload is None:
            st.caption("⚠️ No model found — run `python3 train_model.py`")

        # Show live reversal conditions even when not yet BUY
        try:
            _df = get_history(ticker_input, "1d", "1m")
            if len(_df) >= 20:
                _df = compute_indicators(_df)
                rev_now, rev_reason = detect_realtime_reversal(_df)
            else:
                rev_now, rev_reason = False, None
        except Exception:
            rev_now, rev_reason = False, None

        if sig == "BUY":
            st.markdown(f'<div class="signal-buy">⬆ Signal: BUY &nbsp;|&nbsp; RSI {rsi_str}</div>', unsafe_allow_html=True)
            if rev_reason:
                st.markdown(f'<div style="background:#0d2b1a;border-left:3px solid #00C48C;padding:6px 10px;border-radius:4px;font-size:0.85em;margin-top:4px">✅ {rev_reason}</div>', unsafe_allow_html=True)
        elif sig == "SELL":
            st.markdown(f'<div class="signal-sell">⬇ Signal: SELL &nbsp;|&nbsp; RSI {rsi_str}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="signal-none">➡ Signal: HOLD &nbsp;|&nbsp; RSI {rsi_str}</div>', unsafe_allow_html=True)

        # Always show reversal box if forming — regardless of signal or market hours
        if rev_now:
            st.markdown(
                f'<div style="background:#1a1500;border-left:3px solid #FFD700;padding:8px 10px;'
                f'border-radius:4px;font-size:0.85em;margin-top:6px">'
                f'<b style="color:#FFD700">⚡ Reversal forming</b><br>{rev_reason}</div>',
                unsafe_allow_html=True
            )

        # Show cooldown status if active
        cooldowns = st.session_state.get("cooldowns", {})
        if ticker_input in cooldowns and ticker_input not in portfolio["positions"]:
            elapsed_cd = time.time() - cooldowns[ticker_input]
            if elapsed_cd < COOLDOWN_SECONDS:
                remaining_cd = int(COOLDOWN_SECONDS - elapsed_cd)
                mins, secs = divmod(remaining_cd, 60)
                st.markdown(
                    f'<div style="background:#1a1020;border-left:3px solid #BB86FC;padding:8px 10px;'
                    f'border-radius:4px;font-size:0.85em;margin-top:6px">'
                    f'<b style="color:#BB86FC">⏳ Cooldown active</b><br>'
                    f'Bot re-scans for new pattern in {mins}m {secs}s</div>',
                    unsafe_allow_html=True
                )

    st.divider()

    # ── Auto-trading toggle ───────────────────────────────────────────────────
    st.subheader("Auto-Trading")
    auto_enabled = st.toggle("Enable Auto-Trading", value=st.session_state.auto_trade_enabled)
    st.session_state.auto_trade_enabled = auto_enabled

    auto_tickers_raw = st.text_input("Watchlist (comma-separated)", value="XIU.TO")
    auto_tickers = [t.strip().upper() for t in auto_tickers_raw.split(",") if t.strip()]
    position_pct = st.slider("Position size (% of cash per trade)", 5, 50, 20) / 100

    if auto_enabled:
        if is_market_open():
            st.success("Bot is active — market is open")
        else:
            st.warning("Bot is on — waiting for market open (9:30 ET)")
    else:
        st.info("Bot is paused")

    st.divider()

    # ── Manual trading ────────────────────────────────────────────────────────
    st.subheader("Manual Trade")
    shares_input = st.number_input("Shares", min_value=1, max_value=10000, value=10, step=1)
    col1, col2 = st.columns(2)
    with col1:
        buy_btn = st.button("🟢 BUY", type="primary")
    with col2:
        sell_btn = st.button("🔴 SELL")

    if buy_btn and live_price:
        ok, msg = execute_buy(portfolio, ticker_input, shares_input, live_price)
        st.session_state.portfolio = portfolio
        st.success(msg) if ok else st.error(msg)

    if sell_btn and live_price:
        ok, msg = execute_sell(portfolio, ticker_input, shares_input, live_price)
        st.session_state.portfolio = portfolio
        st.success(msg) if ok else st.error(msg)

    st.divider()

    # ── Limit Sell ────────────────────────────────────────────────────────────
    st.subheader("Limit Sell")
    held_pos = portfolio["positions"].get(ticker_input)
    if held_pos:
        entry_price = held_pos["avg_cost"]
        st.caption(f"Holding {held_pos['shares']} shares @ ${entry_price:.2f} avg cost")
        limit_price = st.number_input(
            "Sell when price reaches ($)",
            min_value=0.01,
            value=round(entry_price + 0.10, 2),
            step=0.01,
            format="%.2f",
            key="limit_sell_price"
        )
        limit_shares = st.number_input(
            "Shares to sell",
            min_value=1,
            max_value=held_pos["shares"],
            value=held_pos["shares"],
            step=1,
            key="limit_sell_shares"
        )
        col_set, col_cancel = st.columns(2)
        with col_set:
            if st.button("📌 Set Limit", type="primary"):
                if "limit_orders" not in st.session_state:
                    st.session_state.limit_orders = {}
                st.session_state.limit_orders[ticker_input] = {
                    "price": limit_price,
                    "shares": limit_shares
                }
                st.success(f"Limit sell set: {limit_shares} shares @ ${limit_price:.2f}")
        with col_cancel:
            if st.button("❌ Cancel Limit"):
                if "limit_orders" in st.session_state:
                    st.session_state.limit_orders.pop(ticker_input, None)
                st.info("Limit order cancelled.")

        # Show active limit order
        limit_orders = st.session_state.get("limit_orders", {})
        if ticker_input in limit_orders:
            lo = limit_orders[ticker_input]
            st.markdown(
                f'<div style="background:#1a1f2e;border-left:3px solid #FFB300;padding:8px 12px;'
                f'border-radius:4px;font-size:0.9em;margin-top:6px">'
                f'📌 <b>Limit order active:</b> sell {lo["shares"]} shares when price ≥ '
                f'<b style="color:#FFB300">${lo["price"]:.2f}</b>'
                f'</div>',
                unsafe_allow_html=True
            )
    else:
        st.caption(f"No open position in {ticker_input} to set a limit sell on.")

    st.divider()

    if st.button("🗑 Reset Portfolio"):
        reset = {"cash": STARTING_CASH, "positions": {}, "trades": []}
        save_portfolio(reset)
        st.session_state.portfolio = reset
        st.session_state.auto_log  = []
        st.rerun()

# ── Run auto-trading on each refresh (market hours only) ─────────────────────
if st.session_state.auto_trade_enabled and elapsed >= REFRESH_INTERVAL and is_market_open():
    for at in auto_tickers:
        msg = run_auto_trade(portfolio, at, position_pct)
        if msg:
            st.session_state.auto_log.insert(0, f"{datetime.now().strftime('%H:%M:%S')} — {msg}")
    st.session_state.auto_log = st.session_state.auto_log[:50]  # keep last 50
    st.session_state.portfolio = portfolio

# ── Trigger refresh ───────────────────────────────────────────────────────────
if elapsed >= REFRESH_INTERVAL:
    st.session_state.last_refresh = time.time()
    st.cache_data.clear()
    st.rerun()

# ── Main content ──────────────────────────────────────────────────────────────
total_value, position_rows = get_portfolio_value(portfolio)
total_pnl = total_value - STARTING_CASH
pnl_pct   = (total_pnl / STARTING_CASH) * 100

m1, m2, m3, m4 = st.columns(4)
m1.metric("Portfolio Value",  f"${total_value:,.2f}")
m2.metric("Cash Available",   f"${portfolio['cash']:,.2f}")
m3.metric("Total P&L",        f"${total_pnl:+,.2f}", f"{pnl_pct:+.2f}%")
m4.metric("Open Positions",   len(portfolio["positions"]))

st.divider()

left, right = st.columns([2, 1])

with left:
    chart_title_col, fc_toggle_col, fc_bars_col = st.columns([2, 1, 1])
    with chart_title_col:
        st.subheader(f"{ticker_input} Chart")
    with fc_toggle_col:
        show_forecast = st.toggle("Show Forecast", value=True)
    with fc_bars_col:
        forecast_bars = st.slider("Forecast bars", 10, 60, 30, label_visibility="collapsed") if show_forecast else 30

    entry_price = portfolio["positions"].get(ticker_input, {}).get("avg_cost")
    peak_price  = portfolio["positions"].get(ticker_input, {}).get("peak_price")
    try:
        chart_df = get_history(ticker_input, period, interval)
        detected_patterns = detect_patterns(chart_df) if not chart_df.empty else []
        fig = build_chart(ticker_input, period, interval, show_forecast, forecast_bars, entry_price, detected_patterns, peak_price)
        if fig:
            st.plotly_chart(fig, use_container_width=True)
            if show_forecast:
                st.caption("⚠️ Forecast is based on linear regression + momentum — directional guidance only.")
        else:
            st.warning("No chart data available.")
    except Exception as e:
        st.error(f"Chart error: {e}")

    # Pattern summary cards
    if detected_patterns:
        st.markdown("#### Detected Patterns")
        pcols = st.columns(len(detected_patterns))
        for i, pat in enumerate(detected_patterns):
            sig_color = "#00C48C" if pat["signal"] == "BUY" else ("#FF5252" if pat["signal"] == "SELL" else "#FFA500")
            with pcols[i]:
                st.markdown(
                    f"""<div style="background:#1E2530;border-left:4px solid {pat['color']};
                    padding:10px;border-radius:6px;margin-bottom:6px">
                    <b style="color:{pat['color']}">{pat['name']}</b><br>
                    <span style="color:#aaa;font-size:0.85em">{pat['type']}</span><br>
                    <span style="color:{sig_color};font-weight:700">{pat['signal']}</span><br>
                    <span style="font-size:0.8em">{pat['reason']}</span>
                    </div>""",
                    unsafe_allow_html=True,
                )

with right:
    st.subheader("Open Positions")
    if position_rows:
        display_cols = ["Ticker", "Shares", "Avg Cost", "Current", "Mkt Value", "P&L", "P&L %"]
        df_pos = pd.DataFrame(position_rows)[display_cols]
        st.dataframe(df_pos, use_container_width=True, hide_index=True)
    else:
        st.info("No open positions.")

    st.subheader("Quick Stats")
    invested = total_value - portfolio["cash"]
    st.write(f"**Invested:** ${invested:,.2f}")
    st.write(f"**Cash %:** {(portfolio['cash']/total_value*100):.1f}%")
    st.write(f"**Invested %:** {(invested/total_value*100):.1f}%")

    # Auto-trading log
    if st.session_state.auto_log:
        st.subheader("Bot Activity")
        for entry in st.session_state.auto_log[:10]:
            st.caption(entry)

# ── Trade history ─────────────────────────────────────────────────────────────
st.divider()
st.subheader("Trade History")
if portfolio["trades"]:
    trades_rev = list(reversed(portfolio["trades"]))
    df_trades  = pd.DataFrame(trades_rev)
    df_trades["total"] = df_trades["total"].apply(lambda x: f"${x:,.2f}")
    df_trades["price"] = df_trades["price"].apply(lambda x: f"${x:,.2f}")
    df_trades["auto"] = df_trades.get("auto", pd.Series([False]*len(df_trades))).apply(
        lambda x: "🤖 Auto" if x else "👤 Manual"
    )
    if "reason" not in df_trades.columns:
        df_trades["reason"] = "–"
    else:
        df_trades["reason"] = df_trades["reason"].fillna("–")
    if "buy_reason" not in df_trades.columns:
        df_trades["buy_reason"] = "–"
    else:
        df_trades["buy_reason"] = df_trades["buy_reason"].fillna("–")
    if "pnl" not in df_trades.columns:
        df_trades["pnl"] = "–"
    else:
        df_trades["pnl"] = df_trades["pnl"].apply(lambda x: f"${x:+.2f}" if isinstance(x, (int, float)) else "–")
    df_trades = df_trades[["time","action","ticker","shares","price","total","auto","buy_reason","reason","pnl"]]
    df_trades.columns = ["Time", "Action", "Ticker", "Shares", "Price", "Total", "Type", "Buy Reason", "Sell Reason", "Trade P&L"]

    def color_action(val):
        color = "#00C48C" if val == "BUY" else "#FF5252"
        return f"color: {color}; font-weight: 600"

    styled = df_trades.style.applymap(color_action, subset=["Action"])
    st.dataframe(styled, use_container_width=True, hide_index=True)
else:
    st.info("No trades yet. Use the sidebar to place your first trade.")

# ── Keep countdown ticking ────────────────────────────────────────────────────
time.sleep(1)
st.rerun()
