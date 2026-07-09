"""
train_model.py — XIU.TO ML Signal Trainer
==========================================
Fetches up to 2 years of hourly XIU.TO data, engineers features from the
same indicators the bot uses (RSI, EMA9, VWAP deviation, ATR, volume),
labels each candle as BUY (1) or HOLD (0) based on whether price rises by
at least 0.3% within the next 3 candles, trains a Random Forest classifier,
and saves model.pkl.

Run this before starting the bot:
    python3 train_model.py

Re-run weekly to keep the model fresh.
"""

import yfinance as yf
import pandas as pd
import numpy as np
import pickle
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import classification_report, precision_score
from sklearn.preprocessing import StandardScaler

TICKER       = "XIU.TO"
MODEL_PATH   = os.path.join(os.path.dirname(__file__), "model.pkl")
FORWARD_BARS = 3       # look N candles ahead to determine if trade is profitable
MIN_GAIN_PCT = 0.003   # minimum gain to label as BUY (0.3%)

# ── Fetch data ────────────────────────────────────────────────────────────────

print(f"Fetching {TICKER} hourly data (up to 2 years)...")
df = yf.download(TICKER, period="730d", interval="1h", auto_adjust=True, progress=False)
df.dropna(inplace=True)
print(f"  Got {len(df)} hourly candles")

if len(df) < 200:
    print("Not enough data to train. Need at least 200 candles.")
    exit(1)

# Flatten MultiIndex columns if present (yfinance sometimes returns them)
if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)

# ── Feature engineering ───────────────────────────────────────────────────────

def compute_rsi(series, period=14):
    delta = series.diff()
    gain  = delta.clip(lower=0).rolling(period).mean()
    loss  = (-delta.clip(upper=0)).rolling(period).mean()
    rs    = gain / loss
    return 100 - (100 / (1 + rs))

def compute_atr(df, period=14):
    high, low, close = df["High"], df["Low"], df["Close"]
    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low  - close.shift()).abs()
    ], axis=1).max(axis=1)
    return tr.rolling(period).mean()

print("Engineering features...")

df["EMA9"]  = df["Close"].ewm(span=9,  adjust=False).mean()
df["EMA21"] = df["Close"].ewm(span=21, adjust=False).mean()
df["RSI"]   = compute_rsi(df["Close"])
df["ATR"]   = compute_atr(df)

# VWAP (reset daily)
df["Date"]  = df.index.date
df["VWAP"]  = (
    (df["Close"] * df["Volume"]).groupby(df["Date"]).cumsum()
    / df["Volume"].groupby(df["Date"]).cumsum()
)
df.drop(columns=["Date"], inplace=True)

# Derived features
df["RSI_prev"]       = df["RSI"].shift(1)
df["RSI_delta"]      = df["RSI"] - df["RSI_prev"]
df["EMA9_slope"]     = df["EMA9"] - df["EMA9"].shift(1)
df["price_vs_vwap"]  = (df["Close"] - df["VWAP"]) / df["VWAP"]   # % deviation from VWAP
df["price_vs_ema9"]  = (df["Close"] - df["EMA9"]) / df["EMA9"]
df["vol_ratio"]      = df["Volume"] / df["Volume"].rolling(20).mean()  # volume spike ratio
df["candle_body"]    = (df["Close"] - df["Open"]) / df["ATR"]          # body size in ATR units
df["high_low_range"] = (df["High"] - df["Low"]) / df["ATR"]
df["ema_cross"]      = (df["EMA9"] > df["EMA21"]).astype(int)
df["above_vwap"]     = (df["Close"] > df["VWAP"]).astype(int)

# Lag features (1 and 2 bars back)
for lag in [1, 2]:
    df[f"RSI_lag{lag}"]        = df["RSI"].shift(lag)
    df[f"candle_body_lag{lag}"] = df["candle_body"].shift(lag)
    df[f"vol_ratio_lag{lag}"]   = df["vol_ratio"].shift(lag)

# ── Label: did price rise >= MIN_GAIN_PCT within next FORWARD_BARS candles? ──

future_max = df["High"].shift(-1).rolling(FORWARD_BARS).max().shift(-(FORWARD_BARS - 1))
df["label"] = ((future_max - df["Close"]) / df["Close"] >= MIN_GAIN_PCT).astype(int)

# ── Drop NaN rows ─────────────────────────────────────────────────────────────

df.dropna(inplace=True)
print(f"  Clean dataset: {len(df)} rows | BUY labels: {df['label'].sum()} ({df['label'].mean()*100:.1f}%)")

# ── Train / test split (time-series safe — no shuffling) ─────────────────────

FEATURES = [
    "RSI", "RSI_prev", "RSI_delta",
    "EMA9_slope", "price_vs_vwap", "price_vs_ema9",
    "vol_ratio", "candle_body", "high_low_range",
    "ema_cross", "above_vwap",
    "RSI_lag1", "candle_body_lag1", "vol_ratio_lag1",
    "RSI_lag2", "candle_body_lag2", "vol_ratio_lag2",
]

X = df[FEATURES].values
y = df["label"].values

split = int(len(X) * 0.8)
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# Scale
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)

# ── Train Random Forest ───────────────────────────────────────────────────────

print("Training Random Forest...")
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=8,
    min_samples_leaf=20,
    class_weight="balanced",   # handles imbalanced BUY/HOLD ratio
    random_state=42,
    n_jobs=-1
)
model.fit(X_train, y_train)

# ── Evaluate ──────────────────────────────────────────────────────────────────

y_pred = model.predict(X_test)
precision = precision_score(y_test, y_pred, zero_division=0)
print(f"\n=== Test Set Performance ===")
print(classification_report(y_test, y_pred, target_names=["HOLD", "BUY"], zero_division=0))

# Feature importance
importances = sorted(zip(FEATURES, model.feature_importances_), key=lambda x: -x[1])
print("Top 5 most predictive features:")
for feat, imp in importances[:5]:
    print(f"  {feat:25s} {imp*100:.1f}%")

# ── Save model + scaler + feature list ───────────────────────────────────────

payload = {
    "model":    model,
    "scaler":   scaler,
    "features": FEATURES,
    "ticker":   TICKER,
    "min_gain": MIN_GAIN_PCT,
    "precision": round(precision, 3),
}
with open(MODEL_PATH, "wb") as f:
    pickle.dump(payload, f)

print(f"\n✅ Model saved to {MODEL_PATH}")
print(f"   Precision on test set: {precision*100:.1f}% (of BUY signals, how many were actually profitable)")
print(f"   Re-run this script weekly to keep the model fresh.")
