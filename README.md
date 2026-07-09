# Quantitative Systematic Trading of SPY: An Ensemble Alpha & Execution Framework

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Framework: VectorBT Pro](https://img.shields.io/badge/Framework-VectorBT%20Pro%20%2F%20Zipline-orange)](https://vectorbt.pro/)

A high-frequency, multi-layered quantitative systematic trading framework optimized for the **SPDR S&P 500 ETF Trust (SPY)**. This production-ready system bridges the gap between microstructural alpha generation and institutional risk engineering by combining momentum, mean reversion, event-driven anomalies, and order flow metrics into a robust dynamic ensemble engine.

## 🚀 Architectural Overview

The framework is constructed using a decoupled, event-driven modular architecture designed to mitigate look-ahead bias, handle massive high-frequency datasets, and guarantee execution fidelity.
1. data_layer/          # Ingestion & data cleaning (yfinance, Alpha Vantage, FRED)
2. alpha_models/        # Signal generation engines (Momentum, OU Mean Reversion, ORB, FOMC)
3. execution/           # LOB processing, OFI filtration, and order execution layers
4. risk_management/     # Fractional Kelly sizing, GARCH volatility forecasting, regime filters
5. backtester/          # Event-driven simulations utilizing VectorBT Pro & Zipline
---

## ⚡ Core Alpha Strategy Engines

### 1. Intraday Momentum & Structural Noise Boundaries
To isolate genuine directional breakouts from stochastic intraday whipsaws, the system computes an absolute deviation envelope from the session open over a rolling 14-day lookback window:
* **Upper Boundary:** $\text{Open}_t + \text{AvgMove}_{14}$
* **Lower Boundary:** $\text{Open}_t - \text{AvgMove}_{14}$
* **Execution & Management:** Standard entry on boundary violation, managed via dynamic trailing stops anchored tightly to the running intraday Volume Weighted Average Price (VWAP).

### 2. Stochastic Mean Reversion (Ornstein-Uhlenbeck Process)
Continuous-time modeling of asset prices gravitating toward historical mean fair values using the stochastic differential equation:
$$dX_t = \theta(\mu - X_t)dt + \sigma dW_t$$
Parameters ($\theta$, $\mu$, $\sigma$) are dynamically updated via Maximum Likelihood Estimation (MLE) on high-frequency intraday intervals. Entries are heavily filtered using standard deviation $Z$-scores, Relative Strength Index (RSI) exhaustion levels, and institutional VWAP deviations.

### 3. Structural Breakouts & Pattern Coiling (ORB / NR)
* **Opening Range Breakout (ORB):** Captures high-information processing intervals on the market open (15-minute standard candle body close filtering).
* **Narrow Range Contraction (NR4 / NR7):** Monitors multi-day volatility compression cycles using structural coiling signals to position for imminent breakout expansions.

### 4. Macroeconomic Macro Drift (Pre-FOMC Anomaly)
Exploits the historical systematic resolution of uncertainty by executing a targeted 24-hour long accumulation phase exactly preceding scheduled Federal Open Market Committee (FOMC) announcements. Positions are cleanly liquidated 5 minutes prior to release to avoid tail-risk volatility.

### 5. High-Frequency Order Flow Imbalance (OFI)
Quantifies immediate limit order book (LOB) imbalances at Millisecond Resolution. Employs stringent filtration parameters (e.g., minimum order persistence of 10ms) to successfully discard institutional HFT flickering quotes and fleeting order noise.

---

## 🛡️ Risk Engineering & Execution Rules

The system mitigates capital erosion through rigorous continuous mathematical constraints:

* **Fractional Kelly Sizing:** Sizing optimization utilizes the continuous form adjusted for non-Gaussian distributions:
    $$f^* = \frac{\mu - r}{\sigma^2}$$
    The system deploys a conservative **Half-Kelly ($0.5 \cdot f^*$)** implementation to heavily guard against structural parameter variance and catastrophic black swan drawdowns.
* **Regime-Adaptive Sizing:** Integrates conditional variance calculations via **GARCH models** and VIX percentiles. Positions are aggressively scaled down or completely sidelined when market volatility shifts above the 90th percentile.

---

## 🛠️ Technology Stack & Dependencies

* **Core Math & Data:** `numpy`, `pandas`, `scipy`
* **Technical Indicator Compute:** `TA-Lib`
* **Backtesting Frameworks:** `vectorbt-pro` (or `vectorbt`), `zipline-reloaded`
* **Volatility & Statistical Modeling:** `arch` (GARCH modeling), `statsmodels`
* **Data Pipelines:** `yfinance`, `AlphaVantage`, Kafka (real-time streaming layer pipeline ready)

---
