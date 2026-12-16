# Polymarket 5-Minute BTC Mispricing Detector & Backtester

A leak-free ML pipeline and FastAPI scoring service that predicts 5-minute BTC binary market outcomes on Polymarket using strictly pre-resolution data (`t <= 180s`), benchmarks probability calibration against live crowd odds, and evaluates spread-adjusted paper-trading returns.

![diagnostics.png](./diagnostics.png)

## Key Results (Chronological 20% Test Set — 2,756 Markets)

| Model | Accuracy | Log-Loss | Brier Score |
| :--- | :---: | :---: | :---: |
| Market Baseline (`up_mid`) | 0.7598 | 0.4918 | 0.1617 |
| Logistic Regression (v1) | 0.7580 | 0.4923 | 0.1621 |
| Decision Tree (`depth=5`) | 0.7562 | 0.4975 | 0.1638 |
| Random Forest (v1, `depth=8`) | 0.7587 | 0.4924 | 0.1622 |
| **LogReg v2 (`logit` + `z-score`)** | 0.7587 | 0.4911 | 0.1616 |
| **Random Forest v2 (`logit` + `z-score`)** | **0.7598** | **0.4897** | **0.1613** |

### Spread-Adjusted Paper-Trading Backtest ($10/trade, paying live `ask`)
Excluding extreme `<$0.15` longshots (`0.15 <= ask <= 0.85`):

| Edge Threshold | Trades | Total PnL | ROI | Max Drawdown |
| :---: | :---: | :---: | :---: | :---: |
| `> 0.01` | 1,225 | +$303.10 | +2.47% | -$447.68 |
| `> 0.02` | 885 | +$498.01 | +5.63% | -$465.34 |
| **`> 0.03`** | **575** | **+$545.32** | **+9.48%** | **-$274.52** |
| `> 0.05` | 209 | +$190.06 | +9.09% | -$146.73 |

## Methodology & Anti-Leakage Design
- **Dataset:** 14,361 resolved 5-minute BTC Up/Down contracts (100ms Binance, Coinbase, Kraken spot prices + Polymarket bid/ask quotes).
- **Pre-Resolution Cutoff:** `preprocess.ipynb` streams raw Parquet row groups, downsamples to 1s bars (2.55M rows), and freezes all features at `t = 180s` (`13,780` clean markets, `50.26%` UP rate).
- **Chronological Split:** Oldest 80% train / newest 20% test; `StandardScaler` fit strictly on `X_train`.
- **Feature Engineering:** Converted `up_mid` to log-odds (`market_logit`) to eliminate double-sigmoid distortion and added volatility-normalized momentum (`btc_zscore`, `shock_10s_z`).

## Quickstart (FastAPI `/score` Service)
Single-request inference latency: **29.85 ms median / 39.43 ms P95**.

```bash
pip install -r requirements.txt
python -m uvicorn app:app --reload
```

Open http://127.0.0.1:8000/docs and send a POST `/score` payload to receive `{p_up, edge_up, edge_down, signal}`.