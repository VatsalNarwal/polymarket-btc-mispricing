import joblib
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel, Field

artifact = joblib.load("rf_model.joblib")
model = artifact["model"]
THRESHOLD = artifact["default_edge_threshold"]  # 0.03
MIN_ASK, MAX_ASK = artifact["min_ask"], artifact["max_ask"]  # 0.15, 0.85

app = FastAPI(title="Polymarket BTC 5m Mispricing Scorer")


class MarketSnapshot(BaseModel):
    btc_ret_since_open: float
    btc_ret_10s: float
    btc_ret_30s: float
    btc_vol_60s: float = Field(..., ge=0.0)
    binance_vs_coinbase: float
    binance_vs_kraken: float
    up_mid: float = Field(..., gt=0.0, lt=1.0)
    poly_ret_30s: float
    up_spread: float = Field(..., ge=0.0)
    down_spread: float = Field(..., ge=0.0)
    book_overround: float
    hour_utc: int = Field(..., ge=0, le=23)
    poly_up_ask: float = Field(..., gt=0.0, lt=1.0)
    poly_down_ask: float = Field(..., gt=0.0, lt=1.0)


@app.post("/score")
def score_market(s: MarketSnapshot):
    p = float(np.clip(s.up_mid, 1e-4, 1 - 1e-4))
    market_logit = float(np.log(p / (1.0 - p)))
    btc_zscore = s.btc_ret_since_open / (s.btc_vol_60s + 1e-6)
    shock_10s_z = s.btc_ret_10s / (s.btc_vol_60s + 1e-6)

    x = np.array([[
        s.btc_ret_since_open, s.btc_ret_10s, s.btc_ret_30s, s.btc_vol_60s,
        s.binance_vs_coinbase, s.binance_vs_kraken, s.up_mid, s.poly_ret_30s,
        s.up_spread, s.down_spread, s.book_overround, s.hour_utc,
        market_logit, btc_zscore, shock_10s_z,
    ]])

    p_up = float(model.predict_proba(x)[0, 1])
    edge_up = p_up - s.poly_up_ask
    edge_down = (1.0 - p_up) - s.poly_down_ask

    signal = "HOLD"
    if edge_up > THRESHOLD and edge_up >= edge_down and MIN_ASK <= s.poly_up_ask <= MAX_ASK:
        signal = "BUY_UP"
    elif edge_down > THRESHOLD and edge_down > edge_up and MIN_ASK <= s.poly_down_ask <= MAX_ASK:
        signal = "BUY_DOWN"

    return {
        "p_up": round(p_up, 4),
        "edge_up": round(edge_up, 4),
        "edge_down": round(edge_down, 4),
        "signal": signal,
    }