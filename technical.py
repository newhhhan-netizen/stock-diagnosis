"""기술적 분석: 일봉 OHLCV로 지표를 계산하고 0~100 점수로 환산한다.

기술 점수는 '언제 살까'(진입 시점)를 판단하는 보조 지표다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """df: columns = 시가, 고가, 저가, 종가, 거래량 (index = 날짜)"""
    out = df.copy()
    close = out["종가"]

    for n in (5, 20, 60, 120):
        out[f"MA{n}"] = close.rolling(n).mean()

    # RSI(14) - Wilder 방식
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    out["RSI"] = 100 - 100 / (1 + rs)

    # MACD(12, 26, 9)
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    out["MACD"] = ema12 - ema26
    out["MACD_signal"] = out["MACD"].ewm(span=9, adjust=False).mean()
    out["MACD_hist"] = out["MACD"] - out["MACD_signal"]

    # 볼린저밴드(20, 2)
    std20 = close.rolling(20).std()
    out["BB_upper"] = out["MA20"] + 2 * std20
    out["BB_lower"] = out["MA20"] - 2 * std20

    out["VOL_MA20"] = out["거래량"].rolling(20).mean()
    return out


def technical_score(df: pd.DataFrame) -> dict:
    """지표가 붙은 df의 마지막 시점을 기준으로 항목별 점수(0~100)와 설명을 돌려준다."""
    d = add_indicators(df) if "RSI" not in df.columns else df
    if len(d) < 130:
        return {"score": np.nan, "items": {}, "comments": ["데이터 부족(최소 130거래일 필요)"]}

    last = d.iloc[-1]
    close = last["종가"]
    items: dict[str, float] = {}
    comments: list[str] = []

    # 1) 추세 (35%): 이동평균 위치와 정배열
    above = sum(close > last[f"MA{n}"] for n in (20, 60, 120))
    aligned = last["MA20"] > last["MA60"] > last["MA120"]
    trend = above / 3 * 70 + (30 if aligned else 0)
    items["추세"] = trend
    if aligned and above == 3:
        comments.append("이동평균 정배열 · 상승 추세")
    elif above == 0:
        comments.append("주요 이동평균선 아래 · 하락 추세")

    # 2) 모멘텀 (25%): RSI는 50~65 구간을 가장 좋게 보고, 과열·과매도는 감점
    rsi = last["RSI"]
    if rsi >= 75:
        rsi_s = 30
        comments.append(f"RSI {rsi:.0f} · 단기 과열")
    elif rsi >= 65:
        rsi_s = 70
    elif rsi >= 50:
        rsi_s = 100
    elif rsi >= 35:
        rsi_s = 55
    else:
        rsi_s = 35
        comments.append(f"RSI {rsi:.0f} · 과매도 구간")
    macd_s = 100 if last["MACD_hist"] > 0 else 30
    recent = d["MACD_hist"].iloc[-5:]
    if (recent.iloc[0] <= 0) and (recent.iloc[-1] > 0):
        comments.append("최근 MACD 골든크로스")
    items["모멘텀"] = rsi_s * 0.6 + macd_s * 0.4

    # 3) 수익률 (20%): 6개월 수익률(최근 1개월 제외, 단기 반전 효과 회피)
    r6 = d["종가"].iloc[-21] / d["종가"].iloc[-126] - 1
    items["중기 수익률"] = float(np.clip(50 + r6 * 150, 0, 100))

    # 4) 위험 (20%): 변동성이 낮고 고점 대비 낙폭이 작을수록 높은 점수
    vol = d["종가"].pct_change().iloc[-60:].std() * np.sqrt(252)
    dd = close / d["종가"].iloc[-250:].max() - 1
    risk = np.clip(100 - (vol - 0.2) * 150, 0, 100) * 0.5 + np.clip(100 + dd * 200, 0, 100) * 0.5
    items["위험 관리"] = float(risk)
    if dd < -0.4:
        comments.append(f"52주 고점 대비 {dd:.0%} 하락")

    if last["VOL_MA20"] > 0 and last["거래량"] > last["VOL_MA20"] * 3:
        comments.append("거래량 급증(20일 평균의 3배 이상)")

    weights = {"추세": 0.35, "모멘텀": 0.25, "중기 수익률": 0.20, "위험 관리": 0.20}
    score = sum(items[k] * w for k, w in weights.items())
    return {"score": round(float(score), 1), "items": {k: round(float(v), 1) for k, v in items.items()}, "comments": comments}
