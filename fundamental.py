"""기본적 분석: 재무 지표를 계산하고, 비교 집단 안의 순위(백분위)로 점수를 매긴다.

원칙
- 절대값이 아니라 '같은 업종 안에서 몇 등인가'를 본다 (업종 동료가 5개 미만이면 전체 시장 기준).
- 가치(싸게 사는가) · 질(돈을 잘 버는가) · 성장(더 벌게 되는가)의 세 축으로 나눈다.
- 재무 건전성이 나쁜 종목은 점수 이전에 필터로 탈락시킨다.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from config import FUND_WEIGHTS, MIN_PEERS

FINANCIAL_KEYWORDS = ("은행", "보험", "금융", "증권", "신탁", "투자")

# 지표 이름 → (소속 축, 높을수록 좋은가, 화면에 보일 설명)
METRICS = {
    "PER":        ("가치", False, "주가수익비율"),
    "PBR":        ("가치", False, "주가순자산비율"),
    "추정PER":    ("가치", False, "향후 이익 기준 PER"),
    "배당수익률":  ("가치", True,  "배당수익률(%)"),
    "ROE":        ("질",   True,  "자기자본이익률(%)"),
    "ROE_3년평균": ("질",   True,  "3년 평균 ROE(%)"),
    "영업이익률":  ("질",   True,  "영업이익률(%)"),
    "부채비율":    ("질",   False, "부채비율(%)"),
    "매출성장률":  ("성장", True,  "최근 연도 매출 증가율(%)"),
    "영업이익성장률": ("성장", True, "최근 연도 영업이익 증가율(%)"),
    "추정EPS성장률": ("성장", True, "컨센서스 EPS 증가율(%)"),
}


def is_financial(industry) -> bool:
    return isinstance(industry, str) and any(k in industry for k in FINANCIAL_KEYWORDS)


def _growth(cur: float, prev: float) -> float:
    """증가율(%). 적자→흑자 전환은 +100, 흑자→적자는 -100으로 처리."""
    if any(map(lambda v: v is None or math.isnan(v), (cur, prev))):
        return np.nan
    if prev > 0:
        return float(np.clip((cur / prev - 1) * 100, -100, 300))
    if prev <= 0 < cur:
        return 100.0
    if cur <= 0 < prev or (cur <= 0 and prev <= 0 and cur < prev):
        return -100.0
    return 0.0


def compute_metrics(fund: dict, industry=None) -> dict:
    """get_fundamentals() 결과 → 점수에 쓸 원시 지표와 필터 사유."""
    a = fund.get("연간", {})
    years = fund.get("실적연도", [])
    y0 = years[-1] if years else None
    y1 = years[-2] if len(years) >= 2 else None

    def val(row, y):
        return a.get(row, {}).get(y, np.nan) if y else np.nan

    per, pbr, fper = fund.get("PER"), fund.get("PBR"), fund.get("추정PER")
    eps, feps = fund.get("EPS"), fund.get("추정EPS")
    roes = [val("ROE", y) for y in years[-3:]]
    roes = [r for r in roes if not math.isnan(r)]

    m = {
        # 적자 기업의 PER처럼 의미 없는 값은 화면에는 빈칸(NaN)으로 두고, 아래 '_최하위' 표시로 순위에서 꼴찌 처리한다.
        # 반면 컨센서스가 없는 것처럼 '데이터가 없는' 경우는 표시 없이 NaN → 그 지표만 빼고 평균한다.
        "PER": per if _pos(per) else np.nan,
        "PBR": pbr if _pos(pbr) else np.nan,
        "추정PER": fper if _pos(fper) else np.nan,
        "PER_최하위": _nonpos(per) or _nonpos(eps),
        "PBR_최하위": _nonpos(pbr),
        "추정PER_최하위": _nonpos(fper) or _nonpos(feps),
        "배당수익률": fund.get("배당수익률") if not _isnan(fund.get("배당수익률")) else 0.0,
        "ROE": val("ROE", y0),
        "ROE_3년평균": float(np.mean(roes)) if roes else np.nan,
        "영업이익률": val("영업이익률", y0),
        "부채비율": np.nan if is_financial(industry) else val("부채비율", y0),
        "매출성장률": _growth(val("매출액", y0), val("매출액", y1)),
        "영업이익성장률": _growth(val("영업이익", y0), val("영업이익", y1)),
        "추정EPS성장률": _growth(feps, eps) if not _isnan(feps) else np.nan,
    }

    # ---- 필터(탈락 사유)
    reasons = []
    ni = [val("당기순이익", y) for y in years[-2:]]
    if len(ni) == 2 and all(not math.isnan(x) and x < 0 for x in ni):
        reasons.append("2년 연속 순손실")
    if not is_financial(industry) and not _isnan(m["부채비율"]) and m["부채비율"] > 300:
        reasons.append(f"부채비율 {m['부채비율']:.0f}% (300% 초과)")
    if not years:
        reasons.append("재무 데이터 없음")
    m["탈락사유"] = ", ".join(reasons)
    m["기준연도"] = f"{y0[:4]}년" if y0 else "-"
    return m


def _isnan(v) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v))


def _pos(v) -> bool:
    return not _isnan(v) and v > 0


def _nonpos(v) -> bool:
    """값이 있고 0 이하인가(적자·자본잠식). 값이 없으면 False."""
    return not _isnan(v) and v <= 0


def _pct_rank(s: pd.Series, higher_better: bool) -> pd.Series:
    """0~100 백분위. 값이 없으면 NaN 그대로 둔다(해당 지표를 평균에서 뺀다)."""
    return s.rank(pct=True, ascending=higher_better) * 100


def score_universe(df: pd.DataFrame) -> pd.DataFrame:
    """df: 행=종목, columns에 METRICS 지표 + '업종'. 지표별 백분위와 축별·종합 기본 점수를 붙여 돌려준다."""
    out = df.copy()
    industry = out["업종"].fillna("기타")
    peer_n = industry.map(industry.value_counts())

    for name, (_, higher, _) in METRICS.items():
        s = pd.to_numeric(out[name], errors="coerce")
        # 적자 PER·자본잠식 PBR 등은 '가장 나쁜 값'으로 바꿔 순위 꼴찌가 되게 한다
        flag = f"{name}_최하위"
        if flag in out:
            worst = -np.inf if higher else np.inf
            s = s.mask(out[flag].fillna(False).astype(bool), worst)
        market = _pct_rank(s, higher)
        sector = s.groupby(industry).transform(lambda g: _pct_rank(g, higher))
        # 업종 내 값이 없으면 시장 순위만 쓴다
        blended = np.where((peer_n >= MIN_PEERS) & sector.notna(), 0.5 * market + 0.5 * sector, market)
        # 금융업 부채비율처럼 '해당 없음'인 지표는 빼고 평균한다
        if name == "부채비율":
            blended = np.where(out["업종"].map(is_financial), np.nan, blended)
        out[f"{name}_점수"] = np.round(blended, 1)

    for axis in ("가치", "질", "성장"):
        cols = [f"{n}_점수" for n, (ax, _, _) in METRICS.items() if ax == axis]
        # 있는 지표만으로 평균. 축 전체가 비어 있으면(재무 데이터 없음 등) 0점
        out[f"{axis}_점수"] = out[cols].mean(axis=1, skipna=True).fillna(0).round(1)

    out["기본점수"] = sum(out[col] * w for col, w in FUND_WEIGHTS.items()).round(1)
    return out


def describe(row: pd.Series) -> list[str]:
    """백분위가 두드러진 지표를 사람이 읽을 문장으로."""
    notes = []
    for name, (_, higher, label) in METRICS.items():
        p = row.get(f"{name}_점수")
        raw = row.get(name)
        if _isnan(p) or _isnan(raw):
            continue
        shown = f"{raw:,.2f}" if abs(raw) < 100 else f"{raw:,.0f}"
        if p >= 80:
            notes.append(f"✅ {label} {shown} · 상위권")
        elif p <= 20:
            notes.append(f"⚠️ {label} {shown} · 하위권")
    return notes
