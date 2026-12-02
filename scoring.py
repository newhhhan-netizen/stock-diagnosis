"""종합 진단: 기본·기술·뉴스 점수를 모아 종합 점수와 순위를 만든다."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable

import numpy as np
import pandas as pd

import data_sources as ds
from config import MAX_WORKERS, TOTAL_WEIGHTS
from fundamental import METRICS, compute_metrics, score_universe
from news import analyze_news
from technical import technical_score

log = ds.log

# 재무 수집이 이 비율 이상 실패하면 결과를 믿을 수 없으므로 순위를 만들지 않는다
MAX_FAIL_RATIO = 0.5


class DataSourceError(RuntimeError):
    """데이터 수집이 대량으로 실패해 진단 결과를 만들 수 없는 경우."""


def known_names() -> tuple[str, ...]:
    """뉴스에서 이름이 겹치는 다른 회사를 구분하기 위한 전체 상장사 이름."""
    try:
        return tuple(ds.get_listing()["종목명"].dropna())
    except Exception as e:
        log.warning("상장사 목록을 못 받아 뉴스 회사 구분을 생략: %r", e)
        return ()


def collect_stock(code: str, name: str, industry, names: tuple[str, ...] | None = None) -> dict:
    """한 종목의 원시 데이터를 모아 점수 계산 전 단계의 행(dict)을 만든다.

    수집에 실패한 항목은 '수집오류' 열에 남긴다(예: "뉴스, 주가"). 실패를 정상 데이터로 위장하지 않는다.
    """
    row: dict = {"코드": code, "종목명": name, "업종": industry}
    errors: list[str] = []
    try:
        row.update(compute_metrics(ds.get_fundamentals(code), industry))
    except Exception as e:
        row["탈락사유"] = f"재무 수집 실패({type(e).__name__})"
        errors.append("재무")
        log.warning("재무 수집 실패 %s %s: %r", code, name, e)
    try:
        prices = ds.get_prices(code)
    except Exception as e:
        prices = None
        row["기술점수"] = np.nan
        errors.append("주가")
        log.warning("주가 수집 실패 %s %s: %r", code, name, e)
    if prices is not None:
        try:
            tech = technical_score(prices)
            row["기술점수"] = tech["score"]
            row["기술코멘트"] = " · ".join(tech["comments"])
            for k, v in tech["items"].items():
                row[f"기술_{k}"] = v
        except Exception as e:  # 비정상 주가 데이터 등
            row["기술점수"] = np.nan
            errors.append("주가")
            log.warning("기술 지표 계산 실패 %s %s: %r", code, name, e)
    try:
        pack = ds.get_news_pack(code)
        nw = analyze_news(pack["items"], name, days=ds.NEWS_DAYS, partial=pack["partial"],
                          known_names=known_names() if names is None else names)
        row["뉴스점수"] = nw["score"]
        row["위험신호"] = ", ".join(nw["flags"])
        row["뉴스확인일"] = nw["coverage_days"]
    except Exception as e:
        # 중립 점수는 주되, 위험 여부를 확인하지 못했다는 사실은 남긴다
        row["뉴스점수"] = 50.0
        row["위험신호"] = ""
        errors.append("뉴스")
        log.warning("뉴스 수집 실패 %s %s: %r", code, name, e)
    row["수집오류"] = ", ".join(errors)
    return row


def finalize(rows: pd.DataFrame) -> pd.DataFrame:
    """원시 행들 → 백분위 점수, 종합 점수, 순위."""
    df = rows.copy()
    for col in ("탈락사유", "위험신호", "기술코멘트", "수집오류"):
        if col not in df:
            df[col] = ""
        df[col] = df[col].fillna("")
    # 재무 수집이 모두 실패해도 열 자체는 있어야 점수 계산이 멈추지 않는다
    for col in (*METRICS, "기술점수", "뉴스점수"):
        if col not in df:
            df[col] = np.nan
    df["뉴스점수"] = df["뉴스점수"].fillna(50.0)

    df = score_universe(df)
    # 기술 데이터가 없는 신규 상장 종목은 중립 50점
    tech = df["기술점수"].fillna(50.0)
    df["종합점수"] = (df["기본점수"] * TOTAL_WEIGHTS["기본점수"]
                    + tech * TOTAL_WEIGHTS["기술점수"]
                    + df["뉴스점수"] * TOTAL_WEIGHTS["뉴스점수"]).round(1)

    df["통과"] = (df["탈락사유"] == "") & (df["위험신호"] == "")
    df["순위"] = df["종합점수"].where(df["통과"]).rank(ascending=False, method="min")
    df["등급"] = df["종합점수"].apply(grade)
    df.loc[~df["통과"], "등급"] = "제외"
    return df.sort_values(["통과", "종합점수"], ascending=[False, False]).reset_index(drop=True)


def grade(score: float) -> str:
    if pd.isna(score):
        return "-"
    if score >= 75:
        return "A"
    if score >= 62:
        return "B"
    if score >= 50:
        return "C"
    if score >= 38:
        return "D"
    return "E"


def universe_codes(size: int) -> pd.DataFrame:
    lst = ds.get_listing()
    lst = lst[lst["종목명"].apply(ds.is_common_stock)]
    return lst.sort_values("시가총액", ascending=False).head(size)


def build_universe(size: int, progress: Callable[[int, int], None] | None = None) -> pd.DataFrame:
    """시가총액 상위 size개 보통주를 수집·채점한다."""
    targets = universe_codes(size)
    names = known_names()
    rows = []
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = [pool.submit(collect_stock, r.코드, r.종목명, r.업종, names) for r in targets.itertuples()]
        for i, f in enumerate(as_completed(futures), 1):
            rows.append(f.result())
            if progress:
                progress(i, len(futures))
    raw = pd.DataFrame(rows)
    _check_failures(raw)
    raw = raw.merge(targets[["코드", "시장", "시가총액"]], on="코드", how="left")
    return finalize(raw)


def _check_failures(raw: pd.DataFrame) -> None:
    """수집 실패 현황을 기록하고, 대량 실패면 순위를 만들지 않고 예외를 낸다."""
    n = len(raw)
    errs = raw.get("수집오류", pd.Series("", index=raw.index)).fillna("")
    counts = {k: int(errs.str.contains(k).sum()) for k in ("재무", "주가", "뉴스")}
    if any(counts.values()):
        log.warning("수집 실패 집계(%d종목 중): %s", n, counts)
    worst = max(counts, key=counts.get)
    if n and counts[worst] / n >= MAX_FAIL_RATIO:
        raise DataSourceError(
            f"{worst} 데이터 수집이 {counts[worst]}/{n}건 실패했습니다. "
            "데이터 제공처(네이버 금융 등)가 접속을 일시적으로 막았거나 네트워크가 불안정할 수 있습니다. "
            "몇 분 뒤 다시 시도해 주세요. 자세한 내용은 data/logs/app.log에 있습니다."
        )


def diagnose(code: str, universe: pd.DataFrame) -> pd.Series:
    """한 종목 진단. 비교 집단(universe)에 없으면 넣어서 다시 순위를 매긴다."""
    if code in set(universe["코드"]):
        return universe[universe["코드"] == code].iloc[0]
    lst = ds.get_listing()
    info = lst[lst["코드"] == code]
    if info.empty:
        raise ValueError(f"상장 종목에서 {code}를 찾을 수 없습니다.")
    info = info.iloc[0]
    row = collect_stock(code, info["종목명"], info["업종"], tuple(lst["종목명"].dropna()))
    row.update({"시장": info["시장"], "시가총액": info["시가총액"]})
    base_cols = [c for c in universe.columns if not c.endswith("_점수")
                 and c not in ("기본점수", "종합점수", "통과", "순위", "등급")]
    merged = pd.concat([universe[base_cols], pd.DataFrame([row])], ignore_index=True)
    scored = finalize(merged)
    return scored[scored["코드"] == code].iloc[0]
