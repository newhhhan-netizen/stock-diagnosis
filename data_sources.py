"""데이터 수집: 종목 목록·주가(FinanceDataReader), 재무·뉴스(네이버 금융 모바일 API).

모든 결과는 data/cache 아래에 날짜별로 저장해 같은 날 다시 요청하지 않는다.
"""
from __future__ import annotations

import datetime as dt
import io
import logging
import os
import pickle
import re
import threading
import time
from pathlib import Path

import FinanceDataReader as fdr
import pandas as pd
import requests

BASE_DIR = Path(__file__).parent
CACHE_DIR = BASE_DIR / "data" / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR = BASE_DIR / "data" / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

CACHE_KEEP_DAYS = 3

_HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
_NAVER = "https://m.stock.naver.com/api"


def _setup_logger() -> logging.Logger:
    logger = logging.getLogger("stock_diag")
    if not logger.handlers:  # Streamlit이 모듈을 다시 불러와도 핸들러가 중복되지 않게
        handler = logging.FileHandler(LOG_DIR / "app.log", encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


log = _setup_logger()


# 해외 클라우드 서버(보통 UTC)에서도 한국 기준 날짜·시각으로 계산한다. 한국은 서머타임이 없어 고정 +9시간.
KST = dt.timezone(dt.timedelta(hours=9), "KST")


def now_kst() -> dt.datetime:
    """한국 현재 시각(시간대 정보 없음 — 네이버 뉴스 시각과 바로 비교할 수 있게)."""
    return dt.datetime.now(KST).replace(tzinfo=None)


def today_kst() -> dt.date:
    return now_kst().date()


def _today() -> str:
    return today_kst().strftime("%Y%m%d")


def cleanup_cache(keep_days: int = CACHE_KEEP_DAYS) -> int:
    """파일명 끝의 날짜(YYYYMMDD)가 keep_days일보다 오래된 캐시와 남은 임시 파일을 지운다."""
    cutoff = (today_kst() - dt.timedelta(days=keep_days)).strftime("%Y%m%d")
    # 가장 최근 종목 목록은 날짜와 상관없이 남긴다(목록을 새로 못 받을 때의 마지막 대비책)
    listings = sorted(CACHE_DIR.glob("listing_*.pkl"))
    keep = {listings[-1]} if listings else set()
    removed = 0
    for p in CACHE_DIR.iterdir():
        if not p.is_file() or p in keep:
            continue
        if p.suffix == ".tmp":
            stale = time.time() - p.stat().st_mtime > 3600  # 저장 중인 파일은 건드리지 않음
        else:
            m = re.search(r"_(\d{8})\.pkl$", p.name)
            stale = bool(m) and m.group(1) < cutoff
        if stale:
            try:
                p.unlink()
                removed += 1
            except OSError:
                pass
    if removed:
        log.info("오래된 캐시 %d개 삭제", removed)
    return removed


def _cached(name: str, fn, max_age_hours: float = 12):
    """pickle 디스크 캐시. max_age_hours 안이면 저장된 값을 돌려준다.

    - 임시 파일에 쓴 뒤 바꿔치기해서, 저장 도중 끊겨도 반쪽짜리 파일이 남지 않는다.
    - 읽다가 깨진 파일이면 지우고 새로 받는다.
    """
    path = CACHE_DIR / f"{name}.pkl"
    if path.exists() and (time.time() - path.stat().st_mtime) < max_age_hours * 3600:
        try:
            with path.open("rb") as f:
                return pickle.load(f)
        except (EOFError, pickle.UnpicklingError, AttributeError, ImportError, ValueError) as e:
            log.warning("깨진 캐시 삭제 후 다시 받음: %s (%s)", path.name, type(e).__name__)
            path.unlink(missing_ok=True)
    value = fn()
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with tmp.open("wb") as f:
            pickle.dump(value, f)
        os.replace(tmp, path)
    except OSError as e:  # 저장 실패는 결과를 버릴 이유가 아님
        log.warning("캐시 저장 실패: %s (%s)", path.name, e)
        tmp.unlink(missing_ok=True)
    return value


class SourceBlockedError(RuntimeError):
    """데이터 제공처가 요청을 거부(차단·과다 요청)한 경우."""


def _get_json(url: str, retries: int = 4):
    """429(요청 과다)·5xx·네트워크 오류는 2·4·8초 간격으로 다시 시도한다."""
    for i in range(retries):
        last = i == retries - 1
        try:
            r = requests.get(url, headers=_HEADERS, timeout=10)
        except requests.RequestException as e:
            if last:
                raise
            log.info("네트워크 오류 재시도 %d/%d: %s (%s)", i + 1, retries - 1, url, type(e).__name__)
            time.sleep(2 ** (i + 1))
            continue
        if r.status_code == 429 or r.status_code >= 500:
            if last:
                if r.status_code == 429:
                    raise SourceBlockedError(f"요청 과다(429): {url}")
                r.raise_for_status()
            wait = 2 ** (i + 1)
            retry_after = r.headers.get("Retry-After", "")
            if retry_after.isdigit():
                wait = min(int(retry_after), 30)
            log.info("HTTP %d 재시도 %d/%d (%d초 대기): %s", r.status_code, i + 1, retries - 1, wait, url)
            time.sleep(wait)
            continue
        if r.status_code in (401, 403):
            raise SourceBlockedError(f"접근 거부({r.status_code}): {url}")
        r.raise_for_status()
        return r.json()


def _num(s) -> float:
    """'1,234.5배', '-', '3.09%' 같은 문자열을 float로. 실패하면 NaN."""
    if s is None:
        return float("nan")
    s = re.sub(r"[^0-9.\-]", "", str(s))
    try:
        return float(s) if s not in ("", "-", ".") else float("nan")
    except ValueError:
        return float("nan")


# ---------------------------------------------------------------- 종목 목록
# FinanceDataReader는 KRX 최신 영업일 날짜의 CSV를 아래 저장소에서 받는다. 그날 파일이 아직 안 올라왔으면
# (주로 아침) 404로 실패하므로, 같은 저장소에서 날짜를 거슬러 가며 가장 최근 파일을 직접 찾는다.
_FDR_LISTING_URL = ("https://raw.githubusercontent.com/FinanceData/fdr_krx_data_cache/"
                    "refs/heads/master/data/listing/{kind}/{day}.csv")
LISTING_LOOKBACK_DAYS = 10

# KRX 시장 구분 → 화면 표시. 'KOSDAQ GLOBAL'은 코스닥 우량주 소속부(알테오젠·에코프로비엠 등)다.
MARKET_MAP = {"KOSPI": "KOSPI", "KOSDAQ": "KOSDAQ", "KOSDAQ GLOBAL": "KOSDAQ"}


def _fdr_listing(kind: str) -> tuple[pd.DataFrame, str]:
    """kind: 'krx'(시세·시총) 또는 'desc'(업종). (DataFrame, 기준일) 반환."""
    fdr_name = {"krx": "KRX", "desc": "KRX-DESC"}[kind]
    try:
        return fdr.StockListing(fdr_name), "최신"
    except Exception as e:
        log.warning("fdr.StockListing(%s) 실패, 최근 날짜 파일로 대체 시도: %r", fdr_name, e)

    today = today_kst()
    for back in range(LISTING_LOOKBACK_DAYS):
        day = (today - dt.timedelta(days=back)).isoformat()
        url = _FDR_LISTING_URL.format(kind=kind, day=day)
        try:
            r = requests.get(url, headers=_HEADERS, timeout=15)
        except requests.RequestException as e:
            log.warning("종목 목록 요청 실패 %s: %r", url, e)
            continue
        if r.status_code == 404:
            continue
        r.raise_for_status()
        df = pd.read_csv(io.StringIO(r.content.decode("utf-8")), index_col=0, dtype={"Code": str})
        log.info("종목 목록(%s) %s 기준 파일 사용", kind, day)
        return df.reset_index(drop=True), day
    raise RuntimeError(f"최근 {LISTING_LOOKBACK_DAYS}일 안의 종목 목록({kind})을 찾지 못했습니다.")


def _latest_saved_listing() -> pd.DataFrame | None:
    files = sorted(CACHE_DIR.glob("listing_*.pkl"))
    for p in reversed(files):
        try:
            with p.open("rb") as f:
                df = pickle.load(f)
            df.attrs["기준일"] = f"저장본 {p.stem.split('_')[-1]}"
            return df
        except Exception:
            continue
    return None


def get_listing() -> pd.DataFrame:
    """KOSPI/KOSDAQ 상장 종목 목록 + 업종. columns: 코드, 종목명, 시장, 업종, 시가총액, 종가
    df.attrs['기준일']에 목록 기준일을 남긴다('최신', 'YYYY-MM-DD', '저장본 YYYYMMDD')."""

    def load():
        base, day = _fdr_listing("krx")
        try:
            desc = _fdr_listing("desc")[0][["Code", "Industry"]]
        except Exception as e:  # 업종이 없어도 시장 전체 비교로 점수는 낼 수 있다
            log.warning("업종 정보 없이 진행: %r", e)
            desc = pd.DataFrame(columns=["Code", "Industry"])
        df = base.merge(desc, on="Code", how="left")
        df = df[df["Market"].isin(MARKET_MAP)].copy()
        df["Market"] = df["Market"].map(MARKET_MAP)
        df = df.rename(columns={"Code": "코드", "Name": "종목명", "Market": "시장",
                                "Industry": "업종", "Marcap": "시가총액", "Close": "종가"})
        out = df[["코드", "종목명", "시장", "업종", "시가총액", "종가"]].reset_index(drop=True)
        out.attrs["기준일"] = day
        return out

    try:
        return _cached(f"listing_{_today()}", load)
    except Exception as e:
        saved = _latest_saved_listing()
        if saved is None:
            raise
        # 오늘 것으로 저장하지 않는다: 다음 호출 때 다시 받아 보도록
        log.warning("종목 목록을 새로 받지 못해 %s 사용: %r", saved.attrs["기준일"], e)
        return saved


def is_common_stock(name: str) -> bool:
    """우선주·스팩·리츠 등 일반 기업 분석에 맞지 않는 종목 제외."""
    if re.search(r"우[A-C]?$|우\(전환\)$", name):
        return False
    if "스팩" in name or "리츠" in name or "SPAC" in name.upper():
        return False
    return True


# ---------------------------------------------------------------- 주가
def get_prices(code: str, days: int = 400) -> pd.DataFrame:
    """일봉. columns: 시가, 고가, 저가, 종가, 거래량"""

    def load():
        start = (today_kst() - dt.timedelta(days=int(days * 1.5))).isoformat()
        df = fdr.DataReader(code, start)
        df = df.rename(columns={"Open": "시가", "High": "고가", "Low": "저가",
                                "Close": "종가", "Volume": "거래량"})
        return df[["시가", "고가", "저가", "종가", "거래량"]]

    return _cached(f"price_{code}_{_today()}", load)


# ---------------------------------------------------------------- 재무
def get_fundamentals(code: str) -> dict:
    """네이버 금융의 현재 밸류에이션 + 연간 재무(최근 3개년 실적, 다음 해 컨센서스)."""

    def load():
        integ = _get_json(f"{_NAVER}/stock/{code}/integration")
        fin = _get_json(f"{_NAVER}/stock/{code}/finance/annual")

        info = {x["code"]: _num(x.get("value")) for x in integ.get("totalInfos", [])}
        result = {
            "PER": info.get("per"), "PBR": info.get("pbr"), "추정PER": info.get("cnsPer"),
            "EPS": info.get("eps"), "추정EPS": info.get("cnsEps"),
            "배당수익률": info.get("dividendYieldRatio"), "외인소진율": info.get("foreignRate"),
        }

        annual: dict[str, dict[str, float]] = {}
        actual_keys: list[str] = []
        consensus_keys: list[str] = []
        fi = (fin or {}).get("financeInfo") or {}
        for t in fi.get("trTitleList", []):
            (consensus_keys if t.get("isConsensus") == "Y" else actual_keys).append(t["key"])
        for row in fi.get("rowList", []):
            annual[row["title"]] = {k: _num(v.get("value")) for k, v in row["columns"].items()}

        result["연간"] = annual
        result["실적연도"] = sorted(actual_keys)
        result["추정연도"] = sorted(consensus_keys)
        return result

    return _cached(f"fund_{code}_{_today()}", load, max_age_hours=24)


# ---------------------------------------------------------------- 뉴스
# 네이버 종목 뉴스 API: 한 번에 최대 50건, 종목당 약 210건(6페이지)까지만 준다.
# 기사가 많은 대형주는 이 한도가 하루~며칠 분량이라 30일을 다 볼 수 없다 → 실제 확인 기간을 함께 돌려준다.
NEWS_PAGE_SIZE = 50
NEWS_MAX_PAGES = 6
NEWS_DAYS = 30


def get_news_pack(code: str) -> dict:
    """최근 NEWS_DAYS일 뉴스를 받을 수 있는 만큼 받는다.

    반환: items(각 항목: 일시, 언론사, 제목, 요약, 링크),
          partial(True면 API 한도 때문에 NEWS_DAYS일을 다 채우지 못함 — 가장 오래된 기사 시점까지만 확인)
    """

    def load():
        cutoff = now_kst() - dt.timedelta(days=NEWS_DAYS)
        items: list[dict] = []
        seen: set[str] = set()
        reached_cutoff = ran_dry = False
        for page in range(1, NEWS_MAX_PAGES + 1):
            raw = _get_json(f"{_NAVER}/news/stock/{code}?pageSize={NEWS_PAGE_SIZE}&page={page}") or []
            got = 0
            for group in raw:
                for it in group.get("items", []):
                    key = it.get("mobileNewsUrl") or f"{it.get('officeId')}-{it.get('articleId')}"
                    if key in seen:
                        continue
                    seen.add(key)
                    got += 1
                    items.append({
                        "일시": pd.to_datetime(it.get("datetime", ""), format="%Y%m%d%H%M", errors="coerce"),
                        "언론사": it.get("officeName", ""),
                        "제목": _clean(it.get("titleFull") or it.get("title", "")),
                        "요약": _clean(it.get("body", "")),
                        "링크": it.get("mobileNewsUrl", ""),
                    })
            times = [i["일시"] for i in items if pd.notna(i["일시"])]
            if times and min(times) < cutoff:
                reached_cutoff = True
                break
            if got == 0:
                ran_dry = True
                break
        # 기사가 적어서 끝난 것(30일 동안 기사가 그만큼뿐)과 API 한도에 걸린 것을 구분한다
        partial = not reached_cutoff and (not ran_dry or len(items) >= NEWS_PAGE_SIZE * 3)
        return {"items": items, "partial": partial}

    return _cached(f"news2_{code}_{_today()}", load, max_age_hours=3)


def get_news(code: str) -> list[dict]:
    """최근 뉴스 목록. 각 항목: 일시, 언론사, 제목, 요약, 링크"""
    return get_news_pack(code)["items"]


def _clean(text: str) -> str:
    text = re.sub(r"<[^>]+>", "", text or "")
    return (text.replace("&quot;", '"').replace("&amp;", "&").replace("&lt;", "<")
            .replace("&gt;", ">").replace("&#39;", "'").strip())
