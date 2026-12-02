"""여러 페이지가 함께 쓰는 캐시된 데이터 로더와 표시 도우미."""
from __future__ import annotations

import pandas as pd
import streamlit as st

import data_sources as ds
import scoring
from config import DEFAULT_UNIVERSE_SIZE

DISCLAIMER = ("이 진단은 공개 데이터를 정해진 규칙으로 계산한 참고 자료이며, 투자 권유나 수익 보장이 아닙니다. "
              "투자 결정과 그 결과의 책임은 본인에게 있습니다.")

GRADE_COLORS = {"A": "green", "B": "blue", "C": "gray", "D": "orange", "E": "red", "제외": "red", "-": "gray"}


def universe_size() -> int:
    if "universe_size" not in st.session_state:
        st.session_state.universe_size = DEFAULT_UNIVERSE_SIZE
    return st.session_state.universe_size


@st.cache_resource(ttl="12h", show_spinner=False)
def run_startup_tasks() -> None:
    """앱 프로세스당 한 번(이후 12시간마다) 오래된 캐시 파일을 정리한다."""
    try:
        ds.cleanup_cache()
    except Exception as e:  # 정리 실패로 앱이 멈추면 안 된다
        ds.log.warning("캐시 정리 실패: %r", e)


@st.cache_data(ttl="6h", show_spinner=False, max_entries=4)
def load_universe(size: int) -> pd.DataFrame:
    # '수집오류' 열이 생긴 뒤의 결과만 쓰도록 함수 본문을 바꿔 이전 메모리 캐시를 무효화한다
    df = scoring.build_universe(size)
    assert "수집오류" in df.columns
    return df


def get_universe() -> pd.DataFrame:
    """분석 대상 전체를 불러온다. 대량 수집 실패면 안내 문구를 보여주고 페이지를 멈춘다(실패는 캐시되지 않음)."""
    size = universe_size()
    with st.spinner(f"시가총액 상위 {size}개 종목을 분석하고 있습니다. 처음 한 번은 1~2분 걸립니다…"):
        try:
            return load_universe(size)
        except scoring.DataSourceError as e:
            st.error(str(e), title="데이터를 충분히 받지 못했습니다", icon=":material/cloud_off:")
        except Exception as e:
            ds.log.exception("종목 분석 실패")
            st.error(f"{type(e).__name__}: {e}\n\n몇 분 뒤 다시 시도해 주세요. 자세한 내용은 data/logs/app.log에 있습니다.",
                     title="종목 분석에 실패했습니다", icon=":material/error:")
    if st.button("다시 시도", icon=":material/refresh:"):
        st.rerun()
    st.stop()


def collection_warning(errors: str) -> str:
    """'뉴스, 주가' → 화면용 경고 문구."""
    return f"{errors} 데이터를 받지 못해 일부 점수는 중립값으로 계산했습니다." if errors else ""


@st.cache_data(ttl="12h", show_spinner=False)
def load_listing() -> pd.DataFrame:
    return ds.get_listing()


@st.cache_data(ttl="1h", show_spinner=False, max_entries=50)
def load_prices(code: str) -> pd.DataFrame:
    return ds.get_prices(code)


@st.cache_data(ttl="1h", show_spinner=False, max_entries=50)
def load_news(code: str) -> dict:
    """{'items': 뉴스 목록, 'partial': 한도 때문에 30일을 다 못 받았는가}"""
    return ds.get_news_pack(code)


def grade_badge(grade: str) -> None:
    st.badge(f"등급 {grade}", color=GRADE_COLORS.get(grade, "gray"))
