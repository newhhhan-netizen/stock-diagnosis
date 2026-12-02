import pandas as pd
import streamlit as st

import data_sources as ds
import scoring
import ui_common as ui
from fundamental import METRICS, describe
from news import analyze_news, coverage_label
from technical import add_indicators

st.title("종목 진단")

listing = ui.load_listing()
options = (listing["종목명"] + " (" + listing["코드"] + ")").tolist()
code_of = dict(zip(options, listing["코드"]))
default_code = st.session_state.get("diagnose_code", "005930")
default_label = next((o for o in options if o.endswith(f"({default_code})")), options[0])

choice = st.selectbox("종목 검색", options, index=options.index(default_label),
                      placeholder="종목명 또는 코드를 입력하세요")
code = code_of[choice]
st.session_state.diagnose_code = code

universe = ui.get_universe()
with st.spinner("종목을 분석하고 있습니다…"):
    try:
        row = scoring.diagnose(code, universe)
    except Exception as e:
        st.error(f"진단에 실패했습니다: {e}", title="데이터를 불러오지 못했습니다")
        st.stop()
    try:
        prices = ui.load_prices(code)
    except Exception as e:
        ds.log.warning("진단 화면 주가 로드 실패 %s: %r", code, e)
        prices = None
    try:
        news_pack = ui.load_news(code)
        news_items = news_pack["items"]
    except Exception as e:
        ds.log.warning("진단 화면 뉴스 로드 실패 %s: %r", code, e)
        news_pack, news_items = {"partial": False}, None
    news = analyze_news(news_items or [], row["종목명"], days=ds.NEWS_DAYS, partial=news_pack["partial"],
                        known_names=listing["종목명"].dropna())

# ------------------------------------------------------------ 요약
with st.container(horizontal=True, vertical_alignment="center"):
    st.subheader(f"{row['종목명']} ({code})")
    ui.grade_badge(row["등급"])
    st.badge(f"{row.get('시장', '')} · {row.get('업종', '')}", color="gray")

if row["탈락사유"]:
    st.warning(row["탈락사유"], title="재무 필터 탈락", icon=":material/block:")
if row["위험신호"]:
    st.error(f"최근 뉴스에서 감지: {row['위험신호']}", title="중대한 위험 신호", icon=":material/report:")
if row.get("수집오류"):
    st.warning(ui.collection_warning(row["수집오류"]), title="일부 데이터를 받지 못했습니다",
               icon=":material/cloud_off:")

rank = f"{int(row['순위'])}위 / {int(universe['통과'].sum())}" if pd.notna(row["순위"]) else "순위 제외"
with st.container(horizontal=True):
    st.metric("종합 점수", f"{row['종합점수']:.1f}", border=True, help="기본 65% + 기술 25% + 뉴스 10%")
    st.metric("기본 점수", f"{row['기본점수']:.1f}", border=True, help="가치 40% + 질 40% + 성장 20%")
    st.metric("기술 점수", "-" if pd.isna(row["기술점수"]) else f"{row['기술점수']:.1f}", border=True)
    st.metric("뉴스 점수", f"{row['뉴스점수']:.1f}", border=True,
              help=f"50점이 중립 · 확인 범위: {coverage_label(news['coverage_days'], ds.NEWS_DAYS)}")
    st.metric("비교 집단 순위", rank, border=True)

# ------------------------------------------------------------ 차트
NO_PRICES = "주가 데이터를 받지 못해 표시할 수 없습니다. 잠시 후 새로고침해 주세요."
has_prices = prices is not None and not prices.empty


def price_chart() -> None:
    ind = add_indicators(prices).iloc[-250:].reset_index()
    ind["날짜"] = ind.iloc[:, 0].dt.strftime("%Y-%m-%d")
    chart_df = ind[["날짜", "시가", "종가", "저가", "고가", "MA20", "MA60", "MA120", "거래량"]].round(0)
    st.echarts_chart(
        {
            "tooltip": {"trigger": "axis", "axisPointer": {"type": "cross"}},
            "legend": {"data": ["주가", "MA20", "MA60", "MA120"]},
            "dataset": {"source": chart_df},
            "grid": [{"left": 60, "right": 20, "top": 40, "height": "58%"},
                     {"left": 60, "right": 20, "top": "76%", "height": "14%"}],
            "xAxis": [{"type": "category", "gridIndex": 0, "boundaryGap": True},
                      {"type": "category", "gridIndex": 1, "axisLabel": {"show": False}}],
            "yAxis": [{"scale": True, "gridIndex": 0}, {"gridIndex": 1, "axisLabel": {"show": False}}],
            "dataZoom": [{"type": "inside", "xAxisIndex": [0, 1], "start": 50, "end": 100},
                         {"type": "slider", "xAxisIndex": [0, 1], "start": 50, "end": 100, "bottom": 0}],
            "series": [
                {"name": "주가", "type": "candlestick", "encode": {"x": "날짜", "y": ["시가", "종가", "저가", "고가"]},
                 "itemStyle": {"color": "#e03131", "color0": "#1c7ed6",
                               "borderColor": "#e03131", "borderColor0": "#1c7ed6"}},
                *[{"name": ma, "type": "line", "encode": {"x": "날짜", "y": ma}, "showSymbol": False,
                   "itemStyle": {"color": color}, "lineStyle": {"width": 1.5, "color": color}}
                  for ma, color in (("MA20", "#f59f00"), ("MA60", "#2f9e44"), ("MA120", "#7048e8"))],
                {"name": "거래량", "type": "bar", "xAxisIndex": 1, "yAxisIndex": 1,
                 "encode": {"x": "날짜", "y": "거래량"}},
            ],
        },
        height=480,
        alt=f"{row['종목명']} 최근 1년 일봉과 이동평균선",
    )


with st.container(border=True):
    st.markdown("**주가 차트** · 최근 1년, 이동평균 20/60/120일")
    if has_prices:
        price_chart()
    else:
        st.warning(NO_PRICES, icon=":material/cloud_off:")

# ------------------------------------------------------------ 상세
left, right = st.columns(2)

with left, st.container(border=True, height="stretch"):
    st.markdown("**기본적 분석** · 업종·시장 내 백분위 (높을수록 좋음)")
    with st.container(horizontal=True):
        for axis in ("가치", "질", "성장"):
            st.metric(axis, f"{row[f'{axis}_점수']:.0f}", border=True)
    table = pd.DataFrame([
        {"축": ax, "지표": f"{name} ({label})", "값": row.get(name), "백분위": row.get(f"{name}_점수")}
        for name, (ax, _, label) in METRICS.items()
    ])
    st.dataframe(
        table, hide_index=True,
        column_config={
            "값": st.column_config.NumberColumn(format="%.2f"),
            "백분위": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.0f"),
        },
        alt="기본적 분석 지표별 값과 백분위",
    )
    st.caption(f"재무 기준: {row.get('기준연도', '-')} 연간 실적 · PER/PBR은 현재 주가 기준")
    for note in describe(row):
        st.markdown(note)

with right, st.container(border=True, height="stretch"):
    st.markdown("**기술적 분석** · 진입 시점 판단용")
    with st.container(horizontal=True):
        for k in ("추세", "모멘텀", "중기 수익률", "위험 관리"):
            v = row.get(f"기술_{k}")
            st.metric(k, "-" if pd.isna(v) else f"{v:.0f}", border=True)
    if has_prices:
        last = add_indicators(prices).iloc[-1]
        st.table({
            "현재가": f"{last['종가']:,.0f}원",
            "RSI(14)": f"{last['RSI']:.1f}",
            "MACD 히스토그램": f"{last['MACD_hist']:,.1f}",
            "20일선 대비": f"{last['종가'] / last['MA20'] - 1:+.1%}",
            "120일선 대비": f"{last['종가'] / last['MA120'] - 1:+.1%}",
        }, border="horizontal", width="content")
    else:
        st.caption(NO_PRICES)
    if row.get("기술코멘트"):
        for c in str(row["기술코멘트"]).split(" · "):
            st.markdown(f"- {c}")

# ------------------------------------------------------------ 뉴스
with st.container(border=True):
    st.markdown(f"**{coverage_label(news['coverage_days'], ds.NEWS_DAYS)} 뉴스** · "
                f"{news['count']}건 중 신호 감지 {len(news['hits'])}건")
    if news["coverage_days"] < ds.NEWS_DAYS:
        st.caption(f"기사가 많아 네이버에서 받을 수 있는 최근 {news['count']}건만 확인했습니다. "
                   f"그 이전 {ds.NEWS_DAYS}일 이내의 악재는 반영되지 않았을 수 있습니다.")
    if news_items is None:
        st.warning("뉴스를 받지 못해 위험 신호를 확인하지 못했습니다. 잠시 후 새로고침해 주세요.",
                   icon=":material/cloud_off:")
    if news["hits"]:
        hits = pd.DataFrame(news["hits"])[["일시", "언론사", "제목", "감지", "링크"]]
        st.dataframe(hits, hide_index=True,
                     column_config={"일시": st.column_config.DatetimeColumn(format="MM/DD HH:mm"),
                                    "링크": st.column_config.LinkColumn(display_text="열기")},
                     alt="위험 또는 호재 키워드가 감지된 뉴스")
    recent = (news_items or [])[:10]
    if recent:
        with st.expander("최신 뉴스 10건"):
            for n in recent:
                when = n["일시"].strftime("%m/%d %H:%M") if pd.notna(n["일시"]) else ""
                st.markdown(f"- [{n['제목']}]({n['링크']}) · {n['언론사']} {when}")

st.caption(ui.DISCLAIMER)
