import streamlit as st

import ui_common as ui

st.title("종목 순위")
st.caption("시가총액 상위 종목을 기본·기술·뉴스 점수로 진단해 종합 점수가 높은 순으로 보여줍니다.")

with st.sidebar:
    picked = st.segmented_control("분석 대상(시총 상위)", [100, 200, 300],
                                  format_func=lambda n: f"{n}개", default=ui.universe_size())
    if picked:
        st.session_state.universe_size = picked
    st.caption("오늘 받은 데이터는 저장해두고 다시 쓰므로, 같은 날 다시 열면 빠르게 열립니다.")

df = ui.get_universe()
passed = df[df["통과"]]

listing_day = ui.load_listing().attrs.get("기준일", "최신")
if listing_day != "최신":
    st.caption(f"종목 목록·시가총액은 {listing_day} 기준입니다(오늘 자 목록이 아직 공개되지 않음).")

with st.container(horizontal=True):
    st.metric("분석 종목", f"{len(df)}개", border=True)
    st.metric("필터 통과", f"{len(passed)}개", border=True)
    st.metric("A·B 등급", f"{passed['등급'].isin(['A', 'B']).sum()}개", border=True)
    st.metric("제외", f"{(~df['통과']).sum()}개", border=True)
    n_err = int((df["수집오류"] != "").sum())
    st.metric("수집 실패", f"{n_err}개", border=True,
              help="재무·주가·뉴스 중 일부를 받지 못한 종목. 해당 항목은 중립값으로 계산했고, 순위표의 '수집오류' 열에 표시됩니다.")

if n_err:
    st.warning(f"{n_err}개 종목은 일부 데이터를 받지 못했습니다. 특히 '뉴스' 실패 종목은 위험 신호를 확인하지 못한 상태입니다.",
               icon=":material/warning:")

# ---- 필터
with st.container(horizontal=True, vertical_alignment="bottom"):
    markets = st.pills("시장", ["KOSPI", "KOSDAQ"], selection_mode="multi", default=["KOSPI", "KOSDAQ"])
    grades = st.pills("등급", ["A", "B", "C", "D", "E"], selection_mode="multi", default=["A", "B", "C", "D", "E"])
    industries = st.multiselect("업종", sorted(passed["업종"].dropna().unique()), placeholder="전체 업종")

view = passed[passed["시장"].isin(markets or []) & passed["등급"].isin(grades or [])]
if industries:
    view = view[view["업종"].isin(industries)]

cols = ["순위", "종목명", "코드", "시장", "업종", "등급", "종합점수", "기본점수", "가치_점수", "질_점수", "성장_점수",
        "기술점수", "뉴스점수", "뉴스확인일", "PER", "PBR", "ROE", "기술코멘트", "수집오류"]
score_col = lambda label: st.column_config.ProgressColumn(label, min_value=0, max_value=100, format="%.1f")

st.caption("행을 클릭하면 해당 종목의 상세 진단으로 이동합니다.")
event = st.dataframe(
    view[cols],
    hide_index=True,
    on_select="rerun",
    selection_mode="single-row",
    key="rank_table",
    height=560,
    column_config={
        "순위": st.column_config.NumberColumn(format="%d", width="small", pinned=True),
        "종목명": st.column_config.TextColumn(pinned=True),
        "종합점수": score_col("종합"),
        "기본점수": score_col("기본"),
        "가치_점수": score_col("가치"),
        "질_점수": score_col("질"),
        "성장_점수": score_col("성장"),
        "기술점수": score_col("기술"),
        "뉴스점수": score_col("뉴스"),
        "뉴스확인일": st.column_config.NumberColumn(
            "뉴스 확인(일)", format="%.1f",
            help="뉴스에서 악재를 확인한 기간. 기사가 많은 대형주는 네이버가 주는 기사 수 한도 때문에 30일보다 짧습니다."),
        "PER": st.column_config.NumberColumn(format="%.1f"),
        "PBR": st.column_config.NumberColumn(format="%.2f"),
        "ROE": st.column_config.NumberColumn("ROE(%)", format="%.1f"),
        "기술코멘트": st.column_config.TextColumn("차트 코멘트"),
        "수집오류": st.column_config.TextColumn("수집오류", help="받지 못한 데이터. 해당 점수는 중립값입니다."),
    },
    alt="종합 점수 기준 종목 순위표",
)

if event.selection.rows:
    st.session_state.diagnose_code = view.iloc[event.selection.rows[0]]["코드"]
    st.switch_page("app_pages/diagnose.py")

excluded = df[~df["통과"]]
with st.expander(f"필터에서 제외된 종목 {len(excluded)}개"):
    st.dataframe(
        excluded[["종목명", "코드", "업종", "탈락사유", "위험신호", "수집오류", "종합점수"]],
        hide_index=True,
        alt="재무 필터 또는 뉴스 위험 신호로 제외된 종목",
    )

st.caption(ui.DISCLAIMER)
