"""주식 종목 진단기 — 실행: streamlit run app.py"""
import streamlit as st

import ui_common as ui

st.set_page_config(page_title="주식 종목 진단기", page_icon=":material/monitoring:", layout="wide")
ui.run_startup_tasks()

pages = [
    st.Page("app_pages/ranking.py", title="종목 순위", icon=":material/leaderboard:", default=True),
    st.Page("app_pages/diagnose.py", title="종목 진단", icon=":material/stethoscope:"),
    st.Page("app_pages/method.py", title="진단 방법", icon=":material/menu_book:"),
]
st.navigation(pages).run()
