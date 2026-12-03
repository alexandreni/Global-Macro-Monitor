"""Global Macro Monitor – entry point.  Run:  python -m streamlit run app.py"""
import streamlit as st

from core.ui import apply_style, footer, top_strip

st.set_page_config(page_title="Global Macro Monitor", page_icon="assets/logo.svg",
                   layout="wide", initial_sidebar_state="collapsed")

pages = [
    st.Page("views/equity.py", title="Equity", default=True),
    st.Page("views/fixed_income.py", title="Fixed Income & FX"),
    st.Page("views/commodity.py", title="Commodities"),
    st.Page("views/macro.py", title="Global Economy"),
    st.Page("views/smart_pricing.py", title="Smart Pricing"),
]
nav = st.navigation(pages, position="top")
apply_style()
top_strip()
nav.run()
footer()
