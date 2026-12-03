"""Smart Pricing – sub-pages: Structured Products, Vanillas & Exotics Options, Swaps
(IRS & FX Swap) and Forwards (FX & Equity).
UI lives in views/sp_*.py, pricing models in pricing/*.py."""
import streamlit as st

from views import sp_forwards, sp_options, sp_structured, sp_swaps
from views.sp_common import apply_css

st.title("Smart Pricing")
apply_css()

SUB_TABS = {
    "Structured Products": sp_structured.render,
    "Vanillas & Exotics Options": sp_options.render,
    "Swaps (IRS & FX Swap)": sp_swaps.render,
    "Forwards (FX & Equity)": sp_forwards.render,
}

# Only the open sub-tab runs (st.tabs with on_change="rerun" + .open).
for _tab, _render in zip(st.tabs(list(SUB_TABS), key="sp_tab", on_change="rerun"),
                         SUB_TABS.values()):
    with _tab:
        if _tab.open:
            _render()
