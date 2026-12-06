"""Shared UI helpers: styling, charts, window selector."""
from __future__ import annotations

import json
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

from core.analytics import last_session, rebase
from core.config import WINDOWS

# ---- Design tokens (dark "terminal" theme) ---------------------------------
BG, PANEL, PANEL2, BORDER = "#0b0d10", "#12151a", "#181c22", "#262c35"
TEXT, MUTED, DIM, ACCENT = "#d4d7dc", "#8b929c", "#5d646e", "#38bdf8"
NAVY, BLUE, LIGHT_BLUE = TEXT, "#3b82f6", PANEL2        # kept for backwards compatibility
GREEN, RED, GREY = "#38bdf8", "#ef4444", "#8b929c"
GRID, ZERO_LINE = "rgba(255,255,255,0.06)", "rgba(255,255,255,0.28)"
SHADE = "rgba(59,130,246,0.10)"          # shaded regions (e.g. projections)
PALETTE = ["#3b82f6", "#f5a524", "#14b8a6", "#ef4444", "#a855f7",
           "#06b6d4", "#ec4899", "#84cc16", "#f97316", "#94a3b8"]
MONO = "JetBrains Mono, IBM Plex Mono, Consolas, Menlo, monospace"

TEMPLATE = "gmm"
pio.templates[TEMPLATE] = go.layout.Template(pio.templates["plotly_dark"])
pio.templates[TEMPLATE].layout.update(
    font=dict(family=MONO, color=TEXT, size=11),
    title=dict(font=dict(family=MONO, color="#e5e7eb")),
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    colorway=PALETTE,
    xaxis=dict(gridcolor=GRID, linecolor=BORDER, zerolinecolor=GRID, tickcolor=BORDER),
    yaxis=dict(gridcolor=GRID, linecolor=BORDER, zerolinecolor=GRID, tickcolor=BORDER),
    hoverlabel=dict(bgcolor=PANEL2, bordercolor=BORDER, font=dict(color=TEXT, family=MONO)),
    legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=MUTED)),
    geo=dict(bgcolor="rgba(0,0,0,0)"),
)

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600;700&display=swap');

:root {
    --bg: #0b0d10; --panel: #12151a; --panel2: #181c22; --border: #262c35;
    --line: #1d2229; --text: #d4d7dc; --bright: #e5e7eb; --muted: #8b929c; --dim: #5d646e;
    --accent: #38bdf8; --accent-bg: rgba(56,189,248,0.12); --red: #ef4444; --blue: #3b82f6;
}
html, body, .stApp, .stApp p, .stApp li, .stApp label, .stApp input, .stApp button,
.stApp textarea, .stApp td, .stApp th {
    font-family: 'JetBrains Mono', 'IBM Plex Mono', Consolas, Menlo, monospace;
}
/* Never override the icon font: Material icons are ligatures rendered from text. */
[data-testid="stIconMaterial"], .material-symbols-rounded, .material-icons {
    font-family: 'Material Symbols Rounded' !important;
}
.stApp {
    background: var(--bg);
    background-image: radial-gradient(rgba(255,255,255,0.025) 1px, transparent 1px);
    background-size: 22px 22px;
}

/* No sidebar in this app: hide its expand/collapse controls. */
[data-testid="stSidebarCollapsedControl"], [data-testid="stExpandSidebarButton"],
[data-testid="stSidebar"] { display: none !important; }

/* ---- Top bar ---- */
header[data-testid="stHeader"] {
    background: #0e1115;
    border-bottom: 1px solid var(--border);
}
header[data-testid="stHeader"] a, header[data-testid="stHeader"] span {
    letter-spacing: 0.08em; text-transform: uppercase; font-size: 0.78rem;
}

/* ---- Main container ---- */
[data-testid="stMainBlockContainer"], .block-container {
    padding-top: 4.6rem;
    padding-bottom: 2rem;
    max-width: 1680px;
}

/* ---- Typography ---- */
h1 {
    font-weight: 700 !important;
    font-size: 1.25rem !important;
    color: var(--bright) !important;
    text-transform: uppercase;
    letter-spacing: 0.14em;
    padding: 0.2rem 0 0.5rem 0 !important;
    border-bottom: 1px solid var(--border);
    margin-bottom: 0.8rem !important;
}
h1::before { content: "▌"; color: var(--accent); margin-right: 0.5rem; }
h3 {
    font-weight: 600 !important;
    font-size: 0.82rem !important;
    color: var(--bright) !important;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    background: var(--panel);
    border: 1px solid var(--border);
    border-left: 2px solid var(--accent);
    padding: 0.45rem 0.7rem !important;
    margin-top: 1.6rem !important;
    border-radius: 2px;
}
h5 { color: var(--muted) !important; font-weight: 600 !important; text-transform: uppercase;
     letter-spacing: 0.08em; font-size: 0.8rem !important; }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {
    color: var(--dim) !important; font-size: 0.74rem !important;
}
a { color: var(--blue); }

/* ---- Cards: tables, charts, expanders ---- */
[data-testid="stDataFrame"], [data-testid="stPlotlyChart"], [data-testid="stExpander"] details {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 3px;
}
[data-testid="stPlotlyChart"] { padding: 6px 4px; }
[data-testid="stMetric"] {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 3px;
    padding: 10px 14px;
}
[data-testid="stMetricLabel"] p { text-transform: uppercase; letter-spacing: 0.08em;
                                  font-size: 0.7rem !important; color: var(--muted) !important; }
[data-testid="stIFrame"], iframe { border-radius: 3px; }

/* ---- Inputs / buttons ---- */
.stButton button, [data-testid="stBaseButton-secondary"] {
    border-radius: 3px; border: 1px solid var(--border); background: var(--panel);
    text-transform: uppercase; letter-spacing: 0.06em; font-size: 0.76rem;
}
.stButton button:hover { border-color: var(--accent); color: var(--accent); }
[data-baseweb="select"] > div, [data-baseweb="input"] > div { border-radius: 3px !important; }
[data-testid="stWidgetLabel"] p { text-transform: uppercase; letter-spacing: 0.06em;
                                  font-size: 0.7rem !important; color: var(--muted) !important; }

/* ---- Tabs ---- */
[data-baseweb="tab-list"] { border-bottom: 1px solid var(--border); gap: 4px; }
[data-baseweb="tab"] { font-weight: 500; text-transform: uppercase; letter-spacing: 0.06em;
                       font-size: 0.76rem; }

/* ---- Session strip under the top bar ---- */
.gmm-strip {
    display: flex; align-items: center; gap: 10px; flex-wrap: wrap;
    font-size: 0.74rem; color: var(--muted); padding-top: 6px; letter-spacing: 0.04em;
    text-transform: uppercase;
}
.gmm-pill {
    background: var(--accent-bg); color: var(--accent); border: 1px solid rgba(56,189,248,0.45);
    border-radius: 3px; padding: 1px 8px; font-weight: 700; font-size: 0.68rem;
    letter-spacing: 0.1em;
}
.gmm-pill::before { content: "● "; }

/* ---- Ticker tape ---- */
.gmm-tape {
    display: flex; align-items: stretch; background: #0e1115; border: 1px solid var(--border);
    border-radius: 2px; overflow: hidden; font-size: 0.76rem; color: var(--text); height: 32px;
    margin-bottom: 0.35rem;
}
.gmm-tape-label {
    flex: 0 0 auto; display: flex; align-items: center; gap: 6px; padding: 0 12px;
    background: var(--accent-bg); color: var(--accent); font-weight: 700; font-size: 0.68rem;
    border-right: 1px solid rgba(56,189,248,0.35);
    letter-spacing: 0.1em; text-transform: uppercase; white-space: nowrap; z-index: 1;
}
.gmm-tape-view { flex: 1 1 auto; overflow: hidden; position: relative; }
.gmm-tape-track {
    display: inline-flex; white-space: nowrap; height: 100%; align-items: center;
    animation: gmm-scroll linear infinite; will-change: transform;
}
.gmm-tape-view:hover .gmm-tape-track { animation-play-state: paused; }
@keyframes gmm-scroll { from { transform: translateX(0); } to { transform: translateX(-50%); } }
.gmm-tape-item { padding: 0 22px; border-right: 1px solid var(--line); }
.gmm-tape-item b { color: var(--bright); }
.gmm-tape-item .x { color: var(--dim); }
.gmm-tape-item .pos { color: #38bdf8; } .gmm-tape-item .neg { color: #ef4444; }
.gmm-tape-item .flat { color: var(--muted); }
.gmm-dot {
    display: inline-block; width: 7px; height: 7px; border-radius: 50%; margin-right: 6px;
    vertical-align: middle;
}
.gmm-dot.open { background: #38bdf8; box-shadow: 0 0 6px #38bdf8; }
.gmm-dot.lunch { background: #f5a524; }
.gmm-dot.closed { background: #5d646e; }
@media (prefers-reduced-motion: reduce) {
    .gmm-tape-track { animation: none; }
    .gmm-tape-view { overflow-x: auto; }
}

/* ---- Market summary cards ---- */
.gmm-sum-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 10px;
}
.gmm-sum {
    background: var(--panel); border: 1px solid var(--border); border-radius: 3px;
    padding: 12px 14px; display: flex; flex-direction: column; gap: 6px;
    border-top: 2px solid var(--blue);
}
.gmm-sum.up { border-top-color: #38bdf8; } .gmm-sum.down { border-top-color: #ef4444; }
.gmm-sum .region {
    font-size: 0.7rem; font-weight: 700; color: var(--bright); letter-spacing: 0.12em;
    text-transform: uppercase;
}
.gmm-sum .idx { font-size: 0.76rem; color: var(--muted); font-weight: 500; }
.gmm-sum .mkt { font-size: 0.68rem; color: var(--dim); margin-top: 2px; }
.gmm-sum .mkt b { color: var(--muted); font-weight: 600; }
.gmm-sum .lvl {
    font-size: 1.4rem; font-weight: 700; color: var(--bright); font-variant-numeric: tabular-nums;
}
.gmm-sum .lvl span { font-size: 0.9rem; margin-left: 6px; }
.gmm-sum svg { width: 100%; height: 38px; display: block; }
.gmm-sum .stats {
    display: flex; justify-content: space-between; font-size: 0.72rem;
    font-variant-numeric: tabular-nums; border-top: 1px solid var(--line); padding-top: 6px;
}
.gmm-sum .stats div { text-align: center; flex: 1; }
.gmm-sum .stats .k { color: var(--dim); font-size: 0.62rem; font-weight: 600; letter-spacing: 0.08em; }
.gmm-sum .sec { font-size: 0.74rem; color: var(--muted); }
.gmm-sum .comment { font-size: 0.76rem; line-height: 1.5; color: #b4bac2; }
.gmm-sum .heads { border-top: 1px solid var(--line); padding-top: 6px; margin-top: auto; }
.gmm-sum .heads a {
    display: block; font-size: 0.72rem; line-height: 1.35; color: var(--text) !important;
    text-decoration: none !important; margin-bottom: 5px;
}
.gmm-sum .heads a:hover { color: var(--accent) !important; }
.gmm-sum .heads a::before { content: "› "; color: var(--accent); font-weight: 700; }
.gmm-sum .sig {
    display: inline-block; padding: 1px 7px; border-radius: 2px; font-size: 0.64rem;
    font-weight: 700; letter-spacing: 0.08em; margin-left: 8px; vertical-align: middle;
    border: 1px solid transparent;
}
.gmm-sum .sig.bull { background: rgba(56,189,248,0.12); color: #38bdf8; border-color: rgba(56,189,248,0.4); }
.gmm-sum .sig.bear { background: rgba(239,68,68,0.12); color: #ef4444; border-color: rgba(239,68,68,0.4); }
.gmm-sum .sig.mixed { background: rgba(245,165,36,0.10); color: #f5a524; border-color: rgba(245,165,36,0.35); }
.gmm-sum .kv {
    display: grid; grid-template-columns: 1fr auto; gap: 2px 10px; font-size: 0.72rem;
    color: var(--muted); border-top: 1px solid var(--line); padding-top: 6px;
    font-variant-numeric: tabular-nums;
}
.gmm-sum .kv b { color: var(--bright); font-weight: 600; text-align: right; }
.gmm-sum .comment p { margin: 0 0 5px 0; }

/* ---- Monitor table ---- */
.gmm-table-wrap {
    overflow: auto; background: var(--panel); border: 1px solid var(--border); border-radius: 3px;
}
.gmm-table {
    border-collapse: separate; border-spacing: 0; width: 100%; min-width: 1050px;
    font-size: 0.78rem; font-variant-numeric: tabular-nums; color: var(--text);
}
.gmm-table th {
    position: sticky; top: 0; z-index: 2; background: var(--panel2); color: var(--muted);
    font-weight: 600; font-size: 0.66rem; letter-spacing: 0.1em; text-transform: uppercase;
    padding: 8px 10px; text-align: right; white-space: nowrap;
    border-bottom: 1px solid var(--border);
}
.gmm-table td {
    padding: 6px 10px; border-bottom: 1px solid var(--line); text-align: right; white-space: nowrap;
}
.gmm-table th.l, .gmm-table td.l { text-align: left; }
.gmm-table tbody tr:hover td { background: #1a1f26; }
.gmm-table tr.region td {
    background: #0e1115; color: var(--accent); font-weight: 700; font-size: 0.66rem;
    letter-spacing: 0.12em; text-transform: uppercase; text-align: left;
    border-bottom: 1px solid var(--border); padding: 5px 10px;
}
.gmm-table td.name { font-weight: 600; color: var(--bright); }
.gmm-table td.muted, .gmm-table .muted { color: var(--muted); }
.gmm-table b { color: var(--bright); }
.gmm-table .spark { height: 34px; min-width: 150px; }
.gmm-table .spark svg { display: block; width: 100%; height: 34px; }
.gmm-table td svg { vertical-align: middle; }
.pos { color: #38bdf8; } .neg { color: #ef4444; } .flat { color: var(--muted); }

/* ---- News panel ---- */
.gmm-panel {
    background: var(--panel); border: 1px solid var(--border); border-radius: 3px;
    overflow: hidden; display: flex; flex-direction: column;
}
.gmm-panel-head {
    background: var(--panel2); color: var(--bright); padding: 8px 12px; font-size: 0.68rem;
    font-weight: 700; letter-spacing: 0.12em; text-transform: uppercase;
    border-bottom: 1px solid var(--border);
}
.gmm-panel-head::after {
    content: "● LIVE"; float: right; color: var(--accent); background: var(--accent-bg);
    border: 1px solid rgba(56,189,248,0.4); border-radius: 2px; padding: 0 6px;
    font-size: 0.6rem;
}
.gmm-news { overflow-y: auto; }
.gmm-news a {
    display: block; padding: 9px 12px; border-bottom: 1px solid var(--line);
    text-decoration: none !important; color: var(--text) !important;
}
.gmm-news a:hover { background: #1a1f26; }
.gmm-news .t { font-size: 0.78rem; font-weight: 600; line-height: 1.4; color: var(--bright); }
.gmm-news .m { font-size: 0.66rem; color: var(--dim); margin-top: 4px; text-transform: uppercase;
               letter-spacing: 0.04em; }
.gmm-news .tk {
    display: inline-block; background: rgba(59,130,246,0.14); color: #60a5fa; border-radius: 2px;
    padding: 0 5px; margin-right: 4px; font-weight: 600; border: 1px solid rgba(59,130,246,0.35);
}

/* ---- Equity analysis card ---- */
.gmm-card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 3px;
    padding: 14px 18px;
}
.gmm-co-name { font-size: 1.25rem; font-weight: 700; color: var(--bright); }
.gmm-co-sub { font-size: 0.78rem; color: var(--muted); margin-top: 2px; }
.gmm-badge {
    display: inline-block; background: var(--accent-bg); color: var(--accent); border-radius: 2px;
    border: 1px solid rgba(56,189,248,0.4); padding: 1px 8px; font-size: 0.72rem;
    font-weight: 700; margin-left: 8px; vertical-align: middle;
}
.gmm-label {
    font-size: 0.64rem; color: var(--dim); text-transform: uppercase; letter-spacing: 0.1em;
    font-weight: 600;
}
.gmm-summary {
    font-size: 0.78rem; line-height: 1.55; color: #b4bac2; max-height: 260px; overflow-y: auto;
    margin-top: 6px; padding-right: 6px;
}
.gmm-kv { display: grid; grid-template-columns: 1fr 1fr; gap: 10px 18px; margin-top: 6px; }
.gmm-kv .v {
    font-size: 1rem; font-weight: 600; color: var(--bright); font-variant-numeric: tabular-nums;
}
.gmm-perf {
    display: grid; grid-template-columns: repeat(7, minmax(90px, 1fr)); gap: 8px;
    overflow-x: auto;
}
.gmm-perf div {
    background: var(--panel); border: 1px solid var(--border); border-radius: 3px;
    padding: 8px 10px; text-align: center;
}
.gmm-perf .v { font-size: 1rem; font-weight: 700; font-variant-numeric: tabular-nums; }

/* ---- Scrollbars ---- */
::-webkit-scrollbar { width: 8px; height: 8px; }
::-webkit-scrollbar-track { background: var(--bg); }
::-webkit-scrollbar-thumb { background: #2b313a; border-radius: 2px; }
::-webkit-scrollbar-thumb:hover { background: #3a414b; }

.gmm-footer {
    margin-top: 2.5rem; padding-top: 0.8rem; border-top: 1px solid var(--border);
    font-size: 0.68rem; color: var(--dim); text-transform: uppercase; letter-spacing: 0.06em;
}
</style>
"""


def sparkline(s: pd.Series, up: bool, w: int = 200, h: int = 38) -> str:
    """Inline SVG mini line chart (blue if up, red if down), stretched to its box."""
    s = s.dropna()
    if len(s) < 2:
        return ""
    lo, hi = float(s.min()), float(s.max())
    span = (hi - lo) or 1.0
    pts = [(i * w / (len(s) - 1), h - 3 - (v - lo) / span * (h - 6)) for i, v in enumerate(s)]
    line = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    color = "#38bdf8" if up else "#ef4444"
    fill = "rgba(56,189,248,0.12)" if up else "rgba(239,68,68,0.12)"
    return (f'<svg viewBox="0 0 {w} {h}" preserveAspectRatio="none" aria-hidden="true">'
            f'<polygon points="0,{h} {line} {w},{h}" fill="{fill}"/>'
            f'<polyline points="{line}" fill="none" stroke="{color}" stroke-width="1.6" '
            'vector-effect="non-scaling-stroke"/></svg>')


def color_signed(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return f"color: {GREY}"
    return f"color: {GREEN}" if v > 0 else (f"color: {RED}" if v < 0 else "")


def fmt_num(v, nd=2):
    return "–" if v is None or pd.isna(v) else f"{v:,.{nd}f}"


def fmt_pct(v, nd=2):
    return "–" if v is None or pd.isna(v) else f"{v:+.{nd}f}%"


def fmt_bp(v):
    return "–" if v is None or pd.isna(v) else f"{v:+.1f}"


def window_selector(key: str, default: str = "1Y") -> str:
    opts = list(WINDOWS)
    return st.radio("Window", opts, index=opts.index(default), horizontal=True,
                    key=key, label_visibility="collapsed")


def prepare_window(close: pd.DataFrame, window: str) -> pd.DataFrame:
    if window == "1D":
        return pd.concat({c: last_session(close[c]) for c in close.columns}, axis=1)
    return close


def line_chart(df: pd.DataFrame, title: str = "", y_title: str = "",
               rebased: bool = False, height: int = 420, window: str | None = None,
               colors: list[str] | None = None) -> go.Figure:
    fig = go.Figure()
    colors = colors or PALETTE
    for i, col in enumerate(df.columns):
        s = df[col].dropna()
        if s.empty:
            continue
        if rebased:
            s = rebase(s)
        fig.add_trace(go.Scatter(x=s.index, y=s.values, mode="lines", name=str(col),
                                 line=dict(width=1.8, color=colors[i % len(colors)])))
    fig.update_layout(
        title=dict(text=title, x=0, font=dict(size=15)),
        template=TEMPLATE, height=height, hovermode="x unified",
        margin=dict(l=10, r=10, t=45 if title else 10, b=10),
        legend=dict(orientation="h", y=1.02, x=1, xanchor="right", yanchor="bottom"),
        yaxis_title=("Rebased (100 = start)" if rebased else y_title),
    )
    if window in ("1W", "1M"):
        fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
    fig.update_xaxes(showgrid=False)
    return fig


def apply_style():
    """Inject the global stylesheet and the logo shown in the top navigation bar."""
    st.markdown(CSS, unsafe_allow_html=True)
    st.logo("assets/logo.svg", size="large")


def top_strip():
    """Thin session bar under the top navigation: timestamp + refresh button."""
    left, right = st.columns([6, 1], vertical_alignment="center")
    left.markdown(
        f'<div class="gmm-strip"><span class="gmm-pill">LIVE</span>'
        f'Session {datetime.now():%d %b %Y · %H:%M} · Free data, may be delayed</div>',
        unsafe_allow_html=True)
    if right.button("↻  Refresh data", width="stretch"):
        st.cache_data.clear()
        st.rerun()


def footer():
    st.markdown(
        '<div class="gmm-footer">Sources: Yahoo Finance (yfinance), companiesmarketcap.com, '
        "Wikipedia, FRED, ECB Data Portal, Bank of Japan, CNBC, Eurostat, OECD, BIS, IMF, "
        "Trading Economics, ForexFactory. Free data – may be delayed. "
        "Not investment advice.</div>", unsafe_allow_html=True)


def safe(section: str):
    """Decorator: show a warning instead of crashing the whole page."""
    def deco(fn):
        def wrapper(*a, **k):
            try:
                return fn(*a, **k)
            except Exception as e:  # noqa: BLE001
                st.warning(f"{section}: data unavailable ({type(e).__name__}: {e})")
        return wrapper
    return deco


def tradingview_widget(config: dict, height: int, alt: str = "TradingView chart"):
    """Embed the TradingView Advanced Chart widget (free, no key) with a fixed height."""
    cfg = json.dumps(config).replace("</", "<\\/")
    # The embed script resizes its container to 100% of <body>: give html/body a real
    # height, otherwise the chart collapses to the iframe's default ~150px.
    # st.iframe with a fixed int height (components.v1.html is deprecated in
    # Streamlit >= 1.5x and its shim auto-sizes the frame to the collapsed content).
    st.iframe(f"""
<style>html, body {{ height: 100%; margin: 0; padding: 0; background: #12151a; }}</style>
<div class="tradingview-widget-container" style="height:{height}px;width:100%">
  <div class="tradingview-widget-container__widget" style="height:{height}px;width:100%"></div>
  <script type="text/javascript" async
    src="https://s3.tradingview.com/external-embedding/embed-widget-advanced-chart.js">
  {cfg}
  </script>
</div>""", height=height + 20, alt=alt)
