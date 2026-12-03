"""Commodities & Digital Assets page: fixed header (ticker tape + title) and 6 sub-tabs
(only the open one runs): Overview & Allocation, Energy, Precious Metals, Industrial Metals,
Softs & Agriculture, Major Cryptos (views/crypto_tab.py). The allocation engine lives in
views/cmd_alloc_tab.py / core/cmd_alloc.py."""
import html
from types import SimpleNamespace

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from core import cmd_alloc as ca
from core import data
from core.analytics import perf_stats
from core.config import COMMODITY_GROUPS, POWER_ZONES
from core.ui import GREEN, GREY, PALETTE, RED, TEMPLATE, safe, sparkline
from views import cmd_alloc_tab, crypto_tab

_tape_slot = st.container()     # WTI / Brent / Gold / Silver / BTC / ETH ticker tape
st.title("Commodities & Digital Assets")

ITEMS = {name: (tk, unit, exch, grp) for grp, rows in COMMODITY_GROUPS.items()
         for name, tk, unit, exch in rows}
WINDOWS = {"1M": pd.DateOffset(months=1), "3M": pd.DateOffset(months=3),
           "6M": pd.DateOffset(months=6), "YTD": None, "1Y": pd.DateOffset(years=1),
           "3Y": pd.DateOffset(years=3), "5Y": pd.DateOffset(years=5)}
CHART_H = 400            # plotly charts
PANEL_H = 505            # news panels: ~ chart + its controls
MMBTU_PER_MWH = 3.412142
ALIGNED_COLS = [1.25, 1.2, 1]   # table | chart | chart, shared by the controls row


def esc(x) -> str:
    return html.escape("" if x is None else str(x))


def pct_cell(v) -> str:
    if v is None or pd.isna(v):
        return '<span class="flat">–</span>'
    cls = "pos" if v > 0 else "neg" if v < 0 else "flat"
    return f'<span class="{cls}">{v:+.2f}%</span>'


@st.cache_data(ttl=900, show_spinner=False)
def load_close() -> pd.DataFrame:
    """5Y daily closes of every contract (+ EUR/USD for unit conversions), by name."""
    tickers = tuple(v[0] for v in ITEMS.values()) + ("EURUSD=X",)
    close = data.yf_close(tickers, period="5y", interval="1d")
    names = {v[0]: k for k, v in ITEMS.items()} | {"EURUSD=X": "EURUSD"}
    return close.rename(columns=names)


def series(name: str) -> pd.Series:
    close = load_close()
    return close[name].dropna() if name in close else pd.Series(dtype=float)


def power(zone: str) -> pd.Series:
    try:
        got = data.power_prices(tuple(POWER_ZONES.values()))
    except Exception:
        return pd.Series(dtype=float)
    return got.get(POWER_ZONES[zone], pd.Series(dtype=float))


def cut(obj, win: str):
    """Trim a series / frame to a display window ending at its last date."""
    if obj.empty:
        return obj
    last = obj.index[-1]
    off = WINDOWS[win]
    start = pd.Timestamp(last.year, 1, 1) if off is None else last - off
    return obj[obj.index >= start]


# --------------------------------------------------------------------------
# 0. Ticker tape (refreshes every 5 min, pauses on hover)
# --------------------------------------------------------------------------
TAPE = [("WTI", "CL=F", "$"), ("Brent", "BZ=F", "$"), ("Gold", "GC=F", "$"),
        ("Silver", "SI=F", "$"), ("BTC", "BTC-USD", "$"), ("ETH", "ETH-USD", "$")]


@st.fragment(run_every=300)
def commodity_tape():
    try:
        close = data.yf_close(tuple(t for _, t, _ in TAPE), period="5d", interval="1d")
    except Exception:
        return
    items = []
    for name, tk, cur in TAPE:
        s = close[tk].dropna() if tk in close else pd.Series(dtype=float)
        if s.empty:
            continue
        last = s.iloc[-1]
        pct = (last / s.iloc[-2] - 1) * 100 if len(s) > 1 else np.nan
        chg = last - s.iloc[-2] if len(s) > 1 else np.nan
        cls = "flat" if pd.isna(pct) or pct == 0 else ("pos" if pct > 0 else "neg")
        arrow = "▲" if cls == "pos" else "▼" if cls == "neg" else "■"
        items.append(f'<span class="gmm-tape-item"><b>{esc(name)}</b> {cur}{last:,.2f} '
                     f'<span class="{cls}">{arrow} {chg:+,.2f} ({pct:+.2f}%)</span></span>')
    if not items:
        return
    track = "".join(items) * 2                       # 6 items: repeat to fill wide screens
    st.markdown(f'<div class="gmm-tape"><div class="gmm-tape-label">Commodities</div>'
                f'<div class="gmm-tape-view"><div class="gmm-tape-track" '
                f'style="animation-duration:60s">{track}{track}</div></div></div>',
                unsafe_allow_html=True)


with _tape_slot:
    commodity_tape()


def window_ctl(key: str, default: str = "1Y") -> str:
    return st.segmented_control("Window", list(WINDOWS), default=default, key=key,
                                label_visibility="collapsed") or default


def style(fig: go.Figure, title: str, height: int = CHART_H, legend: bool = True) -> go.Figure:
    fig.update_layout(template=TEMPLATE, height=height, hovermode="x unified",
                      margin=dict(l=10, r=10, t=45, b=10), showlegend=legend,
                      title=dict(text=title, x=0, font=dict(size=14)),
                      legend=dict(orientation="h", y=1.02, x=1, xanchor="right",
                                  yanchor="bottom"))
    fig.update_xaxes(showgrid=False)
    return fig


# --------------------------------------------------------------------------
# Shared building blocks: price table + news panel
# --------------------------------------------------------------------------
TABLE_CSS = """<style>
.gmm-cmd td, .gmm-cmd th { padding: 5px 7px !important; }
.gmm-cmd td.name { white-space: normal; }
</style>"""
st.markdown(TABLE_CSS, unsafe_allow_html=True)


def price_table(rows: list[tuple[str, pd.Series, str, str]], note: str = "",
                height: int | None = None, max_height: int | None = None):
    """rows: (name, daily series, unit, exchange). Last, 1D/1M/YTD/1Y and a 6M trend.
    With height, the table is stretched to exactly that many px (to align with charts)."""
    head = ("<tr style='height:34px'><th class='l'>Contract</th><th>Last</th><th>1D</th>"
            "<th>1M</th><th>YTD</th><th>1Y</th><th class='l'>6M</th></tr>")
    body, dates = [], []
    for name, s, unit, exch in rows:
        p = perf_stats(s)
        if pd.isna(p["Last"]):
            continue
        dates.append(s.index[-1])
        nd = 2 if p["Last"] >= 10 else 3
        trend = s[s.index >= s.index[-1] - pd.DateOffset(months=6)]
        up = len(trend) > 1 and trend.iloc[-1] >= trend.iloc[0]
        body.append(
            f"<tr><td class='l name'>{esc(name)}<br><span class='muted' style='font-weight:400;"
            f"font-size:0.72rem'>{esc(exch)} · {esc(unit)}</span></td>"
            f"<td><b>{p['Last']:,.{nd}f}</b></td><td>{pct_cell(p['1D %'])}</td>"
            f"<td>{pct_cell(p['1M %'])}</td><td>{pct_cell(p['YTD %'])}</td>"
            f"<td>{pct_cell(p['1Y %'])}</td>"
            f"<td class='l'><div class='spark' style='min-width:64px'>"
            f"{sparkline(trend, up, w=90, h=34)}</div></td></tr>")
    if not body:
        st.info("No price data available.")
        return
    wrap = (f' style="height:{height}px"' if height
            else f' style="max-height:{max_height}px"' if max_height else "")
    tbl = "min-width:0" + (";height:100%" if height else "")
    st.markdown(f'<div class="gmm-table-wrap"{wrap}><table class="gmm-table gmm-cmd" '
                f'style="{tbl}">'
                f"<thead>{head}</thead><tbody>{''.join(body)}</tbody></table></div>",
                unsafe_allow_html=True)
    st.caption(f"Last close {dates[0]:%d %b %Y}. Front-month continuous futures "
               f"(Yahoo Finance, delayed).{(' ' + note) if note else ''}")


def _ago(ts) -> str:
    if ts is None or pd.isna(ts):
        return ""
    mins = int((pd.Timestamp.now(tz="UTC") - ts).total_seconds() // 60)
    if mins < 60:
        return f"{max(mins, 1)} min ago"
    if mins < 24 * 60:
        return f"{mins // 60} h ago"
    return ts.strftime("%d %b")


def news_panel(title: str, queries: tuple[str, ...], rss: tuple[str, ...]):
    news = data.yahoo_news(queries, rss, per_query=8).head(25)
    items = []
    for _, n in news.iterrows():
        link = str(n["link"])
        if not link.startswith(("https://", "http://")) or str(n["title"]).startswith("BC-"):
            continue                                   # AP wire tables ("BC-BOT-Table")
        tks = "".join(f'<span class="tk">{esc(t)}</span>' for t in (n["tickers"] or ())[:3])
        items.append(
            f'<a href="{esc(link)}" target="_blank" rel="noopener noreferrer">'
            f'<div class="t">{esc(n["title"])}</div>'
            f'<div class="m">{tks}{esc(n["publisher"])} · {_ago(n["published"])}</div></a>')
    body = "".join(items) or '<div style="padding:12px">No headlines available.</div>'
    st.markdown(f'<div class="gmm-panel" style="height:{PANEL_H}px">'
                f'<div class="gmm-panel-head">{esc(title)}</div>'
                f'<div class="gmm-news">{body}</div></div>', unsafe_allow_html=True)


def group_rows(group: str) -> list[tuple[str, pd.Series, str, str]]:
    return [(n, series(n), unit, exch) for n, _, unit, exch in COMMODITY_GROUPS[group]]


def price_chart(group: str, key: str, ctl, color_offset: int = 0):
    """Single-contract price chart; its contract selector and window go into `ctl`."""
    names = [n for n, *_ in COMMODITY_GROUPS[group]]
    with ctl:
        c1, c2 = st.columns([1, 1.6])
        name = c1.selectbox("Contract", names, key=f"{key}_name",
                            label_visibility="collapsed")
        with c2:
            win = window_ctl(f"{key}_win")
    s = cut(series(name), win)
    if s.empty:
        st.info(f"{name}: no data.")
        return
    color = PALETTE[(names.index(name) + color_offset) % len(PALETTE)]
    chg = (s.iloc[-1] / s.iloc[0] - 1) * 100
    fig = go.Figure(go.Scatter(x=s.index, y=s.values, mode="lines", name=name,
                               line=dict(color=color, width=2), fill="tozeroy",
                               fillcolor="rgba(59,130,246,0.05)",
                               hovertemplate="%{y:,.2f}<extra></extra>"))
    lo, hi = s.min(), s.max()
    fig.update_yaxes(range=[lo - (hi - lo) * 0.1, hi + (hi - lo) * 0.1],
                     title=ITEMS[name][1])
    st.plotly_chart(style(fig, f"<b>{name}</b> · {s.iloc[-1]:,.2f} "
                               f"<span style='color:{GREEN if chg >= 0 else RED}'>"
                               f"({chg:+.1f}% over {win})</span>", legend=False),
                    use_container_width=True)


# --------------------------------------------------------------------------
# 1. Precious metals: table | price chart | gold/silver & gold/platinum ratios
# --------------------------------------------------------------------------
@safe("Precious-metal ratios")
def precious_ratios(ctl):
    pair = ctl.segmented_control("Ratio", ["Gold / Silver", "Gold / Platinum"],
                                 default="Gold / Silver", key="pm_ratio",
                                 label_visibility="collapsed") or "Gold / Silver"
    other = pair.split(" / ")[1]
    full = (series("Gold") / series(other)).dropna()
    if full.empty:
        st.info("Ratio unavailable.")
        return
    s = cut(full, "5Y")
    mu, sd = s.mean(), s.std()
    fig = go.Figure()
    fig.add_hrect(y0=mu - sd, y1=mu + sd, fillcolor="rgba(59,130,246,0.07)", line_width=0)
    fig.add_trace(go.Scatter(x=s.index, y=s.values, mode="lines", name=pair,
                             line=dict(color="#c99700", width=1.8),
                             hovertemplate="%{y:.1f}x<extra></extra>"))
    fig.add_hline(y=mu, line=dict(color=GREY, width=1, dash="dot"),
                  annotation_text=f"5Y avg {mu:.1f}x", annotation_position="top left",
                  annotation_font=dict(size=11, color=GREY))
    z = (s.iloc[-1] - mu) / sd if sd else np.nan
    st.plotly_chart(style(fig, f"<b>{pair} ratio</b> · {s.iloc[-1]:.1f}x "
                               f"<span style='color:{GREY}'>(z = {z:+.1f})</span>",
                          legend=False), use_container_width=True)
    st.caption("Ounces of the second metal one ounce of gold buys. Shaded band = 5Y mean ±1σ; "
               "a high ratio means gold is expensive relative to the other metal.")


@safe("Precious metals")
def precious_section():
    st.subheader("Precious metals")
    _, k2, k3 = st.columns(ALIGNED_COLS, gap="medium")      # controls row
    c1, c2, c3 = st.columns(ALIGNED_COLS, gap="medium")      # blocks, same height
    with c1:
        price_table(group_rows("Precious metals"), height=CHART_H)
    with c2:
        price_chart("Precious metals", "pm", k2)
    with c3:
        precious_ratios(k3)


# --------------------------------------------------------------------------
# 2. Energy: oil (table | WTI-Brent | news) then gas & power (2 charts)
# --------------------------------------------------------------------------
@safe("Crude oil chart")
def oil_chart():
    win = window_ctl("oil_win")
    wti, brent = cut(series("WTI crude"), win), cut(series("Brent crude"), win)
    if wti.empty or brent.empty:
        st.info("Crude oil data unavailable.")
        return
    spread = (brent - wti).dropna()
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.7, 0.3],
                        vertical_spacing=0.06)
    fig.add_trace(go.Scatter(x=wti.index, y=wti.values, name="WTI", mode="lines",
                             line=dict(color="#3b82f6", width=1.8)), 1, 1)
    fig.add_trace(go.Scatter(x=brent.index, y=brent.values, name="Brent", mode="lines",
                             line=dict(color="#f5a524", width=1.8)), 1, 1)
    fig.add_trace(go.Bar(x=spread.index, y=spread.values, name="Brent–WTI",
                         marker_color=["#38bdf8" if v >= 0 else RED for v in spread.values]),
                  2, 1)
    fig.update_yaxes(title_text="USD/bbl", row=1, col=1)
    fig.update_yaxes(title_text="Spread", row=2, col=1)
    style(fig, f"<b>WTI vs Brent</b> · Brent–WTI spread {spread.iloc[-1]:+.2f} USD/bbl")
    fig.update_layout(bargap=0)
    st.plotly_chart(fig, use_container_width=True)


@safe("Natural gas chart")
def gas_chart():
    win = window_ctl("gas_win")
    ttf = series("Nat. gas Dutch TTF")
    hh = series("Nat. gas Henry Hub")
    fx = series("EURUSD").reindex(hh.index).ffill()
    hh_eur = (hh * MMBTU_PER_MWH / fx).dropna()            # USD/MMBtu -> EUR/MWh
    ttf, hh_eur = cut(ttf, win), cut(hh_eur, win)
    if ttf.empty and hh_eur.empty:
        st.info("Gas data unavailable.")
        return
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ttf.index, y=ttf.values, name="Dutch TTF", mode="lines",
                             line=dict(color="#a855f7", width=1.8)))
    fig.add_trace(go.Scatter(x=hh_eur.index, y=hh_eur.values, name="Henry Hub (converted)",
                             mode="lines", line=dict(color="#38bdf8", width=1.8)))
    fig.update_yaxes(title="EUR/MWh")
    ratio = ttf.iloc[-1] / hh_eur.iloc[-1] if len(ttf) and len(hh_eur) else np.nan
    st.plotly_chart(style(fig, f"<b>Natural gas · Europe vs US</b> · TTF {ttf.iloc[-1]:,.1f} "
                               f"EUR/MWh ({ratio:.1f}x Henry Hub)"),
                    use_container_width=True)
    st.caption("Henry Hub converted to EUR/MWh (1 MWh = 3.412 MMBtu, at EUR/USD spot) so both "
               "hubs are comparable; the gap reflects LNG shipping and regas costs.")


@safe("Power prices chart")
def power_chart():
    c1, c2 = st.columns([1.6, 1])
    with c1:
        win = window_ctl("pw_win", "3M")
    smooth = c2.toggle("7D average", value=True, key="pw_smooth")
    fig = go.Figure()
    last = []
    for i, zone in enumerate(POWER_ZONES):
        s = power(zone)
        if s.empty:
            continue
        last.append(f"{zone[:2].upper()} {s.iloc[-1]:,.0f}")
        if smooth:
            s = s.rolling(7, min_periods=1).mean()
        s = cut(s, win if win not in ("3Y", "5Y") else "1Y")
        fig.add_trace(go.Scatter(x=s.index, y=s.values, name=zone, mode="lines",
                                 line=dict(color=PALETTE[i], width=1.8),
                                 hovertemplate="%{y:,.1f}<extra></extra>"))
    if not fig.data:
        st.info("Power prices unavailable (Energy-Charts API rate-limited); retry shortly.")
        return
    fig.update_yaxes(title="EUR/MWh")
    st.plotly_chart(style(fig, "<b>Electricity · day-ahead spot</b> · last "
                               + " · ".join(last) + " EUR/MWh"), use_container_width=True)
    st.caption("Daily average of the EPEX/OMIE day-ahead auction per bidding zone "
               "(Fraunhofer ISE Energy-Charts). History limited to ~13 months.")


@safe("Energy")
def energy_section():
    st.subheader("Energy · Crude oil")
    c1, c2, c3 = st.columns([1.25, 1.2, 1], gap="medium")
    with c1:
        rows = group_rows("Energy")
        days = []
        for zone in POWER_ZONES:
            s = power(zone)
            rows.append((f"Power {zone} (day-ahead)", s, "EUR/MWh", "EPEX/OMIE spot"))
            days += [s.index[-1]] if len(s) else []
        price_table(rows, "Power: daily average day-ahead auction price"
                    + (f", delivery day {max(days):%d %b}." if days else "."),
                    max_height=PANEL_H)          # scrolls; same height as the news panel
    with c2:
        oil_chart()
    with c3:
        news_panel("Top news · Energy · Yahoo Finance",
                   ("oil prices", "OPEC", "crude oil", "natural gas prices", "LNG",
                    "electricity prices Europe"),
                   ("CL=F", "BZ=F", "NG=F"))
    st.subheader("Energy · Gas & electricity")
    g1, g2 = st.columns(2, gap="medium")
    with g1:
        gas_chart()
    with g2:
        power_chart()


# --------------------------------------------------------------------------
# 3. Industrial metals: table | price chart | copper/gold vs US 10Y
# --------------------------------------------------------------------------
@safe("Copper/gold ratio")
def copper_gold(ctl):
    with ctl:
        win = window_ctl("cu_win", "3Y")
    ratio = cut((series("Copper") / series("Gold") * 1000).dropna(), win)
    if ratio.empty:
        st.info("Copper/gold ratio unavailable.")
        return
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=ratio.index, y=ratio.values, name="Copper/Gold ×1000",
                             mode="lines", line=dict(color="#d9774b", width=1.8)),
                  secondary_y=False)
    try:
        y10 = cut(data.fred_series("DGS10", "2019-01-01"), win)
        fig.add_trace(go.Scatter(x=y10.index, y=y10.values, name="US 10Y yield (rhs)",
                                 mode="lines", line=dict(color="#3b82f6", width=1.4,
                                                         dash="dot")), secondary_y=True)
        fig.update_yaxes(title_text="%", secondary_y=True, showgrid=False)
    except Exception:
        pass
    fig.update_yaxes(title_text="Ratio ×1000", secondary_y=False)
    st.plotly_chart(style(fig, f"<b>Copper / Gold ratio</b> · {ratio.iloc[-1]:.2f}"),
                    use_container_width=True)
    st.caption("Growth barometer: copper (cyclical demand) over gold (safe haven). "
               "It historically tracks the US 10Y yield.")


@safe("Industrial metals")
def industrial_section():
    st.subheader("Industrial metals")
    _, k2, k3 = st.columns(ALIGNED_COLS, gap="medium")
    c1, c2, c3 = st.columns(ALIGNED_COLS, gap="medium")
    with c1:
        price_table(group_rows("Industrial metals"),
                    "Nickel, zinc and other LME metals have no free feed; "
                    "DBB (Cu/Al/Zn basket ETF) is the proxy.", height=CHART_H)
    with c2:
        price_chart("Industrial metals", "im", k2, color_offset=3)
    with c3:
        copper_gold(k3)


# --------------------------------------------------------------------------
# 4. Soft commodities: table | performance bars | news
# --------------------------------------------------------------------------
@safe("Soft commodities performance")
def softs_perf():
    hz = st.segmented_control("Horizon", ["1W", "1M", "YTD", "1Y"], default="YTD",
                              key="sf_hz", label_visibility="collapsed") or "YTD"
    vals = {n: perf_stats(series(n))[f"{hz} %"] for n, *_ in COMMODITY_GROUPS["Soft commodities"]}
    s = pd.Series(vals).dropna().sort_values()
    if s.empty:
        st.info("Performance unavailable.")
        return
    fig = go.Figure(go.Bar(x=s.values, y=s.index, orientation="h",
                           marker_color=[GREEN if v >= 0 else RED for v in s.values],
                           text=[f"{v:+.1f}%" for v in s.values], textposition="outside",
                           cliponaxis=False, hovertemplate="%{y}: %{x:+.2f}%<extra></extra>"))
    pad = max(abs(s.min()), abs(s.max())) * 0.25
    fig.update_xaxes(range=[min(0, s.min()) - pad, max(0, s.max()) + pad], ticksuffix="%",
                     zeroline=True, zerolinecolor=GREY)
    style(fig, f"<b>Soft commodities · {hz} performance</b>", legend=False)
    fig.update_layout(hovermode="closest")
    fig.update_yaxes(showgrid=False)
    st.plotly_chart(fig, use_container_width=True)
    best, worst = s.index[-1], s.index[0]
    st.caption(f"Best {best} ({s[best]:+.1f}%), worst {worst} ({s[worst]:+.1f}%) over {hz}.")


@safe("Soft commodities")
def softs_section():
    st.subheader("Soft commodities")
    c1, c2, c3 = st.columns([1.25, 1.2, 1], gap="medium")
    with c1:
        price_table(group_rows("Soft commodities"))
    with c2:
        softs_perf()
    with c3:
        news_panel("Top news · Agriculture · Yahoo Finance",
                   ("grain prices", "wheat futures", "coffee prices", "cocoa prices",
                    "sugar prices", "soybeans"),
                   ("ZW=F", "KC=F", "CC=F"))


# --------------------------------------------------------------------------
# 5. Market summary & analysis cards: Energy | Precious metals | Soft commodities
# --------------------------------------------------------------------------
def tech(s: pd.Series, ann: int = 252) -> dict:
    """Trend / range / volatility facts of a daily price series (ann = 365 for 24/7 coins)."""
    s = s.dropna()
    if len(s) < 30:
        return {}
    last = s.iloc[-1]
    y1 = s[s.index >= s.index[-1] - pd.DateOffset(years=1)]
    ret = np.log(s).diff().dropna()
    vol = ret.rolling(20).std() * np.sqrt(ann) * 100
    ma50, ma200 = s.tail(50).mean(), s.tail(200).mean()
    m1 = perf_stats(s)["1M %"]
    score = (np.sign(last - ma50) + np.sign(last - ma200)
             + (np.sign(m1) if pd.notna(m1) else 0))
    return {"last": last, "ma50": ma50, "ma200": ma200, "hi": y1.max(), "lo": y1.min(),
            "from_hi": (last / y1.max() - 1) * 100, "vol": vol.iloc[-1],
            "vol_avg": vol.tail(252).mean(), "score": score}


def signal_badge(score: float) -> str:
    if score >= 2:
        return '<span class="sig bull">BULLISH TREND</span>'
    if score <= -2:
        return '<span class="sig bear">BEARISH TREND</span>'
    return '<span class="sig mixed">MIXED</span>'


def trend_sentence(name: str, t: dict) -> str:
    if not t:
        return ""
    pos = lambda ma: "above" if t["last"] >= t[ma] else "below"   # noqa: E731
    rng = ("at a 52-week high" if t["from_hi"] > -0.5
           else f"{abs(t['from_hi']):.1f}% below its 52-week high")
    v = ("elevated" if t["vol"] > t["vol_avg"] * 1.2
         else "subdued" if t["vol"] < t["vol_avg"] * 0.8 else "in line with its 1Y average")
    return (f"{esc(name)} trades {pos('ma50')} its 50-day and {pos('ma200')} its 200-day "
            f"moving averages, {rng}. 20-day realised volatility {t['vol']:.0f}% ({v}).")


def move_sentence(name: str, p: dict, unit: str = "") -> str:
    d1 = p["1D %"]
    if pd.isna(d1):
        return f"<b>{esc(name)}</b>: no recent quote."
    verb = "is flat" if abs(d1) < 0.05 else f"{'rises' if d1 > 0 else 'falls'} {abs(d1):.2f}%"
    return (f"<b>{esc(name)}</b> {verb} to {p['Last']:,.2f}{unit}, "
            f"{p['1M %']:+.1f}% over one month and {p['YTD %']:+.1f}% year-to-date.")


def breadth(names: list[str], key: str = "1M %") -> tuple[int, int]:
    vals = [perf_stats(series(n))[key] for n in names]
    vals = [v for v in vals if pd.notna(v)]
    return sum(v > 0 for v in vals), len(vals)


def headlines(queries: tuple[str, ...], rss: tuple[str, ...], n: int = 3) -> str:
    try:
        news = data.yahoo_news(queries, rss, per_query=4)
    except Exception:
        return "<span class=flat>No headlines.</span>"
    news = news[~news["title"].astype(str).str.startswith("BC-")].head(n)
    out = "".join(
        f'<a href="{esc(r["link"])}" target="_blank" rel="noopener noreferrer">'
        f'{esc(r["title"])} <span style="color:#6b727c">· {_ago(r["published"])}</span></a>'
        for _, r in news.iterrows() if str(r["link"]).startswith(("https://", "http://")))
    return out or "<span class=flat>No headlines.</span>"


def card(region: str, title: str, lead: pd.Series, kv: list[tuple[str, str]],
         paragraphs: list[str], news: str) -> str:
    p, t = perf_stats(lead), tech(lead)
    d1 = p["1D %"]
    cls = "" if pd.isna(d1) else ("up" if d1 >= 0 else "down")
    month = lead[lead.index >= lead.index[-1] - pd.DateOffset(months=1)] if len(lead) else lead
    stats = "".join(f'<div><div class="k">{k}</div>{pct_cell(p[k + " %"])}</div>'
                    for k in ("1W", "1M", "YTD", "1Y"))
    rows = "".join(f"<span>{esc(k)}</span><b>{v}</b>" for k, v in kv)
    asof = f" · as of {lead.index[-1]:%a %d %b %Y}" if len(lead) else ""
    body = "".join(f"<p>{x}</p>" for x in paragraphs if x)
    return (f'<div class="gmm-sum {cls}"><div class="region">{esc(region)}'
            f'{signal_badge(t.get("score", 0))}</div>'
            f'<div class="idx">{esc(title)}<span class="mkt">{asof}</span></div>'
            f'<div class="lvl">{fmt_last(p["Last"])}{pct_cell(d1)}</div>'
            f'{sparkline(month, not (pd.notna(p["1M %"]) and p["1M %"] < 0))}'
            f'<div class="stats">{stats}</div><div class="kv">{rows}</div>'
            f'<div class="comment">{body}</div><div class="heads">{news}</div></div>')


def fmt_last(v) -> str:
    return "–" if pd.isna(v) else f"{v:,.2f}"


def energy_card() -> str:
    brent, wti = series("Brent crude"), series("WTI crude")
    ttf, hh = series("Nat. gas Dutch TTF"), series("Nat. gas Henry Hub")
    names = [n for n, *_ in COMMODITY_GROUPS["Energy"]]
    spread = (brent - wti).dropna()
    sp_avg = spread[spread.index >= spread.index[-1] - pd.DateOffset(years=1)].mean()
    fx = series("EURUSD")
    hh_eur = hh.iloc[-1] * MMBTU_PER_MWH / fx.iloc[-1] if len(hh) and len(fx) else np.nan
    de = power("Germany")
    up, n = breadth(names)
    kv = [("WTI", f"{wti.iloc[-1]:,.2f} {pct_cell(perf_stats(wti)['1D %'])}"),
          ("Brent–WTI spread", f"{spread.iloc[-1]:+.2f} (1Y avg {sp_avg:+.2f})"),
          ("Dutch TTF (EUR/MWh)", f"{ttf.iloc[-1]:,.1f} {pct_cell(perf_stats(ttf)['1D %'])}"),
          ("Henry Hub (USD/MMBtu)", f"{hh.iloc[-1]:,.3f} {pct_cell(perf_stats(hh)['1D %'])}")]
    if len(de):
        kv.append(("Power DE day-ahead", f"{de.iloc[-1]:,.0f} EUR/MWh"))
    gas = (f"European gas (TTF) trades at {ttf.iloc[-1] / hh_eur:.1f}x US Henry Hub in "
           f"EUR/MWh terms, {'a wide' if ttf.iloc[-1] / hh_eur > 2.5 else 'a narrow'} "
           f"transatlantic premium." if pd.notna(hh_eur) and len(ttf) else "")
    spread_txt = (f"The Brent–WTI spread ({spread.iloc[-1]:+.2f} USD/bbl) is "
                  f"{'wider' if spread.iloc[-1] > sp_avg else 'narrower'} than its 1Y average.")
    return card("Energy", "Brent crude · ICE · USD/bbl", brent, kv,
                [move_sentence("Brent", perf_stats(brent), " USD/bbl"),
                 trend_sentence("Brent", tech(brent)),
                 f"{spread_txt} {gas}",
                 f"Breadth: {up}/{n} energy contracts are up over one month."],
                headlines(("oil prices", "OPEC", "natural gas prices"), ("BZ=F", "CL=F")))


def precious_card() -> str:
    gold, silver = series("Gold"), series("Silver")
    ratio = (gold / silver).dropna()
    r5 = cut(ratio, "5Y")
    z = (ratio.iloc[-1] - r5.mean()) / r5.std() if len(r5) > 30 else np.nan
    names = [n for n, *_ in COMMODITY_GROUPS["Precious metals"]]
    up, n = breadth(names)
    kv = [("Silver (USD/oz)", f"{silver.iloc[-1]:,.2f} {pct_cell(perf_stats(silver)['1D %'])}"),
          ("Platinum (USD/oz)", f"{series('Platinum').iloc[-1]:,.2f} "
                                f"{pct_cell(perf_stats(series('Platinum'))['1D %'])}"),
          ("Gold/Silver ratio", f"{ratio.iloc[-1]:.1f}x (z {z:+.1f})")]
    real = ""
    try:
        tips = data.fred_series("DFII10", "2024-01-01")
        d1m = (tips.iloc[-1] - tips[tips.index <= tips.index[-1]
                                    - pd.DateOffset(months=1)].iloc[-1]) * 100
        kv.append(("US 10Y real yield (TIPS)", f"{tips.iloc[-1]:.2f}% ({d1m:+.0f} bp 1M)"))
        g1m = perf_stats(gold)["1M %"]
        consistent = (d1m < 0) == (g1m > 0)
        real = (f"US real yields have {'fallen' if d1m < 0 else 'risen'} {abs(d1m):.0f} bp over "
                f"the month, {'a tailwind' if d1m < 0 else 'a headwind'} for non-yielding gold"
                f"{'' if consistent else ' that the price is currently ignoring'}.")
    except Exception:
        pass
    ratio_txt = (f"At {ratio.iloc[-1]:.1f}x, the gold/silver ratio is "
                 f"{'above' if z > 0 else 'below'} its 5Y mean ({r5.mean():.1f}x): silver is "
                 f"{'cheap' if z > 0.5 else 'rich' if z < -0.5 else 'fairly valued'} "
                 f"relative to gold." if pd.notna(z) else "")
    return card("Precious metals", "Gold · COMEX · USD/oz", gold, kv,
                [move_sentence("Gold", perf_stats(gold), " USD/oz"),
                 trend_sentence("Gold", tech(gold)), f"{real} {ratio_txt}",
                 f"Breadth: {up}/{n} precious metals are up over one month."],
                headlines(("gold price", "silver price", "precious metals"), ("GC=F", "SI=F")))


def softs_card() -> str:
    names = [n for n, *_ in COMMODITY_GROUPS["Soft commodities"]]
    close = pd.concat({n: series(n) for n in names}, axis=1, sort=True).ffill().dropna(how="all")
    rets = close.pct_change(fill_method=None).mean(axis=1).fillna(0)
    basket = (1 + rets).cumprod()
    one_y = basket[basket.index >= basket.index[-1] - pd.DateOffset(years=1)]
    basket = basket / one_y.iloc[0] * 100                  # 100 = one year ago
    perf = pd.DataFrame({n: perf_stats(series(n)) for n in names}).T
    ytd = perf["YTD %"].dropna().sort_values()
    d1 = perf["1D %"].dropna()
    above = sum(series(n).iloc[-1] > series(n).tail(50).mean() for n in names if len(series(n)))
    grains = perf.loc[["Wheat", "Corn", "Soybeans"], "YTD %"].mean()
    tropical = perf.loc[["Coffee (Arabica)", "Cocoa", "Sugar #11", "Orange juice"], "YTD %"].mean()
    kv = [("Best YTD", f"{esc(ytd.index[-1])} {pct_cell(ytd.iloc[-1])}"),
          ("Worst YTD", f"{esc(ytd.index[0])} {pct_cell(ytd.iloc[0])}"),
          ("Top mover today", f"{esc(d1.abs().idxmax())} {pct_cell(d1[d1.abs().idxmax()])}"),
          ("Above 50-day average", f"{above}/{len(names)}")]
    p = perf_stats(basket)
    lead_txt = (f"<b>The equal-weight softs basket</b> "
                f"{'rises' if p['1D %'] >= 0 else 'falls'} {abs(p['1D %']):.2f}% today, "
                f"{p['1M %']:+.1f}% over one month and {p['YTD %']:+.1f}% year-to-date.")
    rot = (f"Grains (wheat, corn, soybeans) average {grains:+.1f}% YTD against "
           f"{tropical:+.1f}% for tropical softs (coffee, cocoa, sugar, OJ): "
           f"{'grains' if grains > tropical else 'tropical softs'} lead.")
    return card("Soft commodities", "Equal-weight basket of 8 softs · 100 = 1Y ago", basket, kv,
                [lead_txt, trend_sentence("The basket", tech(basket)), rot,
                 f"{ytd.index[-1]} leads the complex YTD while {ytd.index[0]} lags."],
                headlines(("grain prices", "coffee prices", "cocoa prices"), ("ZW=F", "KC=F")))


def crypto_card() -> str:
    btc, eth = ca.crypto("BTC"), ca.crypto("ETH")
    gold = series("Gold")
    eb = (eth / btc).dropna()
    bg = (btc.reindex(gold.index) / gold).dropna()
    z = (bg.iloc[-1] - bg.mean()) / bg.std() if len(bg) > 30 and bg.std() else np.nan
    t = tech(btc, 365)
    try:
        liq = ca.load_liquidity()
        nl_d, real = ca.pct(liq.get("net_liq", ca.EMPTY), 3), liq.get("real10", ca.EMPTY)
        real_d = ca.chg(real, 3) * 100
    except Exception:  # noqa: BLE001
        nl_d = real_d = np.nan
        real = ca.EMPTY
    regime = ca.crypto_regime(ca.trend(btc), nl_d, real_d)
    p_eb = perf_stats(eb)
    kv = [("Regime", f"<span style='color:#38BDF8'>{esc(regime)}</span>"),
          ("Ethereum (USD)", f"{eth.iloc[-1]:,.2f} {pct_cell(perf_stats(eth)['1D %'])}"),
          ("ETH / BTC", f"{eb.iloc[-1]:.4f} ({p_eb['1M %']:+.1f}% 1M)"),
          ("BTC / Gold (oz per BTC)", f"{bg.iloc[-1]:.1f} (z {z:+.1f} vs 5Y)"),
          ("30D realised vol", f"{ca.realised_vol(btc, 30):.0f}%")]
    liq_txt = ""
    if pd.notna(nl_d) or pd.notna(real_d):
        bits = []
        if pd.notna(nl_d):
            bits.append(f"Fed net liquidity has {'expanded' if nl_d > 0 else 'contracted'} "
                        f"{abs(nl_d):.1f}% over 3 months")
        if pd.notna(real_d):
            bits.append(f"the US 10Y real yield is {'down' if real_d < 0 else 'up'} "
                        f"{abs(real_d):.0f} bp at {real.iloc[-1]:.2f}%")
        liq_txt = (" and ".join(bits) + f": regime read as <b>{esc(regime.lower())}</b>.")
        liq_txt = liq_txt[0].upper() + liq_txt[1:]
    rot = (f"ETH/BTC is {'up' if p_eb['1M %'] > 0 else 'down'} {abs(p_eb['1M %']):.1f}% over "
           f"the month: {'rotation into altcoins (risk appetite rising)' if p_eb['1M %'] > 0 else 'bitcoin dominance strengthening (defensive within crypto)'}."
           if pd.notna(p_eb["1M %"]) else "")
    return card("Digital assets / crypto", "Bitcoin · spot · USD", btc, kv,
                [move_sentence("Bitcoin", perf_stats(btc), " USD"),
                 trend_sentence("Bitcoin", t), liq_txt, rot],
                headlines(("bitcoin price", "crypto market", "ethereum"), ("BTC-USD", "ETH-USD")))


@safe("Commodity market summary")
def market_summary():
    st.subheader("Market summary & analysis")
    cards = []
    for fn in (energy_card, precious_card, softs_card, crypto_card):
        try:
            cards.append(fn())
        except Exception:
            continue
    st.markdown(f'<div class="gmm-sum-grid" style="grid-template-columns:repeat(auto-fit,'
                f'minmax(300px,1fr))">{"".join(cards)}</div>', unsafe_allow_html=True)
    st.caption("Commentary is generated from the data (trend vs 50/200-day averages, 52-week "
               "range, 20-day realised volatility, breadth). The trend badge scores price vs "
               "both averages and 1M momentum; it is a description, not a recommendation. "
               "Crypto regime = BTC trend + 3M change of Fed net liquidity and US real yields. "
               "Headlines from Yahoo Finance.")


# --------------------------------------------------------------------------
# Page layout: fixed header (tape + title) + 6 sub-tabs. Only the open sub-tab runs
# (st.tabs with on_change="rerun" + .open), so each desk loads its data on demand.
# --------------------------------------------------------------------------
FUTURES_NOTE = ("Yahoo Finance continuous front-month futures: roll dates create small jumps in "
                "long histories.")


def segment_leads() -> dict[str, pd.Series]:
    """Equal-weight baskets used for the trend regime of each allocation segment."""
    g = {k: [n for n, *_ in v] for k, v in COMMODITY_GROUPS.items()}
    return {
        "Energy (Crude & Gas)": ca.basket([series(n) for n in g["Energy"]]),
        "Precious Metals (Gold/Silver)": ca.basket([series("Gold"), series("Silver")]),
        "Industrial Metals (Copper)": ca.basket([series(n) for n in
                                                 ("Copper", "Aluminium", "Iron ore 62% Fe")]),
        "Softs & Grains": ca.basket([series(n) for n in g["Soft commodities"]]),
        "Major Cryptos (BTC/ETH)": ca.basket([ca.crypto("BTC"), ca.crypto("ETH")]),
    }


def overview_tab():
    market_summary()
    cmd_alloc_tab.safe_render(segment_leads())


def energy_tab():
    energy_section()
    st.caption(FUTURES_NOTE)


def precious_tab():
    precious_section()
    st.caption(FUTURES_NOTE)


def industrial_tab():
    industrial_section()
    st.caption(FUTURES_NOTE)


def softs_tab():
    softs_section()
    st.caption(FUTURES_NOTE)


KIT = SimpleNamespace(gold=lambda: series("Gold"), cut=cut, style=style, news_panel=news_panel,
                      pct_cell=pct_cell)


def crypto_tab_():
    safe("Major cryptos")(crypto_tab.render)(KIT)


SUB_TABS = {
    "Overview & Allocation": overview_tab,
    "Energy": energy_tab,
    "Precious Metals": precious_tab,
    "Industrial Metals": industrial_tab,
    "Softs & Agriculture": softs_tab,
    "Major Cryptos": crypto_tab_,
}

for _tab, _render in zip(st.tabs(list(SUB_TABS), key="cmd_tab", on_change="rerun"),
                         SUB_TABS.values()):
    with _tab:
        if _tab.open:
            _render()
