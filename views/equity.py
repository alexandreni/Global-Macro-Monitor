import html
import json
import re

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core import data
from datetime import datetime, timezone

from core.analytics import hist_vol, market_status, perf_extended, perf_table, trend_facts
from core.config import (EQUITY_INDICES, MARKET_SESSIONS, MARKET_SUMMARY, PROXY_NOTE,
                         TV_INTERVALS, TV_STUDIES, TV_STYLES, TV_SYMBOLS, VIX_TICKER,
                         WORLD_MAP_INDICES)
from core.ui import TEMPLATE, fmt_num, line_chart, safe, sparkline
from views import fundamentals_view, sectors_tab


# --------------------------------------------------------------------------
# 0. Ticker tape: stock markets open right now
# --------------------------------------------------------------------------
def _dur(delta) -> str:
    mins = max(int(delta.total_seconds() // 60), 0)
    return f"{mins // 60}h{mins % 60:02d}" if mins >= 60 else f"{mins} min"


@st.fragment(run_every=300)
def market_tape():
    now = datetime.now(timezone.utc)
    status = [(m, market_status(now, m[2], m[3])) for m in MARKET_SESSIONS]
    live = [(m, s) for m, s in status if s["state"] in ("open", "lunch")]
    try:
        close = data.yf_close(tuple(m[5] for m, _ in live), period="1mo", interval="1d") \
            if live else pd.DataFrame()
        perf = perf_table(close) if not close.empty else pd.DataFrame()
    except Exception:
        perf = pd.DataFrame()

    items = []
    for (exch, city, _, _, index, yahoo), s in live:
        quote = ""
        if yahoo in perf.index and pd.notna(perf.loc[yahoo, "Last"]):
            quote = (f' · {esc(index)} {fmt_num(perf.loc[yahoo, "Last"])} '
                     f'{pct_cell(perf.loc[yahoo, "1D %"])}')
        if s["state"] == "open":
            tail = f'closes in {_dur(s["closes"] - s["local"])}'
        else:
            tail = f'lunch break · reopens in {_dur(s["next_open"] - s["local"])}'
        items.append(
            f'<span class="gmm-tape-item"><span class="gmm-dot {s["state"]}"></span>'
            f'<b>{esc(city)}</b> <span class="x">{esc(exch)} · {s["local"]:%H:%M}</span>'
            f'{quote} <span class="x">· {tail}</span></span>')
    if not items:  # weekend / night: show the next openings instead
        upcoming = sorted(((s["next_open"], m) for m, s in status if s["next_open"]),
                          key=lambda x: x[0])[:6]
        items = [f'<span class="gmm-tape-item"><span class="gmm-dot closed"></span>'
                 f'<b>{esc(m[1])}</b> <span class="x">{esc(m[0])} · opens in '
                 f'{_dur(t - now)} ({t:%a %H:%M} local)</span></span>' for t, m in upcoming]
        label = "All markets closed · next openings"
    else:
        n_open = sum(s["state"] == "open" for _, s in live)
        label = f"Markets open · {n_open}/{len(MARKET_SESSIONS)}"

    track = "".join(items)
    seconds = max(40, 9 * len(items))           # slow scroll: ~9 s per market
    st.markdown(
        f'<div class="gmm-tape"><div class="gmm-tape-label"><span class="gmm-dot open"></span>'
        f'{label}</div><div class="gmm-tape-view">'
        f'<div class="gmm-tape-track" style="animation-duration:{seconds}s">{track}{track}</div>'
        f"</div></div>", unsafe_allow_html=True)



IDX = pd.DataFrame(EQUITY_INDICES,
                   columns=["Region", "Index", "BBG Ticker", "Yahoo", "Ccy", "Country"])
# Monitor layout: Europe first, then Asia, then the Americas
REGIONS = [("Europe", "Europe"), ("Asia-Pacific", "Asia-Pacific"), ("Americas", "Americas")]
PCT_COLS = ["1D %", "1W %", "1M %", "YTD %", "1Y %"]
TV_SYMBOL_RE = re.compile(r"[A-Z0-9_]+:[A-Z0-9_.!&/-]+|[A-Z0-9_.!/-]+")
YAHOO_TICKER_RE = re.compile(r"[A-Z0-9^=.\-]{1,20}")
PANEL_HEIGHT = 560
EQUITY_NEWS = (("stock market", "stocks", "Wall Street", "earnings", "European stocks",
                "Asian markets", "Nasdaq"), ("^GSPC", "^STOXX", "^N225", "^HSI"))


def esc(x) -> str:
    return html.escape("" if x is None else str(x))


def pct_cell(v, nd=2) -> str:
    if v is None or pd.isna(v):
        return '<span class="flat">–</span>'
    cls = "pos" if v > 0 else ("neg" if v < 0 else "flat")
    return f'<span class="{cls}">{v:+.{nd}f}%</span>'


def _ago(ts) -> str:
    if ts is None or pd.isna(ts):
        return ""
    mins = int((pd.Timestamp.now(tz="UTC") - ts).total_seconds() // 60)
    if mins < 60:
        return f"{max(mins, 1)} min ago"
    if mins < 24 * 60:
        return f"{mins // 60} h ago"
    return ts.strftime("%d %b")


# --------------------------------------------------------------------------
# Market summary: US, Europe, France, China, Japan
# --------------------------------------------------------------------------
def _ordinal(n: int) -> str:
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def market_comment(name: str, p: dict, f: dict, vix: float | None = None) -> str:
    d1 = p.get("1D")
    if d1 is None or pd.isna(d1):
        return f"{esc(name)}: no recent quote."
    if abs(d1) < 0.05:
        move = f"<b>{esc(name)}</b> is flat"
    else:
        move = f"<b>{esc(name)}</b> {'rises' if d1 > 0 else 'falls'} {abs(d1):.2f}%"
    streak = f["streak"]
    if abs(streak) >= 2:
        move += f" ({_ordinal(abs(streak))} {'gain' if streak > 0 else 'loss'} in a row)"
    parts = [move]
    if pd.notna(p.get("YTD")):
        parts.append(f"{p['YTD']:+.1f}% year-to-date")
    fh = f["from_high"]
    if pd.notna(fh):
        if fh > -0.5:
            parts.append("trading at a 52-week high")
        elif fh < -10:
            parts.append(f"{abs(fh):.1f}% below its 52-week high (correction territory)")
        else:
            parts.append(f"{abs(fh):.1f}% below its 52-week high")
    text = ", ".join(parts) + "."
    if f["above_ma50"] is not None:
        text += f" {'Above' if f['above_ma50'] else 'Below'} its 50-day average"
        m1 = p.get("1M")
        text += (f", {m1:+.1f}% over one month." if pd.notna(m1) else ".")
    if vix is not None and pd.notna(vix):
        mood = "calm" if vix < 15 else ("normal" if vix < 20 else ("elevated" if vix < 30
                                                                   else "stressed"))
        text += f" VIX at {vix:.1f} ({mood})."
    return text


SESSION_BY_TICKER = {m[5]: m for m in MARKET_SESSIONS}
SESSION_BY_TICKER.setdefault("^STOXX", SESSION_BY_TICKER.get("^FCHI"))  # Stoxx 600 ~ Paris hours


def session_badge(tk: str, s: pd.Series, now: datetime) -> str:
    """'● Open · 2 Dec 14:32 CET' or '● Closed · close 1 Dec 17:30 CET' for the card."""
    m = SESSION_BY_TICKER.get(tk)
    if m is None or not len(s):
        return ""
    st_ = market_status(now, m[2], m[3])
    local, last_day = st_["local"], pd.Timestamp(s.index[-1]).date()
    tz = local.strftime("%Z")
    if st_["state"] in ("open", "lunch") and last_day == local.date():
        label = "Open" if st_["state"] == "open" else "Lunch break"
        when = f"live (delayed) · {local:%a %d %b, %H:%M} {tz}"
        state = st_["state"]
    else:
        # last available bar = close of that day's final session
        close_t = datetime.combine(last_day, datetime.strptime(m[3][-1][1], "%H:%M").time(),
                                   tzinfo=local.tzinfo)
        label, state = "Closed", "closed"
        when = f"last close {close_t:%a %d %b, %H:%M} {close_t:%Z}"
    return (f'<div class="mkt"><span class="gmm-dot {state}"></span>'
            f'<b>{label}</b> · {esc(when)}</div>')


@safe("Market summary")
def market_summary():
    now = datetime.now(timezone.utc)
    tickers = [m[1][1] for m in MARKET_SUMMARY] + [m[2][1] for m in MARKET_SUMMARY if m[2]]
    close = data.yf_close(tuple(tickers + [VIX_TICKER]), period="2y", interval="1d")
    vix = float(close[VIX_TICKER].dropna().iloc[-1]) if VIX_TICKER in close else None
    cards = []
    for region, (name, tk), sec, queries in MARKET_SUMMARY:
        s = close[tk].dropna() if tk in close else pd.Series(dtype=float)
        p, f = perf_extended(s), trend_facts(s)
        d1 = p["1D"]
        cls = "" if pd.isna(d1) else ("up" if d1 >= 0 else "down")
        month = s[s.index >= s.index[-1] - pd.DateOffset(months=1)] if len(s) else s
        last = fmt_num(s.iloc[-1]) if len(s) else "–"
        sec_html = ""
        if sec and sec[1] in close:
            ps = perf_extended(close[sec[1]])
            sec_html = (f'<div class="sec">{esc(sec[0])}: {fmt_num(close[sec[1]].dropna().iloc[-1])}'
                        f' {pct_cell(ps["1D"])} · YTD {pct_cell(ps["YTD"], 1)}</div>')
        try:
            news = data.yahoo_news(tuple(queries), (tk,), per_query=4).head(2)
        except Exception:
            news = pd.DataFrame()
        heads = "".join(
            f'<a href="{esc(n["link"])}" target="_blank" rel="noopener noreferrer">'
            f'{esc(n["title"])} <span style="color:#6b727c">· {_ago(n["published"])}</span></a>'
            for _, n in news.iterrows() if str(n["link"]).startswith(("https://", "http://")))
        stats = "".join(f'<div><div class="k">{k}</div>{pct_cell(p[k], 1)}</div>'
                        for k in ("1W", "1M", "YTD", "1Y"))
        cards.append(
            f'<div class="gmm-sum {cls}"><div class="region">{esc(region)}</div>'
            f'<div class="idx">{esc(name)}</div>{session_badge(tk, s, now)}'
            f'<div class="lvl">{last}{pct_cell(d1)}</div>'
            f'{sparkline(month, not (pd.notna(p["1M"]) and p["1M"] < 0))}'
            f'<div class="stats">{stats}</div>{sec_html}'
            f'<div class="comment">{market_comment(name, p, f, vix if tk == "^GSPC" else None)}</div>'
            f'<div class="heads">{heads or "<span class=flat>No headlines.</span>"}</div></div>')
    st.markdown(f'<div class="gmm-sum-grid">{"".join(cards)}</div>', unsafe_allow_html=True)
    st.caption("Snapshot from Yahoo Finance daily closes (intraday for open markets, may be "
               "delayed); sparkline = last month. Comments are generated from the data, "
               "headlines from Yahoo Finance.")


# --------------------------------------------------------------------------
# 1. World indices monitor (3/4) + Top news (1/4)
# --------------------------------------------------------------------------
@safe("World indices")
def indices_monitor():
    close = data.yf_close(tuple(IDX["Yahoo"]), period="2y", interval="1d")
    df = IDX.merge(perf_table(close), left_on="Yahoo", right_index=True, how="left")
    head = ["Index", "Country", "BBG Ticker", "Ccy", "Last", *PCT_COLS, "Date"]
    left = {"Index", "Country", "BBG Ticker", "Ccy"}
    ths = "".join(f'<th class="{"l" if h in left else ""}">{esc(h)}</th>' for h in head)
    rows = []
    for region, label in REGIONS:
        sub = df[df["Region"] == region]
        if sub.empty:
            continue
        rows.append(f'<tr class="region"><td colspan="{len(head)}">{esc(label)}</td></tr>')
        for _, r in sub.iterrows():
            date = pd.to_datetime(r["Date"]).strftime("%d-%b-%y") if pd.notna(r["Date"]) else "–"
            rows.append(
                "<tr>"
                f'<td class="l name">{esc(r["Index"])}</td>'
                f'<td class="l muted">{esc(r["Country"])}</td>'
                f'<td class="l muted">{esc(r["BBG Ticker"])}</td>'
                f'<td class="l muted">{esc(r["Ccy"])}</td>'
                f"<td>{fmt_num(r['Last'])}</td>"
                + "".join(f"<td>{pct_cell(r[c])}</td>" for c in PCT_COLS)
                + f'<td class="muted">{date}</td></tr>')
    st.markdown(
        f'<div class="gmm-table-wrap" style="height:{PANEL_HEIGHT}px">'
        f'<table class="gmm-table"><thead><tr>{ths}</tr></thead>'
        f'<tbody>{"".join(rows)}</tbody></table></div>', unsafe_allow_html=True)
    st.caption(PROXY_NOTE)


@safe("Top news")
def top_news():
    queries, rss = EQUITY_NEWS
    news = data.yahoo_news(queries, rss, per_query=8).head(30)
    items = []
    for _, n in news.iterrows():
        link = str(n["link"])
        if not link.startswith(("https://", "http://")):
            continue
        tks = "".join(f'<span class="tk">{esc(t)}</span>' for t in (n["tickers"] or ())[:3])
        items.append(
            f'<a href="{esc(link)}" target="_blank" rel="noopener noreferrer">'
            f'<div class="t">{esc(n["title"])}</div>'
            f'<div class="m">{tks}{esc(n["publisher"])} · {_ago(n["published"])}</div></a>')
    body = "".join(items) or '<div style="padding:12px">No headlines available.</div>'
    st.markdown(
        f'<div class="gmm-panel" style="height:{PANEL_HEIGHT}px">'
        '<div class="gmm-panel-head">Top news · Yahoo Finance</div>'
        f'<div class="gmm-news">{body}</div></div>', unsafe_allow_html=True)


# --------------------------------------------------------------------------
# 2. TradingView interactive chart (1/2) + world equity map (1/2)
# --------------------------------------------------------------------------
MAP_WINDOWS = {"1D": "1D %", "1W": "1W %", "1M": "1M %", "YTD": "YTD %", "1Y": "1Y %"}
MAP_RANGE = {"1D": 3, "1W": 5, "1M": 8, "YTD": 25, "1Y": 30}


@safe("TradingView chart")
def tradingview_chart(height: int):
    names = IDX["Index"].tolist()
    tv = IDX.set_index("Index")["Yahoo"].map(TV_SYMBOLS)
    c1, c2 = st.columns(2)
    main = c1.selectbox("Index", names, index=names.index("S&P 500"), key="tv_index")
    custom = c2.text_input("…or any TradingView symbol", key="tv_custom",
                           placeholder="e.g. NASDAQ:AAPL, FX:EURUSD")
    c3, c4 = st.columns(2)
    interval = c3.selectbox("Interval", list(TV_INTERVALS), index=5, key="tv_interval")
    style = c4.selectbox("Chart type", list(TV_STYLES), key="tv_style")
    c5, c6 = st.columns(2)
    compare = c5.multiselect("Compare with", [n for n in names if n != main], key="tv_compare")
    studies = c6.multiselect("Indicators", list(TV_STUDIES), key="tv_studies")

    symbol = custom.strip().upper()
    if symbol and not TV_SYMBOL_RE.fullmatch(symbol):
        st.warning("Invalid symbol: use the EXCHANGE:TICKER form, e.g. NASDAQ:AAPL.")
        return
    symbol = symbol or tv[main]
    config = {
        "autosize": False, "width": "100%", "height": height, "symbol": symbol, "interval": TV_INTERVALS[interval],
        "timezone": "exchange", "theme": "dark", "style": TV_STYLES[style], "locale": "en",
        "backgroundColor": "#12151a", "gridColor": "rgba(255, 255, 255, 0.06)", "allow_symbol_change": True,
        "withdateranges": True, "hide_side_toolbar": False, "details": False,
        "calendar": False, "save_image": True,
        "studies": [TV_STUDIES[s] for s in studies],
        "compareSymbols": [{"symbol": tv[n], "position": "SameScale"} for n in compare],
        "support_host": "https://www.tradingview.com",
    }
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
</div>""", height=height + 20, alt="TradingView chart")
    st.caption("Interactive chart by TradingView (free embed widget): drawing tools on the left, "
               "date ranges at the bottom, symbol search in the toolbar. Compared indices are "
               "plotted in % on the same scale. Some exchange feeds may be delayed.")


@safe("World equity map")
def world_map(map_height: int, rank_height: int):
    meta = pd.DataFrame(WORLD_MAP_INDICES, columns=["iso3", "Country", "Index", "Yahoo"])
    window = st.segmented_control("Performance window", list(MAP_WINDOWS), default="1D",
                                  key="map_window") or "1D"
    col = MAP_WINDOWS[window]
    close = data.yf_close(tuple(meta["Yahoo"]), period="2y", interval="1d")
    df = meta.merge(perf_table(close), left_on="Yahoo", right_index=True, how="left")
    df = df.dropna(subset=[col])
    rng = MAP_RANGE[window]
    fig = px.choropleth(
        df, locations="iso3", color=col, hover_name="Country",
        custom_data=["Index", "Last", col, "Date"],
        color_continuous_scale=[[0, "#ef4444"], [0.5, "#2a3038"], [1, "#38bdf8"]],
        range_color=(-rng, rng), color_continuous_midpoint=0,
    )
    fig.update_traces(
        marker_line_color="#0b0d10", marker_line_width=0.6,
        hovertemplate="<b>%{hovertext}</b><br>%{customdata[0]}<br>"
                      "Last: %{customdata[1]:,.2f}<br>" + window +
                      ": %{customdata[2]:+.2f}%<extra></extra>",
    )
    fig.update_geos(
        projection_type="natural earth", showframe=False, showcoastlines=False,
        showcountries=True, countrycolor="#0b0d10", showland=True, landcolor="#1c2128",
        showocean=True, oceancolor="#0b0d10", lataxis_range=[-58, 85],
        bgcolor="rgba(0,0,0,0)",
    )
    fig.update_layout(
        template=TEMPLATE, height=map_height, margin=dict(l=0, r=0, t=10, b=0),
        coloraxis_colorbar=dict(title="%", orientation="h", y=-0.02, yanchor="top",
                                thickness=10, len=0.6, x=0.5, xanchor="center"),
    )
    st.plotly_chart(fig, use_container_width=True)

    # Ranking of every country for the selected window (scrollable)
    rank = df.sort_values(col, ascending=False)
    rows = "".join(
        f'<tr><td class="l muted">{i}</td><td class="l name">{esc(r["Country"])}</td>'
        f'<td class="l muted">{esc(r["Index"])}</td><td>{fmt_num(r["Last"])}</td>'
        f"<td>{pct_cell(r[col])}</td></tr>"
        for i, (_, r) in enumerate(rank.iterrows(), 1))
    st.markdown(
        f'<div class="gmm-table-wrap" style="height:{rank_height}px">'
        '<table class="gmm-table" style="min-width:0"><thead><tr><th class="l">#</th>'
        f'<th class="l">Country</th><th class="l">Index</th><th>Last</th><th>{window}</th>'
        f"</tr></thead><tbody>{rows}</tbody></table></div>", unsafe_allow_html=True)
    st.caption(f"Colour scale capped at ±{rng}%. One benchmark index per country, in local "
               "currency (Brazil: EWZ in USD). Grey = no free daily data.")


TV_HEIGHT = 560


# --------------------------------------------------------------------------
# 3. Single-stock analysis
# --------------------------------------------------------------------------
def fmt_big(v, ccy: str | None = "") -> str:
    if v is None or pd.isna(v):
        return "–"
    for div, suf in ((1e12, "T"), (1e9, "B"), (1e6, "M")):
        if abs(v) >= div:
            return f"{v / div:,.2f} {suf} {ccy or ''}".strip()
    return f"{v:,.0f} {ccy or ''}".strip()


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def stock_universe() -> pd.DataFrame:
    """Selectable companies: the 3,000 largest listed companies worldwide."""
    uni = data.global_mcap_universe().head(3000)
    uni = uni.assign(label=uni["name"].astype(str) + "  ·  " + uni["ticker"].astype(str))
    return uni[["ticker", "name", "label"]]


def kv(label: str, value: str) -> str:
    return f'<div><div class="gmm-label">{esc(label)}</div><div class="v">{value}</div></div>'


@safe("Equity analysis")
def equity_analysis():
    try:
        uni = stock_universe()
        labels = uni["label"].tolist()
    except Exception:
        uni, labels = pd.DataFrame(columns=["ticker", "label"]), []
    c1, c2 = st.columns([3, 1.3])
    default = next((i for i, t in enumerate(uni["ticker"]) if t == "AAPL"), 0)
    pick = c1.selectbox("Company (search by name or ticker)", labels, index=default if labels else None,
                        key="eq_pick", placeholder="Type a company name…")
    custom = c2.text_input("…or any Yahoo ticker", key="eq_custom",
                           placeholder="e.g. MC.PA, 7203.T, AIR.PA").strip().upper()
    if custom:
        if not YAHOO_TICKER_RE.fullmatch(custom):
            st.warning("Invalid Yahoo ticker.")
            return
        ticker = custom
    elif pick:
        ticker = uni.loc[uni["label"] == pick, "ticker"].iloc[0]
    else:
        st.info("Select a company.")
        return

    with st.spinner(f"Loading {ticker}…"):
        info, close = data.yf_company(ticker)
    if close.empty and not info.get("longName"):
        st.warning(f"No Yahoo Finance data for '{ticker}'.")
        return

    ccy = info.get("currency") or ""
    name = info.get("longName") or info.get("shortName") or ticker
    sub = " · ".join(esc(x) for x in (info.get("fullExchangeName") or info.get("exchange"),
                                       info.get("country"), info.get("sector"),
                                       info.get("industry")) if x)
    last = float(close.iloc[-1]) if len(close) else np.nan
    perf = perf_extended(close)
    vol = hist_vol(close, 21)
    lo, hi = info.get("fiftyTwoWeekLow"), info.get("fiftyTwoWeekHigh")

    st.markdown(
        f'<div class="gmm-card"><div class="gmm-co-name">{esc(name)}'
        f'<span class="gmm-badge">{esc(ticker)}</span></div>'
        f'<div class="gmm-co-sub">{sub}</div></div>', unsafe_allow_html=True)
    st.write("")

    left, right = st.columns([1.6, 1], gap="medium")
    summary = info.get("longBusinessSummary") or "No business description available."
    left.markdown(
        '<div class="gmm-card" style="height:100%"><div class="gmm-label">Business summary</div>'
        f'<div class="gmm-summary">{esc(summary)}</div></div>', unsafe_allow_html=True)

    pe_t, pe_f = info.get("trailingPE"), info.get("forwardPE")
    eps_t, eps_f = info.get("trailingEps"), info.get("forwardEps")
    stats = "".join([
        kv("Country", esc(info.get("country") or "–")),
        kv("Sector", esc(info.get("sector") or "–")),
        kv(f"Last price ({ccy})" if ccy else "Last price", fmt_num(last)),
        kv("Market cap", esc(fmt_big(info.get("marketCap"), ccy))),
        kv("EPS (TTM)", fmt_num(eps_t)),
        kv("EPS (Fwd)", fmt_num(eps_f)),
        kv("P/E (TTM)", fmt_num(pe_t, 1)),
        kv("P/E (Fwd)", fmt_num(pe_f, 1)),
        kv("Hist. volatility 1M", "–" if pd.isna(vol) else f"{vol:.1f}%"),
        kv("52-week range", f"{fmt_num(lo)} – {fmt_num(hi)}" if lo and hi else "–"),
    ])
    right.markdown(f'<div class="gmm-card"><div class="gmm-label" style="margin-bottom:4px">'
                   f'Key statistics</div><div class="gmm-kv">{stats}</div></div>',
                   unsafe_allow_html=True)

    st.markdown('<div class="gmm-label" style="margin:14px 0 6px">Historical performance</div>',
                unsafe_allow_html=True)
    tiles = "".join(f'<div><div class="gmm-label">{k}</div><div class="v">{pct_cell(v)}</div></div>'
                    for k, v in perf.items())
    st.markdown(f'<div class="gmm-perf">{tiles}</div>', unsafe_allow_html=True)

    if len(close):
        one_y = close[close.index >= close.index[-1] - pd.DateOffset(years=1)]
        st.plotly_chart(line_chart(one_y.to_frame(ticker), title=f"{name} – 1 year",
                                   y_title=ccy, height=340), use_container_width=True)
    st.caption("Source: Yahoo Finance. Prices and EPS in the listing currency; performance on "
               "closing prices (not dividend-adjusted). Historical volatility = annualised "
               "standard deviation of daily log returns over the last 21 sessions.")
    fundamentals_view.render(ticker, info, last)


# --------------------------------------------------------------------------
# 4. Heatmaps (rendered before the Equity analysis section)
# --------------------------------------------------------------------------
HEAT_PERIODS = {"1D": "1D %", "1W": "1W %", "1M": "1M %", "YTD": "YTD %"}


@st.cache_data(ttl=900, show_spinner=False)
def heatmap_frame(which: str) -> pd.DataFrame:
    """Index members + daily performance (1D..YTD) + size (market cap, or index weight for
    the Stoxx 600). Rows without a size are kept (the heatmap drops them)."""
    cons = data.index_members(which)
    tickers = tuple(cons["ticker"])
    perf = perf_table(data.yf_close(tickers, start=data.ytd_start(), interval="1d"))
    df = cons.merge(perf, left_on="ticker", right_index=True, how="inner")
    if which == "SXXP":
        df["size"] = df["weight"] * 100          # index weight (free-float market cap)
        return df
    try:  # batch quotes: a handful of requests for the whole index
        mcap = pd.to_numeric(data.yf_quotes(tickers)["marketCap"], errors="coerce")
    except Exception:
        mcap = pd.Series(dtype=float)
    mcap = mcap.reindex(df["ticker"])
    missing = tuple(t for t in df["ticker"] if pd.isna(mcap.get(t, np.nan)))
    if missing and len(missing) <= 60:
        try:
            mcap = mcap.combine_first(data.yf_market_caps(missing))
        except Exception:
            pass
    df["size"] = df["ticker"].map(mcap)
    if "weight" in df:  # e.g. Nikkei 225 (price-weighted index weights)
        df["size"] = df["size"].fillna(df["weight"])
    return df


def heatmap(which: str, title: str, metric: str):
    df = heatmap_frame(which).dropna(subset=["size"])
    col = HEAT_PERIODS[metric]
    df = df.dropna(subset=[col])
    rng = {"1D": 3, "1W": 6, "1M": 10, "YTD": 30}[metric]
    fig = px.treemap(
        df, path=[px.Constant(title), "sector", "ticker"], values="size", color=col,
        color_continuous_scale=[[0, "#ef4444"], [0.5, "#2a3038"], [1, "#38bdf8"]],
        range_color=(-rng, rng), color_continuous_midpoint=0,
        custom_data=["name", col, "Last"],
    )
    # Treemap texttemplate does not support %{color}, so copy each node's colour
    # value (leaf perf, or size-weighted perf for sector/root) into customdata.
    tr = fig.data[0]
    cd = np.array(tr.customdata, dtype=object)
    cd[:, 1] = np.asarray(tr.marker.colors, dtype=float)
    is_parent = ~np.isin(np.asarray(tr.ids), [f"{title}/{s}/{t}" for s, t in
                                              zip(df["sector"], df["ticker"])])
    cd[~is_parent, 2] = pd.to_numeric(cd[~is_parent, 2], errors="coerce")
    cd[is_parent, 0] = "Weighted average"
    cd[is_parent, 2] = ""
    fig.update_traces(
        customdata=cd,
        texttemplate="<b>%{label}</b><br>%{customdata[1]:+.2f}%",
        hovertemplate="<b>%{label}</b><br>%{customdata[0]}<br>"
                      "Perf: %{customdata[1]:+.2f}%<br>Last: %{customdata[2]:,.2f}<extra></extra>",
        marker=dict(line=dict(width=1, color="#0b0d10")),
    )
    fig.update_layout(template=TEMPLATE, height=770, margin=dict(l=0, r=0, t=30, b=0),
                      coloraxis_colorbar=dict(title="%"))
    st.plotly_chart(fig, use_container_width=True)


_MCAP_NOTE = "Size: market cap (Yahoo Finance) · Colour: price performance, local currency."
MARKETS = {  # label: (code, heatmap note, Yahoo index symbol)
    "S&P 500": ("SPX", "Constituents: Wikipedia · " + _MCAP_NOTE, "^GSPC"),
    "Nasdaq 100": ("NDX", "Constituents: Nasdaq.com · " + _MCAP_NOTE, "^NDX"),
    "Stoxx Europe 600": ("SXXP", "Constituents & weights: Xtrackers STOXX Europe 600 UCITS ETF "
                                 "holdings (DWS), tickers via Yahoo Finance · Size: index weight "
                                 "(free-float market cap) · Colour: price performance in local "
                                 "currency.", "^STOXX"),
    "CAC 40": ("CAC", "Constituents: Wikipedia · " + _MCAP_NOTE, "^FCHI"),
    "DAX": ("DAX", "Constituents: Wikipedia · " + _MCAP_NOTE, "^GDAXI"),
    "FTSE 100": ("UKX", "Constituents: Wikipedia · " + _MCAP_NOTE, "^FTSE"),
    "FTSE MIB": ("FTSEMIB", "Constituents: Wikipedia · " + _MCAP_NOTE, "FTSEMIB.MI"),
    "IBEX 35": ("IBEX", "Constituents: Wikipedia · " + _MCAP_NOTE, "^IBEX"),
    "Nikkei 225": ("N225", "Constituents & weights: Nikkei Inc. · " + _MCAP_NOTE, "^N225"),
    "Hang Seng": ("HSI", "Constituents: Wikipedia (may lag quarterly reviews) · " + _MCAP_NOTE,
                  "^HSI"),
}
MOVERS_N = 10


def movers_table(df: pd.DataFrame, col: str, title: str, gainers: bool) -> str:
    sub = (df.nlargest if gainers else df.nsmallest)(MOVERS_N, col)
    rows = "".join(
        f'<tr><td class="l muted">{i}</td>'
        f'<td class="l name" style="max-width:220px;overflow:hidden;text-overflow:ellipsis"'
        f' title="{esc(r["name"])}">{esc(r["name"])}</td>'
        f'<td class="l muted">{esc(r["ticker"])}</td>'
        f'<td class="l muted" style="max-width:150px;overflow:hidden;text-overflow:ellipsis">'
        f'{esc(r["sector"])}</td>'
        f"<td>{fmt_num(r['Last'])}</td><td><b>{pct_cell(r[col])}</b></td></tr>"
        for i, (_, r) in enumerate(sub.iterrows(), 1))
    accent = "#38bdf8" if gainers else "#ef4444"
    return (f'<div class="gmm-panel" style="margin-bottom:12px">'
            f'<div class="gmm-panel-head" style="border-left:4px solid {accent}">{title}</div>'
            '<div class="gmm-table-wrap" style="border:0;border-radius:0">'
            '<table class="gmm-table" style="min-width:0"><thead><tr>'
            '<th class="l">#</th><th class="l">Company</th><th class="l">Ticker</th>'
            '<th class="l">Sector</th><th>Last</th><th>Perf</th></tr></thead>'
            f"<tbody>{rows}</tbody></table></div></div>")


@safe("Top movers")
def top_movers(which: str, market: str, metric: str):
    col = HEAT_PERIODS[metric]
    df = heatmap_frame(which).dropna(subset=[col])
    st.markdown(movers_table(df, col, f"Top {MOVERS_N} gainers · {market} · {metric}", True)
                + movers_table(df, col, f"Top {MOVERS_N} losers · {market} · {metric}", False),
                unsafe_allow_html=True)
    st.caption(f"{len(df)} constituents ranked by {metric} price performance, local currency.")


# --------------------------------------------------------------------------
# 5. Index constituents today: index intraday + breadth + table with sparklines
# --------------------------------------------------------------------------
def _local_times(ts: list, tz: str | None) -> pd.DatetimeIndex:
    idx = pd.to_datetime(ts, unit="s", utc=True)
    try:
        return idx.tz_convert(tz or "UTC").tz_localize(None)
    except Exception:
        return idx.tz_localize(None)


def index_intraday_chart(idx: pd.Series, market: str) -> go.Figure | None:
    if idx is None or not idx.get("close"):
        return None
    t = _local_times(idx["ts"], idx["tz"])
    y, prev = pd.Series(idx["close"], index=t), idx["prev"]
    up = pd.notna(idx["chg"]) and idx["chg"] >= 0
    col = "#38BDF8" if up else "#F87171"
    fig = go.Figure(go.Scatter(
        x=y.index, y=y.values, mode="lines", line=dict(color=col, width=2), name=market,
        hovertemplate="%{x|%H:%M}: %{y:,.2f}<extra></extra>"))
    if prev:
        fig.add_hline(y=prev, line=dict(color="#5d646e", width=1, dash="dot"),
                      annotation_text=f"prev close {prev:,.2f}", annotation_position="bottom right",
                      annotation_font=dict(size=10, color="#8b929c"))
    lo, hi = min(y.min(), prev or y.min()), max(y.max(), prev or y.max())
    pad = (hi - lo) * 0.12 or hi * 0.002
    fig.update_layout(
        template=TEMPLATE, height=250, margin=dict(l=10, r=10, t=34, b=10), hovermode="x",
        showlegend=False,
        title=dict(text=f"{market} · today ({idx['tz'] or 'local'} time) · "
                        f"{idx['last']:,.2f} {'+' if up else ''}{idx['chg']:.2f}%",
                   x=0, font=dict(size=12)),
        yaxis=dict(range=[lo - pad, hi + pad], tickformat=",.0f"),
        xaxis=dict(tickformat="%H:%M"))
    return fig


def breadth_html(df: pd.DataFrame, asof: str) -> str:
    chg = df["chg"].dropna()
    n = len(chg)
    if not n:
        return '<div class="gmm-card">No intraday quotes.</div>'
    adv, dec = int((chg > 0.05).sum()), int((chg < -0.05).sum())
    flat = n - adv - dec
    best, worst = df.loc[chg.idxmax()], df.loc[chg.idxmin()]
    w = lambda k: f"{k / n * 100:.1f}%"  # noqa: E731
    bar = (f'<div style="display:flex;height:10px;border-radius:2px;overflow:hidden;gap:2px;'
           f'margin:8px 0 4px"><span style="width:{w(adv)};background:#38bdf8"></span>'
           f'<span style="width:{w(flat)};background:#3a414b"></span>'
           f'<span style="width:{w(dec)};background:#ef4444"></span></div>')
    big_up, big_dn = int((chg >= 2).sum()), int((chg <= -2).sum())
    return (
        f'<div class="gmm-card" style="height:250px;font-size:0.8rem;line-height:1.6">'
        f'<div class="gmm-label">Market breadth · {esc(asof)}</div>{bar}'
        f'<div><span class="pos"><b>{adv}</b> up</span> · <span class="flat">{flat} flat</span> · '
        f'<span class="neg"><b>{dec}</b> down</span> of {n}</div>'
        f'<div>Median move {pct_cell(chg.median())} · average {pct_cell(chg.mean())}</div>'
        f'<div>Moves ≥ +2%: <b>{big_up}</b> · ≤ −2%: <b>{big_dn}</b></div>'
        f'<div>Best: <b>{esc(best["name"])}</b> {pct_cell(best["chg"])}</div>'
        f'<div>Worst: <b>{esc(worst["name"])}</b> {pct_cell(worst["chg"])}</div>'
        f'<div class="flat" style="font-size:0.7rem;margin-top:4px">Advance/decline ratio '
        f'{adv / max(dec, 1):.2f} · {"broad rally" if adv >= 0.7 * n else "broad sell-off" if dec >= 0.7 * n else "mixed tape"}</div></div>')


def constituents_frame(which: str) -> tuple[pd.DataFrame, pd.Series | None]:
    """Members + daily perf + intraday sparkline (spark endpoint, cached 5 min)."""
    df = heatmap_frame(which).copy()
    idx_tk = next(v[2] for v in MARKETS.values() if v[0] == which)
    try:
        sp = data.yf_spark(tuple(df["ticker"]) + (idx_tk,))
    except Exception:
        sp = pd.DataFrame(columns=["last", "prev", "chg", "close", "time", "tz"])
    idx = sp.loc[idx_tk] if idx_tk in sp.index else None
    sp = sp.reindex(df["ticker"])
    df["last"] = pd.to_numeric(sp["last"].values, errors="coerce")
    df["last"] = df["last"].fillna(df["Last"])
    df["chg"] = pd.to_numeric(sp["chg"].values, errors="coerce")
    df["chg"] = df["chg"].fillna(df["1D %"])
    df["today"] = [([p] + list(c)) if isinstance(c, list) and c and pd.notna(p) else
                   (list(c) if isinstance(c, list) else [])
                   for p, c in zip(sp["prev"].values, sp["close"].values)]
    df["time"] = sp["time"].values
    return df, idx


def _color_pct(v):
    if v is None or pd.isna(v):
        return "color:#6b727c"
    return "color:#38bdf8" if v > 0 else ("color:#ef4444" if v < 0 else "color:#8b929c")


def constituents_table(df: pd.DataFrame):
    view = pd.DataFrame({
        "Ticker": df["ticker"], "Company": df["name"], "Sector": df["sector"],
        "Last": df["last"], "1D %": df["chg"], "Today": df["today"],
        "1W %": df["1W %"], "1M %": df["1M %"], "YTD %": df["YTD %"],
        "Mkt cap (bn)": df["size"] / 1e9 if "weight" not in df or df["size"].median() > 1e6
        else np.nan,
    }).sort_values("1D %", ascending=False, na_position="last")
    styled = view.style.map(_color_pct, subset=["1D %", "1W %", "1M %", "YTD %"])
    st.dataframe(
        styled, hide_index=True, width="stretch", height=520,
        column_config={
            "Company": st.column_config.TextColumn(width="medium"),
            "Sector": st.column_config.TextColumn(width="small"),
            "Last": st.column_config.NumberColumn(format="%.2f"),
            "1D %": st.column_config.NumberColumn(format="%+.2f%%"),
            "Today": st.column_config.LineChartColumn(
                "Today (intraday vs prev close)", width="medium", color="auto"),
            "1W %": st.column_config.NumberColumn(format="%+.2f%%"),
            "1M %": st.column_config.NumberColumn(format="%+.2f%%"),
            "YTD %": st.column_config.NumberColumn(format="%+.1f%%"),
            "Mkt cap (bn)": st.column_config.NumberColumn(format="%.1f"),
        })


@safe("Index constituents")
def index_constituents(which: str, market: str, metric: str):
    spin = ("Loading Stoxx Europe 600 (first load maps ~600 ISINs, ≈1 min)…" if which == "SXXP"
            else f"Loading {market} constituents…")
    with st.spinner(spin):
        df, idx = constituents_frame(which)
    asof = ""
    if df["time"].notna().any():
        t = pd.to_datetime(df["time"]).max()
        asof = f"last quote {t.tz_convert('UTC'):%d %b %H:%M} UTC" if t.tzinfo else ""
    c_chart, c_breadth = st.columns([2.2, 1], gap="medium")
    with c_chart:
        fig = index_intraday_chart(idx, market)
        if fig is not None:
            st.plotly_chart(fig, width="stretch", key="ov_idx_intraday")
        else:
            st.info("No intraday data for the index.")
    c_breadth.markdown(breadth_html(df, asof), unsafe_allow_html=True)

    c_heat, c_movers = st.columns(2, gap="medium")
    with c_heat:
        safe(f"{market} heatmap")(heatmap)(which, market, metric)
        st.caption(MARKETS[market][1])
    with c_movers:
        top_movers(which, market, metric)

    st.markdown(f'<div class="gmm-label" style="margin:12px 0 6px">{esc(market)} · all '
                f'constituents · sortable (click a header), searchable (hover the table)</div>',
                unsafe_allow_html=True)
    constituents_table(df)
    st.caption("Last / 1D % / intraday line: Yahoo Finance quotes (5-minute bars, refreshed "
               "every 5 min, exchange delays apply); the line starts at the previous close and "
               "is blue/red when the stock is up/down on the day. 1W / 1M / YTD: daily closes, "
               "price return in local currency.")


# ==========================================================================
# Page layout: fixed header (tape + title) + 4 sub-tabs
# Only the open sub-tab is executed (st.tabs with on_change="rerun" + .open), so
# heavy modules (Stoxx 600 heatmap, sector P/Es, macro store) load on demand.
# ==========================================================================
def render_overview():
    st.subheader("Market summary")
    market_summary()
    st.subheader("World equity indices")
    c_tab, c_news = st.columns([3, 1], gap="medium")
    with c_tab:
        indices_monitor()
    with c_news:
        top_news()
    st.subheader("Index constituents · heatmap · top movers")
    f1, f2 = st.columns([3, 1.2])
    market = f1.segmented_control("Index", list(MARKETS), default="S&P 500",
                                  key="heat_mkt") or "S&P 500"
    metric = f2.segmented_control("Heatmap / movers window", list(HEAT_PERIODS), default="1D",
                                  key="heat_win") or "1D"
    index_constituents(MARKETS[market][0], market, metric)


def render_charts_map():
    st.subheader("Interactive chart · World equity map")
    c_tv, c_map = st.columns(2, gap="medium")
    with c_tv:
        tradingview_chart(TV_HEIGHT)
    with c_map:
        world_map(map_height=430, rank_height=290)


def render_screener():
    st.subheader("Company profile")
    equity_analysis()


SUB_TABS = {
    "Overview": render_overview,
    "Sectors": lambda: safe("Sectors")(sectors_tab.render)(),
    "Charts & Map": render_charts_map,
    "Screener": render_screener,
}

market_tape()
st.title("Equity")
for tab, render in zip(st.tabs(list(SUB_TABS), key="eq_tab", on_change="rerun"),
                       SUB_TABS.values()):
    with tab:
        if tab.open:
            render()
