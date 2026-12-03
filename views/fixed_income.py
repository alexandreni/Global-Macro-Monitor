import html
import json
from datetime import date

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import data
from core.analytics import change_bp, fx_cross_matrix
from core.config import (BOND_PERF, BOND_PERF_HORIZONS, CDS_INDICES, CMS_TENORS,
                         CURVE_COUNTRIES, CURVE_TENORS, FX_CCYS, FX_YAHOO, GOVT_BONDS,
                         GOVT_TABLE_TENORS, OVERNIGHT_RATES, TERM_SOFR_PROXY, TV_INTERVALS,
                         TV_STYLES, USD_CMT, cnbc_bond_symbol)
from core.data import EURIBOR_TENORS
from core.ui import (GREEN, GREY, PALETTE, RED, TEMPLATE, color_signed, fmt_bp, fmt_num, fmt_pct,
                     line_chart, safe, sparkline)

from views import ficc_tab

_tapes = st.container()   # FX + 10Y yield ticker tapes, filled once the helpers exist
st.title("Fixed Income & FX")

BP_COLS = ["Δ1D (bp)", "Δ1M (bp)", "Δ1Y (bp)"]
BONDS = {b[0]: b for b in GOVT_BONDS}
ALL_BOND_SYMBOLS = tuple(cnbc_bond_symbol(p, s, t) for _, p, s, _, _ in GOVT_BONDS
                         for t in CURVE_TENORS)


def esc(x) -> str:
    return html.escape("" if x is None else str(x))


def signed_cell(v, nd=1, color=True, invert=False) -> str:
    """Signed number; blue up / red down, or the reverse with invert (spreads)."""
    if v is None or pd.isna(v):
        return '<span class="flat">–</span>'
    up, down = ("neg", "pos") if invert else ("pos", "neg")
    cls = (up if v > 0 else down if v < 0 else "flat") if color else ""
    return f'<span class="{cls}">{v:+.{nd}f}</span>'


def bbg_generic(country: str, tenor: str) -> str:
    """Indicative Bloomberg generic ticker: years as a number, months as e.g. '3M'."""
    fmt = BONDS[country][3]
    if tenor.endswith("M"):
        return fmt.replace("{n}YR", "{n}").format(n=tenor)
    return fmt.format(n=tenor[:-1])


def live_quotes() -> pd.DataFrame:
    try:
        return data.cnbc_quotes(ALL_BOND_SYMBOLS)
    except Exception:
        return pd.DataFrame(columns=["last", "chg", "time"])


def quote(live: pd.DataFrame, country: str, tenor: str) -> tuple[float, float, str, str]:
    """(yield %, Δ1D bp, as-of, source) for one country / tenor, CNBC then FRED."""
    _, prefix, suffix, _, fred = BONDS[country]
    sym = cnbc_bond_symbol(prefix, suffix, tenor)
    if sym in live.index and pd.notna(live.loc[sym, "last"]):
        return (live.loc[sym, "last"], live.loc[sym, "chg"] * 100,
                str(live.loc[sym, "time"])[:16].replace("T", " "), "CNBC")
    if tenor in fred:
        try:
            s = data.fred_series(fred[tenor], "2020-01-01")
            daily = fred[tenor].startswith("DGS")
            return (s.iloc[-1], change_bp(s, "1obs"), s.index[-1].strftime("%d-%b-%y"),
                    "FRED" if daily else "FRED/OECD (monthly)")
        except Exception:
            pass
    return np.nan, np.nan, "–", "n/a"


# --------------------------------------------------------------------------
# 0. Ticker tapes: FX rates + 10Y government yields
# --------------------------------------------------------------------------
FX_TAPE = [("EUR/USD", "EURUSD=X"), ("EUR/GBP", "EURGBP=X"), ("EUR/CNY", "EURCNY=X"),
           ("EUR/CHF", "EURCHF=X"), ("EUR/JPY", "EURJPY=X"), ("EUR/KRW", "EURKRW=X"),
           ("GBP/USD", "GBPUSD=X"), ("USD/JPY", "JPY=X"), ("USD/CNY", "CNY=X"),
           ("USD/CHF", "CHF=X")]
YIELD_TAPE = ["France", "United States", "Japan", "Italy", "China", "Spain"]


def _tape(label: str, items: list[str]) -> str:
    track = "".join(items)
    seconds = max(30, 7 * len(items))          # slow scroll: ~7 s per item
    return (f'<div class="gmm-tape"><div class="gmm-tape-label">{esc(label)}</div>'
            f'<div class="gmm-tape-view"><div class="gmm-tape-track" '
            f'style="animation-duration:{seconds}s">{track}{track}</div></div></div>')


def _fx_items() -> list[str]:
    close = data.yf_close(tuple(t for _, t in FX_TAPE), period="5d", interval="1d")
    items = []
    for pair, tk in FX_TAPE:
        s = close[tk].dropna() if tk in close else pd.Series(dtype=float)
        if s.empty:
            continue
        last = s.iloc[-1]
        pct = (last / s.iloc[-2] - 1) * 100 if len(s) > 1 else np.nan
        nd = 2 if last >= 100 else 4                  # JPY / KRW pairs: 2 decimals
        items.append(f'<span class="gmm-tape-item"><b>{esc(pair)}</b> {last:,.{nd}f} '
                     f'{signed_cell(pct, 2)}<span class="x">%</span></span>')
    return items


def _yield_items() -> list[str]:
    live = live_quotes()
    items = []
    for c in YIELD_TAPE:
        y, chg, _, _ = quote(live, c, "10Y")
        if pd.isna(y):
            continue
        items.append(f'<span class="gmm-tape-item"><b>{esc(c)} 10Y</b> {y:.3f}% '
                     f'{signed_cell(chg, 1)}<span class="x"> bp</span></span>')
    return items


@st.fragment(run_every=300)
def rate_tapes():
    for label, fn in (("FX rates", _fx_items), ("10Y govt yields", _yield_items)):
        try:
            items = fn()
        except Exception:
            items = []
        if items:
            st.markdown(_tape(label, items), unsafe_allow_html=True)


with _tapes:
    rate_tapes()


# --------------------------------------------------------------------------
# 1. Government bond yields (1/2) + yield curves (1/2)
# --------------------------------------------------------------------------
@safe("Government bond yields")
def govt_yields():
    tenor = st.segmented_control("Maturity", GOVT_TABLE_TENORS, default="10Y",
                                 key="govt_tenor") or "10Y"
    live = live_quotes()
    rows = []
    for country, *_rest in GOVT_BONDS:
        y, chg, asof, src = quote(live, country, tenor)
        y2, y10 = quote(live, country, "2Y")[0], quote(live, country, "10Y")[0]
        rows.append({"Country": country, "Generic": bbg_generic(country, tenor),
                     "Yield": y, "Δ1D": chg, "2s10s": (y10 - y2) * 100,
                     "As of": asof, "Source": src})
    df = pd.DataFrame(rows).set_index("Country")
    bund, ust = df.loc["Germany", "Yield"], df.loc["United States", "Yield"]
    df["vs Bund"] = (df["Yield"] - bund) * 100
    df["vs UST"] = (df["Yield"] - ust) * 100

    head = ("<tr><th class='l'>Country</th><th class='l'>Generic</th><th>Yield (%)</th>"
            "<th>Δ1D (bp)</th><th>vs Bund (bp)</th><th>vs UST (bp)</th><th>2s10s (bp)</th>"
            "<th>As of</th><th class='l'>Source</th></tr>")
    body = "".join(
        f"<tr><td class='l name'>{esc(c)}</td><td class='l muted'>{esc(r['Generic'])}</td>"
        f"<td><b>{fmt_num(r['Yield'], 3)}</b></td><td>{signed_cell(r['Δ1D'])}</td>"
        f"<td>{signed_cell(r['vs Bund'], 0, False)}</td>"
        f"<td>{signed_cell(r['vs UST'], 0, False)}</td>"
        f"<td>{signed_cell(r['2s10s'], 0, False)}</td>"
        f"<td class='muted'>{esc(r['As of'])}</td><td class='l muted'>{esc(r['Source'])}</td></tr>"
        for c, r in df.iterrows())
    st.markdown(f'<div class="gmm-table-wrap"><table class="gmm-table" style="min-width:720px">'
                f"<thead>{head}</thead><tbody>{body}</tbody></table></div>",
                unsafe_allow_html=True)
    st.caption(f"{tenor} generic government yields. Spreads vs Bund / UST on the same maturity; "
               "2s10s = 10Y − 2Y slope. Live quotes: CNBC; fallbacks: FRED (US daily, others "
               "OECD monthly 10Y). Bloomberg generic tickers are indicative. '–' = maturity "
               "not quoted on free feeds.")


def _value_at(s: pd.Series, when: pd.Timestamp, tolerance_days: int = 10) -> float:
    if s is None or s.empty or not isinstance(s.index, pd.DatetimeIndex):
        return np.nan
    sub = s[s.index <= when]
    if sub.empty or (when - sub.index[-1]).days > tolerance_days:
        return np.nan
    return float(sub.iloc[-1])


@safe("Yield curves")
def yield_curves():
    c1, c2 = st.columns([1.6, 1])
    countries = c1.multiselect("Countries", CURVE_COUNTRIES, default=["France"],
                               max_selections=3, key="curve_countries")
    today = date.today()
    when = c2.date_input("Compare with curve on", value=date(today.year - 1, today.month, 1),
                         min_value=date(2012, 1, 1), max_value=today, key="curve_date",
                         format="DD/MM/YYYY")
    if not countries:
        st.info("Select at least one country.")
        return
    when_ts = pd.Timestamp(when)
    live = live_quotes()
    syms = {c: {t: cnbc_bond_symbol(BONDS[c][1], BONDS[c][2], t) for t in CURVE_TENORS}
            for c in countries}
    with st.spinner("Loading yield history…"):
        hist = data.cnbc_history(tuple(s for d in syms.values() for s in d.values()))

    fig = go.Figure()
    for i, c in enumerate(countries):
        color = PALETTE[CURVE_COUNTRIES.index(c) % len(PALETTE)]
        now = {t: live.loc[s, "last"] if s in live.index else np.nan for t, s in syms[c].items()}
        then = {t: _value_at(hist.get(s, pd.Series(dtype=float)), when_ts)
                for t, s in syms[c].items()}
        tenors = [t for t in CURVE_TENORS if pd.notna(now[t]) or pd.notna(then[t])]
        if not tenors:
            continue
        x = [CURVE_TENORS[t] for t in tenors]
        fig.add_trace(go.Scatter(
            x=x, y=[now[t] for t in tenors], mode="lines+markers", name=f"{c} · today",
            line=dict(color=color, width=2.4), marker=dict(size=6), text=tenors,
            hovertemplate=f"<b>{c}</b> %{{text}}: %{{y:.3f}}%<extra>today</extra>"))
        fig.add_trace(go.Scatter(
            x=x, y=[then[t] for t in tenors], mode="lines+markers",
            name=f"{c} · {when:%d/%m/%Y}", line=dict(color=color, width=1.6, dash="dot"),
            marker=dict(size=5, symbol="circle-open"), text=tenors,
            hovertemplate=f"<b>{c}</b> %{{text}}: %{{y:.3f}}%<extra>{when:%d/%m/%Y}</extra>"))
    if not fig.data:
        st.info("No curve data for this selection.")
        return
    used = sorted({v for t in fig.data for v in t.x})
    labels = {v: k for k, v in CURVE_TENORS.items()}
    fig.update_layout(template=TEMPLATE, height=430, hovermode="closest",
                      margin=dict(l=10, r=10, t=10, b=10), yaxis_title="Yield (%)",
                      legend=dict(orientation="h", y=-0.15, x=0))
    fig.update_xaxes(type="log", tickvals=used, ticktext=[labels[v] for v in used],
                     title="Maturity", showgrid=False)
    st.plotly_chart(fig, use_container_width=True)


# --------------------------------------------------------------------------
# 1b. Yield history of one govt bond (1/2) + spread between two govts (1/2)
# --------------------------------------------------------------------------
HIST_WINDOWS = {"1M": pd.DateOffset(months=1), "3M": pd.DateOffset(months=3),
                "6M": pd.DateOffset(months=6), "YTD": None, "1Y": pd.DateOffset(years=1),
                "5Y": pd.DateOffset(years=5), "Max": "max"}


def window_cut(s: pd.Series, off) -> pd.Series:
    """Keep the window `off` (DateOffset, None = YTD, 'max') ending at the last point."""
    if s.empty:
        return s
    start = (pd.Timestamp(s.index[-1].year, 1, 1) if off is None
             else s.index[0] if isinstance(off, str) else s.index[-1] - off)
    return s[s.index >= start]


def yield_history(country: str, tenor: str) -> pd.Series:
    """Yield history in % (CNBC: ~3y daily + weekly before; FRED daily fallback for the
    US), extended with today's live quote."""
    _, prefix, suffix, _, fred = BONDS[country]
    sym = cnbc_bond_symbol(prefix, suffix, tenor)
    s = data.cnbc_history((sym,)).get(sym, pd.Series(dtype=float)).dropna()
    if s.empty and fred.get(tenor, "").startswith("DGS"):
        s = data.fred_series(fred[tenor], "2005-01-01").dropna()
    live = live_quotes()
    if not s.empty and sym in live.index and pd.notna(live.loc[sym, "last"]):
        today = pd.Timestamp.today().normalize()
        if s.index[-1] < today:
            s = pd.concat([s, pd.Series([live.loc[sym, "last"]], index=[today])])
    return s


def history_figure(s: pd.Series, title: str, unit: str, nd: int, color: str,
                   zero_line: bool = False) -> go.Figure:
    chg = (s.iloc[-1] - s.iloc[0]) * (100 if unit == "%" else 1)
    fig = go.Figure(go.Scatter(
        x=s.index, y=s.values, mode="lines", line=dict(color=color, width=2),
        hovertemplate=f"%{{x|%d %b %Y}}: <b>%{{y:,.{nd}f}} {unit}</b><extra></extra>"))
    fig.add_hline(y=s.mean(), line=dict(color=GREY, width=1, dash="dot"),
                  annotation_text=f"avg {s.mean():,.{nd}f}", annotation_position="top left",
                  annotation_font=dict(size=11, color=GREY))
    if zero_line and s.min() < 0 < s.max():
        fig.add_hline(y=0, line=dict(color="#94a3b8", width=1))
    fig.update_layout(
        template=TEMPLATE, height=380, margin=dict(l=10, r=10, t=40, b=10), showlegend=False,
        hovermode="x", yaxis_title=f"{'Yield (%)' if unit == '%' else 'Spread (bp)'}",
        title=dict(text=f"<b>{title}</b> · {s.iloc[-1]:,.{nd}f} {unit} "
                        f"<span style='color:{RED if chg > 0 else GREEN}'>({chg:+,.0f} bp)</span>",
                   x=0, font=dict(size=14)))
    fig.update_xaxes(showgrid=False)
    return fig


@safe("Yield history")
def yield_history_chart():
    c1, c2 = st.columns([1.2, 1])
    country = c1.selectbox("Government", list(BONDS), index=list(BONDS).index("France"),
                           key="yh_country")
    tenor = c2.selectbox("Maturity", GOVT_TABLE_TENORS, index=GOVT_TABLE_TENORS.index("10Y"),
                         key="yh_tenor")
    win = st.segmented_control("Window", list(HIST_WINDOWS), default="1Y", key="yh_win") or "1Y"
    with st.spinner("Loading yield history…"):
        s = window_cut(yield_history(country, tenor), HIST_WINDOWS[win])
    if len(s) < 2:
        st.info(f"No {tenor} history for {country} on free feeds. Try another maturity.")
        return
    color = PALETTE[list(BONDS).index(country) % len(PALETTE)]
    st.plotly_chart(history_figure(s, f"{country} {tenor}", "%", 3, color),
                    use_container_width=True)
    st.caption(f"{bbg_generic(country, tenor)} · CNBC (daily ~3 years, weekly before), "
               "last point = live quote. Change in bp over the window.")


@safe("Government bond spreads")
def spread_chart():
    names = list(BONDS)
    c1, c2, c3 = st.columns([1, 1, 0.8])
    a = c1.selectbox("Government", names, index=names.index("France"), key="sp_a")
    b = c2.selectbox("vs", names, index=names.index("Germany"), key="sp_b")
    tenor = c3.selectbox("Maturity", GOVT_TABLE_TENORS, index=GOVT_TABLE_TENORS.index("10Y"),
                         key="sp_tenor")
    win = st.segmented_control("Window", list(HIST_WINDOWS), default="1Y", key="sp_win") or "1Y"
    if a == b:
        st.info("Pick two different governments.")
        return
    with st.spinner("Loading yield histories…"):
        both = pd.concat({a: yield_history(a, tenor), b: yield_history(b, tenor)}, axis=1,
                         sort=True)
    # align the two curves (holidays differ): carry a quote forward for a few days at most
    both = both.ffill(limit=5).dropna()
    s = window_cut((both[a] - both[b]) * 100, HIST_WINDOWS[win])
    if len(s) < 2:
        st.info(f"No common {tenor} history for {a} and {b} on free feeds.")
        return
    st.plotly_chart(history_figure(s, f"{a} – {b} {tenor}", "bp", 0, "#a855f7",
                                   zero_line=True), use_container_width=True)
    st.caption(f"Spread = {bbg_generic(a, tenor)} − {bbg_generic(b, tenor)} yield, in bp "
               "(positive = the first government pays more). Source: CNBC.")


# --------------------------------------------------------------------------
# 2. CDS indices: monitor (1/2) + history of one index (1/2)
# --------------------------------------------------------------------------
CDS = {c[0]: c for c in CDS_INDICES}
CDS_WINDOWS = {"1M": pd.DateOffset(months=1), "3M": pd.DateOffset(months=3),
               "6M": pd.DateOffset(months=6), "YTD": None, "1Y": pd.DateOffset(years=1),
               "Max": "max"}


def cds_series(name: str) -> pd.Series:
    """Daily spread history in bp for one CDS index (via its proxy); empty if none."""
    fred_id = CDS[name][4]
    if not fred_id:
        return pd.Series(dtype=float)
    return data.fred_series(fred_id, "2015-01-01") * 100


CDS_FIELDS = ["BBG generic", "Segment", "Spread (bp)", "Δ1D", "Δ1W", "Δ1M", "ΔYTD",
              "1Y low", "1Y high", "As of"]
FI_PANEL_HEIGHT = 520
FI_NEWS = (("bond market", "Treasury yields", "credit markets", "corporate bonds",
            "high yield bonds", "Bund yields", "ECB rates", "Federal Reserve rates"),
           ("^TNX", "TLT", "HYG", "LQD"))


@safe("CDS indices")
def cds_monitor():
    """One column per index, one row per field (fits a 1/3-width column)."""
    na = "<span class='flat'>n/a</span>"
    cols = {}
    for name, bbg, region, proxy, fred_id in CDS_INDICES:
        s = cds_series(name)
        cells = {"BBG generic": f"<span class='muted'>{esc(bbg)}</span>",
                 "Segment": esc(region)}
        if s.empty:
            cells.update({f: na for f in CDS_FIELDS[2:]})
        else:
            last = s.iloc[-1]
            ytd = s[s.index < pd.Timestamp(s.index[-1].year, 1, 1)]
            y1 = s[s.index >= s.index[-1] - pd.DateOffset(years=1)]
            cells.update({
                "Spread (bp)": f"<b>{last:,.0f}</b>",
                "Δ1D": signed_cell(change_bp(s / 100, "1obs"), 0, invert=True),
                "Δ1W": signed_cell(change_bp(s / 100, pd.DateOffset(weeks=1)), 0, invert=True),
                "Δ1M": signed_cell(change_bp(s / 100, pd.DateOffset(months=1)), 0, invert=True),
                "ΔYTD": signed_cell(last - ytd.iloc[-1] if len(ytd) else np.nan, 0, invert=True),
                "1Y low": f"{y1.min():,.0f}", "1Y high": f"{y1.max():,.0f}",
                "As of": f"<span class='muted'>{s.index[-1]:%d-%b-%y}</span>",
            })
        cols[name] = cells
    head = "<tr><th class='l'></th>" + "".join(
        f"<th style='white-space:normal;vertical-align:bottom'>{esc(n)}</th>" for n in cols) + "</tr>"
    body = "".join(
        f"<tr><td class='l name'>{esc(f)}</td>"
        + "".join(f"<td>{cols[n][f]}</td>" for n in cols) + "</tr>"
        for f in CDS_FIELDS)
    st.markdown(f'<div class="gmm-table-wrap"><table class="gmm-table" style="min-width:0">'
                f"<thead>{head}</thead><tbody>{body}</tbody></table></div>",
                unsafe_allow_html=True)
    st.caption("CDS index (S&P Global/Markit) are proprietary and have no free feed. "
               "Each index is tracked by the closest ICE BofA cash-bond OAS "
               "(FRED, daily, ~1 day lag). Levels differ from the CDS quote (cash–CDS basis), "
               " Spreads widening (red) = credit risk rising.")


def _ago(ts) -> str:
    if ts is None or pd.isna(ts):
        return ""
    mins = int((pd.Timestamp.now(tz="UTC") - ts).total_seconds() // 60)
    if mins < 60:
        return f"{max(mins, 1)} min ago"
    if mins < 24 * 60:
        return f"{mins // 60} h ago"
    return ts.strftime("%d %b")


@safe("Fixed income news")
def fi_news():
    queries, rss = FI_NEWS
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
        f'<div class="gmm-panel" style="height:{FI_PANEL_HEIGHT}px">'
        '<div class="gmm-panel-head">Top news · Fixed income · Yahoo Finance</div>'
        f'<div class="gmm-news">{body}</div></div>', unsafe_allow_html=True)


@safe("CDS index chart")
def cds_chart():
    name = st.selectbox("Index", list(CDS), index=2, key="cds_index")
    win = st.segmented_control("Window", list(CDS_WINDOWS), default="1Y", key="cds_win") or "1Y"
    s = cds_series(name)
    if s.empty:
        st.info(f"{name}: no free data source (iTraxx Main has no free Euro IG spread proxy). "
                "Pick another index.")
        return
    off = CDS_WINDOWS[win]
    start = (pd.Timestamp(s.index[-1].year, 1, 1) if off is None
             else s.index[0] if off == "max" else s.index[-1] - off)
    s = s[s.index >= start]
    color = PALETTE[list(CDS).index(name)]
    fig = go.Figure(go.Scatter(
        x=s.index, y=s.values, mode="lines", name=name, line=dict(color=color, width=2),
        fill="tozeroy", fillcolor="rgba(59,130,246,0.06)",
        hovertemplate="%{x|%d %b %Y}: <b>%{y:,.0f} bp</b><extra></extra>"))
    fig.add_hline(y=s.mean(), line=dict(color=GREY, width=1, dash="dot"),
                  annotation_text=f"avg {s.mean():,.0f}", annotation_position="top left",
                  annotation_font=dict(size=11, color=GREY))
    chg = s.iloc[-1] - s.iloc[0]
    fig.update_layout(template=TEMPLATE, height=360, margin=dict(l=10, r=10, t=40, b=10),
                      showlegend=False, yaxis_title="Spread (bp)", hovermode="x",
                      title=dict(text=f"<b>{name}</b> · {s.iloc[-1]:,.0f} bp "
                                      f"<span style='color:{RED if chg > 0 else GREEN}'>"
                                      f"({chg:+,.0f} bp over {win})</span>",
                                 x=0, font=dict(size=14)))
    lo, hi = s.min(), s.max()
    fig.update_yaxes(range=[max(0, lo - (hi - lo) * 0.15), hi + (hi - lo) * 0.15])
    fig.update_xaxes(showgrid=False)
    st.plotly_chart(fig, use_container_width=True)
    st.caption(f"Proxy: {CDS[name][3]} (FRED {CDS[name][4]}).")


# --------------------------------------------------------------------------
# 3. Overnight risk-free rates
# --------------------------------------------------------------------------
@safe("Overnight rates")
def overnight_rates(c_tab, c_hist):
    """Table + term rates into the left container, 5-year history into the right one."""
    series = data.overnight_rate_series()
    rows = []
    for ccy, name, admin in OVERNIGHT_RATES:
        s, src = series.get(name, (pd.Series(dtype=float), "unavailable"))
        rows.append({
            "Ccy": ccy, "Rate": name, "Administrator": admin,
            "Last (%)": s.iloc[-1] if len(s) else np.nan,
            "As of": s.index[-1].strftime("%d-%b-%y") if len(s) else "–",
            "Δ1D (bp)": change_bp(s, "1obs"),
            "Δ1M (bp)": change_bp(s, pd.DateOffset(months=1)),
            "Δ1Y (bp)": change_bp(s, pd.DateOffset(years=1)),
            "Source": src,
        })
    df = pd.DataFrame(rows)
    sty = (df.style.format({"Last (%)": lambda v: fmt_num(v, 3), **{c: fmt_bp for c in BP_COLS}})
           .map(color_signed, subset=BP_COLS))
    with c_tab:
        st.dataframe(sty, hide_index=True, use_container_width=True)
        st.caption("Overnight RFRs are published with a one-business-day lag (SOFR, SONIA, "
                   "€STR for T-1). Δ1D = change vs previous publication.")
        term_rates()
    with c_hist:
        hist = pd.concat({n: s for n, (s, _) in series.items()}, axis=1, sort=True).ffill()
        hist = hist[hist.index >= hist.index.max() - pd.DateOffset(years=5)]
        st.plotly_chart(line_chart(hist, "History of overnight rates (5 years)", y_title="%",
                                   height=560), use_container_width=True)


def _delta_1w(s: pd.Series) -> float:
    """Change in bp vs about one week earlier (the fixing on or before last − 7 days;
    with a short 5-fixing history, the oldest one if it is at least 5 days older)."""
    s = s.dropna()
    if len(s) < 2:
        return np.nan
    last = s.index[-1]
    prev = s[s.index <= last - pd.Timedelta(days=7)]
    if len(prev):
        return (s.iloc[-1] - prev.iloc[-1]) * 100
    return (s.iloc[-1] - s.iloc[0]) * 100 if (last - s.index[0]).days >= 5 else np.nan


@safe("Euribor · Term SOFR")
def term_rates():
    rows = []
    try:
        eur, eur_src = data.euribor_daily()
    except Exception:
        eur, eur_src = pd.DataFrame(), "unavailable"
    for tenor in EURIBOR_TENORS.values():
        s = eur[tenor].dropna() if tenor in eur else pd.Series(dtype=float)
        rows.append({"Rate": "Euribor", "Tenor": tenor,
                     "Last (%)": s.iloc[-1] if len(s) else np.nan,
                     "As of": s.index[-1].strftime("%d-%b-%y") if len(s) else "–",
                     "Δ1D (bp)": change_bp(s, "1obs") if len(s) > 1 else np.nan,
                     "Δ1W (bp)": _delta_1w(s), "Source": f"EMMI via {eur_src}"})
    for tenor, fred_id in TERM_SOFR_PROXY.items():
        try:
            s = data.fred_series(fred_id, "2024-01-01")
        except Exception:
            s = pd.Series(dtype=float)
        rows.append({"Rate": "Term SOFR*", "Tenor": tenor,
                     "Last (%)": s.iloc[-1] if len(s) else np.nan,
                     "As of": s.index[-1].strftime("%d-%b-%y") if len(s) else "–",
                     "Δ1D (bp)": change_bp(s, "1obs") if len(s) > 1 else np.nan,
                     "Δ1W (bp)": _delta_1w(s), "Source": f"FRED {fred_id} (proxy)"})
    df = pd.DataFrame(rows)
    cols = ["Δ1D (bp)", "Δ1W (bp)"]
    sty = (df.style.format({"Last (%)": lambda v: fmt_num(v, 3), **{c: fmt_bp for c in cols}})
           .map(color_signed, subset=cols))
    st.markdown("**Euribor · Term SOFR**")
    st.dataframe(sty, hide_index=True, use_container_width=True)
    st.caption("Euribor (EMMI) fixings are free with a 24h delay; daily values scraped from "
               "euribor-rates.eu (fallback global-rates.com). *Term SOFR (CME) is licensed "
               "with no free feed: proxied by the US Treasury bill constant-maturity yield of "
               "the same tenor (FRED DGS1MO / DGS3MO / DGS6MO / DGS1). Like Term SOFR it is "
               "forward-looking, but the bill–SOFR basis can reach tens of bp: read the "
               "moves rather than the level.")


# --------------------------------------------------------------------------
# 3b. CMS rates: EUR / USD table (1/2) + term structure (1/2)
# --------------------------------------------------------------------------
TENOR_YEARS = {t: int(t[:-1]) for t in CMS_TENORS}


@st.cache_data(ttl=3600, show_spinner=False)
def cms_curves() -> dict[str, pd.DataFrame]:
    """{'EUR': frame, 'USD': frame}: daily rates in %, one column per CMS tenor."""
    start = str(date.today().year - 2) + "-01-01"
    out = {}
    try:
        out["EUR"] = data.ecb_yield_curve(tuple(CMS_TENORS), start)
    except Exception:
        out["EUR"] = pd.DataFrame(columns=CMS_TENORS)
    usd = {}
    for t, sid in USD_CMT.items():
        try:
            usd[t] = data.fred_series(sid, start)
        except Exception:
            continue
    usd = pd.concat(usd, axis=1, sort=True) if usd else pd.DataFrame()
    if {"10Y", "20Y"} <= set(usd.columns):
        usd["12Y"] = usd["10Y"] + (usd["20Y"] - usd["10Y"]) * 0.2   # linear 10Y → 20Y
    out["USD"] = usd.reindex(columns=CMS_TENORS).dropna(how="all")
    return out


def _curve_on(df: pd.DataFrame, when: pd.Timestamp) -> pd.Series:
    sub = df[df.index <= when].dropna(how="all")
    return sub.iloc[-1] if len(sub) else pd.Series(np.nan, index=df.columns)


@safe("CMS rates")
def cms_table(curves: dict[str, pd.DataFrame]):
    def stats(df, t):
        s = df[t].dropna() if t in df else pd.Series(dtype=float)
        if s.empty:
            return np.nan, np.nan, np.nan
        return (s.iloc[-1], change_bp(s, "1obs"), change_bp(s, pd.DateOffset(months=1)))

    body = []
    for t in CMS_TENORS:
        e, e1d, e1m = stats(curves["EUR"], t)
        u, u1d, u1m = stats(curves["USD"], t)
        body.append(
            f"<tr><td class='l name'>{t}</td>"
            f"<td><b>{fmt_num(e, 3)}</b></td><td>{signed_cell(e1d)}</td><td>{signed_cell(e1m)}</td>"
            f"<td><b>{fmt_num(u, 3)}</b></td><td>{signed_cell(u1d)}</td><td>{signed_cell(u1m)}</td>"
            f"<td>{signed_cell((u - e) * 100, 0, False)}</td></tr>")
    asof = {k: (v.dropna(how='all').index[-1].strftime('%d-%b-%y') if not v.empty else '–')
            for k, v in curves.items()}
    head = ("<tr><th class='l' rowspan='2'>Tenor</th>"
            f"<th colspan='3' style='text-align:center'>EUR CMS* · {asof['EUR']}</th>"
            f"<th colspan='3' style='text-align:center'>USD CMS* · {asof['USD']}</th>"
            "<th rowspan='2'>USD − EUR (bp)</th></tr>"
            "<tr><th>Rate (%)</th><th>Δ1D (bp)</th><th>Δ1M (bp)</th>"
            "<th>Rate (%)</th><th>Δ1D (bp)</th><th>Δ1M (bp)</th></tr>")
    st.markdown(f'<div class="gmm-table-wrap"><table class="gmm-table" style="min-width:620px">'
                f"<thead>{head}</thead><tbody>{''.join(body)}</tbody></table></div>",
                unsafe_allow_html=True)
    st.caption("*Proxies: EUR and USD swap (CMS) fixings (ICE Swap Rate) are licensed and FRED "
               "stopped its swap series in 2016. EUR = ECB euro-area AAA government par yield "
               "curve (daily); USD = US Treasury constant-maturity par yields (FRED), 12Y "
               "interpolated between 10Y and 20Y. Levels differ from swaps by the swap spread "
               "(USD swaps currently trade below Treasuries), but shape and moves track them.")


@safe("CMS term structure")
def cms_chart(curves: dict[str, pd.DataFrame]):
    c1, c2 = st.columns([1, 1.3])
    which = c1.segmented_control("Curve", ["EUR", "USD", "Both"], default="Both",
                                 key="cms_ccy") or "Both"
    compare = c2.multiselect("Compare with", ["1W ago", "1M ago", "3M ago", "1Y ago"],
                             default=["1M ago"], key="cms_cmp")
    offsets = {"1W ago": pd.DateOffset(weeks=1), "1M ago": pd.DateOffset(months=1),
               "3M ago": pd.DateOffset(months=3), "1Y ago": pd.DateOffset(years=1)}
    colors = {"EUR": "#3b82f6", "USD": "#f5a524"}
    dashes = {"1W ago": "dot", "1M ago": "dash", "3M ago": "dashdot", "1Y ago": "longdash"}
    x = [TENOR_YEARS[t] for t in CMS_TENORS]
    fig = go.Figure()
    for ccy in (["EUR", "USD"] if which == "Both" else [which]):
        df = curves[ccy].dropna(how="all")
        if df.empty:
            continue
        last = df.index[-1]
        fig.add_trace(go.Scatter(
            x=x, y=df.iloc[-1].reindex(CMS_TENORS).values, mode="lines+markers",
            name=f"{ccy} · {last:%d-%b-%y}", line=dict(color=colors[ccy], width=2.6),
            marker=dict(size=7), text=CMS_TENORS,
            hovertemplate=f"<b>{ccy}</b> %{{text}}: %{{y:.3f}}%<extra>{last:%d-%b-%y}</extra>"))
        for c in compare:
            when = last - offsets[c]
            past = _curve_on(df, when).reindex(CMS_TENORS)
            fig.add_trace(go.Scatter(
                x=x, y=past.values, mode="lines+markers", name=f"{ccy} · {c}",
                line=dict(color=colors[ccy], width=1.4, dash=dashes[c]),
                marker=dict(size=5, symbol="circle-open"), text=CMS_TENORS, opacity=0.8,
                hovertemplate=f"<b>{ccy}</b> %{{text}}: %{{y:.3f}}%<extra>{c}</extra>"))
    if not fig.data:
        st.info("No CMS data available.")
        return
    fig.update_layout(template=TEMPLATE, height=CMS_CHART_HEIGHT,
                      margin=dict(l=10, r=10, t=10, b=10),
                      yaxis_title="Rate (%)", hovermode="closest",
                      legend=dict(orientation="h", y=-0.12, x=0))
    fig.update_xaxes(tickvals=x, ticktext=CMS_TENORS, title="Tenor", showgrid=False)
    st.plotly_chart(fig, use_container_width=True)


# Overnight + CMS share one two-column row: the left column (overnight table, Euribor /
# Term SOFR table, CMS table) is taller than the overnight history chart, so the CMS
# term-structure chart sits right under it and fills the space. Its height is tuned so
# its bottom lines up with the bottom of the CMS table on a typical wide screen.
CMS_CHART_HEIGHT = 545


# --------------------------------------------------------------------------
# 4. FX cross matrix
# --------------------------------------------------------------------------
@safe("FX matrix")
def fx_matrix():
    tick = {c: t for c, (t, _) in FX_YAHOO.items()}
    close = data.yf_close(tuple(tick.values()), period="1mo", interval="1d").ffill()
    usd = {}
    for c in FX_CCYS:
        if c == "USD":
            usd[c] = pd.Series(1.0, index=close.index)
        else:
            t, invert = FX_YAHOO[c]
            usd[c] = 1 / close[t] if invert else close[t]
    usd = pd.DataFrame(usd)[FX_CCYS].dropna()
    spot = fx_cross_matrix(usd.iloc[-1])
    prev = fx_cross_matrix(usd.iloc[-2])
    chg = (spot / prev - 1) * 100

    mode = st.radio("Show", ["Spot", "1D % change"], horizontal=True, key="fx_mode")
    if mode == "Spot":
        def f(v):
            return "1" if abs(v - 1) < 1e-12 else (f"{v:,.2f}" if v >= 100 else f"{v:,.4f}")
        sty = spot.style.format(f).map(
            lambda v: "color:#64748b" if abs(v - 1) < 1e-12 else "")
    else:
        sty = chg.style.format(fmt_pct).map(color_signed)
    st.dataframe(sty, use_container_width=True)
    st.caption(f"Read as: 1 unit of the row currency = X units of the column currency. "
               f"Yahoo Finance, last close {usd.index[-1]:%d-%b-%y}. "
               "MXP is quoted under its ISO code MXN.")


FX_TV_HEIGHT = 380


@safe("FX TradingView chart")
def fx_tradingview():
    c1, c2, c3, c4 = st.columns([1, 1, 1.1, 1.1])
    base = c1.selectbox("Base", FX_CCYS, index=FX_CCYS.index("EUR"), key="fxtv_base")
    quote = c2.selectbox("Quote", [c for c in FX_CCYS if c != base],
                         index=[c for c in FX_CCYS if c != base].index("USD")
                         if base != "USD" else 0, key="fxtv_quote")
    interval = c3.selectbox("Interval", list(TV_INTERVALS), index=5, key="fxtv_interval")
    style = c4.selectbox("Chart type", list(TV_STYLES), index=2, key="fxtv_style")
    # FX_IDC (ICE Data) quotes every cross of these currencies in the free widget
    config = {
        "autosize": False, "width": "100%", "height": FX_TV_HEIGHT,
        "symbol": f"FX_IDC:{base}{quote}", "interval": TV_INTERVALS[interval],
        "timezone": "Etc/UTC", "theme": "dark", "style": TV_STYLES[style], "locale": "en",
        "backgroundColor": "#12151a", "gridColor": "rgba(255, 255, 255, 0.06)",
        "allow_symbol_change": True, "withdateranges": True, "hide_side_toolbar": True,
        "details": False, "calendar": False, "save_image": True,
        "support_host": "https://www.tradingview.com",
    }
    cfg = json.dumps(config).replace("</", "<\\/")
    # html/body need a real height or the embed collapses to the iframe default ~150px
    st.iframe(f"""
<style>html, body {{ height: 100%; margin: 0; padding: 0; background: #12151a; }}</style>
<div class="tradingview-widget-container" style="height:{FX_TV_HEIGHT}px;width:100%">
  <div class="tradingview-widget-container__widget" style="height:{FX_TV_HEIGHT}px;width:100%"></div>
  <script type="text/javascript" async
    src="https://s3.tradingview.com/external-embedding/embed-widget-advanced-chart.js">
  {cfg}
  </script>
</div>""", height=FX_TV_HEIGHT + 20, alt="TradingView FX chart")
    st.caption("Interactive chart by TradingView (free embed widget, ICE Data FX feed). "
               "Any other pair can be typed in the chart's symbol search.")


# --------------------------------------------------------------------------
# 5. Bond total-return performance: govt (US / Euro, medium & long) + credit
# --------------------------------------------------------------------------
def _ret_over(s: pd.Series, years: int) -> float:
    """Total return (fraction) over `years` ending at the last point; NaN if the
    series does not reach back that far (10 days' tolerance)."""
    s = s.dropna()
    if len(s) < 2:
        return np.nan
    start = s.index[-1] - pd.DateOffset(years=years)
    if s.index[0] > start + pd.Timedelta(days=10):
        return np.nan
    ref = s[s.index <= start]
    ref = ref.iloc[-1] if len(ref) else s.iloc[0]
    return s.iloc[-1] / ref - 1


def _mini_bars(vals: list[float], scale: float, w: int = 110, h: int = 34) -> str:
    """Inline SVG: one bar per horizon (annualised %), zero line in the middle."""
    n, mid = len(vals), h / 2
    bw = w / n
    bars = []
    for i, v in enumerate(vals):
        if v is None or pd.isna(v):
            bars.append(f'<rect x="{i * bw + bw * 0.2:.1f}" y="{mid - 0.5:.1f}" '
                        f'width="{bw * 0.6:.1f}" height="1" fill="#3a414b"/>')
            continue
        bh = min(abs(v) / scale, 1) * (mid - 2)
        y = mid - bh if v >= 0 else mid
        bars.append(f'<rect x="{i * bw + bw * 0.2:.1f}" y="{y:.1f}" width="{bw * 0.6:.1f}" '
                    f'height="{max(bh, 1):.1f}" rx="1" '
                    f'fill="{"#38bdf8" if v >= 0 else "#ef4444"}"/>')
    return (f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" aria-hidden="true">'
            f'<line x1="0" y1="{mid}" x2="{w}" y2="{mid}" stroke="#94a3b8" stroke-width="0.6"/>'
            f'{"".join(bars)}</svg>')


@safe("Bond performance")
def bond_performance():
    c1, c2 = st.columns([1, 1.6])
    mode = c1.segmented_control("Returns", ["Annualised", "Cumulative"], default="Annualised",
                                key="bp_mode") or "Annualised"
    spark_win = c2.segmented_control("Trend chart window", list(BOND_PERF_HORIZONS),
                                     default="5Y", key="bp_spark") or "5Y"
    tickers = tuple(b[2] for b in BOND_PERF)
    with st.spinner("Loading bond total-return histories…"):
        px = data.yf_close(tickers, period="max", interval="1d", adjusted=True)

    rows, ann_all = [], []
    for group, seg, tk, ccy, proxy in BOND_PERF:
        s = px[tk].dropna() if tk in px else pd.Series(dtype=float)
        cum = {h: _ret_over(s, y) for h, y in BOND_PERF_HORIZONS.items()}
        ann = {h: (1 + r) ** (1 / BOND_PERF_HORIZONS[h]) - 1 if pd.notna(r) else np.nan
               for h, r in cum.items()}
        ann_all += [v for v in ann.values() if pd.notna(v)]
        rows.append((group, seg, ccy, proxy, s, cum, ann))
    scale = max((abs(v) for v in ann_all), default=0.01) or 0.01

    yrs = BOND_PERF_HORIZONS[spark_win]
    head = ("<tr><th class='l'>Segment</th><th class='l'>Proxy</th><th class='l'>Ccy</th>"
            + "".join(f"<th>{h}</th>" for h in BOND_PERF_HORIZONS)
            + f"<th style='text-align:center'>Profile (ann.)<br>"
              f"<span style='font-weight:400'>{' · '.join(BOND_PERF_HORIZONS)}</span></th>"
            + f"<th style='text-align:center'>Trend · {spark_win}</th>"
            + "<th>Since</th></tr>")
    body, last_group = [], None
    for group, seg, ccy, proxy, s, cum, ann in rows:
        if group != last_group:
            body.append(f'<tr class="region"><td colspan="{len(BOND_PERF_HORIZONS) + 6}">'
                        f"{esc(group)}</td></tr>")
            last_group = group
        vals = ann if mode == "Annualised" else cum
        cells = "".join(f"<td>{signed_cell(v * 100, 2) if pd.notna(v) else signed_cell(None)}</td>"
                        for v in vals.values())
        win_s = s[s.index >= s.index[-1] - pd.DateOffset(years=yrs)] if len(s) else s
        spark = (sparkline(win_s, win_s.iloc[-1] >= win_s.iloc[0], w=160, h=34)
                 if len(win_s) > 1 else "")
        body.append(
            f"<tr><td class='l name'>{esc(seg)}</td><td class='l muted'>{esc(proxy)}</td>"
            f"<td class='l muted'>{ccy}</td>{cells}"
            f"<td style='text-align:center'>{_mini_bars(list(ann.values()), scale)}</td>"
            f"<td style='width:170px;padding:2px 8px'><div class='spark'>{spark}</div></td>"
            f"<td class='muted'>{s.index[0]:%b %Y}</td></tr>" if len(s) else
            f"<tr><td class='l name'>{esc(seg)}</td><td class='l muted'>{esc(proxy)}</td>"
            f"<td class='l muted'>{ccy}</td>"
            + "<td><span class='flat'>n/a</span></td>" * (len(BOND_PERF_HORIZONS) + 3) + "</tr>")
    st.markdown(f'<div class="gmm-table-wrap"><table class="gmm-table" style="min-width:1050px">'
                f"<thead>{head}</thead><tbody>{''.join(body)}</tbody></table></div>",
                unsafe_allow_html=True)
    asof = px.dropna(how="all").index[-1] if not px.empty else None
    st.caption(f"Total returns in % ({mode.lower()}, local currency, coupons reinvested) of "
               "ETF proxies, from Yahoo Finance dividend-adjusted closes"
               + (f" up to {asof:%d-%b-%y}" if asof is not None else "") + ". "
               "Official Bloomberg / ICE / FTSE bond indices are not freely distributed; ETF "
               "returns are net of fees (0.07–0.50% a year). '–' = the ETF is younger than the "
               "horizon (European bond ETFs start in 2008–2010, HYG in 2007). Profile = "
               "annualised return per horizon, same scale on every row. Trend = total-return "
               "index over the selected window.")


# --------------------------------------------------------------------------
# 0b. Market summary & analysis (rendered at the top of the page via _summary):
#     Credit IG/HY | Government bonds | Central-bank rate outlook
# --------------------------------------------------------------------------
def _fred(sid: str, start: str = "2015-01-01") -> pd.Series:
    try:
        return data.fred_series(sid, start).dropna()
    except Exception:
        return pd.Series(dtype=float)


def _chg_bp(s: pd.Series, off) -> float:
    """Change in bp of a % series over a DateOffset (None = YTD)."""
    if len(s) < 2:
        return np.nan
    last = s.index[-1]
    when = pd.Timestamp(last.year, 1, 1) - pd.Timedelta(days=1) if off is None else last - off
    ref = s[s.index <= when]
    return (s.iloc[-1] - ref.iloc[-1]) * 100 if len(ref) else np.nan


def _bp_cell(v, invert=True) -> str:
    """bp change; by default up = red (yields / spreads up = bond prices down)."""
    return signed_cell(v, 0, invert=invert) + ("<span class='flat'> bp</span>"
                                               if pd.notna(v) else "")


def _badge(label: str, kind: str) -> str:
    return f'<span class="sig {kind}">{esc(label)}</span>'


def _summary_card(region: str, badge: str, title: str, lead: pd.Series, lvl: str,
                  d1_bp: float, kv: list[tuple[str, str]], paragraphs: list[str],
                  invert: bool = True) -> str:
    offs = {"1W": pd.DateOffset(weeks=1), "1M": pd.DateOffset(months=1), "YTD": None,
            "1Y": pd.DateOffset(years=1)}
    stats = "".join(f'<div><div class="k">Δ{k}</div>{signed_cell(_chg_bp(lead, o), 0, invert=invert)}'
                    f"</div>" for k, o in offs.items())
    month = lead[lead.index >= lead.index[-1] - pd.DateOffset(months=3)] if len(lead) else lead
    m3 = _chg_bp(lead, pd.DateOffset(months=3))
    up_good = (pd.notna(m3) and m3 <= 0) if invert else (pd.isna(m3) or m3 >= 0)
    cls = "" if pd.isna(d1_bp) else ("down" if (d1_bp > 0) == invert and d1_bp != 0 else "up")
    rows = "".join(f"<span>{esc(k)}</span><b>{v}</b>" for k, v in kv)
    asof = f" · as of {lead.index[-1]:%a %d %b %Y}" if len(lead) else ""
    body = "".join(f"<p>{x}</p>" for x in paragraphs if x)
    return (f'<div class="gmm-sum {cls}"><div class="region">{esc(region)}{badge}</div>'
            f'<div class="idx">{esc(title)}<span class="mkt">{asof}</span></div>'
            f'<div class="lvl">{lvl}{_bp_cell(d1_bp, invert)}</div>'
            f'{sparkline(month, up_good)}<div class="stats">{stats}</div>'
            f'<div class="kv">{rows}</div><div class="comment">{body}</div></div>')


def _ord(x: float) -> str:
    n = int(round(x))
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def _pctile(s: pd.Series) -> float:
    return (s <= s.iloc[-1]).mean() * 100 if len(s) else np.nan


def credit_card() -> str:
    us_ig, us_hy, eu_hy = _fred("BAMLC0A0CM"), _fred("BAMLH0A0HYM2"), _fred("BAMLHE00EHYIOAS")
    ig_y, hy_y = _fred("BAMLC0A0CMEY"), _fred("BAMLH0A0HYM2EY")
    eu_hy_y = _fred("BAMLHE00EHYIEY")
    if us_hy.empty:
        raise RuntimeError("no credit data")
    hy_bp, ig_bp = us_hy.iloc[-1] * 100, us_ig.iloc[-1] * 100
    p_hy, p_ig = _pctile(us_hy), _pctile(us_ig)
    hy_1m, ig_1m = _chg_bp(us_hy, pd.DateOffset(months=1)), _chg_bp(us_ig, pd.DateOffset(months=1))
    eu_1m = _chg_bp(eu_hy, pd.DateOffset(months=1))
    hy_ig = us_hy / us_ig
    kv = [("US IG OAS", f"{ig_bp:,.0f} bp {_bp_cell(_chg_bp(us_ig, pd.DateOffset(days=1)))}"),
          ("Euro HY OAS", f"{eu_hy.iloc[-1] * 100:,.0f} bp {_bp_cell(eu_1m)} 1M")
          if len(eu_hy) else ("Euro HY OAS", "–"),
          ("US IG / HY yield", f"{ig_y.iloc[-1]:.2f}% / {hy_y.iloc[-1]:.2f}%"
           if len(ig_y) and len(hy_y) else "–"),
          ("Euro HY yield", f"{eu_hy_y.iloc[-1]:.2f}%" if len(eu_hy_y) else "–"),
          ("HY/IG spread ratio", f"{hy_ig.iloc[-1]:.1f}x (3Y avg {hy_ig.mean():.1f}x)")]
    val = ("tight" if p_hy < 25 else "wide" if p_hy > 75 else "close to the middle of")
    p1 = (f"<b>US high yield</b> OAS at {hy_bp:,.0f} bp ({hy_1m:+.0f} bp over one month), "
          f"IG at {ig_bp:,.0f} bp ({ig_1m:+.0f} bp). HY sits at the {_ord(p_hy)} and IG at the "
          f"{_ord(p_ig)} percentile of their 3-year range: spreads are {val} "
          f"{'' if val.startswith('close') else 'versus '}recent history.")
    if hy_1m > 25:
        mom = "Momentum is negative: HY has widened sharply over the month, a risk-off signal."
    elif hy_1m < -25:
        mom = "Momentum is positive: HY spreads compressed strongly over the month."
    else:
        mom = "Spread momentum is muted over the month."
    if hy_ig.iloc[-1] > hy_ig.mean() * 1.05:
        mom += " HY underperforms IG (decompression): investors are moving up in quality."
    elif hy_ig.iloc[-1] < hy_ig.mean() * 0.95:
        mom += " HY outperforms IG (compression): risk appetite favours lower quality."
    if p_hy < 25:
        out = ("Outlook: tight valuations leave little cushion. Returns should come mainly from "
               "carry, with asymmetric downside if growth slows; favour IG over HY.")
    elif p_hy > 75:
        out = ("Outlook: wide spreads already price a meaningful default cycle. Historically "
               "an attractive entry point for patient investors; HY offers the better "
               "risk/reward.")
    else:
        out = ("Outlook: neutral valuations. Carry drives returns; all-in yields of "
               f"{ig_y.iloc[-1]:.1f}% (IG) and {hy_y.iloc[-1]:.1f}% (HY) keep demand "
               "supported." if len(ig_y) and len(hy_y) else "Outlook: neutral valuations.")
    badge = (_badge("SPREADS WIDENING", "bear") if hy_1m > 15
             else _badge("SPREADS TIGHTENING", "bull") if hy_1m < -15
             else _badge("STABLE", "mixed"))
    return _summary_card("Credit · IG & HY", badge, "ICE BofA US High Yield OAS · bp", us_hy,
                         f"{hy_bp:,.0f} bp", _chg_bp(us_hy, pd.DateOffset(days=1)), kv,
                         [p1, mom, out])


def govies_card() -> str:
    us10 = yield_history("United States", "10Y")
    if us10.empty:
        raise RuntimeError("no UST data")
    us2 = yield_history("United States", "2Y")
    de10, de2 = yield_history("Germany", "10Y"), yield_history("Germany", "2Y")
    fr10, it10 = yield_history("France", "10Y"), yield_history("Italy", "10Y")
    live = live_quotes()

    def lvl(c, t="10Y"):
        y, chg, *_ = quote(live, c, t)
        return f"{y:.3f}% {_bp_cell(chg)}" if pd.notna(y) else "–"

    def spread(a, b):
        both = pd.concat({"a": a, "b": b}, axis=1, sort=True).ffill(limit=5).dropna()
        return both["a"] - both["b"]

    oat_bund, btp_bund = spread(fr10, de10), spread(it10, de10)
    us_curve, de_curve = spread(us10, us2), spread(de10, de2)
    kv = [("Bund 10Y", lvl("Germany")), ("OAT 10Y", lvl("France")),
          ("BTP 10Y", lvl("Italy")), ("Gilt 10Y", lvl("United Kingdom")),
          ("JGB 10Y", lvl("Japan"))]
    if len(oat_bund):
        kv.append(("OAT–Bund / BTP–Bund",
                   f"{oat_bund.iloc[-1] * 100:.0f} / {btp_bund.iloc[-1] * 100:.0f} bp"
                   if len(btp_bund) else f"{oat_bund.iloc[-1] * 100:.0f} bp"))
    if len(us_curve) and len(de_curve):
        kv.append(("2s10s US / Germany",
                   f"{us_curve.iloc[-1] * 100:+.0f} / {de_curve.iloc[-1] * 100:+.0f} bp"))
    m = pd.DateOffset(months=1)
    u1m, d1m = _chg_bp(us10, m), _chg_bp(de10, m)
    y1 = us10[us10.index >= us10.index[-1] - pd.DateOffset(years=1)]
    pos = (us10.iloc[-1] - y1.min()) / (y1.max() - y1.min()) * 100 if len(y1) > 1 else np.nan
    p1 = (f"<b>US 10Y</b> at {us10.iloc[-1]:.2f}% ({u1m:+.0f} bp over one month), "
          f"{pos:.0f}% of the way up its 1-year range ({y1.min():.2f}–{y1.max():.2f}%). "
          f"Bund 10Y {d1m:+.0f} bp over the month.")
    c1m = _chg_bp(us_curve, m) if len(us_curve) else np.nan
    s1m = _chg_bp(us2, m)
    curve = ""
    if pd.notna(c1m) and pd.notna(s1m):
        shape = "steepened" if c1m > 0 else "flattened"
        kind = (("bull" if s1m < 0 else "bear") if c1m > 0 else ("bear" if s1m > 0 else "bull"))
        curve = (f"The US curve has {shape} {abs(c1m):.0f} bp over the month "
                 f"({kind} {'steepener' if shape == 'steepened' else 'flattener'}, "
                 f"2Y {s1m:+.0f} bp): "
                 + ("the market prices more rate cuts." if kind == "bull" and shape == "steepened"
                    else "term premium is rising, long bonds under pressure."
                    if kind == "bear" and shape == "steepened"
                    else "front-end repricing towards a more hawkish path." if kind == "bear"
                    else "long-end demand (growth or safe-haven) dominates."))
    peri = ""
    if len(oat_bund) > 60:
        ob, ob_avg = oat_bund.iloc[-1] * 100, cut_mean(oat_bund) * 100
        peri = (f"OAT–Bund at {ob:.0f} bp vs a 1Y average of {ob_avg:.0f} bp: French risk "
                f"premium {'elevated' if ob > ob_avg + 5 else 'contained'}.")
        if len(btp_bund):
            peri += f" BTP–Bund at {btp_bund.iloc[-1] * 100:.0f} bp."
    badge = (_badge("YIELDS RISING", "bear") if u1m > 10 and d1m > 0
             else _badge("YIELDS FALLING", "bull") if u1m < -10 and d1m < 0
             else _badge("RANGE-BOUND", "mixed"))
    return _summary_card("Government bonds", badge, "US Treasury 10Y · %", us10,
                         f"{us10.iloc[-1]:.3f}%", quote(live, "United States", "10Y")[1], kv,
                         [p1, curve, peri])


def cut_mean(s: pd.Series, years: int = 1) -> float:
    return s[s.index >= s.index[-1] - pd.DateOffset(years=years)].mean()


def cb_card() -> str:
    upper, lower = _fred("DFEDTARU"), _fred("DFEDTARL")
    dfr = _fred("ECBDFR")
    on = data.overnight_rate_series()
    live = live_quotes()
    if upper.empty:
        raise RuntimeError("no Fed data")
    mid = (upper + lower.reindex(upper.index).ffill()) / 2

    def last_move(s: pd.Series) -> str:
        d = s.diff()
        d = d[d != 0].dropna()
        if d.empty:
            return "no change since 2015"
        return f"last move {d.iloc[-1] * 100:+.0f} bp on {d.index[-1]:%d %b %Y}"

    # market-implied change ≈ 2Y govt yield − current policy / overnight rate
    banks = [("Fed", "United States", mid.iloc[-1],
              f"{lower.iloc[-1]:.2f}–{upper.iloc[-1]:.2f}%"),
             ("ECB", "Germany", dfr.iloc[-1] if len(dfr) else np.nan,
              f"DFR {dfr.iloc[-1]:.2f}%" if len(dfr) else "–")]
    for name, country, key in (("BoE", "United Kingdom", "SONIA"),
                               ("BoJ", "Japan", "TONAR")):
        s = on.get(key, (pd.Series(dtype=float), ""))[0]
        banks.append((name, country, s.iloc[-1] if len(s) else np.nan,
                      f"{key} {s.iloc[-1]:.2f}%" if len(s) else "–"))
    kv, implied, lines = [], {}, []
    for name, country, rate, label in banks:
        y2 = quote(live, country, "2Y")[0]
        imp = (y2 - rate) * 100 if pd.notna(y2) and pd.notna(rate) else np.nan
        implied[name] = imp
        moves = (f"≈ {abs(imp) / 25:.1f} {'cut' if imp < 0 else 'hike'}s" if pd.notna(imp)
                 and abs(imp) >= 12.5 else "≈ on hold")
        kv.append((f"{name} · {label}",
                   f"2Y {y2:.2f}% → {signed_cell(imp, 0, color=False)} bp" if pd.notna(imp)
                   else "–"))
        if pd.notna(imp):
            lines.append(f"{name} {moves}")
    p1 = (f"<b>Fed</b> funds target {lower.iloc[-1]:.2f}–{upper.iloc[-1]:.2f}% "
          f"({last_move(upper)}). <b>ECB</b> deposit rate "
          f"{dfr.iloc[-1]:.2f}% ({last_move(dfr)})." if len(dfr) else "")
    p2 = ("Market pricing over the next two years (2Y yield vs policy rate): "
          + "; ".join(lines) + "." if lines else "")
    fed, ecb = implied.get("Fed", np.nan), implied.get("ECB", np.nan)
    div = ""
    if pd.notna(fed) and pd.notna(ecb):
        gap = fed - ecb
        div = (f"Policy divergence: the market expects the Fed to be "
               f"{abs(gap):.0f} bp {'more hawkish' if gap > 0 else 'more dovish'} than the ECB "
               f"relative to today's rates, {'supportive' if gap > 0 else 'a headwind'} for "
               "the dollar vs the euro.")
    vals = [v for v in implied.values() if pd.notna(v)]
    avg = np.mean(vals) if vals else np.nan
    badge = (_badge("EASING PRICED", "bull") if pd.notna(avg) and avg < -25
             else _badge("TIGHTENING PRICED", "bear") if pd.notna(avg) and avg > 25
             else _badge("ON HOLD", "mixed"))
    return _summary_card("Central banks · rate outlook", badge,
                         "Fed funds target · midpoint %", mid, f"{mid.iloc[-1]:.3f}%",
                         _chg_bp(mid, pd.DateOffset(days=1)), kv,
                         [p1, p2, div], invert=False)


@safe("Fixed income market summary")
def fi_market_summary():
    st.subheader("Market summary & analysis")
    cards = []
    for fn in (credit_card, govies_card, cb_card):
        try:
            cards.append(fn())
        except Exception:
            continue
    st.markdown(f'<div class="gmm-sum-grid" style="grid-template-columns:repeat(auto-fit,'
                f'minmax(300px,1fr))">{"".join(cards)}</div>', unsafe_allow_html=True)
    st.caption("Commentary is generated from the data. Credit: ICE BofA option-adjusted spreads "
               "(FRED, ~1 day lag; percentiles over the 3 years FRED distributes). Govies: CNBC "
               "live yields. Rate outlook: 2Y government yield minus the current policy rate "
               "(Fed target midpoint, ECB deposit rate) or overnight rate (SONIA for the BoE, "
               "TONAR for the BoJ); a rough proxy for the expected path that also includes a "
               "term premium. Descriptive, not investment advice.")


# ==========================================================================
# Page layout: fixed header (tapes + title) + 5 sub-tabs. Only the open sub-tab runs
# (st.tabs with on_change="rerun" + .open), so each desk loads its data on demand.
# ==========================================================================
def overview_tab():
    fi_market_summary()
    safe("FICC macro link & allocation")(ficc_tab.render)()


def sovereign_tab():
    st.subheader("Government bond yields · Yield curves")
    c_tab, c_curve = st.columns(2, gap="medium")
    with c_tab:
        govt_yields()
    with c_curve:
        yield_curves()
    st.subheader("Yield history · Government bond spreads")
    c_yh, c_sp = st.columns(2, gap="medium")
    with c_yh:
        yield_history_chart()
    with c_sp:
        spread_chart()


def money_markets_tab():
    # Overnight + CMS share one two-column row: the left column (overnight table,
    # Euribor / Term SOFR table, CMS table) is taller than the overnight history chart,
    # so the CMS term-structure chart sits right under it and fills the space.
    st.subheader("Overnight risk-free rates · Term rates")
    c_left, c_right = st.columns(2, gap="medium")
    overnight_rates(c_left, c_right)
    with st.spinner("Loading CMS curves…"):
        cms = cms_curves()
    with c_left:
        st.subheader("CMS rates · Term structure")
        cms_table(cms)
    with c_right:
        cms_chart(cms)


def credit_tab():
    st.subheader("CDS indices · Fixed income news")
    c_cds, c_cds_chart, c_fi_news = st.columns(3, gap="medium")
    with c_cds:
        cds_monitor()
    with c_cds_chart:
        cds_chart()
    with c_fi_news:
        fi_news()
    st.subheader("Bond total-return performance")
    bond_performance()


def fx_tab():
    st.subheader("FX cross-rate matrix · FX chart")
    c_fx, c_fx_tv = st.columns(2, gap="medium")
    with c_fx:
        fx_matrix()
    with c_fx_tv:
        fx_tradingview()


SUB_TABS = {
    "Overview & Strategy": overview_tab,
    "Sovereign & Curves": sovereign_tab,
    "Money Markets & Swaps": money_markets_tab,
    "Credit & Total Return": credit_tab,
    "FX Desk": fx_tab,
}

for _tab, _render in zip(st.tabs(list(SUB_TABS), key="fi_tab", on_change="rerun"),
                         SUB_TABS.values()):
    with _tab:
        if _tab.open:
            _render()
