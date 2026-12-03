"""Global Economy: Growth · Inflation · Monetary policy · Labour market · Business cycle,
for the Eurozone, France, the United States, China and Japan."""
import html
import re

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import data
from core.config import CURVE_TENORS, IMF_CODES, MACRO_FLAGS, NEWS_TOPICS
from core import global_macro
from core.macro_store import (BENCH, ECON, EMPTY, NAN, REGIME_TEXT, YEAR, curve_symbols,
                              load_all, yoy)
from core.ui import GREY, PALETTE, RED, TEMPLATE, ZERO_LINE, safe
from views import macro_overview

_tape_slot = st.container()   # inflation + GDP growth ticker tapes, filled once data is loaded
st.title("Global Economy")
st.caption("Eurozone · France · United States · China · Japan. Official statistics via free "
           "APIs (Eurostat, ECB, FRED, OECD, IMF, BoJ, CNBC); latest available print per "
           "economy. Where no free history exists, the latest print comes from Trading "
           "Economics.")

COLOR = {e: PALETTE[i] for i, e in enumerate(ECON)}


def esc(x) -> str:
    return html.escape("" if x is None else str(x))


def flag(e: str) -> str:
    return f"{MACRO_FLAGS[e]} {e}"




def period_label(o: dict) -> str:
    p = o["period"]
    if pd.isna(p):
        return "–"
    return {"Q": f"Q{p.quarter} {p:%y}", "D": f"{p:%d %b %y}", "A": f"{p:%Y}"}.get(
        o["freq"], f"{p:%b %y}")


# --------------------------------------------------------------------------
# HTML table cells
# --------------------------------------------------------------------------
def num(v, nd=1, suffix="") -> str:
    return "–" if v is None or pd.isna(v) else f"{v:,.{nd}f}{suffix}"


def delta(v, nd=1, good: int = 1) -> str:
    """Signed change; good=+1 up is blue, -1 up is red, 0 neutral."""
    if v is None or pd.isna(v):
        return ""
    cls = "flat" if v == 0 or good == 0 else ("pos" if (v > 0) == (good > 0) else "neg")
    return f'<span class="{cls}" style="font-size:0.74rem">{v:+.{nd}f}</span>'


def cell(o: dict, nd=1, suffix="", good: int = 1, show_period=True) -> str:
    if pd.isna(o["value"]):
        return "<span class='flat'>n/a</span>"
    d = o["value"] - o["previous"] if pd.notna(o["previous"]) else NAN
    per = (f"<br><span class='muted' style='font-size:0.7rem'>{period_label(o)}</span>"
           if show_period else "")
    return f"<b>{num(o['value'], nd, suffix)}</b> {delta(d, nd, good)}{per}"


def table(head: list[str], rows: list[list[str]], min_width: int = 900):
    th = "".join(f"<th class='{'l' if i == 0 else ''}' style='white-space:normal;"
                 f"vertical-align:bottom'>{h}</th>" for i, h in enumerate(head))
    body = "".join("<tr>" + "".join(
        f"<td class='{'l name' if i == 0 else ''}'>{c}</td>" for i, c in enumerate(r))
        + "</tr>" for r in rows)
    st.markdown(f'<div class="gmm-table-wrap"><table class="gmm-table" '
                f'style="min-width:{min_width}px"><thead><tr>{th}</tr></thead>'
                f"<tbody>{body}</tbody></table></div>", unsafe_allow_html=True)


def src_cell(*os: dict) -> str:
    srcs = []
    for o in os:
        if o["src"] not in srcs and o["src"] != "n/a":
            srcs.append(o["src"])
    return f"<span class='muted' style='font-size:0.72rem'>{esc(' · '.join(srcs) or 'n/a')}</span>"


def fig_style(fig: go.Figure, title: str, height: int = 380, y_title: str = "",
              legend: bool = True) -> go.Figure:
    # one look for every chart on the page: same fonts, title on top, legend underneath
    fig.update_layout(template=TEMPLATE, height=height, margin=dict(l=10, r=10, t=45, b=10),
                      font=dict(size=12),
                      title=dict(text=title, x=0, y=0.98, yanchor="top", font=dict(size=14)),
                      showlegend=legend,
                      legend=dict(orientation="h", y=-0.12, x=0, xanchor="left", yanchor="top",
                                  font=dict(size=11)), yaxis_title=y_title)
    fig.update_xaxes(showgrid=False, tickfont=dict(size=11))
    fig.update_yaxes(tickfont=dict(size=11))
    return fig


def lines(series: dict[str, pd.Series], title: str, y_title: str, years: int = 10,
          height: int = 380, step: bool = False, hline: float | None = None) -> go.Figure:
    fig = go.Figure()
    for name, s in series.items():
        s = s.dropna()
        if s.empty:
            continue
        s = s[s.index >= s.index[-1] - pd.DateOffset(years=years)]
        e = name.split(" ·")[0]
        fig.add_trace(go.Scatter(x=s.index, y=s.values, mode="lines", name=name,
                                 line=dict(width=2, color=COLOR.get(e),
                                           shape="hv" if step else "linear")))
    if hline is not None:
        fig.add_hline(y=hline, line=dict(color=GREY, width=1, dash="dot"))
    fig.update_layout(hovermode="x unified")
    return fig_style(fig, title, height, y_title)


def donut(labels: list[str], values: list[float], title: str, colors=None,
          center: str = "", height: int = 380) -> go.Figure:
    fig = go.Figure(go.Pie(labels=labels, values=values, hole=0.55, sort=False,
                           marker=dict(colors=colors or PALETTE,
                                       line=dict(color="#0b0d10", width=2)),
                           textinfo="percent", textposition="outside",
                           hovertemplate="%{label}: %{value:,.1f} (%{percent})<extra></extra>"))
    if center:
        fig.add_annotation(text=center, x=0.5, y=0.5, showarrow=False,
                           font=dict(size=13, color="#e5e7eb"))
    fig = fig_style(fig, title, height)
    fig.update_layout(legend=dict(orientation="v", x=1.02, y=0.5, xanchor="left",
                                  yanchor="middle"), margin=dict(l=10, r=10, t=45, b=20))
    return fig


def section(title: str, sub: str):
    st.markdown("<div style='margin-top:1.6rem'></div>", unsafe_allow_html=True)
    st.subheader(title)
    st.caption(sub)


# ==========================================================================
# Data: shared store (core/macro_store.py) – also read by Equity › Sectors
# ==========================================================================
with st.spinner("Loading global economic data…"):
    _BUNDLE = load_all()
    _GM = global_macro.snapshot()   # shared store: regimes, scores, CB stance, allocation
G, INF, MON, LAB, CYC = (_BUNDLE[k] for k in ("g", "i", "m", "l", "c"))
M = _GM["M"]


# ==========================================================================
# Ticker tapes (top of page): inflation rates, real GDP growth YoY
# ==========================================================================
def _tape_item(label: str, o: dict, good: int, extra: str = "") -> str:
    if pd.isna(o["value"]):
        return ""
    d = o["value"] - o["previous"] if pd.notna(o["previous"]) else NAN
    if pd.isna(d) or abs(d) < 1e-9:
        cls, arrow = "flat", "■"
    else:
        cls = "pos" if (d > 0) == (good > 0) else "neg"
        arrow = "▲" if d > 0 else "▼"
    chg = f"{arrow} {d:+.1f}pp" if pd.notna(d) else ""
    return (f'<span class="gmm-tape-item"><b>{esc(label)}</b> {o["value"]:.1f}% '
            f'<span class="{cls}">{chg}</span>{extra}'
            f'<span class="x"> · {period_label(o)}</span></span>')


def _tape(label: str, items: list[str], seconds: int) -> str:
    track = "".join(i for i in items if i) * 2          # 5 economies: repeat to fill the width
    return (f'<div class="gmm-tape"><div class="gmm-tape-label">{esc(label)}</div>'
            f'<div class="gmm-tape-view"><div class="gmm-tape-track" '
            f'style="animation-duration:{seconds}s">{track}{track}</div></div></div>')


@safe("Ticker tapes")
def macro_tapes():
    infl = []
    for e in ECON:
        core = M[e]["core"]["value"]
        extra = (f'<span class="x"> · core {core:.1f}%</span>' if pd.notna(core) else "")
        infl.append(_tape_item(f"{e} CPI", M[e]["cpi"], -1, extra))
    growth = [_tape_item(f"{e} GDP YoY", M[e]["gdp_yoy"], 1) for e in ECON]
    if any(infl):
        st.markdown(_tape("Inflation rates", infl, 60), unsafe_allow_html=True)
    if any(growth):
        st.markdown(_tape("Real GDP growth YoY", growth, 50), unsafe_allow_html=True)


with _tape_slot:
    macro_tapes()


# ==========================================================================
# 0. AT A GLANCE: heatmap of the latest prints
# ==========================================================================
GLANCE = [("Real GDP YoY", "gdp_yoy", 1, "%"), ("CPI YoY", "cpi", -1, "%"),
          ("Core CPI", "core", -1, "%"), ("Policy rate", "policy", 0, "%"),
          ("10Y yield", "y10Y", 0, "%"), ("Unemployment", "une", -1, "%"),
          ("Mfg PMI", "pmi_m", 1, ""), ("Industrial prod.", "ip", 1, "%"),
          ("Retail sales", "retail", 1, "%"), ("Consumer conf.", "cons", 1, "")]


@safe("At a glance")
def at_a_glance():
    head = "<th class='l'>Economy</th>" + "".join(
        f"<th style='white-space:normal'>{esc(n)}</th>" for n, *_ in GLANCE)
    rows = []
    for e in ECON:
        tds = []
        for _, key, good, unit in GLANCE:
            o = M[e][key]
            if pd.isna(o["value"]):
                tds.append("<td style='background:#161a20'><span class='flat'>n/a</span></td>")
                continue
            d = o["value"] - o["previous"] if pd.notna(o["previous"]) else NAN
            if good == 0 or pd.isna(d) or abs(d) < 1e-9:
                bg = "#161a20"
            else:
                bg = "rgba(56,189,248,0.15)" if (d > 0) == (good > 0) else "rgba(239,68,68,0.15)"
            arrow = "" if pd.isna(d) or abs(d) < 1e-9 else ("▲" if d > 0 else "▼")
            nd = 2 if key in ("policy", "y10Y") else 1
            tds.append(f"<td style='background:{bg}'><b>{num(o['value'], nd, unit)}</b> "
                       f"<span style='font-size:0.7rem;color:#8b929c'>{arrow}</span><br>"
                       f"<span class='muted' style='font-size:0.68rem'>{period_label(o)}"
                       f"</span></td>")
        rows.append(f"<tr><td class='l name'>{esc(flag(e))}</td>{''.join(tds)}</tr>")
    st.markdown(f'<div class="gmm-table-wrap"><table class="gmm-table" style="min-width:1000px">'
                f"<thead><tr>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table></div>",
                unsafe_allow_html=True)
    st.caption("Latest print per economy. Blue = improving vs the previous print "
               "(growth / activity up, inflation / unemployment down), red = deteriorating, "
               "grey = neutral or unchanged. ▲▼ = direction of the last change.")


# ==========================================================================
# 00. SUMMARY & ANALYSIS: strength score, growth / inflation regime, asset views
# ==========================================================================
def assess(e: str) -> dict:
    """Regime & views for one economy (computed once in the shared core.global_macro store)."""
    return _GM["assess"][e]


def _word(score: float, up: str, down: str, flat: str) -> str:
    return up if score > 0.15 else down if score < -0.15 else flat
INSTR = {"Eurozone": {"Equities": "Euro Stoxx 50", "Govt bonds": "Bunds", "Credit": "EUR IG"},
         "France": {"Equities": "CAC 40", "Govt bonds": "OATs", "Credit": "EUR IG"},
         "United States": {"Equities": "S&P 500", "Govt bonds": "Treasuries",
                           "Credit": "US IG / HY"},
         "China": {"Equities": "CSI 300 / Hang Seng", "Govt bonds": "CGBs",
                   "Credit": "CNY credit"},
         "Japan": {"Equities": "Nikkei 225 / TOPIX", "Govt bonds": "JGBs",
                   "Credit": "JPY credit"}}
INSTR_COMMON = {"Commodities / gold": "Gold, Brent", "Cash": "T-bills / money market"}
VIEW = {1: ("OVERWEIGHT", "pos", "▲"), 0: ("NEUTRAL", "flat", "■"), -1: ("UNDERWEIGHT", "neg", "▼")}




def _momentum_pill(label: str, score: float, up_good: bool) -> str:
    if score > 0.15:
        txt, arrow = "Accelerating", "▲"
    elif score < -0.15:
        txt, arrow = "Decelerating", "▼"
    else:
        txt, arrow = "Stable", "■"
    good = (score > 0.15) == up_good if abs(score) > 0.15 else None
    col = "#38bdf8" if good else "#ef4444" if good is False else "#8b929c"
    bg = "rgba(56,189,248,0.15)" if good else "rgba(239,68,68,0.15)" if good is False else "#1c2128"
    return (f"<div style='flex:1;background:{bg};border-radius:6px;padding:4px 6px;"
            f"text-align:center'><div class='k' style='font-size:0.62rem;color:#8b929c;"
            f"font-weight:700;letter-spacing:.05em'>{label}</div>"
            f"<div style='color:{col};font-weight:700;font-size:0.8rem'>{arrow} {txt}</div></div>")


def summary_card(e: str) -> str:
    a, m = assess(e), M[e]
    s = a["strength"]
    lbl = ("Strong" if s >= 65 else "Solid" if s >= 55 else "Moderate" if s >= 45
           else "Weak" if s >= 35 else "Fragile")
    bar_col = "#38bdf8" if s >= 55 else "#f5a524" if s >= 45 else "#ef4444"
    meter = (f"<div style='display:flex;justify-content:space-between;font-size:0.72rem;"
             f"color:#8b929c'><span>Economic strength</span><b style='color:{bar_col}'>"
             f"{s:.0f}/100 · {lbl}</b></div><div style='background:#262c35;border-radius:4px;"
             f"height:7px'><div style='width:{s:.0f}%;background:{bar_col};height:7px;"
             f"border-radius:4px'></div></div>")
    pills = ("<div style='display:flex;gap:6px'>"
             + _momentum_pill("GROWTH", a["g_score"], True)
             + _momentum_pill("INFLATION", a["i_score"], False) + "</div>")

    def v(o, nd=1, suf="%"):
        return num(o["value"], nd, suf) if pd.notna(o["value"]) else "n/a"

    kv = [("Real GDP YoY", v(m["gdp_yoy"])),
          ("CPI / core", f"{v(m['cpi'])} / {v(m['core'])}"),
          ("Policy rate (real)", f"{v(m['policy'], 2)} ({num(a['real'], 1, '%')})"
           if pd.notna(a["real"]) else v(m["policy"], 2)),
          ("Unemployment", v(m["une"])),
          ("Mfg / services PMI", f"{v(m['pmi_m'], 1, '')} / {v(m['pmi_s'], 1, '')}")]
    rows = "".join(f"<span>{esc(k)}</span><b>{x}</b>" for k, x in kv)
    pos = [k for k, x in a["g"].items() if x > 0]
    neg = [k for k, x in a["g"].items() if x < 0]
    infl = m["cpi"]["value"]
    p1 = (f"<b>{esc(e)}</b>: {lbl.lower()} economy ({s:.0f}/100). "
          + (f"Improving: {', '.join(pos)}. " if pos else "")
          + (f"Deteriorating: {', '.join(neg)}. " if neg else "")
          + (f"Inflation at {infl:.1f}% is {'above' if infl > 2.2 else 'below' if infl < 1.8 else 'at'}"
             f" the 2% target and {'rising' if a['i_score'] > 0.15 else 'falling' if a['i_score'] < -0.15 else 'stable'}."
             if pd.notna(infl) else ""))
    intro = (f"growth is {_word(a['g_score'], 'accelerating', 'slowing', 'holding up')} "
             f"while inflation is {_word(a['i_score'], 'accelerating', 'cooling', 'stable')}"
             f": ")
    p2 = (f"<b>Scenario · {a['regime']}</b>: {intro}{REGIME_TEXT[a['regime']]}"
          + (" Also, " + "; ".join(a["notes"]) + "." if a["notes"] else ""))
    instr = {**INSTR_COMMON, **INSTR[e]}
    alloc = "".join(
        f"<tr><td style='padding:2px 0;color:#b4bac2'>{esc(k)}<br><span style='color:#6b727c;"
        f"font-size:0.66rem'>{esc(instr[k])}</span></td><td style='text-align:right;"
        f"padding:2px 0'><span class='{VIEW[x][1]}' style='font-weight:700;font-size:0.7rem'>"
        f"{VIEW[x][2]} {VIEW[x][0]}</span></td></tr>"
        for k, x in a["views"].items())
    best = [k for k, x in a["views"].items() if x > 0]
    return (f'<div class="gmm-sum {"up" if s >= 55 else "down" if s < 45 else ""}">'
            f'<div class="region">{esc(flag(e))}<span class="sig {a["kind"]}">'
            f'{esc(a["regime"].upper())}</span></div>{meter}{pills}'
            f'<div class="kv">{rows}</div>'
            f'<div class="comment"><p>{p1}</p><p>{p2}</p></div>'
            f"<div style='border-top:1px solid #262c35;padding-top:6px'>"
            f"<div style='font-size:0.66rem;font-weight:700;color:#3b82f6;letter-spacing:.06em'>"
            f"ASSET ALLOCATION · PREFER {esc(' & '.join(best).upper() or 'CASH')}</div>"
            f"<table style='width:100%;font-size:0.74rem;border-collapse:collapse'>{alloc}"
            f"</table></div></div>")


@safe("Summary & analysis")
def economy_summary():
    cards = "".join(summary_card(e) for e in ECON)
    st.markdown(f'<div class="gmm-sum-grid" style="grid-template-columns:repeat(auto-fit,'
                f'minmax(255px,1fr))">{cards}</div>', unsafe_allow_html=True)
    with st.expander("Methodology"):
        st.markdown(
            "- **Economic strength (0–100)**: 50 + contributions from real GDP growth vs the "
            "IMF trend forecast, manufacturing & services PMIs vs 50, the 12-month change in "
            "unemployment, and industrial production & retail sales growth.\n"
            "- **Growth momentum**: share of improving vs deteriorating indicators over ~3 "
            "months (GDP growth, PMIs, industrial production, retail sales, consumer "
            "confidence, unemployment).\n"
            "- **Inflation momentum**: 3-month change in headline and core inflation.\n"
            "- **Scenario** (investment clock): growth ▲ inflation ▼ = Goldilocks; growth ▲ "
            "inflation ▲ = Reflation; growth ▼ inflation ▲ = Stagflation; growth ▼ "
            "inflation ▼ = Disinflationary slowdown.\n"
            "- **Asset allocation**: base views per scenario, adjusted for the real policy "
            "rate (policy − core inflation), the rate path priced by the 2Y yield, sovereign "
            "spreads (France), deflation (China) and BoJ normalisation (Japan).\n\n"
            "Rules-based and generated from the latest data; an illustration of a macro "
            "framework, **not investment advice**.")




# ==========================================================================
# 1. GROWTH
# ==========================================================================
@safe("Growth table")
def growth_table():
    head = ["Economy", f"Nominal GDP<br>(USD tn, {YEAR}e)", "GDP growth<br>QoQ %",
            "QoQ SAAR %", "Real GDP growth<br>YoY %", "Real GDP YoY<br>1Y ago",
            f"IMF real growth<br>{YEAR}e", f"IMF real growth<br>{YEAR + 1}f", "Source"]
    rows = []
    for e in ECON:
        m = M[e]
        q = m["gdp_qoq"]["value"]
        s = m["gdp_yoy"]["s"]
        ago = s[s.index <= s.index[-1] - pd.DateOffset(years=1)] if len(s) else EMPTY
        rows.append([esc(flag(e)), cell(m["gdp_usd"], 2, good=1, show_period=False),
                     cell(m["gdp_qoq"], 1), num(((1 + q / 100) ** 4 - 1) * 100, 1)
                     if pd.notna(q) else "–", cell(m["gdp_yoy"], 1),
                     num(ago.iloc[-1] if len(ago) else NAN, 1), num(m["imf_now"], 1),
                     num(m["imf_next"], 1), src_cell(m["gdp_yoy"], m["gdp_usd"])])
    table(head, rows)
    st.caption("GDP growth = quarter-on-quarter change in real GDP (seasonally adjusted); "
               "SAAR = annualised (US headline convention). Real GDP growth = year-on-year. "
               "Nominal GDP and growth forecasts: IMF World Economic Outlook. Small figures "
               "next to each value = change vs the previous print.")


@safe("World GDP share")
def gdp_share_pie():
    ngdpd = G[1]
    if ngdpd.empty or YEAR not in ngdpd.index:
        st.info("IMF data unavailable.")
        return
    r = ngdpd.loc[YEAR]
    world = r.get("WEOWORLD", NAN)
    vals = {"United States": r["USA"], "China": r["CHN"], "Japan": r["JPN"],
            "France": r["FRA"], "Rest of Eurozone": r["EURO"] - r["FRA"]}
    vals["Rest of world"] = world - sum(vals.values()) + 0 if pd.notna(world) else NAN
    vals = {k: v / 1000 for k, v in vals.items() if pd.notna(v)}
    colors = [COLOR["United States"], COLOR["China"], COLOR["Japan"], COLOR["France"],
              COLOR["Eurozone"], "#3a414b"]
    st.plotly_chart(donut(list(vals), list(vals.values()),
                          f"<b>Share of world GDP</b> · {YEAR}e, USD", colors,
                          f"World<br><b>{world / 1000:,.0f} tn</b>"),
                    use_container_width=True)
    st.caption("Nominal GDP at market exchange rates (IMF WEO). The five economies weigh "
               f"{(1 - vals.get('Rest of world', 0) / (world / 1000)) * 100:.0f}% of world GDP.")


@safe("IMF growth forecasts")
def imf_growth_bars():
    rg = G[2]
    if rg.empty:
        st.info("IMF data unavailable.")
        return
    years = [YEAR - 1, YEAR, YEAR + 1]
    fig = go.Figure()
    for i, y in enumerate(years):
        vals = [rg.loc[y, IMF_CODES[e]] if y in rg.index else NAN for e in ECON]
        fig.add_trace(go.Bar(x=ECON, y=vals, name=str(y) + (
            "" if y < YEAR else "e" if y == YEAR else "f"),
            marker_color=["#5d646e", "#3b82f6", "#93c5fd"][i],
            text=[num(v, 1) for v in vals], textposition="outside",
            hovertemplate="%{x}: %{y:.1f}%<extra>" + str(y) + "</extra>"))
    w = rg.loc[YEAR, "WEOWORLD"] if YEAR in rg.index else NAN
    if pd.notna(w):
        fig.add_hline(y=w, line=dict(color=GREY, dash="dot"),
                      annotation_text=f"World {YEAR}e {w:.1f}%", annotation_position="top right",
                      annotation_font=dict(size=11, color=GREY))
    fig.update_layout(barmode="group", bargap=0.25)
    st.plotly_chart(fig_style(fig, "<b>Real GDP growth</b> · IMF actual & forecasts, %",
                              y_title="%"), use_container_width=True)


@safe("GDP growth history")
def gdp_history(ctl):
    measure = ctl.segmented_control("GDP measure", ["YoY", "QoQ"], default="YoY",
                                    key="gdp_hist_m", label_visibility="collapsed") or "YoY"
    gdp = G[0]
    ser = {flag(e): gdp[e][measure][0] for e in ECON}
    fig = lines({k.split(" ", 1)[1]: v for k, v in ser.items()},
                f"<b>Real GDP growth</b> · % {measure}, 10Y", "%", hline=0)
    if measure == "QoQ":
        fig.data = ()
        for e in ECON:
            s = gdp[e]["QoQ"][0].dropna()
            s = s[s.index >= s.index[-1] - pd.DateOffset(years=4)] if len(s) else s
            fig.add_trace(go.Bar(x=s.index, y=s.values, name=e, marker_color=COLOR[e]))
        fig.update_layout(barmode="group", title_text="<b>Real GDP growth</b> · % QoQ, 4Y")
    st.plotly_chart(fig, use_container_width=True)


GROWTH_COLS = [1, 1.1, 1.3]


def growth_section():
    section("1 · Growth", "GDP level, quarterly growth and real GDP growth.")
    growth_table()
    _, _, gk3 = st.columns(GROWTH_COLS, gap="medium")      # controls row: keeps charts aligned
    g1, g2, g3 = st.columns(GROWTH_COLS, gap="medium")
    with g1:
        gdp_share_pie()
    with g2:
        imf_growth_bars()
    with g3:
        gdp_history(gk3)


# ==========================================================================
# 2. INFLATION
# ==========================================================================
CORE_DEF = {"Eurozone": "HICP ex energy, food, alcohol & tobacco",
            "France": "HICP ex energy, food, alcohol & tobacco",
            "United States": "CPI ex food & energy", "China": "CPI ex food & energy",
            "Japan": "CPI ex food & energy"}


@safe("Inflation table")
def inflation_table():
    head = ["Economy", "Inflation rate<br>YoY %", "Core inflation<br>YoY %",
            "Headline − core<br>(pp)", "Gap to 2% target<br>(pp)",
            "5Y5Y inflation<br>expectation %", "5Y5Y measure", "Core definition", "Source"]
    rows = []
    for e in ECON:
        m = M[e]
        h, c, f = m["cpi"], m["core"], m["5y5y"]
        rows.append([esc(flag(e)), cell(h, 1, good=-1), cell(c, 1, good=-1),
                     num(h["value"] - c["value"], 1) if pd.notna(c["value"]) else "–",
                     delta(h["value"] - 2, 1, -1) or "–", cell(f, 2, good=0),
                     f"<span class='muted' style='font-size:0.72rem'>{esc(f['src'])}</span>",
                     f"<span class='muted' style='font-size:0.72rem'>{esc(CORE_DEF[e])}</span>",
                     src_cell(h, c)])
    table(head, rows, 1100)
    st.caption("5Y5Y inflation swaps (EUR, USD, JPY) are proprietary with no free feed. "
               "Proxies: US = 5-year, 5-year-forward breakeven inflation from Treasury/TIPS "
               "(FRED T5YIFR, market-based, daily); Eurozone & France = ECB Survey of "
               "Professional Forecasters longer-term (5Y ahead) HICP expectation (quarterly). "
               "No free proxy for Japan and China (no liquid inflation-linked market).")


@safe("Inflation chart")
def inflation_history():
    cpi = INF[0]
    c1, c2 = st.columns([1, 1.6])
    measure = c1.segmented_control("Measure", ["Headline", "Core"], default="Headline",
                                   key="inf_m", label_visibility="collapsed") or "Headline"
    econs = c2.multiselect("Economies", ECON, default=ECON, key="inf_e",
                           label_visibility="collapsed")
    ser = {e: cpi[e].get(measure, (EMPTY, ""))[0] for e in econs}
    fig = lines(ser, f"<b>{measure} inflation</b> · % YoY, 10Y", "% YoY", hline=2)
    fig.add_hline(y=0, line=dict(color=ZERO_LINE, width=1))
    st.plotly_chart(fig, use_container_width=True)


@safe("Headline vs core")
def inflation_bars():
    fig = go.Figure()
    for name, key, col in (("Headline", "cpi", "#3b82f6"), ("Core", "core", "#f5a524")):
        vals = [M[e][key]["value"] for e in ECON]
        fig.add_trace(go.Bar(x=ECON, y=vals, name=name, marker_color=col,
                             text=[num(v, 1) for v in vals], textposition="outside"))
    fig.add_hline(y=2, line=dict(color=RED, dash="dot", width=1),
                  annotation_text="2% target", annotation_position="top right",
                  annotation_font=dict(size=11, color=RED))
    fig.update_layout(barmode="group", bargap=0.3)
    st.plotly_chart(fig_style(fig, "<b>Headline vs core</b> · latest, % YoY", 420, "%"),
                    use_container_width=True)


HICP_LABELS = {"SERV": "Services", "IGD_NNRG": "Non-energy industrial goods",
               "FOOD": "Food, alcohol & tobacco", "NRG": "Energy"}


@safe("HICP basket")
def hicp_pie():
    weights = INF[4]
    if not weights:
        st.info("Eurostat basket weights unavailable.")
        return
    e = st.segmented_control("Basket", list(weights), default=list(weights)[0], key="hicp_geo",
                             label_visibility="collapsed") or list(weights)[0]
    yr, w = weights[e]
    keys = [k for k in HICP_LABELS if k in w]
    st.plotly_chart(donut([HICP_LABELS[k] for k in keys], [w[k] / 10 for k in keys],
                          f"<b>{e} HICP basket</b> · weights {yr}, %",
                          ["#3b82f6", "#a855f7", "#f5a524", "#ef4444"], "Consumer<br>basket"),
                    use_container_width=True)
    st.caption("Main HICP components and their weight in the consumer basket (Eurostat, "
               "‰ converted to %). Services drive core inflation.")


@safe("5Y5Y chart")
def five_y_five_y():
    _, _, us, spf, _ = INF
    fig = go.Figure()
    if len(us):
        u = us[us.index >= us.index[-1] - pd.DateOffset(years=5)]
        fig.add_trace(go.Scatter(x=u.index, y=u.values, name="US 5Y5Y breakeven",
                                 line=dict(color=COLOR["United States"], width=1.8)))
    if len(spf):
        s = spf[spf.index >= spf.index[-1] - pd.DateOffset(years=5)]
        fig.add_trace(go.Scatter(x=s.index, y=s.values, name="Eurozone SPF 5Y ahead",
                                 line=dict(color=COLOR["Eurozone"], width=2, shape="hv"),
                                 mode="lines+markers", marker=dict(size=5)))
    fig.add_hline(y=2, line=dict(color=GREY, dash="dot"))
    fig.update_layout(hovermode="x unified")
    st.plotly_chart(fig_style(fig, "<b>Long-term inflation expectations</b> · 5Y5Y, %",
                              y_title="%"), use_container_width=True)


def inflation_section():
    section("2 · Inflation", "Headline and core inflation, long-term inflation expectations.")
    inflation_table()
    i1, i2 = st.columns([1.5, 1], gap="medium")
    with i1:
        inflation_history()
    with i2:
        inflation_bars()
    i3, i4 = st.columns([1, 1.5], gap="medium")
    with i3:
        hicp_pie()
    with i4:
        five_y_five_y()


# ==========================================================================
# 3. MONETARY POLICY
# ==========================================================================
CB = {"Eurozone": "ECB", "France": "ECB (euro area)", "United States": "Federal Reserve",
      "China": "PBoC", "Japan": "Bank of Japan"}
OIS = {"Eurozone": "€STR", "France": "€STR", "United States": "SOFR", "Japan": "TONAR",
       "China": "–"}


def last_change(s: pd.Series) -> str:
    d = s.diff()
    d = d[d.abs() > 1e-9].dropna()
    if d.empty:
        return "–"
    return f"{d.iloc[-1] * 100:+.0f} bp · {d.index[-1]:%d %b %y}"


def stance(o: dict) -> tuple[str, float]:
    s = o["s"]
    if s.empty:
        return "n/a", NAN
    ago = s[s.index <= s.index[-1] - pd.DateOffset(years=1)]
    if ago.empty:
        return "n/a", NAN
    ch = (s.iloc[-1] / ago.iloc[-1] - 1) * 100
    return ("QT (shrinking)" if ch < -2 else "QE (expanding)" if ch > 2 else "Neutral"), ch


@safe("Monetary policy table")
def monetary_table():
    fed_u, fed_l, dfr = MON[0], MON[1], MON[2]
    head = ["Economy", "Central bank", "Policy rate %", "Last move", "OIS benchmark<br>(overnight)",
            "2Y govt %", "10Y govt %", "2s10s (bp)", "2Y − policy<br>(bp, ≈ priced path)",
            "Balance sheet<br>(local tn)", "B/S YoY %", "QE / QT"]
    rows = []
    for e in ECON:
        m = M[e]
        p = m["policy"]
        if e == "United States":
            pol = f"<b>{fed_l.iloc[-1]:.2f}–{fed_u.iloc[-1]:.2f}</b>" if len(fed_u) else "n/a"
            move = last_change(fed_u)
        elif e in ("Eurozone", "France"):
            pol = f"<b>{num(p['value'], 2)}</b><br><span class='muted' style='font-size:.7rem'>DFR</span>"
            move = last_change(dfr)
        else:
            pol = cell(p, 2, good=0, show_period=False)
            move = (f"{(p['value'] - p['previous']) * 100:+.0f} bp · {p['period']:%d %b %y}"
                    if pd.notna(p["previous"]) and pd.notna(p["period"]) else "–")
            if pd.notna(p["previous"]) and abs(p["value"] - p["previous"]) < 1e-9:
                move = f"hold · {p['period']:%d %b %y}"
        o = m["overnight"]
        ois = (f"{num(o['value'], 2)} <span class='muted' style='font-size:.7rem'>"
               f"{OIS[e]}</span>" if pd.notna(o["value"]) else "<span class='flat'>n/a</span>")
        y2, y10 = m["y2Y"]["value"], m["y10Y"]["value"]
        slope = (y10 - y2) * 100 if pd.notna(y2) and pd.notna(y10) else NAN
        implied = (y2 - p["value"]) * 100 if pd.notna(y2) and pd.notna(p["value"]) else NAN
        lbl, ch = stance(m["bs"])
        kind = "neg" if lbl.startswith("QT") else "pos" if lbl.startswith("QE") else "flat"
        rows.append([esc(flag(e)), esc(CB[e]), pol, f"<span class='muted'>{move}</span>", ois,
                     num(y2, 2), num(y10, 2), delta(slope, 0, 0) or "–",
                     delta(implied, 0, 0) or "–", num(m["bs"]["value"], 2),
                     delta(ch, 1, 0) or "–",
                     f"<span class='{kind}'>{esc(lbl)}</span>"])
    table(head, rows, 1150)
    st.caption("Policy rates: Fed funds target range, ECB deposit facility rate (FRED), BoJ "
               "policy rate and PBoC 1-year Loan Prime Rate (Trading Economics). OIS swap "
               "curves have no free feed: the overnight benchmark each OIS references is shown "
               "instead, and 2Y government yield − policy rate gives a rough market-implied "
               "path (+ = hikes priced, includes a term premium). Yields: CNBC, Eurozone = "
               "German Bund. Balance sheets: total assets (Fed weekly, ECB weekly, BoJ "
               "monthly; no free PBoC series). QT/QE = balance-sheet change over one year.")


@safe("Policy rates chart")
def policy_chart():
    fed_u, _, dfr, _, boj, pboc, on, *_ = MON
    tona = on.get("TONAR", (EMPTY, ""))[0]
    fig = lines({"United States · Fed (upper)": fed_u, "Eurozone · ECB DFR": dfr,
                 "Japan · TONAR (≈ BoJ rate)": tona}, "<b>Policy rates</b> · %, 10Y", "%",
                step=True)
    if pd.notna(pboc["value"]):
        fig.add_trace(go.Scatter(x=[pboc["period"]], y=[pboc["value"]], mode="markers+text",
                                 name="China · PBoC 1Y LPR", marker=dict(size=10,
                                                                         color=COLOR["China"]),
                                 text=[f"LPR {pboc['value']:.2f}%"], textposition="top left"))
    fig.add_hline(y=0, line=dict(color=ZERO_LINE, width=1))
    st.plotly_chart(fig, use_container_width=True)


@safe("Yield curves")
def yield_curves():
    quotes = MON[7]
    fig = go.Figure()
    for e in ECON:
        syms = curve_symbols(BENCH[e])
        pts = [(CURVE_TENORS[t], quotes.loc[s, "last"], t) for t, s in syms.items()
               if s in quotes.index and pd.notna(quotes.loc[s, "last"])]
        if not pts:
            continue
        x, y, t = zip(*pts)
        label = e if e != "Eurozone" else "Eurozone (Bund)"
        fig.add_trace(go.Scatter(x=x, y=y, text=t, mode="lines+markers", name=label,
                                 line=dict(color=COLOR[e], width=2.2), marker=dict(size=6),
                                 hovertemplate=f"<b>{label}</b> %{{text}}: %{{y:.3f}}%"
                                               "<extra></extra>"))
    used = sorted({v for tr in fig.data for v in tr.x})
    labels = {v: k for k, v in CURVE_TENORS.items()}
    fig.update_xaxes(type="log", tickvals=used, ticktext=[labels[v] for v in used],
                     title="Maturity")
    fig.update_layout(hovermode="closest")
    st.plotly_chart(fig_style(fig, "<b>Government yield curves</b> · today, %", y_title="%"),
                    use_container_width=True)


@safe("Balance sheets")
def balance_sheets():
    bs = MON[8]
    ser = {}
    for name, e in (("Fed", "United States"), ("ECB", "Eurozone"), ("BoJ", "Japan")):
        s = bs[name].dropna()
        base = s[s.index >= "2020-01-01"]
        if len(base):
            ser[f"{e} · {name}"] = s[s.index >= "2019-01-01"] / base.iloc[0] * 100
    fig = lines(ser, "<b>Central-bank balance sheets</b> · total assets, Jan 2020 = 100",
                "Index", years=8, hline=100)
    st.plotly_chart(fig, use_container_width=True)
    st.caption("QE (asset purchases) expands the balance sheet; QT (run-off) shrinks it.")


@safe("Fed balance sheet mix")
def fed_mix_pie():
    bs, mix = MON[8], MON[9]
    tot = bs["Fed"].dropna()
    if tot.empty or any(s.empty for s in mix.values()):
        st.info("Fed balance-sheet detail unavailable.")
        return
    t = mix["Treasuries"].iloc[-1] / 1e6
    m = mix["Agency MBS"].iloc[-1] / 1e6
    other = tot.iloc[-1] - t - m
    st.plotly_chart(donut(["Treasuries", "Agency MBS", "Other (loans, repo, …)"],
                          [t, m, max(other, 0)],
                          f"<b>Fed balance sheet</b> · {tot.index[-1]:%d %b %Y}",
                          ["#3b82f6", "#f5a524", "#3a414b"],
                          f"Total<br><b>${tot.iloc[-1]:.2f} tn</b>"),
                    use_container_width=True)
    st.caption("Securities held outright (FRED WSHOTSL, WSHOMCB). QT runs off both portfolios.")


def monetary_section():
    section("3 · Monetary policy",
            "Central-bank rates, OIS benchmarks, yield curves and QE / QT.")
    monetary_table()
    m1, m2 = st.columns(2, gap="medium")
    with m1:
        policy_chart()
    with m2:
        yield_curves()
    m3, m4 = st.columns([1.5, 1], gap="medium")
    with m3:
        balance_sheets()
    with m4:
        fed_mix_pie()


# ==========================================================================
# 4. LABOUR MARKET
# ==========================================================================
@safe("Labour table")
def labour_table():
    head = ["Economy", "Unemployment<br>rate %", "Unemployment<br>1Y ago %",
            "Employment<br>change", "Non-farm<br>payrolls (k)", "Average hourly earnings<br>/ wage growth YoY %",
            "Wage measure", "Source"]
    measures = {"United States": "Avg hourly earnings, private (BLS)",
                "Eurozone": "Labour cost index, wages & salaries",
                "France": "Labour cost index, wages & salaries",
                "Japan": "Avg monthly cash earnings (MHLW)", "China": "No monthly wage data"}
    rows = []
    for e in ECON:
        m = M[e]
        u = m["une"]
        s = u["s"]
        ago = s[s.index <= s.index[-1] - pd.DateOffset(years=1)] if len(s) else EMPTY
        emp = m["emp"]
        unit = ("%" if emp["freq"] == "Q" else "k")
        nd = 1 if unit == "%" else 0
        rows.append([esc(flag(e)), cell(u, 1, good=-1), num(ago.iloc[-1] if len(ago) else NAN, 1),
                     cell(emp, nd, unit if unit == "%" else "k", good=0),
                     cell(m["nfp"], 0, "k", good=0) if e == "United States"
                     else "<span class='flat'>US only</span>",
                     cell(m["wages"], 1, good=0),
                     f"<span class='muted' style='font-size:0.72rem'>{esc(measures[e])}</span>",
                     src_cell(u, emp, m["wages"])])
    table(head, rows, 1050)
    st.caption("Employment change: US = non-farm payrolls (k, monthly); Japan = employed "
               "persons (k, monthly); Eurozone & France = employment, % QoQ (national "
               "accounts). Non-farm payrolls is a US-only release. China publishes no monthly "
               "employment or wage series. Unemployment: ILO definitions; China = surveyed "
               "urban rate.")


@safe("Unemployment history")
def unemployment_chart():
    une = LAB[0]
    fig = lines({e: une.get(e, (EMPTY, ""))[0] for e in ECON},
                "<b>Unemployment rate</b> · %, 10Y", "%")
    st.plotly_chart(fig, use_container_width=True)


@safe("Payrolls chart")
def nfp_chart():
    payems = LAB[6]
    nfp = payems.diff().dropna()
    nfp = nfp[nfp.index >= nfp.index[-1] - pd.DateOffset(months=24)]
    if nfp.empty:
        st.info("Payrolls unavailable.")
        return
    fig = go.Figure(go.Bar(x=nfp.index, y=nfp.values, name="Monthly change",
                           marker_color=[COLOR["United States"] if v >= 0 else RED
                                         for v in nfp.values],
                           hovertemplate="%{x|%b %Y}: %{y:+,.0f}k<extra></extra>"))
    avg = nfp.rolling(3).mean()
    fig.add_trace(go.Scatter(x=avg.index, y=avg.values, name="3M average",
                             line=dict(color="#f5a524", width=2)))
    fig.update_layout(hovermode="x unified")
    st.plotly_chart(fig_style(fig, f"<b>US non-farm payrolls</b> · {nfp.iloc[-1]:+,.0f}k in "
                                   f"{nfp.index[-1]:%b %Y}", y_title="k jobs"),
                    use_container_width=True)


@safe("Wage growth chart")
def wages_chart():
    ahe, lci_ez, lci_fr = LAB[7], LAB[4], LAB[5]
    fig = lines({"United States · AHE": yoy(ahe), "Eurozone · LCI wages": lci_ez,
                 "France · LCI wages": lci_fr},
                "<b>Wage growth</b> · % YoY, 8Y", "% YoY", years=8)
    st.plotly_chart(fig, use_container_width=True)


@safe("Payrolls by sector")
def payroll_sectors_pie():
    sectors = LAB[10]
    vals = {k: s.iloc[-1] / 1000 for k, s in sectors.items() if len(s)}
    if not vals:
        st.info("Sector payrolls unavailable.")
        return
    when = max(s.index[-1] for s in sectors.values() if len(s))
    st.plotly_chart(donut(list(vals), list(vals.values()),
                          f"<b>US payrolls by sector</b> · {when:%b %Y}, m jobs",
                          PALETTE + ["#94a3b8", "#3a414b", "#64748b"],
                          f"<b>{sum(vals.values()):,.1f} m</b><br>jobs", height=400),
                    use_container_width=True)


def labour_section():
    section("4 · Labour market", "Unemployment, employment change, payrolls and wages.")
    labour_table()
    l1, l2 = st.columns(2, gap="medium")
    with l1:
        unemployment_chart()
    with l2:
        nfp_chart()
    l3, l4 = st.columns([1.4, 1], gap="medium")
    with l3:
        wages_chart()
    with l4:
        payroll_sectors_pie()


# ==========================================================================
# 5. BUSINESS CYCLE
# ==========================================================================
@safe("Business cycle table")
def cycle_table():
    head = ["Economy", "Manufacturing<br>PMI", "Services<br>PMI", "Industrial production<br>YoY %",
            "Retail sales<br>YoY %", "Consumer<br>confidence", "Business<br>confidence",
            "Survey sources"]
    rows = []
    for e in ECON:
        m = M[e]

        def pmi_cell(o):
            if pd.isna(o["value"]):
                return "<span class='flat'>n/a</span>"
            cls = "pos" if o["value"] >= 50 else "neg"
            return cell(o, 1).replace("<b>", f"<b class='{cls}'>", 1)

        rows.append([esc(flag(e)), pmi_cell(m["pmi_m"]), pmi_cell(m["pmi_s"]),
                     cell(m["ip"], 1), cell(m["retail"], 1), cell(m["cons"], 1),
                     cell(m["bus"], 1),
                     src_cell(m["pmi_m"], m["cons"], m["bus"])])
    table(head, rows, 1050)
    st.caption("PMI above 50 = expansion (blue), below 50 = contraction (red). PMIs: HCOB "
               "(Eurozone, France), ISM (US), NBS official (China), S&P Global (Japan), from "
               "the ForexFactory calendar, with Trading Economics fallbacks for ISM and NBS. "
               "Consumer confidence: EC survey balance (Eurozone, France), U. Michigan index "
               "(US), Cabinet Office index (Japan), NBS index (China). Business confidence: EC "
               "industrial confidence (Eurozone), INSEE business climate (France), NFIB small-"
               "business optimism (US), Tankan large manufacturers (Japan), NBS manufacturing "
               "PMI (China). Scales differ between economies: compare changes, not levels.")


@safe("Business cycle clock")
def cycle_clock():
    basis = st.segmented_control("Basis", ["Manufacturing PMI", "Industrial production"],
                                 default="Manufacturing PMI", key="clock_basis",
                                 label_visibility="collapsed") or "Manufacturing PMI"
    key, centre = ("pmi_m", 50.0) if basis.startswith("Manu") else ("ip", 0.0)
    pts = []
    for e in ECON:
        o = M[e][key]
        if pd.notna(o["value"]) and pd.notna(o["previous"]):
            pts.append((e, o["value"] - centre, o["value"] - o["previous"], o["value"]))
    if not pts:
        st.info("Not enough data for the cycle clock.")
        return
    xr = max(max(abs(p[1]) for p in pts) * 1.4, 1.5)
    yr = max(max(abs(p[2]) for p in pts) * 1.4, 0.6)
    fig = go.Figure()
    quads = [(0, xr, 0, yr, "Expansion", "rgba(56,189,248,0.08)"),
             (0, xr, -yr, 0, "Slowdown", "rgba(245,158,11,0.10)"),
             (-xr, 0, -yr, 0, "Contraction", "rgba(198,40,40,0.08)"),
             (-xr, 0, 0, yr, "Recovery", "rgba(59,130,246,0.08)")]
    for x0, x1, y0, y1, name, col in quads:
        fig.add_shape(type="rect", x0=x0, x1=x1, y0=y0, y1=y1, fillcolor=col, line_width=0,
                      layer="below")
        fig.add_annotation(x=(x0 + x1) / 2, y=y1 * 0.9 if y1 > 0 else y0 * 0.9, text=name,
                           showarrow=False, font=dict(size=12, color="#8b929c"))
    for e, x, y, v in pts:
        fig.add_trace(go.Scatter(x=[x], y=[y], mode="markers+text", name=e,
                                 marker=dict(size=16, color=COLOR[e],
                                             line=dict(color="#0b0d10", width=2)),
                                 text=[f"{e} {v:.1f}"], textposition="top center",
                                 hovertemplate=f"<b>{e}</b><br>{basis}: {v:.1f}<br>"
                                               f"Δ vs previous: {y:+.1f}<extra></extra>"))
    fig.add_vline(x=0, line=dict(color=GREY, width=1))
    fig.add_hline(y=0, line=dict(color=GREY, width=1))
    unit = "level − 50" if key == "pmi_m" else "YoY %"
    fig.update_xaxes(range=[-xr, xr], title=f"{basis} ({unit})", zeroline=False)
    fig.update_yaxes(range=[-yr, yr], title="Change vs previous print", zeroline=False)
    st.plotly_chart(fig_style(fig, f"<b>Business-cycle clock</b> · {basis}", 430,
                              legend=False), use_container_width=True)
    st.caption("Each economy is placed by its level (above / below the 50 expansion "
               "threshold, or positive / negative growth) and its momentum (change vs the "
               "previous print). The cycle turns anticlockwise: Recovery → Expansion → "
               "Slowdown → Contraction.")


@safe("PMI chart")
def pmi_bars():
    fig = go.Figure()
    for name, key, col in (("Manufacturing", "pmi_m", "#3b82f6"),
                           ("Services", "pmi_s", "#f5a524")):
        vals = [M[e][key]["value"] for e in ECON]
        fig.add_trace(go.Bar(y=ECON, x=[v - 50 if pd.notna(v) else NAN
                                                           for v in vals],
                             base=50, orientation="h", name=name, marker_color=col,
                             text=[num(v, 1) for v in vals], textposition="outside",
                             hovertemplate="%{y}: %{text}<extra>" + name + "</extra>"))
    fig.add_vline(x=50, line=dict(color=GREY, width=1.5))
    fig.update_layout(barmode="group", bargap=0.25)
    fig.update_xaxes(title="PMI (50 = no change)")
    fig.update_yaxes(autorange="reversed", showgrid=False)
    st.plotly_chart(fig_style(fig, "<b>PMI surveys</b> · latest, expansion vs contraction", 430),
                    use_container_width=True)


@safe("Activity history")
def activity_history():
    _, ip, retail, *_ = CYC
    us = CYC[5]
    what = st.segmented_control("Activity", ["Industrial production", "Retail sales"],
                                default="Industrial production", key="act_what",
                                label_visibility="collapsed") or "Industrial production"
    pair = ip if what.startswith("Ind") else retail
    us_s = us["ip"] if what.startswith("Ind") else us["retail"]
    fig = lines({"Eurozone": pair[0], "France": pair[1], "United States": us_s},
                f"<b>{what}</b> · % YoY, 6Y", "% YoY", years=6, hline=0)
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Monthly history for the Eurozone, France and the US (Eurostat, FRED). "
               "Japan and China: latest print only (table above). US retail sales are nominal.")


@safe("Confidence chart")
def confidence_chart():
    _, _, _, cons, ind, us, _ = CYC
    kind = st.segmented_control("Confidence", ["Consumers", "Industry"], default="Consumers",
                                key="conf_kind", label_visibility="collapsed") or "Consumers"
    ser = ({"Eurozone": cons[0], "France": cons[1], "United States": us["cons"]}
           if kind == "Consumers" else {"Eurozone": ind[0], "France": ind[1]})
    z = {}
    for k, s in ser.items():
        s = s.dropna()
        s = s[s.index >= s.index[-1] - pd.DateOffset(years=10)] if len(s) else s
        if len(s) > 12:
            z[k] = (s - s.mean()) / s.std()
    fig = lines(z, f"<b>{kind} confidence</b> · standardised (z-score, 10Y)", "z-score",
                years=6, hline=0)
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Each survey is standardised against its own 10-year history so that "
               "different scales are comparable: 0 = long-run average, ±1 = one standard "
               "deviation.")


def cycle_section():
    section("5 · Business cycle",
            "PMIs, industrial production, retail sales, consumer and business confidence.")
    cycle_table()
    b1, b2 = st.columns(2, gap="medium")
    with b1:
        cycle_clock()
    with b2:
        pmi_bars()
    b3, b4 = st.columns(2, gap="medium")
    with b3:
        activity_history()
    with b4:
        confidence_chart()


# ==========================================================================
# 6. News
# ==========================================================================
def time_ago(ts) -> str:
    if pd.isna(ts):
        return ""
    mins = int((pd.Timestamp.now(tz="UTC") - ts).total_seconds() // 60)
    if mins < 60:
        return f"{max(mins, 1)} min ago"
    if mins < 24 * 60:
        return f"{mins // 60} h ago"
    return f"{mins // 1440} d ago"


def md_escape(text: str) -> str:
    return re.sub(r"([\\`*_\[\]<>#|$~])", r"\\\1", str(text))


@safe("Financial news")
def news_feed():
    c1, c2, c3 = st.columns([3, 2, 1])
    with c1:
        topic = st.segmented_control("Topic", list(NEWS_TOPICS), default="Macro data",
                                     key="news_topic") or "Macro data"
    with c2:
        custom = st.text_input("Search Yahoo Finance news", key="news_query",
                               placeholder="e.g. ECB rate decision, yen, Treasury auction")
    with c3:
        n_max = st.selectbox("Headlines", [10, 20, 30, 50], index=1, key="news_n")
    if custom.strip():
        queries, rss, label = (custom.strip(),), (), f"“{custom.strip()}”"
    else:
        (queries, rss), label = NEWS_TOPICS[topic], topic
    news = data.yahoo_news(tuple(queries), tuple(rss), per_query=max(10, n_max // 2))
    if news.empty:
        st.info(f"No headlines found for {label}.")
        return
    with st.container(height=520):
        for item in news.head(n_max).itertuples():
            img, txt = st.columns([1, 9], vertical_alignment="center")
            if isinstance(item.thumbnail, str) and item.thumbnail.startswith("http"):
                img.image(item.thumbnail, width=72)
            txt.markdown(f"**[{md_escape(item.title)}]({item.link})**")
            meta = [p for p in (item.publisher, time_ago(item.published),
                                ", ".join(item.tickers[:5])) if p]
            txt.caption(" · ".join(meta))


# ==========================================================================
# Page layout: fixed header (tapes + title) + 6 sub-tabs. Only the open sub-tab runs
# (st.tabs with on_change="rerun" + .open); data come from the cached shared store.
# ==========================================================================
def overview_tab():
    st.subheader("Summary & analysis")
    economy_summary()
    safe("Global macro synthesis")(macro_overview.render)(_GM)
    st.subheader("At a glance")
    at_a_glance()


def growth_cycle_tab():
    growth_section()
    cycle_section()


def news_tab():
    section("Economic news", "Yahoo Finance headlines.")
    news_feed()


SUB_TABS = {
    "Macro Overview & Allocation": overview_tab,
    "Growth & Business Cycle": growth_cycle_tab,
    "Inflation & Prices": inflation_section,
    "Monetary Policy": monetary_section,
    "Labour Market": labour_section,
    "Macro News Feed": news_tab,
}

for _tab, _render in zip(st.tabs(list(SUB_TABS), key="ge_tab", on_change="rerun"),
                         SUB_TABS.values()):
    with _tab:
        if _tab.open:
            _render()
