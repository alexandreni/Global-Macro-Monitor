"""Equity › Screener: financial statements, key ratios and generated fundamental analysis
for one company (UI only; analytics in core/fundamentals.py, data in core/data.py)."""
from __future__ import annotations

import html

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import data
from core import fundamentals as F
from core.ui import TEMPLATE
from views.sectors_tab import CSS as SX_CSS

POS, NEG, AMBER, VIOLET, MUTED = "#38BDF8", "#F87171", "#F5A524", "#A78BFA", "#8B929C"

CSS = """
<style>
.fu-grid { display:grid; grid-template-columns:repeat(auto-fit, minmax(300px, 1fr)); gap:10px; }
.fu-card { background:#0A0B0D; border:1px solid #1F242D; border-radius:3px; padding:10px 12px; }
.fu-card .h { font-size:0.62rem; color:#8b929c; text-transform:uppercase; letter-spacing:0.1em;
              font-weight:700; margin-bottom:6px; }
.fu-r { display:grid; grid-template-columns:1fr 64px 58px 58px; gap:6px; font-size:0.76rem;
        padding:3px 0; border-bottom:1px solid #15181e; font-variant-numeric:tabular-nums; }
.fu-r:last-child { border-bottom:0; }
.fu-r .l { color:#b4bac2; } .fu-r .v { text-align:right; font-weight:700; }
.fu-r .s { text-align:right; color:#5d646e; font-size:0.7rem; }
.fu-r.hd { font-size:0.58rem; color:#5d646e; text-transform:uppercase; letter-spacing:0.08em; }
.fu-good { color:#38BDF8; } .fu-poor { color:#F87171; } .fu-neutral { color:#e5e7eb; }
.fu-score { font-size:2.2rem; font-weight:800; font-variant-numeric:tabular-nums; line-height:1; }
.fu-meter { height:8px; background:#1a1e25; border-radius:2px; margin:8px 0 4px; overflow:hidden; }
.fu-meter span { display:block; height:100%; border-radius:2px; }
.fu-list { margin:4px 0 8px 0; padding-left:18px; font-size:0.78rem; color:#d4d7dc; }
.fu-sec { font-size:0.8rem; color:#b4bac2; line-height:1.55; margin-bottom:9px; }
.fu-sec b.t { color:#e5e7eb; display:block; font-size:0.66rem; text-transform:uppercase;
              letter-spacing:0.1em; color:#8b929c; margin-bottom:1px; }
.sx-table tr.em td { color:#e5e7eb; font-weight:700; background:#0e1116; }
</style>
"""


def esc(x) -> str:
    return html.escape("" if x is None else str(x))


# --------------------------------------------------------------------------
# Statements
# --------------------------------------------------------------------------
def _period_label(ts: pd.Timestamp, quarterly: bool) -> str:
    return f"Q{(ts.month - 1) // 3 + 1} {ts.year}" if quarterly else f"FY {ts:%b %Y}"


def _scale(view: pd.DataFrame) -> tuple[float, str]:
    money = view.drop(index=[i for i in view.index if i in F.PER_SHARE | F.NOT_MONEY],
                      errors="ignore")
    big = float(np.nanmax(np.abs(money.values))) if money.size and np.isfinite(money.values).any() else 0
    return (1e9, "bn") if big >= 2e10 else (1e6, "mn")


def statement_table(view: pd.DataFrame, kind: str, quarterly: bool, ccy: str) -> str:
    div, unit = _scale(view)
    cols = list(view.columns)
    lag = 4 if quarterly and len(cols) >= 5 else 1
    yoy_lbl = "YoY" if (not quarterly or lag == 4) else "QoQ"
    emph = F.emphasis(kind)
    head = ('<th class="l">' + esc(f"{ccy} {unit}") + "</th>"
            + "".join(f"<th>{_period_label(c, quarterly)}</th>" for c in cols)
            + f"<th>{yoy_lbl}</th>")
    rows = []
    for lbl, s in view.iterrows():
        def cell(v):
            if v is None or not np.isfinite(v):
                return '<td class="sx-flat">–</td>'
            if lbl in F.PER_SHARE:
                txt = f"{v:,.2f}"
            elif lbl in F.NOT_MONEY:
                txt = f"{v / 1e6:,.0f} mn"
            else:
                txt = f"{v / div:,.1f}" if unit == "bn" else f"{v / div:,.0f}"
            return f'<td{" class=sx-neg" if v < 0 else ""}>{txt}</td>'
        a = s.iloc[-1 - lag] if len(s) > lag else np.nan
        b = s.iloc[-1]
        chg = (b / a - 1) * 100 if np.isfinite(a) and np.isfinite(b) and a > 0 and b >= 0 else np.nan
        chg_html = ('<td class="sx-flat">–</td>' if not np.isfinite(chg) else
                    f'<td class="{"sx-pos" if chg >= 0 else "sx-neg"}">{chg:+.1f}%</td>')
        rows.append(f'<tr class="{"em" if lbl in emph else ""}"><td class="l">'
                    f'{esc(lbl).replace("  ", "&nbsp;&nbsp;&nbsp;")}</td>'
                    + "".join(cell(v) for v in s.values) + chg_html + "</tr>")
    return (f'<div class="sx-wrap" style="overflow:auto"><table class="sx-table">'
            f'<thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>')


def _bars(series: list[tuple[str, pd.Series, str]], title: str, quarterly: bool, div: float,
          unit: str, ccy: str, height: int = 300) -> go.Figure:
    fig = go.Figure()
    for name, s, col in series:
        if s is None or s.dropna().empty:
            continue
        fig.add_trace(go.Bar(
            x=[_period_label(c, quarterly) for c in s.index], y=s.values / div, name=name,
            marker=dict(color=col, line=dict(width=0)),
            hovertemplate=f"{name} %{{x}}: %{{y:,.1f}} {ccy} {unit}<extra></extra>"))
    fig.update_layout(template=TEMPLATE, barmode="group", height=height, bargap=0.25,
                      bargroupgap=0.08, margin=dict(l=10, r=10, t=34, b=10),
                      title=dict(text=title, x=0, font=dict(size=12)),
                      legend=dict(orientation="h", y=-0.15, x=0),
                      yaxis=dict(title=f"{ccy} {unit}", zeroline=True, zerolinecolor="#3a414b"))
    return fig


def _lines(series: list[tuple[str, pd.Series, str]], title: str, quarterly: bool,
           height: int = 260) -> go.Figure:
    fig = go.Figure()
    for name, s, col in series:
        s = s.dropna() if s is not None else s
        if s is None or s.empty:
            continue
        fig.add_trace(go.Scatter(
            x=[_period_label(c, quarterly) for c in s.index], y=s.values, name=name,
            mode="lines+markers", line=dict(color=col, width=2),
            marker=dict(size=8, color=col, line=dict(width=2, color="#0A0B0D")),
            hovertemplate=f"{name} %{{x}}: %{{y:.1f}}%<extra></extra>"))
    fig.update_layout(template=TEMPLATE, height=height, margin=dict(l=10, r=10, t=34, b=10),
                      title=dict(text=title, x=0, font=dict(size=12)), hovermode="x unified",
                      legend=dict(orientation="h", y=-0.2, x=0), yaxis=dict(ticksuffix="%"))
    return fig


def statement_charts(kind: str, view: pd.DataFrame, quarterly: bool, ccy: str, key: str):
    div, unit = _scale(view)
    g = lambda lbl: view.loc[lbl] if lbl in view.index else None  # noqa: E731
    if kind == "income":
        st.plotly_chart(_bars([("Revenue", g("Revenue"), POS),
                               ("Operating income", g("Operating income (EBIT)"), AMBER),
                               ("Net income", g("Net income (group share)"), VIOLET)],
                              "Revenue & profits", quarterly, div, unit, ccy),
                        width="stretch", key=f"{key}_b")
        rev = g("Revenue")
        if rev is not None:
            m = [(n, (g(lbl) / rev * 100) if g(lbl) is not None else None, c)
                 for n, lbl, c in (("Gross margin", "Gross profit", POS),
                                   ("Operating margin", "Operating income (EBIT)", AMBER),
                                   ("Net margin", "Net income (group share)", VIOLET))]
            st.plotly_chart(_lines(m, "Margins", quarterly), width="stretch", key=f"{key}_m")
    elif kind == "balance":
        st.plotly_chart(_bars([("Cash & ST inv.", g("Cash & short-term investments"), POS),
                               ("Total debt", g("Total debt"), NEG),
                               ("Shareholders' equity", g("Shareholders' equity"), VIOLET)],
                              "Capital structure", quarterly, div, unit, ccy),
                        width="stretch", key=f"{key}_b")
        st.plotly_chart(_bars([("Total assets", g("Total assets"), POS),
                               ("Total liabilities", g("Total liabilities"), NEG)],
                              "Assets vs liabilities", quarterly, div, unit, ccy, height=260),
                        width="stretch", key=f"{key}_a")
    else:
        ret = None
        if g("Dividends paid") is not None or g("Share buybacks") is not None:
            ret = (g("Dividends paid") if g("Dividends paid") is not None else 0) \
                + (g("Share buybacks") if g("Share buybacks") is not None else 0)
            ret = ret.fillna(0) if isinstance(ret, pd.Series) else None
        st.plotly_chart(_bars([("Operating cash flow", g("Operating cash flow"), POS),
                               ("Capex", g("Capital expenditure"), NEG),
                               ("Free cash flow", g("Free cash flow"), AMBER),
                               ("Dividends + buybacks", ret, VIOLET)],
                              "Cash generation & use (outflows negative)", quarterly, div,
                              unit, ccy, height=340),
                        width="stretch", key=f"{key}_b")


# --------------------------------------------------------------------------
# Ratios & analysis
# --------------------------------------------------------------------------
def _rcls(r: int) -> str:
    return {1: "fu-good", -1: "fu-poor"}.get(int(r), "fu-neutral")


def ratio_cards(r: pd.DataFrame, financial: bool) -> str:
    skip = F.FINANCIAL_SKIP if financial else set()
    cards = []
    for grp in F.GROUPS:
        sub = r[(r["group"] == grp) & ~r.index.isin(skip)]
        if sub["value"].notna().sum() == 0:
            continue
        rows = ['<div class="fu-r hd"><span>Ratio</span><span style="text-align:right">Latest'
                '</span><span style="text-align:right">Prev FY</span>'
                '<span style="text-align:right">Avg</span></div>']
        for _, x in sub.iterrows():
            rows.append(
                f'<div class="fu-r"><span class="l">{esc(x["label"])}</span>'
                f'<span class="v {_rcls(x["rating"])}">{F.fmt(x["value"], x["unit"])}</span>'
                f'<span class="s">{F.fmt(x["prev"], x["unit"])}</span>'
                f'<span class="s">{F.fmt(x["avg"], x["unit"])}</span></div>')
        cards.append(f'<div class="fu-card"><div class="h">{esc(grp)}</div>{"".join(rows)}</div>')
    return f'<div class="fu-grid">{"".join(cards)}</div>'


def analysis_html(a: dict, f_score, f_tests, z: float) -> tuple[str, str]:
    sc = a["score"]
    col = POS if np.isfinite(sc) and sc >= 55 else NEG if np.isfinite(sc) and sc < 40 else AMBER
    score_txt = "–" if not np.isfinite(sc) else f"{sc:.0f}"
    strengths = "".join(f"<li>{esc(s)}</li>" for s in a["strengths"]) or "<li>None stands out</li>"
    watch = "".join(f"<li>{esc(s)}</li>" for s in a["watch"]) or "<li>No major red flag</li>"
    extra = ""
    if f_score is not None:
        extra += f'<div class="k" style="margin-top:6px">Piotroski F-score</div><b>{f_score}/9</b>'
    if np.isfinite(z):
        extra += (f'<div class="k" style="margin-top:6px">Altman Z-score</div><b>{z:.2f}</b> '
                  f'({"safe" if z >= 2.99 else "grey" if z >= 1.81 else "distress"} zone)')
    left = (f'<div class="sx-card"><div class="k">Fundamental score</div>'
            f'<div class="fu-score" style="color:{col}">{score_txt}<span style="font-size:0.9rem;'
            f'color:#5d646e">/100</span></div>'
            f'<div class="fu-meter"><span style="width:{0 if not np.isfinite(sc) else sc:.0f}%;'
            f'background:{col}"></span></div><b>{esc(a["verdict"])}</b>'
            f'<div class="k" style="margin-top:10px">Strengths</div><ul class="fu-list">{strengths}</ul>'
            f'<div class="k">Watch points</div><ul class="fu-list">{watch}</ul>{extra}</div>')
    secs = "".join(f'<div class="fu-sec"><b class="t">{esc(t)}</b>{txt}</div>'
                   for t, txt in a["sections"])
    right = f'<div class="sx-card">{secs or "Not enough data for an analysis."}</div>'
    return left, right


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------
def render(ticker: str, info: dict, last_price: float):
    st.markdown(SX_CSS + CSS, unsafe_allow_html=True)
    with st.spinner(f"Loading {ticker} financial statements…"):
        fin = data.yf_financials(ticker)
    if all(fin[k].empty for k in ("income", "balance", "cashflow")):
        st.info(f"No financial statements available on Yahoo Finance for {ticker} "
                "(ETF, index or unsupported listing).")
        return
    ccy = info.get("currency") or ""
    rep = info.get("financialCurrency") or ccy
    fx = data.fx_rate(ccy, rep) if ccy and rep else 1.0
    mcap = info.get("marketCap")
    mcap_rep = float(mcap) * fx if mcap and np.isfinite(fx) else np.nan
    div_rate = info.get("dividendRate")
    div_y = (div_rate / last_price * 100 if div_rate and last_price and np.isfinite(last_price)
             else np.nan)
    mkt = {"mcap": mcap_rep, "fwd_pe": info.get("forwardPE") or np.nan, "div_yield": div_y}
    financial = F.is_financial(info, fin)

    # ---- financial statements -------------------------------------------------------
    st.subheader("Financial statements")
    c1, c2 = st.columns([1, 3])
    period = c1.segmented_control("Period", ["Annual", "Quarterly"], default="Annual",
                                  key="fs_period") or "Annual"
    quarterly = period == "Quarterly"
    c2.caption(f"Reported in {rep}{f' (shares quoted in {ccy})' if rep != ccy else ''}. "
               "Source: Yahoo Finance fundamentals (standardised line items; up to 4–5 fiscal "
               "years / 5–6 quarters). Bold rows = key aggregates.")
    tabs = st.tabs(["Income statement", "Balance sheet", "Cash flow statement"])
    for tab, kind in zip(tabs, ("income", "balance", "cashflow")):
        with tab:
            raw = fin[f"{kind}_q" if quarterly else kind]
            if quarterly and raw.empty:
                st.info("No quarterly data for this company (common for European / Asian "
                        "listings that report half-yearly): showing annual figures.")
                raw, q = fin[kind], False
            else:
                q = quarterly
            view = F.statement_view(raw, kind)
            if view.empty:
                st.info("Statement not available.")
                continue
            left, right = st.columns([1.35, 1], gap="medium")
            left.markdown(statement_table(view, kind, q, rep), unsafe_allow_html=True)
            with right:
                statement_charts(kind, view, q, rep, key=f"fs_{kind}_{int(q)}")
            with st.expander("All reported line items (raw Yahoo data)"):
                st.dataframe((raw / 1e6).round(1).rename(columns=lambda c: f"{c:%Y-%m-%d}"),
                             width="stretch", height=320)

    # ---- ratios ---------------------------------------------------------------------
    st.subheader("Key ratios")
    ratios = F.compute_ratios(fin, mkt)
    f_score, f_tests = F.piotroski(fin)
    z = np.nan if financial else F.altman_z(fin, mcap_rep)
    st.markdown(ratio_cards(ratios, financial), unsafe_allow_html=True)
    st.caption(
        f"Valuation multiples on {ratios.attrs['basis']} figures (sum of the last 4 quarters "
        "when available, otherwise last fiscal year) and the current market cap"
        f"{' converted to ' + rep if rep != ccy else ''}; EV = market cap + total debt − cash "
        "+ minorities. Other ratios on the last fiscal year; ‘Avg’ = average of the fiscal "
        "years available. Colour: blue = favourable, red = unfavourable vs generic "
        "thresholds (not sector-adjusted)."
        + (" Financial company: industrial ratios hidden." if financial else ""))

    # ---- generated analysis ----------------------------------------------------------
    st.subheader("Fundamental analysis")
    a = F.analysis(ratios, f_score, f_tests, z, financial,
                   info.get("longName") or info.get("shortName") or ticker)
    left, right = analysis_html(a, f_score, f_tests, z)
    c1, c2 = st.columns([1, 2.4], gap="medium")
    c1.markdown(left, unsafe_allow_html=True)
    c2.markdown(right, unsafe_allow_html=True)
    if f_tests:
        with st.expander("Piotroski F-score · detail"):
            st.markdown("\n".join(
                f"- {'✅' if ok else '❌' if ok is False else '➖'} {n}" for n, ok in f_tests))
    st.caption("Analysis generated automatically from reported figures with generic rules "
               "(no sector adjustment, no forecasts beyond Yahoo's forward EPS). "
               "Not investment advice.")
