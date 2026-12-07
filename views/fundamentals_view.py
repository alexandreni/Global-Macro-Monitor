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
from core import statement_analysis as SA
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
.fr-tiles { display:grid; grid-template-columns:repeat(3, 1fr); gap:10px; margin-bottom:8px; }
.fr-tile { background:#0A0B0D; border:1px solid #1F242D; border-radius:3px; padding:10px 12px; }
.fr-tile .n { font-size:0.62rem; color:#8b929c; text-transform:uppercase; letter-spacing:0.1em;
              font-weight:700; }
.fr-tile .s { font-size:1.5rem; font-weight:800; font-variant-numeric:tabular-nums; }
.fr-tile .lb { font-size:0.72rem; font-weight:700; margin-left:6px; }
.fr-pill { display:inline-block; font-size:0.6rem; font-weight:700; letter-spacing:0.06em;
           padding:1px 6px; border-radius:2px; border:1px solid; text-transform:uppercase; }
.fr-pill.strong { color:#38BDF8; border-color:rgba(56,189,248,0.45); }
.fr-pill.fragile { color:#F87171; border-color:rgba(248,113,113,0.45); }
.fr-pill.watch { color:#F5A524; border-color:rgba(245,165,36,0.45); }
.fr-pill.neutral { color:#8b929c; border-color:#2a3038; }
.fr-rank { display:inline-block; position:relative; width:70px; height:8px; background:#1a1e25;
           border-radius:2px; vertical-align:middle; margin-right:6px; }
.fr-rank span { position:absolute; top:-2px; width:3px; height:12px; border-radius:1px; }
.fr-note { display:grid; grid-template-columns:10px 1fr; gap:8px; font-size:0.78rem;
           color:#b4bac2; line-height:1.5; padding:6px 0; border-bottom:1px solid #15181e; }
.fr-note:last-child { border-bottom:0; }
.fr-note .dot { width:8px; height:8px; border-radius:50%; margin-top:6px; }
.fr-note b { color:#e5e7eb; }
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
# Statement ratios vs industry + fragility diagnostic
# --------------------------------------------------------------------------
SEV_COL = {"high": NEG, "medium": AMBER, "ok": POS, "info": MUTED}


def _frag_col(score: float) -> str:
    return MUTED if not np.isfinite(score) else POS if score < 20 else AMBER if score < 45 else NEG


def _signal(x: pd.Series) -> str:
    if x["hib"] is None or not np.isfinite(x["value"]):
        return '<span class="fr-pill neutral">–</span>'
    if x["abs"] == -1 and x["rel"] == -1:
        return '<span class="fr-pill fragile">Fragile</span>'
    if x["abs"] == -1 or x["rel"] == -1:
        return '<span class="fr-pill watch">Watch</span>'
    if x["rel"] == 1 or (x["abs"] == 1 and x["rel"] == 0 and x["n"] < 3):
        return '<span class="fr-pill strong">Strong</span>'
    return '<span class="fr-pill neutral">In line</span>'


def _diff(x: pd.Series) -> str:
    v, a, u = x["value"], x["avg"], x["unit"]
    if not (np.isfinite(v) and np.isfinite(a)):
        return '<td class="sx-flat">–</td>'
    d = v - a
    txt = {"%": f"{d:+.1f} pts", "pt": f"{d:+.1f} pts", "d": f"{d:+.0f} d",
           "n": f"{d:+.1f}"}.get(u, f"{d:+.2f}x")
    if x["hib"] is None or abs(d) < 1e-9:
        return f'<td class="sx-flat">{txt}</td>'
    better = d > 0 if x["hib"] else d < 0
    return f'<td class="{"sx-pos" if better else "sx-neg"}">{txt}</td>'


def _rank(x: pd.Series) -> str:
    p = x["pct"]
    if not np.isfinite(p):
        return '<td class="sx-flat">–</td>'
    col = MUTED if x["hib"] is None else POS if p >= 75 else NEG if p <= 25 else AMBER
    lbl = "percentile of the value" if x["hib"] is None else "share of peers beaten"
    return (f'<td title="{lbl}"><span class="fr-rank"><span style="left:calc({p:.0f}% - 1px);'
            f'background:{col}"></span></span>{p:.0f}</td>')


def ratio_table(t: pd.DataFrame) -> str:
    head = ('<th class="l">Ratio</th><th>Company</th><th>Industry avg</th><th>Median</th>'
            '<th>vs avg</th><th>Peer rank</th><th>Signal</th>')
    rows = []
    for _, x in t.iterrows():
        cls = _rcls(x["abs"]) if x["hib"] is not None else "fu-neutral"
        rows.append(
            f'<tr><td class="l">{esc(x["label"])}</td>'
            f'<td class="{cls}" style="font-weight:700">{SA.fmt(x["value"], x["unit"])}</td>'
            f'<td>{SA.fmt(x["avg"], x["unit"])}</td><td class="sx-flat">'
            f'{SA.fmt(x["median"], x["unit"])}</td>{_diff(x)}{_rank(x)}<td>{_signal(x)}</td></tr>')
    return (f'<div class="sx-wrap" style="overflow:auto"><table class="sx-table">'
            f'<thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>')


def fragility_card(fr: dict) -> str:
    sc, col = fr["score"], _frag_col(fr["score"])
    n_hi = sum(s == "high" for s, _, _ in fr["notes"])
    n_md = sum(s == "medium" for s, _, _ in fr["notes"])
    notes = "".join(
        f'<div class="fr-note"><span class="dot" style="background:{SEV_COL[s]}"></span>'
        f'<div><b>{esc(title)}.</b> {esc(txt)}</div></div>' for s, title, txt in fr["notes"])
    return (f'<div class="sx-card"><div class="k">Fragility score</div>'
            f'<div class="fu-score" style="color:{col}">'
            f'{"–" if not np.isfinite(sc) else f"{sc:.0f}"}<span style="font-size:0.9rem;'
            f'color:#5d646e">/100 · {esc(fr["label"])}</span></div>'
            f'<div class="fu-meter"><span style="width:{sc if np.isfinite(sc) else 0:.0f}%;'
            f'background:{col}"></span></div>'
            f'<div style="font-size:0.7rem;color:#8b929c;margin-bottom:6px">{n_hi} high · '
            f'{n_md} medium severity · {fr["n_rated"]} scored ratios</div>'
            f'{notes or "<i>No specific fragility detected on this statement.</i>"}</div>')


def peer_chart(key: str, company: str, comp_val: float, peer_vals: dict[str, float],
               avg: float, unit: str) -> go.Figure | None:
    pts = {k: v for k, v in peer_vals.items() if np.isfinite(v)}
    if not pts or not np.isfinite(comp_val):
        return None
    pts[company] = comp_val
    s = pd.Series(pts).sort_values()
    hib = SA.META[key][4]
    cols = [VIOLET if n == company else MUTED for n in s.index]
    fig = go.Figure(go.Bar(
        x=s.values, y=[n[:28] for n in s.index], orientation="h",
        marker=dict(color=cols, line=dict(width=0)),
        hovertemplate="%{y}: %{x:.2f}<extra></extra>"))
    if np.isfinite(avg):
        fig.add_vline(x=avg, line=dict(color=AMBER, dash="dash", width=1.5),
                      annotation_text=f"Industry avg {SA.fmt(avg, unit)}",
                      annotation_font=dict(size=10, color=AMBER), annotation_position="top")
    arrow = "" if hib is None else " (higher is better)" if hib else " (lower is better)"
    fig.update_layout(template=TEMPLATE, height=max(260, 26 * len(s) + 70), bargap=0.3,
                      margin=dict(l=10, r=10, t=40, b=10), showlegend=False,
                      title=dict(text=f"{SA.META[key][1]} – company vs peers{arrow}", x=0,
                                 font=dict(size=12)),
                      xaxis=dict(ticksuffix="%" if unit == "%" else "", zeroline=True,
                                 zerolinecolor="#3a414b"))
    return fig


def statement_analysis(ticker: str, info: dict, fin: dict, financial: bool):
    st.subheader("Statement ratios vs industry · fragility analysis")
    name = info.get("longName") or info.get("shortName") or ticker
    comp, hist = SA.statement_ratios(fin)
    with st.spinner("Loading industry peers and their statements…"):
        try:
            grp = data.industry_peers(info.get("industry") or "", info.get("sector") or "",
                                      ticker)
        except Exception:  # noqa: BLE001
            grp = {"level": "none", "name": "", "peers": []}
        names = dict(grp["peers"])
        peer_fin = data.peer_financials(tuple(names)) if names else {}
    peer_ratios = {names[tk]: SA.statement_ratios(f)[0] for tk, f in peer_fin.items()}
    t = SA.industry_stats(comp, peer_ratios, financial)
    if peer_ratios:
        lvl = "industry" if grp["level"] == "industry" else "sector (industry too small)"
        st.caption(f"Peer group: {len(peer_ratios)} largest listed companies worldwide in the "
                   f"Yahoo {lvl} **{grp['name']}**: " + ", ".join(peer_ratios) + ".")
    else:
        st.caption("No industry peer data available: ratios are judged against generic "
                   "thresholds only.")

    frag = {k: SA.fragility(k, t, hist, financial) for k in SA.KINDS}
    tiles = ""
    for k, lbl in SA.KINDS.items():
        sc = frag[k]["score"]
        ok = np.isfinite(sc)
        col = _frag_col(sc)
        tiles += (f'<div class="fr-tile"><div class="n">{esc(lbl)}</div>'
                  f'<span class="s" style="color:{col}">{f"{sc:.0f}" if ok else "–"}</span>'
                  f'<span class="lb" style="color:{col}">{esc(frag[k]["label"])} fragility'
                  f'</span><div class="fu-meter"><span style="width:{sc if ok else 0:.0f}%;'
                  f'background:{col}"></span></div></div>')
    st.markdown(f'<div class="fr-tiles">{tiles}</div>'
                f'<div class="sx-card" style="margin-bottom:10px">{SA.summary(frag)}</div>',
                unsafe_allow_html=True)

    for tab, (kind, lbl) in zip(st.tabs(list(SA.KINDS.values())), SA.KINDS.items()):
        with tab:
            sub = t[t["kind"] == kind]
            if sub["value"].notna().sum() == 0:
                st.info("Cash-flow ratios are not meaningful for banks / insurers (deposits and "
                        "float flow through operating cash flow)." if financial and
                        kind == "cashflow" else "Not enough data for this statement.")
                continue
            left, right = st.columns([1.45, 1], gap="medium")
            left.markdown(ratio_table(sub), unsafe_allow_html=True)
            right.markdown(fragility_card(frag[kind]), unsafe_allow_html=True)
            choices = [k for k in sub.index if np.isfinite(sub.loc[k, "value"])
                       and sub.loc[k, "n"] >= 3]
            if choices:
                pick = st.selectbox("Compare with peers", choices,
                                    format_func=lambda k: SA.META[k][1],
                                    key=f"sa_pick_{kind}")
                fig = peer_chart(pick, name, float(sub.loc[pick, "value"]),
                                 {n: float(r.get(pick, np.nan)) for n, r in peer_ratios.items()},
                                 float(sub.loc[pick, "avg"]), SA.META[pick][3])
                if fig is not None:
                    st.plotly_chart(fig, width="stretch", key=f"sa_fig_{kind}")
    st.caption(
        "All ratios on the last fiscal year for the company and its peers (like-for-like; "
        "ratios are currency-neutral). Industry avg = mean of peers excluding outliers "
        "(Tukey fences, ≥ 5 peers); peer rank = share of peers the company beats (direction-aware; "
        "for context-dependent ratios, plain percentile). Signal: Fragile = weak vs generic "
        "thresholds and bottom quartile of peers; Watch = one of the two; Strong = top "
        "quartile. Fragility score = share of scored ratios that fail the threshold and/or "
        "rank in the bottom quartile (0 robust → 100 fragile). Operating-leverage shock "
        "assumes operating expenses stay fixed while gross margin is unchanged.")
    return {"t": t, "frag": frag, "hist": hist, "peers": grp["peers"]}


# --------------------------------------------------------------------------
# Consensus & 12-month price target
# --------------------------------------------------------------------------
RATING_COL = {"BUY": POS, "HOLD": AMBER, "SELL": NEG}


def _macro_inputs(economy: str, universe: str, gics: str | None) -> dict:
    """Local 10Y yield, sector macro score and the economy's equity view, from the shared
    Global Economy store (same engine as Equity › Sectors). Neutral if unavailable."""
    from core import global_macro, macro_store
    from core import sectors as sx
    out = {"rf": np.nan, "sector_raw": np.nan, "eq_view": np.nan, "regime": None, "err": None}
    try:
        gm = global_macro.snapshot()
        drivers = macro_store.load_market_drivers()
        if economy in ("Japan", "China"):
            drivers = {**drivers, "local10y": macro_store.local_10y(economy)}
        m, a = gm["M"][economy], gm["assess"][economy]
        out["rf"] = m.get("y10Y", {}).get("value", np.nan)
        out["eq_view"] = float(a.get("views", {}).get("Equities", np.nan))
        mf = sx.macro_factors(m, a, drivers, universe)
        out["regime"] = mf["readings"]["regime"]
        if gics:
            out["sector_raw"] = float(sx.macro_scores(mf["factors"], out["regime"],
                                                      universe).loc[gics, "raw"])
    except Exception as e:  # noqa: BLE001
        out["err"] = f"{type(e).__name__}: {e}"
    return out


def _px(v, nd=2) -> str:
    return "–" if v is None or not np.isfinite(v) else f"{v:,.{nd}f}"


def _pct_html(v, nd=1) -> str:
    if v is None or not np.isfinite(v):
        return '<span class="sx-flat">–</span>'
    return f'<span class="{"sx-pos" if v >= 0 else "sx-neg"}">{v:+.{nd}f}%</span>'


def rating_card(pt: dict, ccy: str) -> str:
    col = RATING_COL.get(pt["rating"], MUTED)
    pw = pt["pw_target"]
    return (f'<div class="sx-card" style="height:100%"><div class="k">Model rating · 12M</div>'
            f'<div class="fu-score" style="color:{col}">{esc(pt["rating"])}</div>'
            f'<div style="margin:6px 0 2px">Target <b style="font-size:1.25rem">'
            f'{_px(pt["target"])} {esc(ccy)}</b></div>'
            f'Price upside {_pct_html(pt["upside"])} · total return {_pct_html(pt["etr"])}<br>'
            f'Probability-weighted target {_px(pw)} {esc(ccy)}<br>'
            f'Conviction <b>{esc(pt["conviction"])}</b></div>')


def consensus_card(c: dict, ccy: str) -> str:
    if not c["mean"]:
        return ('<div class="sx-card" style="height:100%"><div class="k">Street consensus</div>'
                'No analyst coverage on Yahoo Finance.</div>')
    counts = c["counts"]
    tot = sum(counts.values())
    cols = {"Strong buy": "#0EA5E9", "Buy": POS, "Hold": AMBER, "Sell": "#FB923C",
            "Strong sell": NEG}
    bar = "".join(f'<span title="{k}: {n}" style="width:{n / tot * 100:.1f}%;background:'
                  f'{cols[k]};display:inline-block;height:100%"></span>'
                  for k, n in counts.items() if n) if tot else ""
    legend = " · ".join(f"{k} {n}" for k, n in counts.items() if n)
    rm = f"({c['rec_mean']:.2f} / 5)" if c["rec_mean"] else ""
    return (f'<div class="sx-card" style="height:100%"><div class="k">Street consensus · '
            f'{c["n"]} analysts</div>'
            f'<div class="fu-score" style="color:#e5e7eb;font-size:1.6rem">{esc(c["label"])}'
            f'<span style="font-size:0.8rem;color:#5d646e"> '
            f'{rm}</span></div>'
            f'<div style="margin:6px 0 2px">Mean target <b style="font-size:1.25rem">'
            f'{_px(c["mean"])} {esc(ccy)}</b> {_pct_html(c["upside"])}</div>'
            f'Median {_px(c["median"])} · range {_px(c["low"])} – {_px(c["high"])}'
            + (f'<div class="fu-meter" style="height:10px;display:flex">{bar}</div>'
               f'<div style="font-size:0.68rem;color:#8b929c">{esc(legend)}</div>' if bar else "")
            + "</div>")


def bridge_chart(pt: dict, price: float, ccy: str) -> go.Figure:
    b = pt["scenarios"]["Base"]
    fund = b["fundamental"]
    m_amt = fund * b["tilt_mom"] / 100
    x_amt = fund * b["tilt_macro"] / 100
    fig = go.Figure(go.Waterfall(
        x=["Current price", "Fundamental<br>re-rating", "Momentum", "Macro", "12M target"],
        measure=["absolute", "relative", "relative", "relative", "total"],
        y=[price, fund - price, m_amt, x_amt, 0],
        text=[_px(price), f"{fund - price:+,.2f}", f"{m_amt:+,.2f}", f"{x_amt:+,.2f}",
              _px(pt["target"])], textposition="outside",
        increasing=dict(marker=dict(color=POS)), decreasing=dict(marker=dict(color=NEG)),
        totals=dict(marker=dict(color=VIOLET)), connector=dict(line=dict(color="#3a414b"))))
    lo = min(price, fund, pt["target"]) * 0.85
    fig.update_layout(template=TEMPLATE, height=300, margin=dict(l=10, r=10, t=34, b=10),
                      title=dict(text="Target bridge (base case)", x=0, font=dict(size=12)),
                      yaxis=dict(title=ccy, range=[lo, max(price, fund, pt["target"]) * 1.1]),
                      showlegend=False)
    return fig


def ladder_chart(pt: dict, c: dict, price: float, lo52, hi52, ccy: str) -> go.Figure:
    sc = pt["scenarios"]
    rows = [("52-week range", lo52, hi52, MUTED),
            ("Street targets", c["low"], c["high"], AMBER),
            ("Model scenarios", sc["Bear"]["target"], sc["Bull"]["target"], VIOLET)]
    fig = go.Figure()
    for i, (lbl, a, b, col) in enumerate(rows):
        if a is None or b is None or not (np.isfinite(a) and np.isfinite(b)):
            continue
        fig.add_trace(go.Scatter(x=[a, b], y=[lbl, lbl], mode="lines+markers",
                                 line=dict(color=col, width=8), marker=dict(size=10, color=col),
                                 hovertemplate=f"{lbl}: %{{x:,.2f}}<extra></extra>"))
    pts = [("Street mean", c["mean"], "Street targets", AMBER),
           ("Base", sc["Base"]["target"], "Model scenarios", "#e5e7eb")]
    for lbl, v, yy, col in pts:
        if v and np.isfinite(v):
            fig.add_trace(go.Scatter(x=[v], y=[yy], mode="markers+text", text=[lbl],
                                     textposition="top center", textfont=dict(size=10, color=col),
                                     marker=dict(size=14, symbol="diamond", color=col,
                                                 line=dict(width=1, color="#0A0B0D")),
                                     hovertemplate=f"{lbl}: %{{x:,.2f}}<extra></extra>"))
    fig.add_vline(x=price, line=dict(color=POS, dash="dash", width=1.5),
                  annotation_text=f"Price {_px(price)}", annotation_position="top",
                  annotation_font=dict(size=10, color=POS))
    fig.update_layout(template=TEMPLATE, height=300, showlegend=False,
                      margin=dict(l=10, r=10, t=34, b=10),
                      title=dict(text="Price ladder", x=0, font=dict(size=12)),
                      xaxis=dict(title=ccy), yaxis=dict(categoryorder="array",
                                                        categoryarray=[r[0] for r in rows][::-1]))
    return fig


def scenario_table(pt: dict, price: float, ccy: str) -> str:
    from core.price_target import SCENARIOS
    head = ('<th class="l">Scenario</th><th>Prob.</th><th class="l">Assumptions</th>'
            '<th>Intrinsic (1Y)</th><th>Relative</th><th>Overlays</th>'
            f'<th>Target ({esc(ccy)})</th><th>Upside</th>')
    rows = []
    for k, s in pt["scenarios"].items():
        p = SCENARIOS[k]
        assum = ("as modelled" if k == "Base" else
                 f"growth {p['dg']:+.0f} pts, discount rate {p['dw']:+.0f} pt, peer multiple "
                 f"{p['dm'] * 100:+.0f}%, overlays {'worse' if p['ov'] < 0 else 'better'}")
        up = (s["target"] / price - 1) * 100 if np.isfinite(s["target"]) else np.nan
        rows.append(f'<tr class="{"em" if k == "Base" else ""}"><td class="l">{k}</td>'
                    f'<td>{p["p"] * 100:.0f}%</td><td class="l" style="white-space:normal">'
                    f'{esc(assum)}</td><td>{_px(s["intrinsic_1y"])}</td><td>{_px(s["relative"])}'
                    f'</td><td>{s["tilt_mom"] + s["tilt_macro"]:+.1f}%</td>'
                    f'<td><b>{_px(s["target"])}</b></td><td>{_pct_html(up)}</td></tr>')
    pw_up = (pt["pw_target"] / price - 1) * 100 if np.isfinite(pt["pw_target"]) else np.nan
    rows.append(f'<tr><td class="l" colspan="6">Probability-weighted</td>'
                f'<td><b>{_px(pt["pw_target"])}</b></td><td>{_pct_html(pw_up)}</td></tr>')
    return (f'<div class="sx-wrap" style="overflow:auto"><table class="sx-table">'
            f'<thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>')


def pillar_table(pt: dict, mac: dict, price: float, ccy: str) -> str:
    b = pt["scenarios"]["Base"]
    sign = {1: '<span class="fr-pill strong">Positive</span>',
            -1: '<span class="fr-pill fragile">Negative</span>',
            0: '<span class="fr-pill neutral">Neutral</span>'}
    s_f, s_m, s_x = (int(x) for x in pt["pillar_signs"])
    mom = pt["momentum"]
    rows = [
        ("Fundamental value", f"{pt['method']} + peer {pt['mult_name']}",
         f"{_px(b['fundamental'])} {ccy}", _pct_html(pt["fund_upside"]), sign[s_f]),
        ("Momentum", "12-1M, 6M, vs 200-day MA (vol-scaled)",
         f"score {mom['score']:+.2f}", _pct_html(b["tilt_mom"]), sign[s_m]),
        ("Macro", f"sector macro score + {esc(mac.get('economy', ''))} equity view"
         + (f" · regime {esc(mac['regime'])}" if mac.get("regime") else ""),
         f"score {pt['macro']:+.2f}", _pct_html(b["tilt_macro"]), sign[s_x]),
    ]
    body = "".join(f'<tr><td class="l"><b>{a}</b></td><td class="l" style="white-space:normal;'
                   f'color:#8b929c">{d}</td><td>{v}</td><td>{e}</td><td>{s}</td></tr>'
                   for a, d, v, e, s in rows)
    return ('<div class="sx-wrap" style="overflow:auto"><table class="sx-table"><thead><tr>'
            '<th class="l">Pillar</th><th class="l">Inputs</th><th>Reading</th>'
            '<th>Effect on target</th><th>Signal</th></tr></thead>'
            f'<tbody>{body}</tbody></table></div>')


def price_target_section(ticker: str, info: dict, fin: dict, financial: bool, sa: dict,
                         price: float, fx: float, mcap_rep: float, close: pd.Series):
    from core import price_target as PT
    st.subheader("Consensus & 12-month price target")
    if not np.isfinite(price) or price <= 0:
        st.info("No price available.")
        return
    ccy = info.get("currency") or ""
    name = info.get("longName") or info.get("shortName") or ticker
    economy, universe, eco_note = PT.home_economy(info.get("country") or "")
    gics = PT.YAHOO_TO_GICS.get(info.get("sector") or "")
    with st.spinner("Loading macro regime, peer multiples and analyst consensus…"):
        mac = _macro_inputs(economy, universe, gics)
        mac["economy"] = economy
        peers = tuple(tk for tk, _ in sa["peers"])
        try:
            quotes = data.yf_quotes(peers) if peers else pd.DataFrame()
        except Exception:  # noqa: BLE001
            quotes = pd.DataFrame()
        recs = data.yf_recommendations(ticker)
    shares = info.get("sharesOutstanding") or (info.get("marketCap") or 0) / price
    roe_hist = sa["hist"].loc["roe"] if "roe" in sa["hist"].index else None
    pt = PT.build(fin=fin, info=info, price=price, fx=fx if np.isfinite(fx) else 1.0,
                  shares=shares, mcap_rep=mcap_rep, financial=financial, t=sa["t"],
                  frag=sa["frag"], roe_hist=roe_hist, peer_quotes=quotes, close=close,
                  rf=mac["rf"], economy=economy, sector_macro_raw=mac["sector_raw"],
                  equity_view=mac["eq_view"])
    cons = PT.consensus(info, recs, price)
    if not np.isfinite(pt["target"]):
        st.info("Not enough data to build a price target (no positive free cash flow / "
                "earnings and no usable peer multiple).")
        st.markdown(consensus_card(cons, ccy), unsafe_allow_html=True)
        return

    c1, c2, c3 = st.columns([1, 1, 1.6], gap="medium")
    c1.markdown(rating_card(pt, ccy), unsafe_allow_html=True)
    c2.markdown(consensus_card(cons, ccy), unsafe_allow_html=True)
    with c3:
        st.plotly_chart(ladder_chart(pt, cons, price, info.get("fiftyTwoWeekLow"),
                                     info.get("fiftyTwoWeekHigh"), ccy),
                        width="stretch", key="pt_ladder")

    left, right = st.columns([1.2, 1], gap="medium")
    with left:
        st.markdown('<div class="gmm-label" style="margin:6px 0">Three pillars</div>',
                    unsafe_allow_html=True)
        st.markdown(pillar_table(pt, mac, price, ccy), unsafe_allow_html=True)
        st.markdown('<div class="gmm-label" style="margin:12px 0 6px">Scenarios</div>',
                    unsafe_allow_html=True)
        st.markdown(scenario_table(pt, price, ccy), unsafe_allow_html=True)
    with right:
        st.plotly_chart(bridge_chart(pt, price, ccy), width="stretch", key="pt_bridge")
    secs = "".join(f'<div class="fu-sec"><b class="t">{esc(t)}</b>{txt}</div>'
                   for t, txt in PT.narrative(pt, cons, name, ccy, price))
    st.markdown(f'<div class="sx-card" style="margin-top:8px">{secs}</div>',
                unsafe_allow_html=True)

    with st.expander("Valuation assumptions & DCF sensitivity"):
        c, inp = pt["coc"], pt["inputs"]
        a1, a2 = st.columns([1, 1.3], gap="medium")
        kvs = [("Risk-free (local 10Y)", f"{c['rf']:.2f}%"),
               ("Beta (raw → Blume-adjusted)", f"{_px(c['beta'])} → {c['beta_adj']:.2f}"),
               ("Equity risk premium", f"{PT.ERP:.1f}%"),
               ("Specific risk premium (balance-sheet fragility)", f"{c['srp']:.2f}%"),
               ("Cost of equity", f"{c['ke']:.2f}%"),
               ("Pre-tax cost of debt", f"{c['kd']:.2f}%"), ("Tax rate", f"{c['tax']:.1f}%"),
               ("Debt weight (market values)", f"{c['wd']:.1f}%"),
               ("WACC", f"{c['wacc']:.2f}%"),
               ("Initial growth → terminal", f"{inp['g0']:.1f}% → {pt['g_term']:.1f}%"),
               ("Normalised FCF margin", f"{_px(inp['fcf_margin'], 1)}%"),
               (f"Peer median {pt['mult_name']} ({pt['n_mult']} peers)",
                f"{_px(pt['peer_mult'], 1)}x"),
               ("Quality adjustment", f"{pt['q_adj']:+.1f}%"),
               (f"Own {pt['mult_name']} → target multiple",
                f"{_px(pt['own_mult'], 1)}x → {_px(pt['tgt_mult'], 1)}x"),
               ("Forward EPS (implied) · EPS growth", f"{_px(pt['eps_fwd'])} · {pt['g_eps']:.1f}%")]
        a1.markdown('<div class="sx-wrap"><table class="sx-table"><tbody>' + "".join(
            f'<tr><td class="l">{esc(k)}</td><td>{esc(v)}</td></tr>' for k, v in kvs)
            + "</tbody></table></div>", unsafe_allow_html=True)
        if pt["sens"] is not None:
            sens = pt["sens"]
            def cell(v):
                if not np.isfinite(v):
                    return '<td class="sx-flat">–</td>'
                a = min(abs(v / price - 1), 0.6) / 0.6 * 0.35 + 0.05
                rgb = "56,189,248" if v >= price else "248,113,113"
                return f'<td style="background:rgba({rgb},{a:.2f})">{v:,.2f}</td>'
            head = ('<th class="l">WACC \\ g</th>'
                    + "".join(f"<th>{esc(g)}</th>" for g in sens.columns))
            body = "".join(
                f'<tr class="{"em" if i == 2 else ""}"><td class="l">{esc(w)}</td>'
                + "".join(cell(v) for v in sens.loc[w].values) + "</tr>"
                for i, w in enumerate(sens.index))
            a2.markdown(f"**DCF value per share today ({ccy})** – rows WACC, columns terminal "
                        f"growth; blue = above the current price {_px(price)}")
            a2.markdown(f'<div class="sx-wrap"><table class="sx-table"><thead><tr>{head}</tr>'
                        f'</thead><tbody>{body}</tbody></table></div>', unsafe_allow_html=True)
        else:
            a2.caption("Residual-income model (financial company): no DCF sensitivity.")
        if mac["err"]:
            st.caption(f"Macro data unavailable ({mac['err']}): macro overlay neutral, "
                       "risk-free rate defaulted to 4%.")
    st.caption(
        "Methodology. Fundamental value = 50% intrinsic value (2-stage FCFF DCF; residual "
        "income / justified P/B for banks & insurers) rolled forward one year at the cost of "
        "equity less dividends + 50% relative value (peer median forward P/E, or P/B for "
        "financials, adjusted ±30% for quality vs peers and fragility, averaged with the stock's "
        "own multiple, on forward EPS rolled one year). Overlays: momentum and macro, ±6% each. Scenarios shock growth (±3 pts), "
        "discount rate (±1 pt), peer multiple (±15%) and overlays; weights 25/50/25. Rating on "
        f"expected total return: BUY ≥ +{PT.BUY:.0f}%, SELL ≤ {PT.SELL:.0f}%, otherwise HOLD. "
        f"Macro: {economy} cycle, {gics or 'sector n/a'} sensitivity (Equity › Sectors engine)."
        + (f" {eco_note}" if eco_note else "")
        + " Street consensus: Yahoo Finance. Model illustration, not investment advice.")


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------
def render(ticker: str, info: dict, last_price: float, close: pd.Series | None = None):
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

    # ---- statement ratios vs industry ------------------------------------------------
    sa = statement_analysis(ticker, info, fin, financial)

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

    # ---- consensus & 12-month price target -------------------------------------------
    price_target_section(ticker, info, fin, financial, sa, last_price, fx, mcap_rep,
                         close if close is not None else pd.Series(dtype=float))
