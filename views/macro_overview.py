"""Global Economy › Macro Overview & Allocation: global regime & divergence synthesis and
the cross-asset allocation matrix (UI only; data = core.global_macro shared store)."""
from __future__ import annotations

import html

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import global_macro as gmc
from core.config import MACRO_FLAGS
from core.ui import TEMPLATE

POS, NEG, AMBER, VIOLET, MUTED = "#38BDF8", "#F87171", "#F5A524", "#A78BFA", "#8B929C"
REGIME_COLOR = {"Goldilocks": POS, "Reflation": AMBER, "Stagflation": NEG,
                "Disinflationary slowdown": VIOLET}

CSS = """
<style>
.gm-card { background:#0A0B0D; border:1px solid #1F242D; border-radius:3px; padding:12px 14px;
           font-size:0.8rem; color:#b4bac2; line-height:1.6; }
.gm-card b { color:#e5e7eb; }
.gm-card .k { font-size:0.62rem; color:#5d646e; text-transform:uppercase; letter-spacing:0.1em;
              font-weight:700; }
.gm-card p { margin:0 0 8px 0; }
.gm-b { display:inline-block; min-width:118px; text-align:center; padding:3px 8px; border-radius:2px;
        font-size:0.66rem; font-weight:700; letter-spacing:0.07em; border:1px solid;
        font-family:ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }
.gm-b.ow { color:#38BDF8; background:rgba(56,189,248,0.12); border-color:rgba(56,189,248,0.5); }
.gm-b.nt { color:#8b929c; background:#12151a; border-color:#2a3038; }
.gm-b.uw { color:#F87171; background:rgba(248,113,113,0.12); border-color:rgba(248,113,113,0.5); }
.gm-t { width:100%; border-collapse:separate; border-spacing:0; font-size:0.76rem; color:#d4d7dc;
        font-variant-numeric:tabular-nums; }
.gm-t th { background:#111318; color:#8b929c; font-size:0.62rem; letter-spacing:0.08em;
           text-transform:uppercase; padding:8px 10px; text-align:center; font-weight:700;
           border-bottom:1px solid #1F242D; white-space:nowrap; vertical-align:bottom; }
.gm-t th.l, .gm-t td.l { text-align:left; }
.gm-t td { padding:7px 10px; border-bottom:1px solid #15181e; text-align:center; }
.gm-t td.name { color:#e5e7eb; font-weight:600; white-space:nowrap; }
.gm-t td.cons { background:rgba(56,189,248,0.04); border-left:1px solid #1F242D;
                border-right:1px solid #1F242D; }
.gm-t td.cat { color:#b4bac2; white-space:normal; min-width:300px; line-height:1.45;
               text-align:left; }
.gm-t tr.foot td { background:#0e1116; font-size:0.68rem; color:#b4bac2; white-space:normal;
                   vertical-align:top; line-height:1.4; }
.gm-t tr:hover td { background:#13171d; }
.gm-reg { font-size:0.6rem; font-weight:700; letter-spacing:0.06em; }
</style>
"""
BADGE = {1: ("▲ OVERWEIGHT", "ow"), 0: ("■ NEUTRAL", "nt"), -1: ("▼ UNDERWEIGHT", "uw")}


def esc(x) -> str:
    return html.escape("" if x is None else str(x))


def vbadge(v: int) -> str:
    t, c = BADGE[int(v)]
    return f'<span class="gm-b {c}">{t}</span>'


def _n(v, nd=1, suf="") -> str:
    return "n/a" if v is None or pd.isna(v) else f"{v:,.{nd}f}{suf}"


def _list(es: list[str], eco: dict, key: str = "strength") -> str:
    if not es:
        return "none"
    return ", ".join(f"<b>{esc(gmc.SHORT[e])}</b> {eco[e][key]:.0f}/100" for e in es)


# --------------------------------------------------------------------------
# Block A · global regime & divergence
# --------------------------------------------------------------------------
def summary_html(gm: dict) -> str:
    eco, dv = gm["economies"], gm["divergence"]
    top, bottom = dv["ranked"][0], dv["ranked"][-1]
    p_growth = (
        f"<p><span class='k'>Growth divergence</span><br>Expanding / reflating: "
        f"{_list(dv['expanding'], eco)}; slowing / stagflating: {_list(dv['slowing'], eco)}. "
        f"The gap between the strongest ({esc(gmc.SHORT[top])}, {eco[top]['regime']}) and the "
        f"weakest economy ({esc(gmc.SHORT[bottom])}, {eco[bottom]['regime']}) is "
        f"<b>{dv['gap']:.0f} points</b> – "
        + ("a <b>wide</b> divergence that favours relative-value positioning across regions."
           if dv["gap"] >= 30 else "a moderate divergence." if dv["gap"] >= 15
           else "a synchronised cycle.") + "</p>")

    def cb_line(e):
        o = eco[e]
        return (f"<b>{esc(o['cb'])}</b> ({esc(gmc.SHORT[e])}) {esc(o['cb_stance'])} – CPI "
                f"{_n(o['cpi'])}% ({_n(o['infl_gap'], 1)} pp vs {o['target']:.0f}% target), "
                f"real rate {_n(o['real'], 1, '%')}")
    seen, cb_rows = set(), []
    for e in gmc.ECON:          # France shares the ECB with the euro area
        if eco[e]["cb"] in seen:
            continue
        seen.add(eco[e]["cb"])
        cb_rows.append(cb_line(e))
    easing = sorted({eco[e]["cb"] for e in dv["easing"]})
    tight = sorted({eco[e]["cb"] for e in dv["tight"]})
    if easing and tight:
        opp = (f"Policy impulse is <b>diverging</b>: {', '.join(easing)} easing vs a "
               f"hawkish / restrictive bias at {', '.join(tight)}.")
    elif tight:
        opp = f"Policy is <b>broadly restrictive</b> ({', '.join(tight)})."
    elif easing:
        opp = f"Policy is <b>broadly easing</b> ({', '.join(easing)})."
    else:
        opp = "Central banks are broadly on hold."
    hot = ", ".join(gmc.SHORT[e] for e in dv["hot"]) or "none"
    cold = ", ".join(gmc.SHORT[e] for e in dv["cold"]) or "none"
    p_infl = (f"<p><span class='k'>Inflation & central-bank impulse</span><br>{opp} Inflation "
              f"above target: <b>{esc(hot)}</b>; below target: <b>{esc(cold)}</b>.</p>"
              "<p style='font-size:0.74rem'>" + "<br>".join(cb_rows) + "</p>")
    m = gm["matrix"]
    cons = "; ".join(f"{esc(r['label'])} {gmc.VIEW[r['consensus']].lower()}"
                     for _, r in m.iterrows() if r["consensus"] != 0) or "no strong consensus"
    p_alloc = (f"<p><span class='k'>Cross-asset read-across</span><br>GDP-weighted consensus: "
               f"<b>{cons}</b>.</p>")
    return f'<div class="gm-card">{p_growth}{p_infl}{p_alloc}</div>'


def regime_map(gm: dict) -> go.Figure:
    eco = gm["economies"]
    fig = go.Figure()
    lim = 1.15
    quad = [("Goldilocks", 1, -1), ("Reflation", 1, 1), ("Stagflation", -1, 1),
            ("Disinflationary slowdown", -1, -1)]
    for name, sx, sy in quad:
        c = REGIME_COLOR[name].lstrip("#")
        fig.add_shape(type="rect", x0=0, x1=sx * lim, y0=0, y1=sy * lim, line_width=0, layer="below",
                      fillcolor=f"rgba({int(c[:2], 16)},{int(c[2:4], 16)},{int(c[4:], 16)},0.07)")
        fig.add_annotation(x=sx * lim * 0.96, y=sy * lim * 0.96, text=f"<b>{name.upper()}</b>",
                           showarrow=False, xanchor="right" if sx > 0 else "left",
                           yanchor="top" if sy > 0 else "bottom",
                           font=dict(size=10, color=REGIME_COLOR[name]))
    # small deterministic jitter so overlapping economies stay readable
    jit = {e: (0.035 * np.cos(i * 1.3), 0.035 * np.sin(i * 1.3)) for i, e in enumerate(gmc.ECON)}
    for e in gmc.ECON:
        o = eco[e]
        x, y = o["g_score"] + jit[e][0], o["i_score"] + jit[e][1]
        fig.add_trace(go.Scatter(
            x=[x], y=[y], mode="markers+text", name=gmc.SHORT[e],
            text=[f"{MACRO_FLAGS[e]} {gmc.SHORT[e]} {o['strength']:.0f}"],
            textposition="top center", textfont=dict(size=11, color="#e5e7eb"),
            marker=dict(size=10 + o["strength"] / 5, color=REGIME_COLOR.get(o["regime"], MUTED),
                        line=dict(width=2, color="#0A0B0D")),
            hovertemplate=(f"<b>{e}</b> · {o['regime']}<br>economic strength "
                           f"{o['strength']:.0f}/100<br>growth momentum {o['g_score']:+.2f}<br>"
                           f"inflation momentum {o['i_score']:+.2f}<extra></extra>"),
            showlegend=False))
    fig.update_layout(
        template=TEMPLATE, height=390, margin=dict(l=10, r=10, t=36, b=10),
        title=dict(text="Regime map · bubble size = economic strength", x=0, font=dict(size=12)),
        xaxis=dict(range=[-lim, lim], title="Growth momentum →", zeroline=True,
                   zerolinecolor="#3a414b", showgrid=False),
        yaxis=dict(range=[-lim, lim], title="Inflation momentum →", zeroline=True,
                   zerolinecolor="#3a414b", showgrid=False))
    return fig


# --------------------------------------------------------------------------
# Block B · cross-asset allocation matrix
# --------------------------------------------------------------------------
def matrix_html(gm: dict) -> str:
    eco, m = gm["economies"], gm["matrix"]
    w = m.attrs.get("weights", {})
    head = ['<th class="l">Asset class</th>']
    for e in gmc.ECON:
        o = eco[e]
        head.append(f'<th>{esc(MACRO_FLAGS[e])} {esc(gmc.SHORT[e])}<br>'
                    f'<span class="gm-reg" style="color:{REGIME_COLOR.get(o["regime"], MUTED)}">'
                    f'{esc(o["regime"].upper())}</span><br>'
                    f'<span style="font-weight:400;text-transform:none">strength '
                    f'{o["strength"]:.0f} · wt {w.get(e, np.nan) * 100:.0f}%</span></th>')
    head.append('<th>Global consensus<br><span style="font-weight:400;text-transform:none">'
                'GDP-weighted</span></th><th class="l">Primary macro catalyst</th>')
    rows = []
    for k, r in m.iterrows():
        rows.append(
            f'<tr><td class="l name">{esc(r["label"])}</td>'
            + "".join(f"<td>{vbadge(r[e])}</td>" for e in gmc.ECON)
            + f'<td class="cons">{vbadge(r["consensus"])}<div style="font-size:0.64rem;'
              f'color:#5d646e;margin-top:3px">score {r["score"]:+.2f}</div></td>'
              f'<td class="cat">{esc(r["catalyst"])}</td></tr>')
    rows.append('<tr class="foot"><td class="l name">Regime catalyst</td>'
                + "".join(f"<td>{esc(gmc.region_catalyst(eco[e]))}</td>" for e in gmc.ECON)
                + '<td class="cons"></td><td class="cat">Per-region driver: investment-clock '
                  'regime → over / underweights (from the Summary cards).</td></tr>')
    return (f'<div style="overflow:auto;border:1px solid #1F242D;border-radius:3px;'
            f'background:#0A0B0D"><table class="gm-t"><thead><tr>{"".join(head)}</tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div>')


def store_frame(gm: dict) -> pd.DataFrame:
    eco = gm["economies"]
    return pd.DataFrame([{
        "Economy": e, "Strength": o["strength"], "Regime": o["regime"],
        "Growth mom.": o["g_score"], "Inflation mom.": o["i_score"],
        "CPI − target (pp)": o["infl_gap"], "Core − target (pp)": o["core_gap"],
        "2s10s (bp)": o["curve_2s10s"], "Mfg PMI": o["pmi_m"], "Policy (%)": o["policy"],
        "Real rate (%)": o["real"], "2Y − policy (bp)": o["priced"],
        "CB": o["cb"], "CB stance": o["cb_stance"]} for e, o in eco.items()])


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------
def render(gm: dict):
    st.markdown(CSS, unsafe_allow_html=True)
    st.subheader("Global macro regime & divergence")
    c1, c2 = st.columns([1.35, 1], gap="medium")
    c1.markdown(summary_html(gm), unsafe_allow_html=True)
    c2.plotly_chart(regime_map(gm), width="stretch", key="gm_regime_map")

    st.subheader("Global cross-asset allocation matrix")
    st.markdown(matrix_html(gm), unsafe_allow_html=True)
    st.caption("Views per region = the Asset Allocation grids of the Summary cards above "
               "(investment-clock regime + policy / market refinements). Global consensus = "
               f"IMF nominal-GDP-weighted average of the regional views (France netted out of "
               f"the euro area); ▲ OVERWEIGHT ≥ +{gmc.CONSENSUS_BAND}, ▼ UNDERWEIGHT ≤ "
               f"−{gmc.CONSENSUS_BAND}. Not investment advice.")
    with st.expander("Shared macro store · outputs consumed by Equity › Sectors and "
                     "Fixed Income & FX › Overview & Strategy"):
        st.dataframe(store_frame(gm).round(2), hide_index=True, width="stretch")
        st.caption(f"Computed {gm['asof']:%d %b %Y %H:%M} from the cached Global Economy "
                   "loaders (core/global_macro.py · snapshot()). “Refresh data” clears the "
                   "cache: this store, the sector allocation engine and the FICC allocation "
                   "engine are all recomputed from the same snapshot.")
