"""Commodities › Overview & Allocation: commodities & crypto macro allocation engine (UI).
Analytics: core/cmd_alloc.py. Inputs: the Global Economy store (core/global_macro.snapshot)
and the Fixed Income & FX store (core/macro_store.load_ficc_market), so “Refresh data”
recomputes every signal, score and badge."""
from __future__ import annotations

import html

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import cmd_alloc as ca
from core import global_macro, macro_store
from core.ui import TEMPLATE, safe
from views.sectors_tab import CSS as SX_CSS
from views.sectors_tab import badge

POS, NEG = "#38BDF8", "#F87171"
SHORT = {"United States": "US", "Eurozone": "Eurozone", "China": "China", "Japan": "Japan"}
TREND_KIND = {"Bullish": "bull", "Bearish": "bear", "Range": "mixed", "n/a": "mixed"}
CSS = """<style>
.ca-grid3 { display:grid; grid-template-columns:repeat(auto-fit, minmax(320px, 1fr)); gap:10px; }
</style>"""


def esc(x) -> str:
    return html.escape("" if x is None else str(x))


def _n(v, nd=1, suf="") -> str:
    return "–" if v is None or pd.isna(v) else f"{v:,.{nd}f}{suf}"


def _sn(v, nd=1, suf="") -> str:
    return "–" if v is None or pd.isna(v) else f"{v:+,.{nd}f}{suf}"


def _sig_bar(f: float) -> str:
    if f is None or pd.isna(f):
        return '<div class="sx-sig"></div>'
    w = abs(f) * 50
    side = f"left:50%;width:{w:.0f}%" if f >= 0 else f"right:50%;width:{w:.0f}%"
    return f'<div class="sx-sig"><span style="{side};background:{POS if f >= 0 else NEG}"></span></div>'


def _s(v, nd=2) -> str:
    if v is None or pd.isna(v):
        return '<span class="sx-flat">n/a</span>'
    return f'<span class="{"sx-pos" if v > 0 else "sx-neg" if v < 0 else "sx-flat"}">{v:+.{nd}f}</span>'


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def load_engine(leads: dict[str, pd.Series]) -> dict:
    gm = global_macro.snapshot()                       # Global Economy store
    try:
        mk = macro_store.load_ficc_market()            # Fixed Income & FX store
    except Exception:  # noqa: BLE001
        mk = {"fred": {}, "fx": {}}
    liq = dict(ca.load_liquidity())
    liq["g3"] = ca.g3_balance_sheets(gm["M"], liq)
    inp = ca.macro_inputs(gm, mk, liq)
    return {"gm": gm, "inp": inp, "alloc": ca.allocation(inp, leads)}


# --------------------------------------------------------------------------
# Bridge: macro → commodities / crypto
# --------------------------------------------------------------------------
def signal_tiles(inp: dict) -> str:
    r, s = inp["readings"], inp["signals"]
    p = r["pmi"]
    tiles = [
        ("infl", f"{_sn(r['gap'], 1, ' pp')}", f"CPI gap to target (GDP-wtd) · 10Y BE {_n(r['be10'], 2)}%"),
        ("growth", f"{_n(r['strength'], 0)}/100", f"momentum {_sn(r['g_mom'], 2)} (−1..+1)"),
        ("pmi", f"{_n(p.get('United States'))} / {_n(p.get('China'))}", "ISM / NBS manufacturing"),
        ("china", f"{_n(r['china']['strength'], 0)}/100", f"{r['china']['regime']} · PBoC {r['china']['cb_stance']}"),
        ("real", f"{_n(r['real'], 2, '%')}", f"{_sn(r['real_d'], 0, ' bp')} 3M · 3Y pctile {_n(r['real_pct'], 0)}"),
        ("usd", f"DXY {_n(r['dxy'], 1)}", f"{_sn(r['dxy_d'], 1, '%')} over 3M"),
        ("liq", f"${_n(r['nl'], 2)} tn", f"Fed net liquidity {_sn(r['nl_d'], 1, '%')} 3M · G3 BS {_sn(r['g3_d'], 1, '%')}"),
        ("policy", f"{len(r['easing'])} easing / {len(r['tight'])} tight",
         ", ".join(f"{b} {st_}" for b, st_ in r["stance"].items())),
    ]
    out = "".join(
        f'<div class="sx-tile" title="signal {s[k]:+.2f} (+ = supportive for real / non-yielding assets)">'
        f'<div class="k">{esc(ca.SIGNAL_LABEL[k])} · <span style="color:#3a414b">{esc(ca.SIGNAL_SRC[k])}</span></div>'
        f'<div class="v">{v}</div><div class="d">{esc(d)}</div>{_sig_bar(s[k])}</div>'
        if pd.notna(s[k]) else
        f'<div class="sx-tile"><div class="k">{esc(ca.SIGNAL_LABEL[k])}</div><div class="v">n/a</div></div>'
        for k, v, d in tiles)
    return f'<div class="sx-grid">{out}</div>'


BRIDGES = [
    ("Inflation & stagflation → real assets", ("infl",),
     ("Energy (Crude & Gas)", "Precious Metals (Gold/Silver)", "Softs & Grains"),
     "Rising inflation and stagflation regimes in the Global Economy store support real assets "
     "(energy, gold, agriculture) as inflation hedges."),
    ("Growth & manufacturing PMI (US / China) → industrial metals", ("pmi", "china", "growth"),
     ("Industrial Metals (Copper)", "Energy (Crude & Gas)"),
     "Copper demand follows the manufacturing cycle, above all China's (≈ half of world "
     "copper consumption): PMIs above 50 and a firm Chinese cycle are bullish."),
    ("US real yields & USD → non-yielding assets", ("real", "usd", "liq"),
     ("Precious Metals (Gold/Silver)", "Major Cryptos (BTC/ETH)"),
     "Gold, silver and bitcoin pay no coupon: falling real yields lower their opportunity "
     "cost, a weaker dollar lifts USD prices and expanding liquidity feeds crypto."),
]


def bridge_cards(inp: dict, alloc: pd.DataFrame) -> str:
    s = inp["signals"]
    contrib = alloc.set_index("segment")["contrib"]
    cards = []
    for title, keys, segs, text in BRIDGES:
        readings = "<br>".join(
            f'<b>{esc(ca.fact(k, inp["readings"]))}</b> → {esc(ca.SIGNAL_LABEL[k])} '
            f'signal {_s(s[k])}' for k in keys if pd.notna(s[k]))
        chips = "".join(
            f'<span class="sx-chip">{esc(g)} '
            f'{_s(sum(contrib[g].get(k, 0) for k in keys))}</span>' for g in segs)
        cards.append(
            f'<div class="sx-card"><div class="k">{esc(title)}</div>'
            f'<p style="margin-top:6px">{readings or "n/a"}</p><p>{esc(text)}</p>'
            f'<div class="k">Impact on segments (Σ β × signal)</div>'
            f'<div class="sx-chips">{chips}</div></div>')
    return f'<div class="ca-grid3">{"".join(cards)}</div>'


def transmission_heatmap(alloc: pd.DataFrame) -> go.Figure:
    keys = list(ca.SIGNAL_LABEL)
    segs = alloc["segment"].tolist()
    z = np.array([[alloc.set_index("segment").at[g, "contrib"].get(k, np.nan) for g in segs]
                  for k in keys], dtype=float)
    net = np.nansum(z, axis=0)
    zz = np.vstack([z, net])
    labels = [ca.SIGNAL_LABEL[k] for k in keys] + ["NET MACRO IMPACT"]
    text = [["" if np.isnan(v) else f"{v:+.2f}" for v in row] for row in zz]
    short = [g.split(" (")[0] for g in segs]
    fig = go.Figure(go.Heatmap(
        z=zz, x=short, y=labels, zmid=0, zmin=-1.2, zmax=1.2,
        colorscale=[[0, NEG], [0.5, "#161a20"], [1, POS]], text=text, texttemplate="%{text}",
        textfont=dict(size=10), hoverongaps=False,
        hovertemplate="%{y} → %{x}: %{z:+.2f}<br>(+ = supportive)<extra></extra>",
        colorbar=dict(thickness=8, len=0.8, title="")))
    fig.add_shape(type="line", xref="paper", yref="y", x0=0, x1=1, y0=len(keys) - 0.5,
                  y1=len(keys) - 0.5, line=dict(color="#e5e7eb", width=1))
    fig.update_layout(
        template=TEMPLATE, height=360, margin=dict(l=10, r=10, t=36, b=10),
        title=dict(text="Macro-to-commodities/crypto transmission · contribution = β × signal",
                   x=0, font=dict(size=12)),
        xaxis=dict(side="top", tickfont=dict(size=10)), yaxis=dict(autorange="reversed"))
    return fig


# --------------------------------------------------------------------------
# Conviction table
# --------------------------------------------------------------------------
def conviction_html(alloc: pd.DataFrame) -> str:
    kind = {1: "ow", 0: "nt", -1: "uw"}
    rows = []
    for _, r in alloc.iterrows():
        ts = "" if pd.isna(r["trend_score"]) else f'score {r["trend_score"]:+.0f} / 3'
        scores = (f'<div style="font-size:0.66rem;color:#5d646e;line-height:1.7">'
                  f'macro {_s(r["macro"])}<br>'
                  f'trend {_s(r["trend_score"] / 1.5 if pd.notna(r["trend_score"]) else np.nan)}<br>'
                  f'composite {_s(r["composite"])}</div>')
        rows.append(
            f'<tr><td class="l name">{esc(r["segment"])}</td>'
            f'<td class="l">{badge(r["trend"].upper(), TREND_KIND.get(r["trend"], "mixed"))}'
            f'<div class="sx-flat" style="font-size:0.66rem;margin-top:3px">{ts}</div></td>'
            f'<td class="l">{badge(r["label"], kind[r["stance"]])}</td>'
            f'<td class="l">{scores}</td>'
            f'<td class="l wrap">{esc(r["driver"])}</td></tr>')
    head = ('<th class="l">Segment</th><th class="l">Trend regime</th><th class="l">Stance</th>'
            '<th class="l">Scores</th><th class="l">Macro & real-rate driver</th>')
    return (f'<div class="sx-wrap" style="overflow:auto"><table class="sx-table">'
            f'<thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>')


def render(leads: dict[str, pd.Series]):
    st.markdown(SX_CSS + CSS, unsafe_allow_html=True)
    st.subheader("Commodities & crypto macro allocation")
    with st.spinner("Loading the Global Economy and Fixed Income & FX stores (first load "
                    "≈1–2 min, then cached)…"):
        eng = load_engine(leads)
    eco, inp, alloc = eng["gm"]["economies"], eng["inp"], eng["alloc"]

    regimes = " · ".join(f"{SHORT[e]}: <b>{esc(eco[e]['regime'])}</b> ({eco[e]['strength']:.0f}/100, "
                         f"{esc(eco[e]['cb'])} {esc(eco[e]['cb_stance'])})" for e in ca.CORE_ECON)
    st.markdown(f'<div class="sx-card" style="margin-bottom:8px"><span class="k">Global Economy '
                f'regimes</span>&nbsp;&nbsp;{regimes}</div>', unsafe_allow_html=True)

    # ---- bridge ---------------------------------------------------------------
    st.markdown(signal_tiles(inp), unsafe_allow_html=True)
    st.caption("Signals in [−1, +1], oriented so that + is supportive for real / non-yielding "
               "assets (inflation hot, growth and PMIs up, real yields falling, dollar weaker, "
               "liquidity expanding, central banks easing). Source of each input in grey.")
    st.markdown(bridge_cards(inp, alloc), unsafe_allow_html=True)
    st.plotly_chart(transmission_heatmap(alloc), width="stretch", key="ca_tm")

    # ---- conviction table ---------------------------------------------------------
    st.subheader("Tactical conviction")
    ow = alloc.loc[alloc["stance"] == 1, "segment"].tolist()
    uw = alloc.loc[alloc["stance"] == -1, "segment"].tolist()
    st.markdown(
        f'<div class="sx-card" style="margin-bottom:8px">{badge("OVERWEIGHT", "ow")} '
        f'<b>{esc(", ".join(ow) or "none")}</b><br><div style="height:6px"></div>'
        f'{badge("UNDERWEIGHT", "uw")} <b>{esc(", ".join(uw) or "none")}</b></div>',
        unsafe_allow_html=True)
    st.markdown(conviction_html(alloc), unsafe_allow_html=True)
    with st.expander("Methodology · commodities & crypto allocation engine"):
        betas = "\n".join(f"  - {g}: " + ", ".join(f"{ca.SIGNAL_LABEL[k]} {b:.1f}"
                                                   for k, b in bs.items())
                          for g, bs in ca.SEGMENTS.items())
        st.markdown(
            "- **Signals (−1..+1)** – *inflation*: GDP-weighted CPI gap to target (US, euro area, "
            "China, Japan), share of GDP in Reflation / Stagflation and 3M change of the US 10Y "
            "breakeven; *growth*: Global Economy momentum score and strength; *PMI*: ISM and NBS "
            "manufacturing level and direction; *China*: strength, momentum and PBoC stance; "
            "*real yields*: 3M change of the US 10Y TIPS yield (Fixed Income & FX store); "
            "*USD*: 3M % change of DXY; *liquidity*: 3M change of Fed net liquidity "
            "(WALCL − TGA − RRP) and of G3 central-bank balance sheets, US M2 YoY; *policy*: "
            "central banks easing minus tightening (Global Economy CB stance).\n"
            f"- **Sensitivities β** (static rules of thumb, core/cmd_alloc.py):\n{betas}\n"
            "- **Macro score (−2..+2)** = 2 × Σβ·signal / Σβ. **Trend score** = price vs 50D and "
            "200D averages + sign of 1M momentum (−3..+3, rescaled to −2..+2) on an equal-weight "
            "basket of the segment; ≥ 2 Bullish, ≤ −2 Bearish, otherwise Range.\n"
            f"- **Composite** = {ca.WEIGHTS['macro']:.0%} macro + {ca.WEIGHTS['trend']:.0%} trend. "
            f"**OVERWEIGHT** ≥ +{ca.THRESHOLD}, **UNDERWEIGHT** ≤ −{ca.THRESHOLD}.\n\n"
            "Every input comes from the shared stores: **Refresh data** reloads them and "
            "recomputes all signals and badges. Rules-based illustration, **not investment "
            "advice**.")


safe_render = safe("Commodities & crypto allocation")(render)
