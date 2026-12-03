"""Fixed Income & FX › Overview & Strategy: FICC macro link & allocation engine (UI only).
Analytics: core/ficc.py · data: core/macro_store.py (shared with Global Economy, so the
“Refresh data” button recomputes every score and badge)."""
from __future__ import annotations

import html

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import ficc as fc
from core import global_macro, macro_store
from core.ui import TEMPLATE, safe
from views.sectors_tab import CSS as SX_CSS
from views.sectors_tab import badge, gauge

POS, NEG, MUTED = "#38BDF8", "#F87171", "#8B929C"
ECONS = {"United States": ("USA", "Fed"), "Eurozone": ("EA", "ECB"), "Japan": ("JPN", "BoJ")}
EA_FISCAL = ("Germany", "France", "Italy")

CSS = """
<style>
.fc-grid3 { display:grid; grid-template-columns:repeat(auto-fit, minmax(320px, 1fr)); gap:10px; }
.fc-kv { display:grid; grid-template-columns:auto 1fr; gap:2px 12px; font-size:0.74rem;
         margin:6px 0 8px; font-variant-numeric:tabular-nums; }
.fc-kv span { color:#8b929c; } .fc-kv b { color:#e5e7eb; text-align:right; font-weight:600; }
.fc-bar { height:6px; background:#1a1e25; border-radius:2px; position:relative; min-width:90px;
          margin-top:4px; }
.fc-bar i { position:absolute; top:0; bottom:0; width:3px; border-radius:1px; background:#e5e7eb; }
.fc-bar span { position:absolute; top:0; bottom:0; left:0; border-radius:2px;
               background:linear-gradient(90deg, rgba(56,189,248,0.35), rgba(248,113,113,0.35)); width:100%; }
</style>
"""


def esc(x) -> str:
    return html.escape("" if x is None else str(x))


def bp(v, nd=0, sign=True) -> str:
    if v is None or pd.isna(v):
        return '<span class="sx-flat">–</span>'
    return f"{v:{'+' if sign else ''},.{nd}f} bp"


def sbp(v, invert=True, nd=0) -> str:
    """Signed bp, cyan = tightening / yields down, red = widening (invert=True)."""
    if v is None or pd.isna(v):
        return '<span class="sx-flat">–</span>'
    good = v < 0 if invert else v > 0
    cls = "sx-flat" if v == 0 else "sx-pos" if good else "sx-neg"
    return f'<span class="{cls}">{v:+,.{nd}f} bp</span>'


def spct(v, nd=1) -> str:
    if v is None or pd.isna(v):
        return '<span class="sx-flat">–</span>'
    return f'<span class="{"sx-pos" if v > 0 else "sx-neg" if v < 0 else "sx-flat"}">{v:+.{nd}f}%</span>'


def pbar(p: float) -> str:
    """3Y percentile bar (0 = tight / low, 100 = wide / high)."""
    if p is None or pd.isna(p):
        return '<span class="sx-flat">n/a</span>'
    return (f'<div style="display:flex;align-items:center;gap:8px"><b>{p:.0f}</b>'
            f'<div class="fc-bar" style="flex:1"><span></span><i style="left:calc({p:.0f}% - 1px)"></i>'
            f'</div></div>')


# --------------------------------------------------------------------------
# Block A · FICC market overview
# --------------------------------------------------------------------------
def rates_card(ov: dict) -> str:
    cu, cbs, pe = ov["curves"], ov["cbs"], ov["periph"]
    us, de = cu["US"], cu["Germany"]
    kind = ("bull" if "Bull" in us["label"] else "bear" if "Bear" in us["label"] else "mixed")
    def real_txt(r):
        return "–" if pd.isna(r) else f"{r:+.1f}%"
    kv = "".join(
        f"<span>{esc(c['bank'])} · {c['policy']:.2f}%</span>"
        f"<b>real {real_txt(c['real'])} · {esc(c['stance'])} · {esc(c['moves'])}</b>"
        for c in cbs if pd.notna(c["policy"]))
    kv += "".join(f"<span>{esc(n)}</span><b>{p['level']:.0f} bp · {sbp(p['d1m'])} 1M · "
                  f"{fc._ord(p['pctile'])} pct</b>" for n, p in pe.items() if pd.notna(p["level"]))
    restrictive = [c["bank"] for c in cbs if c["stance"] in ("restrictive", "very restrictive")]
    easy = [c["bank"] for c in cbs if c["stance"] == "accommodative"]
    ob = pe["OAT–Bund"]
    peri = ""
    if pd.notna(ob["level"]):
        peri = (f"Semi-core / periphery: OAT–Bund {ob['level']:.0f} bp "
                f"({'elevated' if ob['pctile'] > 70 else 'contained' if ob['pctile'] < 40 else 'mid-range'}"
                f" vs 3Y), BTP–Bund {pe['BTP–Bund']['level']:.0f} bp "
                f"({pe['BTP–Bund']['d1m']:+.0f} bp 1M).")
    text = (f"<p><b>US curve: {esc(us['label'])}</b> – {esc(fc.CURVE_MEANING[us['label']])} "
            f"(2s10s {us['level']:+.0f} bp, {us['d_curve']:+.0f} bp 1M; 2Y {us['d2']:+.0f} bp). "
            f"<b>Bund curve: {esc(de['label'])}</b> (2s10s {de['level']:+.0f} bp).</p>"
            f"<p>Policy restriction (policy − core inflation): "
            f"{'<b>' + ', '.join(restrictive) + '</b> restrictive' if restrictive else 'no bank clearly restrictive'}"
            f"{'; ' + ', '.join(easy) + ' accommodative' if easy else ''}.</p><p>{peri}</p>")
    return (f'<div class="sx-card"><div class="k">Rates & curves</div>'
            f'<div style="margin:6px 0">{badge(us["label"].upper(), kind)}</div>'
            f'<div class="fc-kv">{kv}</div>{text}</div>')


def credit_card(ov: dict) -> str:
    cr = ov["credit"]
    ig, hy, eh, ratio = cr["US IG"], cr["US HY"], cr["Euro HY"], cr["ratio"]
    kind = "bull" if hy["d1m"] < -15 else "bear" if hy["d1m"] > 15 else "mixed"
    lbl = "SPREADS TIGHTENING" if kind == "bull" else "SPREADS WIDENING" if kind == "bear" else "RANGE-BOUND"
    kv = "".join(f"<span>{n}</span><b>{c['level']:.0f} bp · {sbp(c['d1m'])} 1M · "
                 f"{fc._ord(c['pctile'])} pct · {c['yield']:.2f}%</b>"
                 for n, c in (("US IG OAS", ig), ("US HY OAS", hy), ("Euro HY OAS", eh))
                 if pd.notna(c["level"]))
    pos = ("tight (little cushion)" if hy["pctile"] < 25 else "wide (default risk priced)"
           if hy["pctile"] > 75 else "mid-range")
    comp = ("compressed: HY outperforming, risk appetite strong" if ratio["level"] < ratio["avg"] * 0.95
            else "decompressing: moving up in quality" if ratio["level"] > ratio["avg"] * 1.05
            else "in line with its 3Y average")
    text = (f"<p>US HY sits at the <b>{fc._ord(hy['pctile'])}</b> and IG at the <b>{fc._ord(ig['pctile'])}"
            f"</b> percentile of their 3Y range: valuations are <b>{pos}</b>.</p>"
            f"<p>Momentum (CDX/iTraxx cash proxies): HY {hy['d3m']:+.0f} bp, IG {ig['d3m']:+.0f} bp, "
            f"Euro HY {eh['d3m']:+.0f} bp over 3M.</p>"
            f"<p>HY/IG ratio <b>{ratio['level']:.1f}x</b> vs {ratio['avg']:.1f}x 3Y average – {comp}.</p>")
    return (f'<div class="sx-card"><div class="k">Credit</div>'
            f'<div style="margin:6px 0">{badge(lbl, kind)}</div><div class="fc-kv">{kv}</div>{text}</div>')


def fx_card(ov: dict) -> str:
    f = ov["fx"]
    kind = "bull" if f["dxy_1m"] > 1 else "bear" if f["dxy_1m"] < -1 else "mixed"
    lbl = "USD STRENGTHENING" if kind == "bull" else "USD WEAKENING" if kind == "bear" else "USD RANGE-BOUND"
    rdiff = "n/a" if pd.isna(f["real_diff"]) else f"{f['real_diff']:+.2f}%"
    kv = (f"<span>DXY</span><b>{f['dxy']:.2f} · {spct(f['dxy_1m'])} 1M · {spct(f['dxy_3m'])} 3M</b>"
          f"<span>EURUSD</span><b>{f['eurusd']:.4f} · {spct(f['eurusd_1m'])} 1M</b>"
          f"<span>USDJPY</span><b>{f['usdjpy']:.2f} · {spct(f['usdjpy_1m'])} 1M</b>"
          f"<span>US − DE 2Y</span><b>{bp(f['us_de_2y'])} ({f['d_us_de_2y']:+.0f} bp 3M)</b>"
          f"<span>US − DE 10Y real</span><b>{rdiff}</b>")
    aligned = (pd.notna(f["d_us_de_2y"]) and pd.notna(f["dxy_3m"])
               and np.sign(f["d_us_de_2y"]) == np.sign(f["dxy_3m"]))
    driver = ("<b>rate-driven</b>: the dollar is moving with the US–German 2Y differential"
              if aligned else "<b>not rate-driven</b>: the dollar moves against the 2Y "
              "differential (risk sentiment, flows or positioning dominate)")
    corr = ("" if pd.isna(f["corr"]) else
            f" Six-month correlation of EURUSD with the DE−US 2Y spread: <b>{f['corr']:+.2f}</b>.")
    text = (f"<p>Dollar dynamics are {driver}.{corr}</p>"
            f"<p>Nominal 2Y spread {f['us_de_2y']:.0f} bp and real 10Y gap "
            f"{rdiff} "
            f"{'still favour the USD on carry' if f['us_de_2y'] > 50 else 'offer the USD little carry edge'}; "
            f"DXY at the {fc._ord(f['dxy_pctile'])} percentile of its 3Y range.</p>")
    return (f'<div class="sx-card"><div class="k">FX</div>'
            f'<div style="margin:6px 0">{badge(lbl, kind)}</div><div class="fc-kv">{kv}</div>{text}</div>')


# --------------------------------------------------------------------------
# Block B · macro → FICC link
# --------------------------------------------------------------------------
def _sig_bar(f: float) -> str:
    w = abs(f) * 50
    side = f"left:50%;width:{w:.0f}%" if f >= 0 else f"right:50%;width:{w:.0f}%"
    return f'<div class="sx-sig"><span style="{side};background:{POS if f >= 0 else NEG}"></span></div>'


def _n(v, nd=1, suf="") -> str:
    return "–" if v is None or pd.isna(v) else f"{v:,.{nd}f}{suf}"


def macro_tiles(rd: dict, s: dict) -> str:
    tiles = [
        ("Inflation · CPI / core", f"{_n(rd['cpi'])}% / {_n(rd['core'])}%",
         f"wages {_n(rd['wages'])}% YoY", "inflation"),
        ("Growth · GDP YoY", f"{_n(rd['gdp'])}%", f"PMI mfg {_n(rd['pmi_m'])} · svc {_n(rd['pmi_s'])}",
         "growth"),
        ("Unemployment", f"{_n(rd['une'])}%", f"{_n(rd['d_une'], 2)} pp over 6M", "labour"),
        ("Fiscal balance · debt", f"{_n(rd['deficit'])}% GDP", f"debt {_n(rd['debt'], 0)}% GDP (IMF {macro_store.YEAR})",
         "fiscal"),
        ("Brent (3M change)", f"{_n(rd['brent_3m'])}%", "oil & commodities", "oil"),
        ("Real policy rate", f"{_n(rd['real'])}%", f"policy {_n(rd['policy'], 2)}% − core CPI", "policy"),
    ]
    out = "".join(
        f'<div class="sx-tile" title="{esc(fc.MACRO_LABEL[k])} signal {s[k]:+.2f}">'
        f'<div class="k">{esc(t)}</div><div class="v">{v}</div><div class="d">{esc(d)}</div>'
        f'{_sig_bar(s[k])}</div>' for t, v, d, k in tiles)
    return f'<div class="sx-grid">{out}</div>'


def transmission_heatmap(tm: pd.DataFrame, econ: str) -> go.Figure:
    z = pd.concat([tm, tm.sum().to_frame("NET").T])
    labels = [fc.MACRO_LABEL[k] for k in tm.index] + ["NET IMPACT"]
    zv = z.values.astype(float)
    fig = go.Figure(go.Heatmap(
        z=zv, x=[fc.SEG_LABEL[c] for c in z.columns], y=labels, zmid=0, zmin=-1.2, zmax=1.2,
        colorscale=[[0, NEG], [0.5, "#161a20"], [1, POS]],
        text=[[f"{v:+.2f}" for v in row] for row in zv], texttemplate="%{text}",
        textfont=dict(size=10),
        hovertemplate="%{y} → %{x}: %{z:+.2f}<br>(+ = supportive for the holder)<extra></extra>",
        colorbar=dict(thickness=8, len=0.8, title="")))
    fig.add_shape(type="line", xref="paper", yref="y", x0=0, x1=1, y0=len(tm) - 0.5,
                  y1=len(tm) - 0.5, line=dict(color="#e5e7eb", width=1))
    fig.update_layout(
        template=TEMPLATE, height=380, margin=dict(l=10, r=10, t=36, b=10),
        title=dict(text=f"Macro transmission matrix · {econ} · contribution = β × signal",
                   x=0, font=dict(size=12)),
        xaxis=dict(side="top", tickfont=dict(size=10)), yaxis=dict(autorange="reversed"))
    return fig


CHANNELS = [
    ("Inflation & wages → front end & breakevens", "inflation", ("front", "be"),
     lambda r: f"CPI {_n(r['cpi'])}%, core {_n(r['core'])}%, wages {_n(r['wages'])}%"),
    ("Growth / PMI → HY vs IG & 2s10s", "growth", ("hy", "ig", "steep"),
     lambda r: f"GDP {_n(r['gdp'])}%, PMI mfg {_n(r['pmi_m'])} / svc {_n(r['pmi_s'])}"),
    ("Deficits & issuance → term premium & sovereign spreads", "fiscal", ("long", "sov"),
     lambda r: f"fiscal balance {_n(r['deficit'])}% of GDP, debt {_n(r['debt'], 0)}%"),
]


def channel_cards(tm: pd.DataFrame, s: dict, rd: dict) -> str:
    cards = []
    for title, var, segs, reading in CHANNELS:
        sig = s[var]
        state = fc.MACRO_TEXT[var][0 if sig >= 0 else 1]
        chips = "".join(
            f'<span class="sx-chip">{esc(fc.SEG_LABEL[g])} '
            f'<span class="{"sx-pos" if tm.loc[var, g] > 0 else "sx-neg" if tm.loc[var, g] < 0 else "sx-flat"}">'
            f'{tm.loc[var, g]:+.2f}</span></span>' for g in segs)
        cards.append(
            f'<div class="sx-card"><div class="k">{esc(title)}</div>'
            f'<p style="margin-top:6px"><b>{esc(reading(rd))}</b> → signal {sig:+.2f} '
            f'(<i>{esc(state)}</i>). {esc(fc.TRANSMISSION_TEXT[var])}</p>'
            f'<div class="k">Impact on FICC segments (β × signal)</div>'
            f'<div class="sx-chips">{chips}</div></div>')
    return f'<div class="fc-grid3">{"".join(cards)}</div>'


# --------------------------------------------------------------------------
# Block C · allocation table
# --------------------------------------------------------------------------
def allocation_html(alloc: pd.DataFrame) -> str:
    kind = {1: "ow", 0: "nt", -1: "uw"}
    rows, last_group = [], None
    for _, r in alloc.iterrows():
        if r["group"] != last_group:
            rows.append(f'<tr class="idx"><td class="l" colspan="6">{esc(r["group"].upper())}</td></tr>')
            last_group = r["group"]
        scores = (f'<div style="font-size:0.66rem;color:#5d646e;line-height:1.7">M {gauge(r["macro"])}<br>'
                  f'V {gauge(r["valuation"])}<br>Mo {gauge(r["momentum"])}</div>')
        rows.append(
            f'<tr><td class="l name">{esc(r["segment"])}</td>'
            f'<td class="l">{badge(r["label"], kind[r["stance"]])}'
            f'<div class="sx-flat" style="font-size:0.66rem;margin-top:3px">composite '
            f'{r["composite"]:+.2f}</div></td>'
            f'<td class="l" style="white-space:normal;min-width:170px">{r["carry"]}</td>'
            f'<td class="l" style="min-width:140px">{pbar(r["val_pctile"])}'
            f'<div class="sx-flat" style="font-size:0.64rem">3Y pctile of {esc(r["val_label"])}</div></td>'
            f'<td class="l">{scores}</td>'
            f'<td class="l wrap">{esc(r["driver"])}</td></tr>')
    head = ('<th class="l">Asset class / segment</th><th class="l">Stance</th>'
            '<th class="l">Carry / yield</th><th class="l">Valuation percentile</th>'
            '<th class="l">Scores</th><th class="l">Macro & policy driver</th>')
    return (f'<div class="sx-wrap" style="overflow:auto"><table class="sx-table">'
            f'<thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>')


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------
def _fiscal(mk: dict, econ: str) -> tuple[float, float]:
    f = mk["fiscal"]
    if econ == "Eurozone":
        return (fc.nanmean([f["balance"].get(c) for c in EA_FISCAL]),
                fc.nanmean([f["debt"].get(c) for c in EA_FISCAL]))
    return f["balance"].get(econ, np.nan), f["debt"].get(econ, np.nan)


def load_engine() -> dict:
    """Everything the 3 blocks need – recomputed whenever the shared caches are refreshed."""
    gm = global_macro.snapshot()           # shared Global Economy store
    M = gm["M"]
    mk = macro_store.load_ficc_market()
    try:
        brent = macro_store.load_market_drivers().get("brent")
    except Exception:  # noqa: BLE001
        brent = None
    brent_3m = fc.pct_chg(brent, fc.M3)
    A = {e: gm["assess"][e] for e in ECONS}
    sig = {e: fc.macro_signals(M[e], A[e], *_fiscal(mk, e), brent_3m) for e in ECONS}
    tms = {e: fc.transmission(sig[e]["signals"]) for e in ECONS}
    ov = fc.market_overview(mk, M)
    alloc = fc.allocation(mk, ov, sig, tms)
    return {"M": M, "A": A, "gm": gm, "mk": mk, "sig": sig, "tms": tms, "ov": ov,
            "alloc": alloc}


def render():
    st.markdown(SX_CSS + CSS, unsafe_allow_html=True)
    st.subheader("FICC macro link & allocation engine")
    with st.spinner("Loading Global Economy store & FICC market data (first load ≈1–2 min, "
                    "then cached)…"):
        eng = load_engine()
    A, ov = eng["A"], eng["ov"]

    # ---- A ------------------------------------------------------------------------
    eco = eng["gm"]["economies"]
    regimes = " · ".join(f"{e}: <b>{esc(A[e]['regime'])}</b> ({eco[e]['strength']:.0f}/100, "
                         f"{esc(eco[e]['cb'])} {esc(eco[e]['cb_stance'])})" for e in ECONS)
    st.markdown(f'<div class="sx-card" style="margin-bottom:8px"><span class="k">FICC market overview'
                f'</span>&nbsp;&nbsp;Global Economy regimes – {regimes}</div>',
                unsafe_allow_html=True)
    st.markdown(f'<div class="fc-grid3">{rates_card(ov)}{credit_card(ov)}{fx_card(ov)}</div>',
                unsafe_allow_html=True)
    st.caption("Curve regime = 1M change of 2s10s and 2Y (bull/bear steepening/flattening). "
               "Restriction = policy rate − core CPI (Global Economy). Percentiles over the last "
               "3 years. Credit = ICE BofA OAS (FRED), used as CDX/iTraxx proxies. Real 10Y "
               "differential = US TIPS 10Y − (Bund 10Y − euro-area core HICP).")

    # ---- B ------------------------------------------------------------------------
    st.subheader("Macro-to-FICC link")
    econ = st.segmented_control("Economy", list(ECONS), default="United States",
                                key="ficc_econ") or "United States"
    s, rd, tm = eng["sig"][econ]["signals"], eng["sig"][econ]["readings"], eng["tms"][econ]
    left, right = st.columns([1, 1.5], gap="medium")
    with left:
        st.markdown(
            f'<div class="sx-card" style="margin-bottom:8px"><div class="k">Global Economy · '
            f'{esc(econ)}</div><div style="margin:6px 0">{badge(rd["regime"].upper(), A[econ]["kind"])}'
            f'</div><p>Growth momentum {A[econ]["g_score"]:+.2f} · inflation momentum '
            f'{A[econ]["i_score"]:+.2f}. Signals in [−1, +1] (bar under each tile, + = variable '
            f'running hot / rising).</p></div>', unsafe_allow_html=True)
        st.markdown(macro_tiles(rd, s), unsafe_allow_html=True)
    with right:
        st.plotly_chart(transmission_heatmap(tm, econ), width="stretch", key="ficc_tm")
    st.markdown(channel_cards(tm, s, rd), unsafe_allow_html=True)
    st.caption("+ (cyan) = supportive for the holder of the segment (yields / spreads lower, "
               "breakevens wider, curve steeper, currency stronger); − (red) = adverse. "
               "Sensitivities β are static rules of thumb (core/ficc.py, BETA). Fiscal: IMF WEO "
               "general-government balance and gross debt for the current year (euro area = "
               "average of Germany, France, Italy).")

    # ---- C ------------------------------------------------------------------------
    st.subheader("Tactical FICC allocation")
    safe("FICC allocation")(render_allocation)(eng["alloc"])


def render_allocation(alloc: pd.DataFrame):
    ow = alloc.loc[alloc["stance"] == 1, "segment"].tolist()
    uw = alloc.loc[alloc["stance"] == -1, "segment"].tolist()
    st.markdown(
        f'<div class="sx-card" style="margin-bottom:8px">{badge("OVERWEIGHT", "ow")} '
        f'<b>{esc(", ".join(ow) or "none")}</b><br><div style="height:6px"></div>'
        f'{badge("UNDERWEIGHT", "uw")} <b>{esc(", ".join(uw) or "none")}</b></div>',
        unsafe_allow_html=True)
    st.markdown(allocation_html(alloc), unsafe_allow_html=True)
    with st.expander("Methodology · FICC allocation engine"):
        w = fc.WEIGHTS
        st.markdown(
            f"- **Macro (M, −2..+2)**: net transmission of the Global Economy variables to the "
            f"segment (Block B, Σ β × signal) for the relevant economy; sovereign spreads add the "
            f"issuer's IMF fiscal balance / debt; FX uses the relative macro of the two "
            f"economies, the 3M change of the US–DE 2Y spread and a safe-haven term "
            f"(JPY, CHF, USD) when global growth slows; JGBs include a BoJ-normalisation penalty.\n"
            f"- **Valuation (V, −2..+2)**: 3-year percentile — high yield / wide spread = cheap "
            f"(+); for currencies, a strong level vs its 3Y range = expensive (−).\n"
            f"- **Momentum (Mo, −2..+2)**: 3M change — yields / spreads falling (+), currency "
            f"appreciating (+).\n"
            f"- **Composite** = {w['macro']:.0%} M + {w['valuation']:.0%} V + "
            f"{w['momentum']:.0%} Mo (re-weighted if missing). **OVERWEIGHT** ≥ +{fc.THRESHOLD}, "
            f"**UNDERWEIGHT** ≤ −{fc.THRESHOLD}.\n"
            "- Euro IG has no free OAS: valuation uses the US IG percentile and momentum the "
            "Euro HY OAS (flagged *proxy*).\n\n"
            "Every input comes from the shared store: **Refresh data** reloads Global Economy "
            "and market data and recomputes all scores and badges. Rules-based illustration, "
            "**not investment advice**.")
