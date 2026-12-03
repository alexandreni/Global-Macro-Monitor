"""Equity › Sectors sub-tab (UI only). Analytics: core/sectors.py · macro data: core/macro_store.py.

Rendered progressively: A (performance, fast) → B (macro link, Global Economy store) →
forward P/Es (slow on the first load, cached 12h) → A re-rendered with P/E → C (allocation).
"""
from __future__ import annotations

import html

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import data, global_macro, macro_store
from core import sectors as sx
from core.ui import TEMPLATE, safe

POS, NEG, AMBER, MUTED = "#38BDF8", "#F87171", "#F5A524", "#8B929C"

CSS = """
<style>
.sx-wrap { background:#0A0B0D; border:1px solid #1F242D; border-radius:3px; }
.sx-table { width:100%; border-collapse:separate; border-spacing:0; font-size:0.78rem;
            font-variant-numeric:tabular-nums; color:#d4d7dc; }
.sx-table th { position:sticky; top:0; background:#111318; color:#8b929c; font-weight:600;
               font-size:0.64rem; letter-spacing:0.1em; text-transform:uppercase;
               padding:8px 10px; text-align:right; white-space:nowrap;
               border-bottom:1px solid #1F242D; }
.sx-table th.hz { color:#38BDF8; }
.sx-table td { padding:6px 10px; border-bottom:1px solid #15181e; text-align:right;
               white-space:nowrap; }
.sx-table th.l, .sx-table td.l { text-align:left; }
.sx-table tr:hover td { background:#13171d; }
.sx-table tr.idx td { background:#0e1116; color:#e5e7eb; font-weight:700;
                      border-bottom:1px solid #1F242D; }
.sx-table td.name { color:#e5e7eb; font-weight:600; }
.sx-table td.hz { background:rgba(56,189,248,0.05); }
.sx-table td.wrap { white-space:normal; color:#b4bac2; line-height:1.45; min-width:320px; }
.sx-pos { color:#38BDF8; } .sx-neg { color:#F87171; } .sx-flat { color:#8b929c; }
.sx-tag { display:inline-block; font-size:0.56rem; font-weight:700; letter-spacing:0.08em;
          border-radius:2px; padding:0 5px; margin-left:6px; vertical-align:middle;
          border:1px solid #2a3038; color:#8b929c; }
.sx-tag.Cyclical { color:#f5a524; border-color:rgba(245,165,36,0.4); }
.sx-tag.Defensive { color:#a78bfa; border-color:rgba(167,139,250,0.4); }
.sx-tag.Growth { color:#38BDF8; border-color:rgba(56,189,248,0.4); }
.sx-bar { position:relative; height:12px; min-width:150px; background:#12151a;
          border-radius:2px; }
.sx-bar .mid { position:absolute; left:50%; top:-2px; bottom:-2px; width:1px; background:#3a414b; }
.sx-bar .fill { position:absolute; top:2px; bottom:2px; border-radius:1px; }
.sx-bar .fill.pos { background:#38BDF8; } .sx-bar .fill.neg { background:#F87171; }
.sx-card { background:#0A0B0D; border:1px solid #1F242D; border-radius:3px; padding:12px 14px;
           font-size:0.78rem; color:#b4bac2; line-height:1.55; }
.sx-card b { color:#e5e7eb; }
.sx-card .k { font-size:0.62rem; color:#5d646e; text-transform:uppercase; letter-spacing:0.1em;
              font-weight:600; }
.sx-card p { margin:0 0 8px 0; }
.sx-badge { display:inline-block; padding:2px 9px; border-radius:2px; font-size:0.68rem;
            font-weight:700; letter-spacing:0.08em; border:1px solid; }
.sx-badge.bull { color:#38BDF8; background:rgba(56,189,248,0.10); border-color:rgba(56,189,248,0.45); }
.sx-badge.bear { color:#F87171; background:rgba(248,113,113,0.10); border-color:rgba(248,113,113,0.45); }
.sx-badge.mixed { color:#F5A524; background:rgba(245,165,36,0.08); border-color:rgba(245,165,36,0.4); }
.sx-badge.ow { color:#38BDF8; background:rgba(56,189,248,0.12); border-color:rgba(56,189,248,0.5); }
.sx-badge.nt { color:#c9a24a; background:rgba(245,165,36,0.06); border-color:#3a3424; }
.sx-badge.uw { color:#F87171; background:rgba(248,113,113,0.12); border-color:rgba(248,113,113,0.5); }
.sx-grid { display:grid; grid-template-columns:repeat(auto-fit, minmax(150px, 1fr)); gap:8px; }
.sx-tile { background:#0A0B0D; border:1px solid #1F242D; border-radius:3px; padding:8px 10px; }
.sx-tile .k { font-size:0.6rem; color:#5d646e; text-transform:uppercase; letter-spacing:0.1em;
              font-weight:600; }
.sx-tile .v { font-size:1.02rem; font-weight:700; color:#e5e7eb; margin-top:2px;
              font-variant-numeric:tabular-nums; }
.sx-tile .d { font-size:0.68rem; color:#8b929c; font-variant-numeric:tabular-nums; }
.sx-sig { height:4px; background:#1a1e25; border-radius:2px; margin-top:6px; position:relative; }
.sx-sig span { position:absolute; top:0; bottom:0; border-radius:2px; }
.sx-chips { margin-top:8px; display:flex; flex-wrap:wrap; gap:5px; }
.sx-chip { font-size:0.66rem; padding:1px 7px; border-radius:2px; border:1px solid #1F242D;
           background:#0e1116; font-variant-numeric:tabular-nums; }
.sx-gauge { display:inline-flex; gap:2px; margin-left:6px; vertical-align:middle; }
.sx-gauge i { width:6px; height:6px; border-radius:1px; background:#1F242D; display:inline-block; }
</style>
"""


def esc(x) -> str:
    return html.escape("" if x is None else str(x))


def pct(v, nd=2, suffix="%") -> str:
    if v is None or pd.isna(v):
        return '<span class="sx-flat">–</span>'
    cls = "sx-pos" if v > 0 else "sx-neg" if v < 0 else "sx-flat"
    return f'<span class="{cls}">{v:+.{nd}f}{suffix}</span>'


def badge(text: str, kind: str) -> str:
    return f'<span class="sx-badge {kind}">{esc(text)}</span>'


# --------------------------------------------------------------------------
# Block A · performance matrix & overview
# --------------------------------------------------------------------------
def sparkbar(v: float, vmax: float) -> str:
    if v is None or pd.isna(v) or not vmax:
        return '<div class="sx-bar"><span class="mid"></span></div>'
    w = min(abs(v) / vmax, 1) * 50
    side = f"left:50%;width:{w:.1f}%" if v >= 0 else f"right:50%;width:{w:.1f}%"
    return (f'<div class="sx-bar" title="{v:+.2f} pp"><span class="mid"></span>'
            f'<span class="fill {"pos" if v >= 0 else "neg"}" style="{side}"></span></div>')


def perf_table_html(perf: pd.DataFrame, universe: str, horizon: str,
                    pe: pd.Series | None, pe_note: str) -> str:
    u = sx.UNIVERSES[universe]
    cols = ["1D", "1W", "1M", "YTD", "1Y"]
    rel = f"rel_{horizon}"
    body = perf.drop(index="_index").sort_values(horizon, ascending=False, na_position="last")
    vmax = float(body[rel].abs().max()) if body[rel].notna().any() else 0.0
    head = ('<th class="l">Sector</th><th class="l">ETF proxy</th>'
            + "".join(f'<th class="{"hz" if c == horizon else ""}">{c} %</th>' for c in cols)
            + f'<th class="hz">Rel. strength vs index ({horizon})</th>'
            '<th class="l">Rotation</th><th>P/E fwd</th>')

    def pe_cell(key):
        v = pe.get(key, np.nan) if pe is not None else np.nan
        return f"{v:.1f}x" if pd.notna(v) else '<span class="sx-flat">…</span>' \
            if pe is None else '<span class="sx-flat">–</span>'

    ix = perf.loc["_index"]
    rows = [f'<tr class="idx"><td class="l">{esc(u["index"][0])}</td>'
            f'<td class="l">{esc(u["index"][1])}</td>'
            + "".join(f'<td class="{"hz" if c == horizon else ""}">{pct(ix[c])}</td>' for c in cols)
            + '<td class="hz">benchmark</td><td class="l"></td>'
            f'<td>{pe_cell("_index")}</td></tr>']
    for sec, r in body.iterrows():
        rows.append(
            f'<tr><td class="l name">{esc(sec)}<span class="sx-tag {r["group"]}">'
            f'{r["group"][:3].upper()}</span></td><td class="l sx-flat">{esc(r["etf"])}</td>'
            + "".join(f'<td class="{"hz" if c == horizon else ""}">{pct(r[c])}</td>' for c in cols)
            + f'<td class="hz"><b>{pct(r[rel], 2, " pp")}</b></td>'
            f'<td class="l">{sparkbar(r[rel], vmax)}</td><td>{pe_cell(sec)}</td></tr>')
    return (f'<div class="sx-wrap" style="overflow:auto"><table class="sx-table">'
            f'<thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'
            f'<div style="font-size:0.7rem;color:#5d646e;margin-top:6px">{esc(u["note"])} '
            f'Price returns (not dividend-adjusted), local currency. Rel. strength = sector − '
            f'index ({horizon}), pp. {esc(pe_note)}</div>')


def overview_html(rot: dict, horizon: str) -> str:
    if not rot:
        return '<div class="sx-card">No sector data.</div>'
    r = rot["ranked"]
    fmt = lambda names: ", ".join(f"<b>{esc(sx.SHORT[n])}</b> {pct(r[n], 1)}" for n in names)  # noqa: E731
    spread = rot["spread"]
    if rot["kind"] == "bull":
        read = ("Cyclicals are leading defensives: the market is pricing a firmer cycle "
                "(risk appetite, higher yields or reflation).")
    elif rot["kind"] == "bear":
        read = ("Defensives are outperforming cyclicals: a flight to quality / bond proxies "
                "consistent with growth worries or falling yields.")
    else:
        read = "No decisive cyclical-vs-defensive tilt: leadership is sector-specific."
    disp = {"high": "High dispersion: sector selection is a key source of alpha right now.",
            "moderate": "Moderate dispersion between sectors.",
            "low": "Low dispersion: sectors move together, macro / beta dominates."}
    tiles = "".join(
        f'<div class="sx-tile"><div class="k">{k}</div><div class="v">{pct(v, 2)}</div></div>'
        for k, v in (("Cyclicals", rot["cyc"]), ("Growth", rot["growth"]),
                     ("Defensives", rot["def"])))
    return (
        f'<div class="sx-card"><div class="k">Sector overview · {horizon}</div>'
        f'<div style="margin:6px 0 10px">{badge(rot["regime"].upper(), rot["kind"])}</div>'
        f'<p>{read}</p>'
        f'<p><span class="k">Leaders</span><br>{fmt(rot["leaders"])}</p>'
        f'<p><span class="k">Laggards</span><br>{fmt(rot["laggards"])}</p>'
        f'<div class="sx-grid" style="grid-template-columns:repeat(3,1fr);margin-bottom:8px">'
        f'{tiles}</div>'
        f'<p>Cyclicals − defensives: <b>{pct(spread, 2, " pp")}</b>. '
        f'Index {pct(rot["index"], 2)}; <b>{rot["breadth"]}/{rot["n"]}</b> sectors up, '
        f'<b>{rot["beat"]}/{rot["n"]}</b> beating the index.</p>'
        f'<p>Cross-sector dispersion σ = <b>{rot["dispersion"]:.2f} pp</b> '
        f'({rot["dispersion_lbl"]}). {disp[rot["dispersion_lbl"]]}</p></div>')


# --------------------------------------------------------------------------
# Block B · macro-to-sector link
# --------------------------------------------------------------------------
def _signal(f: float) -> str:
    w = abs(f) * 50
    col = POS if f >= 0 else NEG
    side = f"left:50%;width:{w:.0f}%" if f >= 0 else f"right:50%;width:{w:.0f}%"
    return f'<div class="sx-sig"><span style="{side};background:{col}"></span></div>'


def _num(v, nd=2, suf="") -> str:
    return "–" if v is None or pd.isna(v) else f"{v:,.{nd}f}{suf}"


def factor_tiles(rd: dict, f: dict, us: bool) -> str:
    def d(v, nd=0, suf=" bp"):
        return "" if v is None or pd.isna(v) else f"{v:+.{nd}f}{suf} 3M"
    tiles = [
        ("Policy rate · real", f'{_num(rd["policy"])}%', f'real {_num(rd["real_policy"], 1)}%', None),
        ("Curve 2s10s", f'{_num(rd["curve"], 0)} bp', d(rd["d_curve"]), "curve"),
        ("10Y yield" + (" · real" if us else ""), f'{_num(rd["y10"])}%',
         (d(rd["d10"]) + (f' · real {_num(rd["real10"])}%' if us else "")), "rates"),
        ("CPI · core" + (" · core PCE" if us else ""), f'{_num(rd["cpi"], 1)}% · {_num(rd["core"], 1)}%',
         f'core PCE {_num(rd["core_pce"], 1)}%' if us else "", "inflation"),
        ("GDP YoY · Mfg PMI", f'{_num(rd["gdp"], 1)}% · {_num(rd["pmi"], 1)}',
         f'services PMI {_num(rd["pmi_s"], 1)}', "growth"),
        ("Dollar index DXY", _num(rd["dxy"]), d(rd["d_dxy"], 1, "%"), "usd"),
        ("Brent", f'${_num(rd["brent"])}', d(rd["d_brent"], 1, "%"), "oil"),
        ("Copper", f'${_num(rd["copper"])}', d(rd["d_copper"], 1, "%"), "metals"),
        ("US HY OAS", f'{_num(rd["hy"])}%', d(rd["d_hy"]), "credit"),
    ]
    out = []
    for k, v, dd, fac in tiles:
        sig = _signal(f[fac]) if fac else ""
        title = (f' title="{esc(sx.FACTOR_LABEL[fac])} signal {f[fac]:+.2f}"' if fac else "")
        out.append(f'<div class="sx-tile"{title}><div class="k">{esc(k)}</div>'
                   f'<div class="v">{v}</div><div class="d">{esc(dd)}</div>{sig}</div>')
    return f'<div class="sx-grid">{"".join(out)}</div>'


CHANNELS = [
    ("Rates & curve", ("rates", "curve"),
     ["Financials", "Real Estate", "Utilities", "Information Technology"]),
    ("Inflation & commodities", ("inflation", "oil", "metals"),
     ["Energy", "Materials", "Consumer Staples", "Consumer Discretionary"]),
    ("PMI / growth cycle", ("growth", "credit"),
     ["Industrials", "Information Technology", "Materials", "Consumer Discretionary"]),
]


def channel_text(name: str, rd: dict, f: dict) -> str:
    if name == "Rates & curve":
        direction = ("rising" if f["rates"] > 0.15 else "falling" if f["rates"] < -0.15
                     else "range-bound")
        shape = ("steepening" if f["curve"] > 0.15 else "flattening / inverted"
                 if f["curve"] < -0.15 else "broadly stable")
        return (f"Yields are <b>{direction}</b> ({_num(rd['d10'], 0)} bp over 3M) and the "
                f"curve is <b>{shape}</b> ({_num(rd['curve'], 0)} bp). A steeper curve lifts "
                "bank NIMs; higher yields de-rate bond proxies (Real Estate, Utilities) and "
                "long-duration growth cash flows (Tech).")
    if name == "Inflation & commodities":
        return (f"Inflation momentum is <b>{'up' if f['inflation'] > 0.15 else 'down' if f['inflation'] < -0.15 else 'flat'}</b>"
                f" (CPI {_num(rd['cpi'], 1)}%, core {_num(rd['core'], 1)}%); Brent "
                f"{_num(rd['d_brent'], 1)}% and copper {_num(rd['d_copper'], 1)}% over 3M. "
                "Energy and Materials carry the commodity beta; Staples and Discretionary "
                "absorb input-cost and real-income pressure.")
    return (f"Manufacturing PMI at <b>{_num(rd['pmi'], 1)}</b> "
            f"({'expansion' if pd.notna(rd['pmi']) and rd['pmi'] >= 50 else 'contraction'}), "
            f"growth momentum {rd['g_score']:+.2f}. The PMI cycle drives Industrials and "
            "semiconductors (Tech); credit spreads "
            f"({_num(rd['d_hy'], 0)} bp over 3M) confirm or fade the cyclical signal.")


def channel_cards(rd: dict, f: dict, ms: pd.DataFrame) -> str:
    cards = []
    for name, facs, secs in CHANNELS:
        chips = "".join(
            f'<span class="sx-chip">{esc(sx.SHORT[s])} '
            f'{pct(ms.loc[s, list(facs)].sum(), 2, "")}</span>' for s in secs)
        cards.append(f'<div class="sx-card"><div class="k">{esc(name)}</div>'
                     f'<p style="margin-top:6px">{channel_text(name, rd, f)}</p>'
                     f'<div class="k">Impact on sectors (Σ β × signal)</div>'
                     f'<div class="sx-chips">{chips}</div></div>')
    return ('<div class="sx-grid" style="grid-template-columns:repeat(auto-fit,minmax(280px,1fr))">'
            + "".join(cards) + "</div>")


def sensitivity_heatmap(ms: pd.DataFrame) -> go.Figure:
    cols = sx.FACTORS + ["tilt"]
    z = ms[cols].reindex(sx.SECTORS)
    z["tilt"] = z["tilt"] * 0.6
    labels = [sx.FACTOR_LABEL[c] for c in sx.FACTORS] + ["Regime tilt"]
    zv = z.values.astype(float)
    fig = go.Figure(go.Heatmap(
        z=zv, x=labels, y=[sx.SHORT[s] for s in z.index], zmid=0, zmin=-1, zmax=1,
        colorscale=[[0, NEG], [0.5, "#161a20"], [1, POS]],
        text=[[f"{v:+.2f}" for v in row] for row in zv], texttemplate="%{text}",
        textfont=dict(size=10), hovertemplate="%{y} · %{x}: %{z:+.2f}<extra></extra>",
        colorbar=dict(thickness=8, len=0.8, title="")))
    fig.add_trace(go.Heatmap(  # macro score column
        z=ms["score"].reindex(sx.SECTORS).values.reshape(-1, 1).astype(float) / 2,
        x=["MACRO SCORE"], y=[sx.SHORT[s] for s in sx.SECTORS], zmid=0, zmin=-1, zmax=1,
        colorscale=[[0, NEG], [0.5, "#161a20"], [1, POS]], showscale=False,
        text=[[f"{v:+d}"] for v in ms["score"].reindex(sx.SECTORS)], texttemplate="<b>%{text}</b>",
        hovertemplate="%{y} · macro score %{text}<extra></extra>", xaxis="x2"))
    fig.update_layout(template=TEMPLATE, height=430, margin=dict(l=10, r=10, t=30, b=10),
                      title=dict(text="Macro sensitivity matrix · contribution = β × factor signal",
                                 x=0, font=dict(size=12)),
                      xaxis=dict(domain=[0, 0.86], side="top", tickfont=dict(size=10)),
                      xaxis2=dict(domain=[0.89, 1], side="top", tickfont=dict(size=10)),
                      yaxis=dict(autorange="reversed"))
    return fig


# --------------------------------------------------------------------------
# Block C · tactical allocation
# --------------------------------------------------------------------------
def gauge(score) -> str:
    if score is None or pd.isna(score):
        return '<span class="sx-flat">n/a</span>'
    s = int(score)
    col = POS if s > 0 else NEG if s < 0 else MUTED
    dots = "".join(
        f'<i style="background:{col if (s > 0 and 0 < k <= s) or (s < 0 and s <= k < 0) or (s == 0 and k == 0) else "#1F242D"}"></i>'
        for k in range(-2, 3))
    return f'<span style="color:{col};font-weight:700">{s:+d}</span><span class="sx-gauge">{dots}</span>'


def allocation_html(alloc: pd.DataFrame) -> str:
    kind = {1: "ow", 0: "nt", -1: "uw"}
    rows = "".join(
        f'<tr><td class="l name">{esc(r["sector"])}<span class="sx-tag {r["group"]}">'
        f'{r["group"][:3].upper()}</span><br><span class="sx-flat" style="font-size:0.68rem">'
        f'{esc(r["etf"])}</span></td>'
        f'<td class="l">{badge(r["label"], kind[r["stance"]])}</td>'
        f'<td>{gauge(r["macro"])}</td><td>{gauge(r["momentum"])}</td>'
        f'<td>{gauge(r["valuation"])}</td><td>{pct(r["composite"], 2, "")}</td>'
        f'<td class="l wrap">{esc(r["rationale"])}</td></tr>'
        for _, r in alloc.iterrows())
    head = ('<th class="l">Sector</th><th class="l">Stance</th><th>Macro score</th>'
            '<th>Momentum score</th><th>Valuation score</th><th>Composite</th>'
            '<th class="l">Key catalyst / rationale</th>')
    return (f'<div class="sx-wrap" style="overflow:auto"><table class="sx-table">'
            f'<thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table></div>')


# --------------------------------------------------------------------------
# Data helpers (cached in core.data / core.macro_store)
# --------------------------------------------------------------------------
def load_pe(universe: str) -> tuple[pd.Series, str]:
    """Aggregate forward P/E per sector from constituents; ETF trailing P/E as fallback."""
    u = sx.UNIVERSES[universe]
    pe, note = pd.Series(dtype=float), ""
    try:
        pe = sx.aggregate_forward_pe(data.constituent_valuations(u["key"]))
        note = ("P/E fwd = cap-weighted aggregate of constituents' forward P/E (Yahoo), "
                "Σ weight / Σ (weight / P/E).")
    except Exception as e:  # noqa: BLE001
        note = (f"No free {u['index'][0]} constituent list: P/E from the sector ETFs."
                if isinstance(e, ValueError) and "no free constituent" in str(e)
                else f"Constituent P/E unavailable ({type(e).__name__}).")
    missing = [s for s in [*sx.SECTORS, "_index"] if pd.isna(pe.get(s, np.nan))]
    if missing:
        etfs = {s: (u["etf"][s] if s != "_index" else u["index"][1]) for s in missing}
        try:
            q = data.yf_quotes(tuple(etfs.values()))
            filled = []
            for s, tk in etfs.items():
                v = q["forwardPE"].get(tk)
                v = v if v is not None and pd.notna(v) else q["trailingPE"].get(tk)
                if v is not None and pd.notna(v):
                    pe[s] = float(v)
                    filled.append(sx.SHORT.get(s, "index"))
            if filled:
                note += f" ETF P/E (trailing when no forward) for: {', '.join(filled)}."
        except Exception:  # noqa: BLE001
            note += " ETF P/E fallback unavailable (Yahoo rate limit?)."
    return pe, note


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------
def render():
    st.markdown(CSS, unsafe_allow_html=True)
    c1, c2 = st.columns([2.2, 1.6])
    universe = c1.segmented_control("Universe", list(sx.UNIVERSES), default="US / S&P 500",
                                    key="sx_univ") or "US / S&P 500"
    horizon = c2.segmented_control("Horizon", sx.HORIZONS, default="1M", key="sx_hz") or "1M"
    u = sx.UNIVERSES[universe]

    # ---- A. performance matrix & overview --------------------------------------
    st.subheader("Sector performance matrix · overview")
    tickers = tuple([*u["etf"].values(), u["index"][1]])
    try:
        close = sx.clean_prices(data.yf_close(tickers, period="2y", interval="1d"))
        perf = sx.sector_performance(close, universe)
    except Exception as e:  # noqa: BLE001
        st.warning(f"Sector prices unavailable ({type(e).__name__}: {e})")
        return
    rot = sx.rotation_summary(perf, horizon)
    c_tab, c_ov = st.columns([2.35, 1], gap="medium")
    with c_tab:
        table_slot = st.empty()
        table_slot.markdown(perf_table_html(perf, universe, horizon, None,
                                            "P/E fwd loading…"), unsafe_allow_html=True)
    with c_ov:
        st.markdown(overview_html(rot, horizon), unsafe_allow_html=True)

    # ---- B. macro-to-sector link -----------------------------------------------
    st.subheader(f"Macro-to-sector link · {u['economy']}")
    macro = None
    try:
        with st.spinner("Loading Global Economy data (shared store)…"):
            gm = global_macro.snapshot()
            drivers = macro_store.load_market_drivers()
            if u["economy"] in ("Japan", "China"):
                drivers = {**drivers, "local10y": macro_store.local_10y(u["economy"])}
        M, a = gm["M"], gm["assess"][u["economy"]]
        macro = sx.macro_factors(M[u["economy"]], a, drivers, universe)
        rd, f = macro["readings"], macro["factors"]
        ms = sx.macro_scores(f, rd["regime"], universe)
        o = gm["economies"][u["economy"]]
        rd["cb_line"] = (f'{o["cb"]} {o["cb_stance"]} · CPI {_num(o["infl_gap"], 1)} pp vs '
                         f'target · 2s10s {_num(o["curve_2s10s"], 0)} bp')
        render_macro(rd, f, ms, a, universe)
    except Exception as e:  # noqa: BLE001
        st.warning(f"Macro link unavailable ({type(e).__name__}: {e})")

    # ---- B2. sector rotation in the Growth × Inflation matrix ----------------------
    st.subheader("Sector rotation · Growth × Inflation matrix")
    safe("Sector rotation")(render_rotation)(perf, universe,
                                              macro["readings"]["regime"] if macro else None)

    # ---- P/E (slow first load) then A re-rendered ---------------------------------
    with st.spinner("Loading constituents' forward P/E (first load ≈1–2 min, then cached "
                    "12h)…"):
        pe, pe_note = load_pe(universe)
    table_slot.markdown(perf_table_html(perf, universe, horizon, pe, pe_note),
                        unsafe_allow_html=True)

    # ---- C. tactical allocation ---------------------------------------------------
    st.subheader("Tactical allocation engine")
    if macro is None:
        st.info("Allocation needs the macro regime (Block B).")
        return
    safe("Allocation")(render_allocation)(perf, pe, ms, macro["factors"], universe, rd)


def render_macro(rd: dict, f: dict, ms: pd.DataFrame, a: dict, universe: str):
    us = sx.UNIVERSES[universe]["economy"] == "United States"
    regime = rd["regime"]
    kind = {"Goldilocks": "bull", "Reflation": "mixed", "Stagflation": "bear"}.get(regime, "bear")
    g_word = ("accelerating" if rd["g_score"] > 0.15 else "decelerating"
              if rd["g_score"] < -0.15 else "stable")
    i_word = ("accelerating" if rd["i_score"] > 0.15 else "decelerating"
              if rd["i_score"] < -0.15 else "stable")
    left, right = st.columns([1, 2.2], gap="medium")
    left.markdown(
        f'<div class="sx-card" style="height:100%"><div class="k">Detected macro regime</div>'
        f'<div style="margin:8px 0">{badge(regime.upper(), kind)}</div>'
        f'<p>{esc(sx.REGIME_DESC[regime])}</p>'
        f'<p>Growth momentum <b>{g_word}</b> ({rd["g_score"]:+.2f}) · inflation momentum '
        f'<b>{i_word}</b> ({rd["i_score"]:+.2f}) · economic strength '
        f'<b>{_num(rd["strength"], 0)}/100</b>. {esc(rd.get("cb_line", ""))}.</p>'
        f'<div class="k">Source</div><p>Global Economy tab · {esc(sx.UNIVERSES[universe]["economy"])}'
        f' (shared global macro store, refreshed by “Refresh data”) + FRED / Yahoo market '
        f'drivers.</p>'
        f'</div>', unsafe_allow_html=True)
    right.markdown(factor_tiles(rd, f, us), unsafe_allow_html=True)
    st.write("")
    st.markdown(channel_cards(rd, f, ms), unsafe_allow_html=True)
    st.plotly_chart(sensitivity_heatmap(ms), width="stretch", key="sx_heat")
    st.caption("Factor signals in [−1, +1] (bar under each tile; + = factor rising): growth = "
               "Global Economy growth momentum & PMI vs 50; inflation = inflation momentum & "
               "core vs 2.5%; rates = 10Y change over 3M (±50 bp); curve = 2s10s level & 3M "
               "change (US only); dollar = DXY 3M % (Europe, Japan and China use exporter-"
               "positive dollar betas: a strong USD / weak EUR, JPY or CNY helps exporters); "
               "10Y = local benchmark (Bund for Europe, JGB / CGB via CNBC for Japan / China); "
               "oil / metals = Brent / copper 3M %; credit = US HY OAS 3M "
               "change (tightening = +). Contribution = sector β × signal; macro score = "
               "(Σ contributions + 0.6 × regime tilt) rounded to −2..+2.")


# --------------------------------------------------------------------------
# Block B2 · sector rotation in the Growth × Inflation matrix
# --------------------------------------------------------------------------
QUAD_COLOR = {"Goldilocks": "#38BDF8", "Reflation": "#F5A524", "Stagflation": "#F87171",
              "Slowdown / Contraction": "#A78BFA"}
QUAD_POS = {"Goldilocks": (1, -1), "Reflation": (1, 1), "Stagflation": (-1, 1),
            "Slowdown / Contraction": (-1, -1)}
GROUP_COLOR = {"Cyclical": "#F5A524", "Growth": "#38BDF8", "Defensive": "#A78BFA"}
TRAIL = 24


def _rgba(hex_: str, a: float) -> str:
    h = hex_.lstrip("#")
    return f"rgba({int(h[:2], 16)},{int(h[2:4], 16)},{int(h[4:], 16)},{a})"


def clock_chart(clock: pd.DataFrame, leaders: dict) -> go.Figure:
    trail = clock.tail(TRAIL)
    lim = float(np.nanmax(np.abs(trail[["d_growth", "d_inflation"]].values))) * 1.25
    lim = max(lim, 1.0)
    fig = go.Figure()
    for q, (sx_, sy) in QUAD_POS.items():
        fig.add_shape(type="rect", x0=0, x1=sx_ * lim, y0=0, y1=sy * lim, line_width=0,
                      fillcolor=_rgba(QUAD_COLOR[q], 0.07), layer="below")
        best = ", ".join(sx.SHORT[s] for s in leaders.get(q, ([], []))[0])
        fig.add_annotation(x=sx_ * lim * 0.97, y=sy * lim * 0.97, showarrow=False,
                           xanchor="right" if sx_ > 0 else "left",
                           yanchor="top" if sy > 0 else "bottom", align="right" if sx_ > 0 else "left",
                           text=(f"<b>{q.upper()}</b><br><span style='font-size:10px;color:#8b929c'>"
                                 f"{sx.QUAD_SHORT[q]}<br>best: {best or '–'}</span>"),
                           font=dict(size=11, color=QUAD_COLOR[q]))
    n = len(trail)
    fig.add_trace(go.Scatter(
        x=trail["d_growth"], y=trail["d_inflation"], mode="lines+markers",
        line=dict(color="#5d646e", width=2),
        marker=dict(size=8, color=[QUAD_COLOR[r] for r in trail["regime"]],
                    opacity=[0.25 + 0.75 * k / max(n - 1, 1) for k in range(n)],
                    line=dict(width=2, color="#0A0B0D")),
        customdata=np.stack([trail.index.strftime("%b %Y"), trail["regime"], trail["growth"],
                             trail["inflation"]], axis=-1),
        hovertemplate=("<b>%{customdata[0]}</b> · %{customdata[1]}<br>growth momentum "
                       "%{x:+.2f} pp (level %{customdata[2]:.1f}%)<br>inflation momentum "
                       "%{y:+.2f} pp (level %{customdata[3]:.1f}%)<extra></extra>"),
        showlegend=False))
    last = trail.iloc[-1]
    fig.add_trace(go.Scatter(
        x=[last["d_growth"]], y=[last["d_inflation"]], mode="markers+text",
        marker=dict(size=16, color=QUAD_COLOR[last["regime"]], line=dict(width=2, color="#e5e7eb")),
        text=[f"  {trail.index[-1]:%b %Y}"], textposition="middle right",
        textfont=dict(color="#e5e7eb", size=11), hoverinfo="skip", showlegend=False))
    fig.update_layout(
        template=TEMPLATE, height=430, margin=dict(l=10, r=10, t=36, b=10),
        title=dict(text=f"Macro clock · last {TRAIL} months", x=0, font=dict(size=12)),
        xaxis=dict(range=[-lim, lim], zeroline=True, zerolinecolor="#3a414b",
                   title="Growth momentum (Δ6M of activity YoY, pp) →", showgrid=False),
        yaxis=dict(range=[-lim, lim], zeroline=True, zerolinecolor="#3a414b",
                   title="Inflation momentum (Δ6M of CPI YoY, pp) →", showgrid=False))
    return fig


def regime_heatmap(stats: dict, current: str) -> go.Figure:
    ex, hit, months = stats["excess"], stats["hit"], stats["months"]
    order = ex[current].sort_values(ascending=False).index if current in ex else ex.index
    ex, hit = ex.loc[order], hit.loc[order]
    xlab = [f"{'▶ ' if q == current else ''}{q.split(' /')[0]}<br>"
            f"<span style='font-size:9px'>{months[q]} months</span>" for q in sx.QUADRANTS]
    zv = ex.values.astype(float)
    lim = float(np.nanmax(np.abs(zv))) if np.isfinite(zv).any() else 1.0
    custom = np.dstack([hit.values.astype(float),
                        np.tile(np.array(sx.QUADRANTS, dtype=object), (len(ex), 1))])
    fig = go.Figure(go.Heatmap(
        z=zv, x=xlab, y=[sx.SHORT[s] for s in ex.index], zmid=0, zmin=-lim, zmax=lim,
        colorscale=[[0, NEG], [0.5, "#161a20"], [1, POS]], customdata=custom,
        text=[["–" if np.isnan(v) else f"{v:+.1f}" for v in row] for row in zv],
        texttemplate="%{text}", textfont=dict(size=10),
        hovertemplate=("%{y} in %{customdata[1]}<br>excess return %{z:+.1f}% p.a. vs index"
                       "<br>beat the index in %{customdata[0]:.0f}% of months<extra></extra>"),
        colorbar=dict(thickness=8, len=0.8, title="% p.a.")))
    ci = sx.QUADRANTS.index(current) if current in sx.QUADRANTS else None
    if ci is not None:
        fig.add_shape(type="rect", xref="x", yref="paper", x0=ci - 0.5, x1=ci + 0.5, y0=0, y1=1,
                      line=dict(color="#e5e7eb", width=1.5))
    fig.update_layout(
        template=TEMPLATE, height=430, margin=dict(l=10, r=10, t=36, b=10),
        title=dict(text=f"Historical excess return vs index by regime · since "
                        f"{stats['since']:%Y}", x=0, font=dict(size=12)),
        xaxis=dict(side="top", tickfont=dict(size=10)), yaxis=dict(autorange="reversed"))
    return fig


def rotation_check_chart(chk: pd.DataFrame, regime: str) -> tuple[go.Figure, float]:
    rho = float(chk["expected"].rank().corr(chk["realised"].rank())) if len(chk) > 3 else np.nan
    fig = go.Figure()
    for grp, col in GROUP_COLOR.items():
        d = chk[chk["group"] == grp]
        if d.empty:
            continue
        fig.add_trace(go.Scatter(
            x=d["expected"], y=d["realised"], mode="markers+text", name=grp,
            text=[sx.SHORT[s] for s in d.index], textposition="top center",
            textfont=dict(size=10, color="#b4bac2"),
            marker=dict(size=11, color=col, line=dict(width=2, color="#0A0B0D")),
            hovertemplate=("<b>%{text}</b><br>historical in " + regime +
                           ": %{x:+.1f}% p.a.<br>last 3M vs index: %{y:+.2f} pp<extra></extra>")))
    fig.add_hline(y=0, line=dict(color="#3a414b", width=1))
    fig.add_vline(x=0, line=dict(color="#3a414b", width=1))
    fig.update_layout(
        template=TEMPLATE, height=400, margin=dict(l=10, r=10, t=36, b=10),
        title=dict(text=f"Is the rotation playing out? · Spearman ρ = "
                        f"{'n/a' if np.isnan(rho) else f'{rho:+.2f}'}", x=0, font=dict(size=12)),
        xaxis=dict(title=f"Expected: historical excess return in {regime} (% p.a.)",
                   zeroline=False),
        yaxis=dict(title="Realised: relative perf vs index, last 3M (pp)", zeroline=False),
        legend=dict(orientation="h", y=-0.18, x=0))
    return fig, rho


def cycdef_chart(ratio: pd.Series, clock: pd.DataFrame, years: int = 10) -> go.Figure:
    start = ratio.index[-1] - pd.DateOffset(years=years)
    r = ratio[ratio.index >= start]
    r = r / r.iloc[0] * 100
    fig = go.Figure()
    reg = clock["regime"][clock.index >= start]
    if len(reg):  # shade contiguous runs of the same regime
        runs = (reg != reg.shift()).cumsum()
        for _, seg in reg.groupby(runs):
            end = seg.index[-1] + pd.DateOffset(months=1)
            fig.add_vrect(x0=seg.index[0], x1=end, fillcolor=_rgba(QUAD_COLOR[seg.iloc[0]], 0.10),
                          line_width=0, layer="below")
        for q in sx.QUADRANTS:  # legend entries for the bands
            fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=q,
                                     marker=dict(size=10, symbol="square",
                                                 color=_rgba(QUAD_COLOR[q], 0.6))))
    fig.add_trace(go.Scatter(x=r.index, y=r.values, mode="lines", name="Cyclicals / Defensives",
                             line=dict(color="#e5e7eb", width=2),
                             hovertemplate="%{x|%b %Y}: %{y:.1f}<extra></extra>"))
    fig.add_hline(y=100, line=dict(color="#3a414b", width=1, dash="dot"))
    fig.update_layout(
        template=TEMPLATE, height=400, margin=dict(l=10, r=10, t=36, b=10), hovermode="x",
        title=dict(text="Cyclicals vs defensives (equal-weight, total return, rebased 100) · "
                        "background = macro regime", x=0, font=dict(size=12)),
        legend=dict(orientation="h", y=-0.12, x=0, font=dict(size=10)),
        yaxis=dict(title="relative index"))
    return fig


def rotation_text(clock: pd.DataFrame, stats: dict, leaders: dict, block_b: str | None,
                  rho: float, universe: str) -> str:
    cur = clock.iloc[-1]
    q = cur["regime"]
    best, worst = leaders[q]
    agree = ("" if not block_b else
             f" It <b>matches</b> the Block B regime ({esc(block_b)})." if block_b == q else
             f" Block B (level-based Global Economy assessment) reads <b>{esc(block_b)}</b>: "
             "the two disagree, so treat the quadrant call with caution.")
    if np.isnan(rho):
        play = ""
    elif rho > 0.3:
        play = (f"The market is <b>trading the regime</b>: sectors that historically lead in {q} "
                f"have outperformed over 3M (ρ = {rho:+.2f}).")
    elif rho < -0.3:
        play = (f"The market is <b>trading against the regime</b> (ρ = {rho:+.2f}): either it "
                "anticipates a regime change, or laggards offer catch-up potential.")
    else:
        play = (f"No clear link between the regime playbook and recent sector moves "
                f"(ρ = {rho:+.2f}): leadership is driven by sector-specific stories.")
    act, prc = sx.CLOCK_SERIES[universe]
    return (
        f'<div class="sx-card"><div class="k">Growth × Inflation quadrant · '
        f'{clock.index[-1]:%b %Y}</div>'
        f'<div style="margin:6px 0 8px">{badge(q.upper(), "mixed")}</div>'
        f'<p>Growth momentum <b>{cur["d_growth"]:+.2f} pp</b> (activity {cur["growth"]:.1f}% YoY), '
        f'inflation momentum <b>{cur["d_inflation"]:+.2f} pp</b> (CPI {cur["inflation"]:.1f}% YoY) '
        f'→ <b>{esc(sx.QUAD_SHORT[q])}</b>.{agree}</p>'
        f'<p><span class="k">Historically best in this quadrant</span><br>'
        + ", ".join(f"<b>{esc(sx.SHORT[s])}</b> {pct(stats['excess'].loc[s, q], 1, '%')}"
                    for s in best)
        + '<br><span class="k">Historically worst</span><br>'
        + ", ".join(f"<b>{esc(sx.SHORT[s])}</b> {pct(stats['excess'].loc[s, q], 1, '%')}"
                    for s in worst)
        + f'</p><p>{play}</p>'
        f'<div class="k">Data</div><p style="font-size:0.7rem">{esc(act)} · {esc(prc)}; sector '
        f'ETFs monthly total return since {stats["since"]:%Y}.</p></div>')


def render_rotation(perf: pd.DataFrame, universe: str, block_b_regime: str | None):
    u = sx.UNIVERSES[universe]
    with st.spinner("Loading macro & sector history…"):
        act, prc = macro_store.load_clock_inputs(u["economy"])
        monthly = sx.clean_prices(data.yf_close(tuple([*u["etf"].values(), u["index"][1]]),
                                                period="max", interval="1mo", adjusted=True))
    clock = sx.macro_clock(act, prc, sx.CLOCK_RATES.get(universe, (False, False)))
    if clock.empty:
        st.info("Not enough macro history for the growth × inflation matrix.")
        return
    stats = sx.regime_sector_stats(monthly, clock, universe)
    leaders = sx.regime_leaders(stats)
    current = clock["regime"].iloc[-1]
    chk = sx.rotation_check(stats, perf, current)
    fig_chk, rho = rotation_check_chart(chk, current)

    c1, c2, c3 = st.columns([1.25, 1.25, 1], gap="medium")
    c1.plotly_chart(clock_chart(clock, leaders), width="stretch", key="sx_clock")
    c2.plotly_chart(regime_heatmap(stats, current), width="stretch", key="sx_regime_heat")
    c3.markdown(rotation_text(clock, stats, leaders, block_b_regime, rho, universe),
                unsafe_allow_html=True)
    d1, d2 = st.columns([1, 1.4], gap="medium")
    d1.plotly_chart(fig_chk, width="stretch", key="sx_rot_check")
    ratio = sx.cyclical_defensive_ratio(monthly, universe)
    if len(ratio) > 12:
        d2.plotly_chart(cycdef_chart(ratio, clock), width="stretch", key="sx_cycdef")
    st.caption(
        "Quadrants: growth momentum = 6-month change of the 3-month average YoY growth of "
        "industrial production; inflation momentum = same on CPI/HICP (sign of each → "
        "quadrant). Excess returns = monthly sector ETF total return − index, averaged by "
        "quadrant (contemporaneous classification, annualised ×12). Equity markets lead the "
        "macro data, which are also published with a 1–2 month lag: this is descriptive, not "
        "a trading backtest (e.g. early-recovery rallies fall in the 'slowdown' quadrant). "
        "Europe ETFs are ICB supersector proxies (history since 2008); Japan uses TOPIX-17 "
        "ETFs (since 2008); China uses onshore A-share sector ETFs (2013–2017, Industrials and "
        "Utilities only since 2021), and its activity axis is the OECD leading indicator "
        "(trend-restored YoY) for lack of a free industrial-production index. The level-based "
        "Block B regime and this momentum-based quadrant can differ.")


def render_allocation(perf, pe, ms, factors, universe, rd):
    alloc = sx.allocation(perf, pe, ms, factors, universe)
    ow = alloc.loc[alloc["stance"] == 1, "sector"].map(sx.SHORT).tolist()
    uw = alloc.loc[alloc["stance"] == -1, "sector"].map(sx.SHORT).tolist()
    st.markdown(
        f'<div class="sx-card" style="margin-bottom:8px">'
        f'{badge("OVERWEIGHT", "ow")} <b>{esc(", ".join(ow) or "none")}</b>'
        f'&nbsp;&nbsp;·&nbsp;&nbsp;{badge("UNDERWEIGHT", "uw")} <b>{esc(", ".join(uw) or "none")}</b>'
        f'&nbsp;&nbsp;·&nbsp;&nbsp;Regime: <b>{esc(rd["regime"])}</b></div>',
        unsafe_allow_html=True)
    st.markdown(allocation_html(alloc), unsafe_allow_html=True)
    with st.expander("Methodology · tactical allocation engine"):
        w = sx.WEIGHTS
        st.markdown(
            f"- **Macro score (−2..+2)**: Σ (sector β × factor signal) + 0.6 × regime tilt, "
            f"from the Global Economy regime and market drivers (Block B).\n"
            f"- **Momentum score (−2..+2)**: cross-sectional z-scores of relative performance "
            f"vs the index over 1M (35%) and 3M (45%) and distance to the 200-day average (20%).\n"
            f"- **Valuation score (−2..+2)**: forward P/E premium vs an approximate long-run "
            f"average (static reference in `core/sectors.py`), ±12% per notch; cheaper = higher.\n"
            f"- **Composite** = {w['macro']:.0%} macro + {w['momentum']:.0%} momentum + "
            f"{w['valuation']:.0%} valuation (re-weighted if a score is missing). "
            f"**OVERWEIGHT** ≥ +0.55, **UNDERWEIGHT** ≤ −0.55, otherwise **NEUTRAL**.\n"
            "- Rationale = strongest macro driver in the direction of the call (with its "
            "transmission channel), plus valuation / momentum when material.\n\n"
            "Rules-based illustration generated from free data, **not investment advice**.")
