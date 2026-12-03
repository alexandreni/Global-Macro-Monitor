"""Commodities › Major Cryptos sub-tab (UI). Data & analytics: core/cmd_alloc.py.

Block A  market table (last, 1D/1W/1M/YTD/1Y, market cap, 30D vol, 6M sparkline)
Block B  interactive price chart + ETH/BTC or BTC/Gold ratio (history mean ±1σ)
Block C  BTC vs US real yields / liquidity overlay + digital-asset news

`kit` carries the page helpers of views/commodity.py (gold series, window control, cut,
chart style, news panel, pct cell) so the look stays identical to the other desks.
"""
from __future__ import annotations

import html

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from core import cmd_alloc as ca
from core.analytics import perf_stats
from core.ui import GREY, safe, sparkline

POS, NEG = "#38BDF8", "#F87171"
COIN_COLOR = {"BTC": "#f5a524", "ETH": "#a78bfa", "SOL": "#14b8a6", "BNB": "#eab308",
              "XRP": "#94a3b8", "AVAX": "#f87171", "LINK": "#3b82f6", "IBIT": "#f5a524"}
CRYPTO_WINDOWS = ["1M", "3M", "6M", "YTD", "1Y", "3Y"]
OVERLAYS = {
    "US 10Y real yield (TIPS)": ("real10", "%", True),
    "Fed net liquidity (WALCL − TGA − RRP)": ("net_liq", "USD tn", False),
    "G3 central-bank balance sheets": ("g3", "USD tn", False),
    "US M2 money supply": ("m2", "USD tn", False),
}


def esc(x) -> str:
    return html.escape("" if x is None else str(x))


def fmt_px(v) -> str:
    if v is None or pd.isna(v):
        return "–"
    return f"{v:,.2f}" if v >= 10 else f"{v:,.4f}"


def fmt_cap(v) -> str:
    if v is None or pd.isna(v) or v <= 0:
        return '<span class="flat">–</span>'
    return f"${v / 1e12:,.2f}T" if v >= 1e12 else f"${v / 1e9:,.1f}B"


# --------------------------------------------------------------------------
# Block A · market table
# --------------------------------------------------------------------------
@safe("Major cryptos table")
def market_table(kit):
    caps = ca.crypto_mcaps()
    head = ("<tr style='height:34px'><th class='l'>Asset / ticker</th><th>Last (USD)</th>"
            "<th>1D %</th><th>1W %</th><th>1M %</th><th>YTD %</th><th>1Y %</th>"
            "<th>Market cap</th><th>30D vol</th><th class='l'>6M</th></tr>")
    body, dates = [], []
    for name, tk, code in ca.CRYPTO:
        s = ca.crypto(code)
        p = perf_stats(s)
        if pd.isna(p["Last"]):
            continue
        dates.append(s.index[-1])
        trend = s[s.index >= s.index[-1] - pd.DateOffset(months=6)]
        up = len(trend) > 1 and trend.iloc[-1] >= trend.iloc[0]
        vol = ca.realised_vol(s, 30, code in ca.ETF)
        sub = "spot ETF · NASDAQ" if code in ca.ETF else "spot · USD"
        body.append(
            f"<tr><td class='l name'>{esc(name)}<br><span class='muted' style='font-weight:400;"
            f"font-size:0.72rem'>{esc(tk)} · {sub}</span></td>"
            f"<td><b>{fmt_px(p['Last'])}</b></td>"
            + "".join(f"<td>{kit.pct_cell(p[k + ' %'])}</td>" for k in ("1D", "1W", "1M", "YTD", "1Y"))
            + f"<td>{fmt_cap(caps.get(code))}</td>"
            f"<td>{'–' if pd.isna(vol) else f'{vol:.0f}%'}</td>"
            f"<td class='l'><div class='spark' style='min-width:64px'>"
            f"{sparkline(trend, up, w=90, h=34)}</div></td></tr>")
    if not body:
        st.info("Crypto prices unavailable (Yahoo Finance).")
        return
    st.markdown(f'<div class="gmm-table-wrap"><table class="gmm-table gmm-cmd" style="min-width:0">'
                f"<thead>{head}</thead><tbody>{''.join(body)}</tbody></table></div>",
                unsafe_allow_html=True)
    coins = caps.drop(labels=list(ca.ETF), errors="ignore").dropna()
    dom = (f" BTC share of the listed coins' market cap: {coins.get('BTC', np.nan) / coins.sum():.0%}."
           if len(coins) and pd.notna(coins.get("BTC")) else "")
    st.caption(f"Last print {max(dates):%d %b %Y}. Coins trade 24/7 (1D = last vs previous "
               f"UTC daily close); IBIT is the iShares spot-bitcoin ETF (US hours). 30D vol = "
               f"annualised realised volatility of daily log returns (√365, √252 for IBIT). "
               f"Market caps from Yahoo quotes (refreshed every 12 h; IBIT has none).{dom}")


# --------------------------------------------------------------------------
# Block B · price chart + relative ratios
# --------------------------------------------------------------------------
def _cut(s: pd.Series, win: str, kit) -> pd.Series:
    return kit.cut(s, win)


@safe("Crypto price chart")
def price_chart(kit, code: str, win: str):
    full = ca.crypto(code)
    s = _cut(full, win, kit)
    if s.empty:
        st.info(f"{code}: no data.")
        return
    color = COIN_COLOR.get(code, POS)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=s.index, y=s.values, mode="lines", name=code,
                             line=dict(color=color, width=2), fill="tozeroy",
                             fillcolor="rgba(245,165,36,0.05)",
                             hovertemplate="%{y:,.2f}<extra></extra>"))
    for n, dash in ((50, "dot"), (200, "dash")):
        ma = _cut(full.rolling(n).mean(), win, kit).dropna()
        if len(ma):
            fig.add_trace(go.Scatter(x=ma.index, y=ma.values, mode="lines", name=f"{n}D MA",
                                     line=dict(color=GREY, width=1, dash=dash),
                                     hovertemplate="%{y:,.2f}<extra></extra>"))
    lo, hi = s.min(), s.max()
    fig.update_yaxes(range=[lo - (hi - lo) * 0.1, hi + (hi - lo) * 0.1], title="USD")
    chg = (s.iloc[-1] / s.iloc[0] - 1) * 100
    st.plotly_chart(kit.style(fig, f"<b>{ca.CRYPTO_NAME[code]}</b> · {fmt_px(s.iloc[-1])} "
                                   f"<span style='color:{POS if chg >= 0 else NEG}'>"
                                   f"({chg:+.1f}% over {win})</span>"),
                    width="stretch", key="cr_price")


def ratio_series(kind: str, kit) -> pd.Series:
    if kind == "ETH / BTC":
        return (ca.crypto("ETH") / ca.crypto("BTC")).dropna()
    gold = kit.gold()
    btc = ca.crypto("BTC")
    if gold.empty or btc.empty:
        return pd.Series(dtype=float)
    return (btc.reindex(gold.index) / gold).dropna()      # gold trading days


@safe("Crypto ratios")
def ratio_chart(kit, kind: str, win: str):
    full = ratio_series(kind, kit)
    if full.empty:
        st.info("Ratio unavailable.")
        return
    s = _cut(full, win, kit)
    mu, sd = full.mean(), full.std()
    yrs = (full.index[-1] - full.index[0]).days / 365.25
    fig = go.Figure()
    fig.add_hrect(y0=mu - sd, y1=mu + sd, fillcolor="rgba(59,130,246,0.07)", line_width=0)
    fmt = ".4f" if kind == "ETH / BTC" else ".1f"
    fig.add_trace(go.Scatter(x=s.index, y=s.values, mode="lines", name=kind,
                             line=dict(color="#c99700", width=1.8),
                             hovertemplate=f"%{{y:{fmt}}}<extra></extra>"))
    fig.add_hline(y=mu, line=dict(color=GREY, width=1, dash="dot"),
                  annotation_text=f"{yrs:.0f}Y avg {mu:{fmt}}", annotation_position="top left",
                  annotation_font=dict(size=11, color=GREY))
    z = (full.iloc[-1] - mu) / sd if sd else np.nan
    lo, hi = min(s.min(), mu - sd), max(s.max(), mu + sd)
    fig.update_yaxes(range=[lo - (hi - lo) * 0.08, hi + (hi - lo) * 0.08],
                     title="ETH per BTC" if kind == "ETH / BTC" else "oz of gold per BTC")
    st.plotly_chart(kit.style(fig, f"<b>{kind} ratio</b> · {full.iloc[-1]:{fmt}} "
                                   f"<span style='color:{GREY}'>(z = {z:+.1f})</span>",
                              legend=False), width="stretch", key="cr_ratio")
    if kind == "ETH / BTC":
        st.caption("Ether priced in bitcoin: a rising ratio signals rotation into altcoins "
                   "(higher risk appetite); a falling one, a flight to BTC quality. Band = mean "
                   f"±1σ over the last {yrs:.0f} years.")
    else:
        st.caption("Ounces of gold one bitcoin buys (‘digital gold’ vs physical gold). A rising "
                   "ratio means BTC outperforms gold as the store-of-value trade. Band = mean "
                   f"±1σ over the last {yrs:.0f} years (gold = COMEX front month).")


def chart_block(kit):
    st.subheader("Crypto chart & relative ratios")
    k1, k2, k3 = st.columns([1.3, 1.1, 1], gap="medium")
    codes = [c for _, _, c in ca.CRYPTO]
    code = k1.segmented_control("Asset", codes, default="BTC", key="cr_asset",
                                label_visibility="collapsed") or "BTC"
    win = k2.segmented_control("Window", CRYPTO_WINDOWS, default="1Y", key="cr_win",
                               label_visibility="collapsed") or "1Y"
    kind = k3.segmented_control("Ratio", ["ETH / BTC", "BTC / Gold"], default="ETH / BTC",
                                key="cr_ratio_kind", label_visibility="collapsed") or "ETH / BTC"
    c1, c2 = st.columns([1.2, 1], gap="medium")
    with c1:
        price_chart(kit, code, win)
    with c2:
        ratio_chart(kit, kind, win)


# --------------------------------------------------------------------------
# Block C · liquidity & real-yield overlay + news
# --------------------------------------------------------------------------
def overlay_series(key: str) -> pd.Series:
    liq = ca.load_liquidity()
    if key == "g3":
        from core import global_macro
        return ca.g3_balance_sheets(global_macro.snapshot()["M"], liq)
    return liq.get(key, pd.Series(dtype=float))


@safe("BTC macro overlay")
def overlay_chart(kit):
    k1, k2, k3 = st.columns([1.6, 1, 0.9])
    label = k1.selectbox("Overlay", list(OVERLAYS), key="cr_overlay",
                         label_visibility="collapsed")
    key, unit, is_rate = OVERLAYS[label]
    win = k2.segmented_control("Window", ["1Y", "3Y", "5Y"], default="3Y", key="cr_ov_win",
                               label_visibility="collapsed") or "3Y"
    invert = k3.toggle("Invert rhs", value=is_rate, key=f"cr_inv_{key}",
                       help="Inverted axis: the overlay moves with BTC when the usual "
                            "negative relation holds (lower real yields → higher BTC).")
    with st.spinner("Loading the Global Economy store…" if key == "g3" else "Loading…"):
        ov = overlay_series(key)
    btc = kit.cut(ca.crypto("BTC"), win)
    ov = kit.cut(ov.dropna(), win) if len(ov) else ov
    if btc.empty or ov.empty:
        st.info(f"{label}: data unavailable.")
        return
    # correlation of 4-week changes (weekly sampling): % for BTC, level change for rates
    wk_b = btc.resample("W-FRI").last()
    wk_o = ov.resample("W-FRI").last().ffill()
    d_b = np.log(wk_b).diff(4)
    d_o = wk_o.diff(4) if is_rate else np.log(wk_o).diff(4)
    both = pd.concat([d_b, d_o], axis=1).dropna()
    rho = both.corr().iloc[0, 1] if len(both) > 8 else np.nan
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=btc.index, y=btc.values, name="Bitcoin (lhs, log)",
                             mode="lines", line=dict(color="#f5a524", width=1.8),
                             hovertemplate="%{y:,.0f}<extra></extra>"), secondary_y=False)
    fig.add_trace(go.Scatter(x=ov.index, y=ov.values,
                             name=f"{label} (rhs{', inverted' if invert else ''})",
                             mode="lines", line=dict(color=POS, width=1.5, dash="dot"),
                             hovertemplate=f"%{{y:,.2f}} {unit}<extra></extra>"),
                  secondary_y=True)
    fig.update_yaxes(type="log", title_text="BTC (USD)", secondary_y=False)
    fig.update_yaxes(title_text=unit, secondary_y=True, showgrid=False,
                     autorange="reversed" if invert else True)
    rtxt = "n/a" if pd.isna(rho) else f"{rho:+.2f}"
    st.plotly_chart(kit.style(fig, f"<b>Bitcoin vs {label}</b> · ρ(4W changes, {win}) = {rtxt}",
                              height=430), width="stretch", key="cr_overlay_fig")
    last_v = ov.iloc[-1]
    d3 = ca.chg(ov, 3) * 100 if is_rate else ca.pct(ov, 3)
    move = (f"{d3:+.0f} bp" if is_rate else f"{d3:+.1f}%") if pd.notna(d3) else "n/a"
    if pd.isna(rho) or abs(rho) <= 0.15:
        read = "weak over this window: crypto-specific flows dominate"
    elif is_rate:
        read = ("negative, as expected: falling real yields coincide with BTC gains (a "
                "long-duration, non-yielding asset)" if rho < 0 else
                "positive: BTC currently rises with real yields (growth / risk-on driver dominates)")
    else:
        read = ("positive: BTC moves with liquidity" if rho > 0 else
                "negative: BTC is currently moving against liquidity")
    st.caption(f"Last {label.split(' (')[0]}: {last_v:,.2f} {unit} ({move} over 3M). Correlation "
               f"of 4-week changes is {read}. Sources: Yahoo Finance (BTC-USD), FRED (DFII10, "
               f"WALCL, WTREGEN, RRPONTSYD, M2SL, DEXUSEU, DEXJPUS), Global Economy store (Fed / "
               f"ECB / BoJ total assets). Two y-axes: compare direction, not levels.")


def liquidity_block(kit):
    st.subheader("Liquidity & real yields overlay")
    c1, c2 = st.columns([2.1, 1], gap="medium")
    with c1:
        overlay_chart(kit)
    with c2:
        kit.news_panel("Top news · Digital assets · Yahoo Finance",
                       ("bitcoin price", "ethereum", "crypto market", "bitcoin ETF flows",
                        "stablecoin regulation", "solana"),
                       ("BTC-USD", "ETH-USD", "IBIT"))


def render(kit):
    st.subheader("Major cryptos")
    with st.spinner("Loading crypto prices…"):
        ca.load_crypto()
    market_table(kit)
    chart_block(kit)
    liquidity_block(kit)
