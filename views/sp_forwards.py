"""Smart Pricing · Forwards on FX, Single Equity and Index. UI only: models in
pricing/linear.py."""
import math
from datetime import date, timedelta

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from core.ui import BLUE, DIM, GREEN, TEMPLATE, safe
from pricing import linear as ln
from views.sp_common import (AMBER, ASSET_CLASSES, default_rate, kv_grid, pick_underlying,
                             price_card, tile_row)

CHART_H = 360


def render():
    st.caption("Outright forwards · FX (interest-rate parity) and Equity / Index "
               "(cost of carry)")
    asset = st.radio("Asset class (underlying)", ASSET_CLASSES, index=2, horizontal=True,
                     key="fw_asset")
    fx = asset == "FX"
    c_terms, c_mkt, c_out = st.columns([1, 1, 1.15], gap="medium")

    # ---- market -----------------------------------------------------------
    with c_mkt:
        st.markdown("### Underlying & market")
        u = pick_underlying(asset, "fw")
        base, quote, ccy, dec, step = u["base"], u["quote"], u["ccy"], u["dec"], u["step"]
        sdec = dec + 1 if fx else dec
        S = st.number_input("Spot S₀", 1e-6, 1e9, round(u["last"], sdec), step / (10 if fx
                                                                                  else 1),
                            format=f"%.{sdec}f", key=f"fw_spot_{u['ticker']}",
                            help="Default: Yahoo last close (editable)")
        a, b = st.columns(2)
        if fx:
            rd0, rd_src = default_rate(quote)
            rf0, rf_src = default_rate(base)
            r = a.number_input(f"{quote} rate r_d (%)", -5.0, 50.0, rd0, 0.01, format="%.3f",
                               key=f"fw_rd_{quote}",
                               help=f"Money-market (simple) rate for the tenor. Default: "
                                    f"{rd_src}")
            q = b.number_input(f"{base} rate r_f (%)", -5.0, 50.0, rf0, 0.01, format="%.3f",
                               key=f"fw_rf_{base}",
                               help=f"Money-market (simple) rate for the tenor. Default: "
                                    f"{rf_src}")
            a, b = st.columns(2)
            bd = a.selectbox(f"{quote} basis", [360, 365],
                             index=[360, 365].index(ln.MM_BASIS.get(quote, 360)),
                             key=f"fw_bd_{quote}")
            bf = b.selectbox(f"{base} basis", [360, 365],
                             index=[360, 365].index(ln.MM_BASIS.get(base, 360)),
                             key=f"fw_bf_{base}")
            borrow = 0.0
            st.caption("F = S·(1 + r_d·d/B_d)/(1 + r_f·d/B_f) · rates default to the "
                       "overnight fixing: enter the term deposit rates for accuracy.")
        else:
            r0, r_src = default_rate(ccy)
            r = a.number_input(f"Risk-free rate r {ccy} (%)", -5.0, 50.0, r0, 0.01,
                               format="%.3f", key=f"fw_r_{ccy}",
                               help=f"Continuous. Default: {r_src}")
            q = b.number_input("Dividend yield q (%)", 0.0, 25.0, 2.0, 0.1,
                               key=f"fw_q_{u['ticker']}", help="Continuous dividend yield")
            borrow = st.number_input("Borrow / repo cost b (%)", -5.0, 20.0, 0.0, 0.05,
                                     key=f"fw_b_{u['ticker']}",
                                     help="Securities-lending fee earned by the stock lender: "
                                          "lowers the forward, F = S·e^((r − q − b)T)")
            bd = bf = 365
            st.caption("F = S·e^((r − q − b)·T), continuous rates, T = Act/365")

    # ---- terms ------------------------------------------------------------
    with c_terms:
        st.markdown("### Forward terms")
        a, b = st.columns(2)
        side = a.radio("Position", ["Long", "Short"], horizontal=True, key="fw_side",
                       help=f"Long = buy {base if fx else 'the underlying'} forward")
        notional = b.number_input(f"Notional ({base if fx else ccy})", 1.0, 1e11,
                                  1_000_000.0, 10_000.0, format="%.0f", key="fw_notional",
                                  help=f"FX: amount of {base} · Equity / Index: amount in "
                                       f"{ccy}, i.e. N / S₀ units")
        a, b = st.columns(2)
        vdate = a.date_input("Value date", date.today(), key="fw_vdate")
        mdate = b.date_input("Maturity / delivery date", date.today() + timedelta(days=365),
                             key="fw_mdate")
        days = (mdate - vdate).days
        if days <= 0:
            st.error("Maturity must be after the value date.")
            return
        T = days / 365

        def fwd(s=S, rr=r, qq=q, d=days):
            if fx:
                return ln.fx_forward(s, rr, qq, d, bd, bf)
            return ln.equity_forward(s, rr, qq, borrow, d / 365)

        def df_pay(rr=r, d=days):
            return ln.mm_df(rr, d, bd) if fx else math.exp(-rr / 100 * d / 365)

        F = fwd()
        K = st.number_input("Contract forward price K", 1e-6, 1e9, round(F, sdec + 1),
                            step / (10 if fx else 1), format=f"%.{sdec + 1}f",
                            key=f"fw_k_{u['ticker']}",
                            help="Delivery price agreed in the contract (default: today's "
                                 "fair forward, MtM = 0)")
        st.caption(f"T = {days} days = {T:.4f} years")

    qty = notional if fx else notional / S
    sgn = 1 if side == "Long" else -1

    def value(s=S, rr=r, qq=q, d=days):
        return sgn * qty * (fwd(s, rr, qq, d) - K) * df_pay(rr, d)

    v0 = value()
    hs = S * 1e-4
    delta = (value(s=S + hs) - value(s=S - hs)) / (2 * hs)
    dv01_r = value(rr=r + 0.01) - v0
    dv01_q = value(qq=q + 0.01) - v0
    theta = value(d=days - 1) - v0 if days > 1 else 0.0
    n_ccy = notional * S if fx else notional
    pip = ln.pip_factor(quote)
    basis_txt = (f"{(F - S) * pip:+.2f} pips" if fx else f"{F - S:+,.2f} pts")
    carry = (math.log(F / S) / T * 100) if T > 0 else float("nan")

    with c_out:
        st.markdown("### Valuation")
        price_card(f"MtM (% of notional) · {side.lower()} forward", f"{v0 / n_ccy * 100:+.4f}%",
                   f"{v0:+,.2f} {quote}" + (f" = {v0 / S:+,.2f} {base} at spot" if fx else ""),
                   "Fair forward price", f"{F:,.{sdec + 1}f}",
                   f"vs spot {basis_txt} · contract K {K:,.{sdec + 1}f} "
                   f"({(K - F) * (pip if fx else 1):+,.2f} {'pips' if fx else 'pts'})",
                   tag=side.upper())

    st.markdown("### Risk")
    rf_name = f"DV01 {base}" if fx else "Dividend DV01"
    tile_row([
        ("MtM", f"{v0:+,.0f}", quote, f"{v0 / n_ccy * 100:+.4f}% of N",
         "Value of the forward: ±qty·(F − K)·DF(T)"),
        ("Fair forward", f"{F:,.{sdec + 1}f}", f"{quote} per {base}" if fx else ccy,
         basis_txt + " vs spot", "Arbitrage-free forward price for the maturity"),
        ("Forward points" if fx else "Basis F − S", basis_txt,
         f"implied carry {carry:+.3f}% p.a.", "",
         "Forward minus spot; carry = ln(F/S)/T"),
        ("Delta", f"{delta:+,.0f}", f"{base if fx else 'units'} (∂V/∂S)",
         f"{delta * S:+,.0f} {quote}",
         "Spot sensitivity: qty·DF_f(T) (FX) or qty·e^(−(q+b)T) (equity)"),
        (f"DV01 {quote}" if fx else "Rate DV01", f"{dv01_r:+,.0f}",
         f"{quote} per +1 bp {'r_d' if fx else 'r'}", "", "MtM change for +1 bp on r / r_d"),
        (rf_name, f"{dv01_q:+,.0f}", f"{quote} per +1 bp {'r_f' if fx else 'q'}", "",
         "MtM change for +1 bp on r_f / q"),
        ("Theta", f"{theta:+,.0f}", f"{quote} per day", "",
         "MtM change after one calendar day, spot and rates unchanged"),
    ])

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        curve_chart(fwd, S, K, days, sdec, quote, u["name"], fx)
    with c2:
        pnl_chart(S, F, K, qty, sgn, quote, u["name"])

    st.markdown("### Pricing details")
    kv = [("Time to maturity", f"{days} days · {T:.4f} y"),
          ("Spot S₀", f"{S:,.{sdec}f}"),
          ("Discount factor (payment)", f"{df_pay():.6f}")]
    if fx:
        kv += [(f"DF {base} (foreign)", f"{ln.mm_df(q, days, bf):.6f}"),
               ("Rate differential r_d − r_f", f"{r - q:+.3f}%"),
               ("Day-count bases", f"{quote} {bd} · {base} {bf}")]
    else:
        kv += [("Net carry r − q − b", f"{r - q - borrow:+.3f}%"),
               ("PV of dividends (yield)", f"{S * (1 - math.exp(-q / 100 * T)):,.2f}"),
               ("Units (N / S₀)", f"{qty:,.2f}")]
    kv.append(("Undiscounted payoff at F", f"{sgn * qty * (F - K):+,.2f} {quote}"))
    kv_grid(kv)

    with st.expander("Methodology"):
        st.markdown(
            "- **FX** – covered interest parity with money-market rates: "
            "F = S·(1 + r_d·d/B_d)/(1 + r_f·d/B_f); forward points = (F − S)·10⁴ "
            "(10² for JPY). MtM = ±N·(F − K)·DF_d, in quote currency.\n"
            "- **Equity / Index** – cost of carry F = S·e^((r − q − b)T) with the dividend "
            "yield q and the borrow (repo) cost b; MtM = ±(N/S₀)·(F − K)·e^(−rT).\n"
            "- **Risk** – finite differences: Delta (±0.01% spot), DV01 (+1 bp on each rate), "
            "Theta (maturity shortened by one calendar day).")


@safe("Forward curve")
def curve_chart(fwd, S, K, days, sdec, quote, name, fx):
    horizon = max(2 * days, 365)
    d = np.linspace(1, horizon, 200)
    f = [fwd(d=int(x)) for x in d]
    fig = go.Figure(go.Scatter(x=d, y=f, name="Fair forward F(t)",
                               line=dict(color=BLUE, width=2)))
    fig.add_hline(y=S, line=dict(color=DIM, width=1, dash="dot"), annotation_text="spot",
                  annotation_font=dict(color=DIM, size=10))
    fig.add_trace(go.Scatter(x=[days], y=[K], mode="markers", name="Contract K",
                             marker=dict(color=AMBER, size=10, symbol="diamond")))
    fig.add_vline(x=days, line=dict(color=DIM, dash="dash", width=1),
                  annotation_text="maturity", annotation_font=dict(color=DIM, size=10))
    fig.update_layout(template=TEMPLATE, height=CHART_H, hovermode="x unified",
                      title=dict(text=f"{name} forward curve", x=0, font=dict(size=13)),
                      margin=dict(l=10, r=10, t=40, b=10),
                      legend=dict(orientation="h", y=-0.15, x=0),
                      xaxis_title="Days from value date", yaxis_title=quote)
    st.plotly_chart(fig, width="stretch", key="fw_curve_chart")


@safe("P&L chart")
def pnl_chart(S, F, K, qty, sgn, quote, name):
    x = np.linspace(min(S, K) * 0.8, max(S, K) * 1.2, 120)
    fig = go.Figure(go.Scatter(x=x, y=sgn * qty * (x - K), name="P&L at maturity",
                               line=dict(color=AMBER, width=2)))
    fig.add_hline(y=0, line=dict(color=DIM, width=1))
    for xv, lbl, col, dash in ((K, "K", DIM, "dash"), (F, "F", BLUE, "dot"),
                               (S, "S₀", GREEN, "dot")):
        fig.add_vline(x=xv, line=dict(color=col, dash=dash, width=1.2), annotation_text=lbl,
                      annotation_position="top", annotation_font=dict(color=col, size=10))
    fig.update_layout(template=TEMPLATE, height=CHART_H, hovermode="x unified",
                      title=dict(text=f"{name} · P&L at maturity vs S_T ({quote})", x=0,
                                 font=dict(size=13)),
                      margin=dict(l=10, r=10, t=40, b=10),
                      xaxis_title="S_T", yaxis_title=quote)
    st.plotly_chart(fig, width="stretch", key="fw_pnl_chart")
