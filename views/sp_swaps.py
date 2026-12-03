"""Smart Pricing · Swaps: Interest Rate Swap (OIS IRS) and FX Swap. UI only: models in
pricing/linear.py."""
from dataclasses import replace
from datetime import date, timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import data
from core.ui import BLUE, DIM, GREEN, RED, TEMPLATE, safe
from pricing import linear as ln
from views.sp_common import (AMBER, RATE_FALLBACK, default_rate, kv_grid, ois_rate,
                             pick_underlying, price_card, tile_row)

CHART_H = 360
CURVE_CCYS = ["EUR", "USD", "GBP", "JPY", "CHF"]
OIS_INDEX = {"EUR": "€STR", "USD": "SOFR", "GBP": "SONIA", "JPY": "TONA", "CHF": "SARON"}
# OIS swap market conventions: (fixed freq, fixed day count, float freq, float day count)
IRS_CONV = {"EUR": ("Annual", "Act/360", "Annual", "Act/360"),
            "USD": ("Annual", "Act/360", "Annual", "Act/360"),
            "GBP": ("Annual", "Act/365F", "Annual", "Act/365F"),
            "JPY": ("Annual", "Act/365F", "Annual", "Act/365F"),
            "CHF": ("Annual", "Act/360", "Annual", "Act/360")}
CURVE_TENORS = ["1M", "3M", "6M", "1Y", "2Y", "3Y", "5Y", "7Y", "10Y", "15Y", "20Y", "30Y"]
SWAP_TENORS = ["1Y", "2Y", "3Y", "4Y", "5Y", "7Y", "10Y", "12Y", "15Y", "20Y", "25Y", "30Y"]
FXS_TENORS = {"1W": 0, "1M": 1, "2M": 2, "3M": 3, "6M": 6, "9M": 9, "1Y": 12, "2Y": 24}
USD_FRED = {"3M": "DGS3MO", "6M": "DGS6MO", "1Y": "DGS1", "2Y": "DGS2", "3Y": "DGS3",
            "5Y": "DGS5", "7Y": "DGS7", "10Y": "DGS10", "20Y": "DGS20", "30Y": "DGS30"}


# --------------------------------------------------------------------------
# Market curve (proxies, editable)
# --------------------------------------------------------------------------
def _overnight(ccy: str) -> tuple[float | None, str]:
    if ccy in ("EUR", "USD", "JPY"):
        return ois_rate(ccy)
    try:
        s = (data.fred_series("IUDSOIA", "2025-01-01") if ccy == "GBP"
             else data.snb_saron("2025-01-01")).dropna()
        return float(s.iloc[-1]), f"{OIS_INDEX[ccy]} {s.index[-1]:%d %b %Y}"
    except Exception:  # noqa: BLE001
        return None, "unavailable"


@st.cache_data(ttl=3600, show_spinner=False)
def market_quotes(ccy: str) -> tuple[dict[str, float], str]:
    """Default curve quotes {tenor: %}: overnight fixing at the short end, government par
    yields as a proxy of OIS par swap rates beyond 1Y (no free swap feed)."""
    on, on_src = _overnight(ccy)
    if on is None:
        on, on_src = RATE_FALLBACK.get(ccy, 2.0), "default"
    q = {t: on for t in CURVE_TENORS}
    src = f"flat {on_src} fixing"
    start = (date.today() - timedelta(days=45)).isoformat()
    try:
        if ccy == "EUR":
            long_t = tuple(t for t in CURVE_TENORS if t.endswith("Y"))
            row = data.ecb_yield_curve(long_t, start).dropna(how="all").iloc[-1]
            q.update({t: float(row[t]) for t in long_t if t in row and np.isfinite(row[t])})
            src = f"≤6M: {on_src} · ≥1Y: ECB AAA govt par yields {row.name:%d %b} (proxy)"
        elif ccy == "USD":
            last = {}
            for t, sid in USD_FRED.items():
                s = data.fred_series(sid, start).dropna()
                if not s.empty:
                    last[t] = float(s.iloc[-1])
            if "10Y" in last and "20Y" in last:
                last["15Y"] = (last["10Y"] + last["20Y"]) / 2
            q.update(last)
            src = f"1M: {on_src} · ≥3M: US Treasury CMT (proxy)"
    except Exception:  # noqa: BLE001
        pass
    return {k: round(v, 4) for k, v in q.items()}, src


def curve_editor(ccy: str) -> tuple[dict[str, float], str]:
    quotes, src = market_quotes(ccy)
    df = pd.DataFrame({"Tenor": list(quotes), "Rate (%)": list(quotes.values())})
    ed = st.data_editor(df, key=f"irs_curve_{ccy}", hide_index=True, disabled=["Tenor"],
                        width="stretch", height=455,
                        column_config={"Rate (%)": st.column_config.NumberColumn(
                            format="%.4f", step=0.0001)})
    out = {t: float(r) for t, r in zip(ed["Tenor"], ed["Rate (%)"]) if pd.notna(r)}
    return out, src


# --------------------------------------------------------------------------
# Interest Rate Swap
# --------------------------------------------------------------------------
def irs_page():
    c_terms, c_curve, c_out = st.columns([1, 0.8, 1.15], gap="medium")
    with c_terms:
        st.markdown("### Swap terms")
        a, b = st.columns(2)
        ccy = a.selectbox("Currency", CURVE_CCYS, key="irs_ccy")
        side = b.radio("Direction", ["Payer", "Receiver"], horizontal=True, key="irs_side",
                       help="Payer = pay fixed / receive float · Receiver = the opposite")
        a, b = st.columns(2)
        notional = a.number_input(f"Notional ({ccy})", 1_000.0, 1e11, 10_000_000.0,
                                  1_000_000.0, format="%.0f", key="irs_notional")
        vdate = b.date_input("Value date", date.today(), key="irs_vdate")
        a, b = st.columns(2)
        start = a.date_input("Effective (start) date", ln.spot_date(date.today()),
                             key="irs_start", help="Default spot start (T+2); a later date "
                                                   "gives a forward-starting swap")
        tenor = b.selectbox("Tenor", SWAP_TENORS + ["Custom end date"], index=4,
                            key="irs_tenor")
        if tenor == "Custom end date":
            end = st.date_input("End date", ln.add_months(start, 60), key="irs_end")
        else:
            end = ln.adjust(ln.add_months(start, 12 * int(tenor[:-1])))
        ff, fdc, flf, fldc = IRS_CONV[ccy]
        with st.expander(f"Leg conventions · {OIS_INDEX[ccy]} OIS", expanded=False):
            a, b = st.columns(2)
            fixed_freq = a.selectbox("Fixed frequency", list(ln.FREQ_MONTHS),
                                     index=list(ln.FREQ_MONTHS).index(ff), key=f"irs_ff_{ccy}")
            fixed_dc = b.selectbox("Fixed day count", ln.DAY_COUNTS,
                                   index=ln.DAY_COUNTS.index(fdc), key=f"irs_fdc_{ccy}")
            a, b = st.columns(2)
            float_freq = a.selectbox("Float frequency", list(ln.FREQ_MONTHS),
                                     index=list(ln.FREQ_MONTHS).index(flf),
                                     key=f"irs_lf_{ccy}")
            float_dc = b.selectbox("Float day count", ln.DAY_COUNTS,
                                   index=ln.DAY_COUNTS.index(fldc), key=f"irs_ldc_{ccy}")
            a, b = st.columns(2)
            spread = a.number_input("Float spread (bp)", -500.0, 500.0, 0.0, 1.0,
                                    key="irs_spread", help="Margin added to the float index")
            basis = b.number_input("Projection basis (bp)", -200.0, 200.0, 0.0, 1.0,
                                   key=f"irs_basis_{ccy}",
                                   help="Spread of the projected index over the OIS curve "
                                        "(0 = OIS swap; e.g. ≈ +20/30 bp for Euribor 6M vs "
                                        "€STR). Discounting stays on OIS.")

    with c_curve:
        st.markdown(f"### {ccy} OIS curve")
        quotes, src = curve_editor(ccy)
        shift = st.number_input("Parallel shift scenario (bp)", -500.0, 500.0, 0.0, 5.0,
                                key="irs_shift")
        st.caption(f"Editable quotes · {src}. ≤1Y money-market, >1Y par OIS swap rates.")
    quotes = {k: v + shift / 100 for k, v in quotes.items()}

    if end <= start:
        c_terms.error("End date must be after the start date.")
        return
    if start < vdate:
        c_terms.error("Start date before the value date: seasoned swaps (with past "
                      "fixings) are not supported; set the start on or after the value date.")
        return
    try:
        disc = ln.bootstrap(quotes)
    except ValueError as e:
        c_curve.error(str(e))
        return
    proj = disc.shifted(basis)
    base_spec = ln.SwapSpec(notional, 0.0, side == "Payer", start, end,
                            ln.FREQ_MONTHS[fixed_freq], fixed_dc, ln.FREQ_MONTHS[float_freq],
                            float_dc, spread)
    par = ln.irs_npv(base_spec, vdate, disc, proj)["par_rate"]
    with c_terms:
        K = st.number_input("Fixed rate (%)", -5.0, 50.0, round(par, 5), 0.0005,
                            format="%.5f", key=f"irs_k_{ccy}_{tenor}",
                            help="Defaults to the par swap rate of the curve (NPV = 0)")
        st.caption(f"{start:%d %b %Y} → {end:%d %b %Y} · "
                   f"{(end - start).days / 365.25:.2f}y · fixed {fixed_freq.lower()} "
                   f"{fixed_dc} vs {OIS_INDEX[ccy]} {float_freq.lower()} {float_dc}")
    spec = replace(base_spec, fixed_rate=float(K))
    res = ln.irs_risk(spec, vdate, quotes, basis)
    npv = res["npv"]

    with c_out:
        st.markdown("### Valuation")
        price_card(f"NPV (% of notional) · {side.lower()}", f"{npv / notional * 100:+.4f}%",
                   f"{npv:+,.0f} {ccy} · fixed {K:.4f}% vs par {res['par_rate']:.4f}% "
                   f"({(K - res['par_rate']) * 100:+.1f} bp)",
                   "Par swap rate", f"{res['par_rate']:.4f}%",
                   f"Fixed rate that sets NPV = 0 · {len(res['fixed'])} fixed / "
                   f"{len(res['float'])} float periods", tag=side.upper())

    st.markdown("### Risk")
    sgn = 1 if side == "Payer" else -1
    tile_row([
        ("NPV", f"{npv:+,.0f}", ccy, f"{npv / notional * 100:+.4f}% of N",
         "Present value to the swap holder (float leg − fixed leg for a payer)"),
        ("Par rate", f"{res['par_rate']:.4f}%", "fair fixed rate",
         f"{(K - res['par_rate']) * 100:+.2f} bp vs fixed", "PV(float) / annuity"),
        ("DV01", f"{res['dv01']:+,.0f}", f"{ccy} per +1 bp",
         "parallel, all quotes", "NPV change for +1 bp on every curve quote (rebootstrapped)"),
        ("PV01 (annuity)", f"{res['pv01']:,.0f}", f"{ccy} per 1 bp of fixed",
         f"Annuity {res['annuity'] / notional:.4f}",
         "Value of 1 bp on the fixed rate: N·Σ α·DF"),
        ("PV fixed leg", f"{-sgn * res['pv_fixed']:+,.0f}", ccy, "", "Signed for the holder"),
        ("PV float leg", f"{sgn * res['pv_float']:+,.0f}", ccy, "", "Signed for the holder"),
        ("Mod. duration", f"{abs(res['dv01']) / notional * 1e4:.2f}", "years (≈ DV01/N)",
         "", "Rate sensitivity of the swap expressed as a duration of the notional"),
    ])

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        curve_chart(disc, proj, quotes, basis, vdate, end, ccy)
    with c2:
        bucket_chart(res["buckets"], ccy)

    st.markdown("### Cashflows")
    c1, c2 = st.columns(2, gap="medium")
    for col, leg, lbl, s in ((c1, res["fixed"], "Fixed leg", -sgn), (c2, res["float"],
                                                                      "Float leg", sgn)):
        with col:
            pay_rec = "pay" if s < 0 else "receive"
            st.markdown(f"**{lbl}** · {pay_rec} · PV {s * sum(r['pv'] for r in leg):+,.0f} {ccy}")
            st.dataframe(pd.DataFrame([{
                "Start": r["start"], "End": r["end"], "Accrual": round(r["accrual"], 5),
                "Rate (%)": round(r["rate"], 5), "Cashflow": round(s * r["cashflow"], 2),
                "DF": round(r["df"], 6), "PV": round(s * r["pv"], 2)} for r in leg]),
                hide_index=True, width="stretch", height=min(38 + 35 * len(leg), 420))

    with st.expander("Methodology"):
        st.markdown(
            "- **Curve** – single OIS curve bootstrapped from the editable quotes: ≤1Y "
            "money-market rates DF = 1/(1 + r·t); >1Y par OIS swap rates on an annual grid "
            "(par rates linearly interpolated between pillars), DF_n = (1 − S_n·Σ_{i<n} DF_i) "
            "/ (1 + S_n). Log-linear interpolation of DFs, t = Act/365F.\n"
            "- **Defaults** – no free swap feed exists: the short end is the latest overnight "
            "fixing, the long end uses government par yields as a proxy (EUR: ECB AAA curve, "
            "USD: Treasury CMT). Replace the quotes with dealer OIS levels for production "
            "use.\n"
            "- **Swap** – fixed leg Σ N·K·α_i·DF(t_i); float leg Σ N·(F_i + s)·α_i·DF(t_i) with "
            "F_i the simple forward of the projection curve (OIS + basis). For an OIS swap "
            "with no spread the float leg equals N·(DF(t_0) − DF(t_n)). NPV payer = PV float "
            "− PV fixed. Par rate = PV float / annuity.\n"
            "- **Schedules** – rolled backward from the end date, weekends adjusted "
            "modified-following (no holiday calendar), payment on the accrual end date.\n"
            "- **Risk** – DV01 = NPV(all quotes +1 bp) − NPV with the curve rebootstrapped; "
            "key-rate DV01 = same bump on one quote at a time.")


@safe("Curve chart")
def curve_chart(disc, proj, quotes, basis, vdate, end, ccy):
    horizon = max(ln.TENORS[max(quotes, key=lambda k: ln.TENORS[k])],
                  (end - vdate).days / 365)
    t = np.linspace(1 / 12, horizon, 240)
    z = [disc.zero(x) * 100 for x in t]
    f = [proj.fwd(x, x + 0.25, 0.25) * 100 for x in t]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t, y=z, name="Zero rate (cont.)", line=dict(color=BLUE,
                                                                             width=2)))
    fig.add_trace(go.Scatter(x=t, y=f, name="3M forward" + (" (proj.)" if basis else ""),
                             line=dict(color=AMBER, width=1.5, dash="dot")))
    fig.add_trace(go.Scatter(x=[ln.TENORS[k] for k in quotes], y=list(quotes.values()),
                             mode="markers", name="Quotes", marker=dict(color=GREEN, size=7)))
    fig.add_vline(x=(end - vdate).days / 365, line=dict(color=DIM, dash="dash", width=1),
                  annotation_text="swap end", annotation_font=dict(color=DIM, size=10))
    fig.update_layout(template=TEMPLATE, height=CHART_H, hovermode="x unified",
                      title=dict(text=f"{ccy} OIS curve", x=0, font=dict(size=13)),
                      margin=dict(l=10, r=10, t=40, b=10),
                      legend=dict(orientation="h", y=-0.15, x=0),
                      xaxis_title="Years", yaxis_title="%")
    st.plotly_chart(fig, width="stretch", key="irs_curve_chart")


@safe("Key-rate DV01")
def bucket_chart(buckets, ccy):
    keys = list(buckets)
    vals = [buckets[k] for k in keys]
    fig = go.Figure(go.Bar(x=keys, y=vals, marker_color=[GREEN if v >= 0 else RED
                                                         for v in vals],
                           text=[f"{v:+,.0f}" for v in vals], textposition="outside"))
    fig.update_layout(template=TEMPLATE, height=CHART_H,
                      title=dict(text=f"Key-rate DV01 ({ccy} per +1 bp on each quote)", x=0,
                                 font=dict(size=13)),
                      margin=dict(l=10, r=10, t=40, b=10), yaxis_title=ccy)
    st.plotly_chart(fig, width="stretch", key="irs_bucket_chart")


# --------------------------------------------------------------------------
# FX Swap
# --------------------------------------------------------------------------
def fxs_page():
    c_terms, c_mkt, c_out = st.columns([1, 1, 1.15], gap="medium")
    with c_mkt:
        st.markdown("### Market")
        u = pick_underlying("FX", "fxs")
        base, quote, dec, step = u["base"], u["quote"], u["dec"], u["step"]
        pip = ln.pip_factor(quote)
        S = st.number_input(f"Spot {u['name']}", 1e-6, 1e9, round(u["last"], dec + 1),
                            step / 10, format=f"%.{dec + 1}f", key=f"fxs_spot_{u['ticker']}",
                            help="Default: Yahoo last close")
        rd0, rd_src = default_rate(quote)
        rf0, rf_src = default_rate(base)
        a, b = st.columns(2)
        rd = a.number_input(f"{quote} rate r_d (%)", -5.0, 50.0, rd0, 0.01, format="%.3f",
                            key=f"fxs_rd_{quote}", help=f"Money-market (simple) rate for the "
                                                        f"tenor. Default: {rd_src}")
        rf = b.number_input(f"{base} rate r_f (%)", -5.0, 50.0, rf0, 0.01, format="%.3f",
                            key=f"fxs_rf_{base}", help=f"Money-market (simple) rate for the "
                                                       f"tenor. Default: {rf_src}")
        a, b = st.columns(2)
        bd = a.selectbox(f"{quote} basis", [360, 365],
                         index=[360, 365].index(ln.MM_BASIS.get(quote, 360)),
                         key=f"fxs_bd_{quote}")
        bf = b.selectbox(f"{base} basis", [360, 365],
                         index=[360, 365].index(ln.MM_BASIS.get(base, 360)),
                         key=f"fxs_bf_{base}")
        st.caption(f"F = S·(1 + r_d·d/{bd}) / (1 + r_f·d/{bf}) · rates default to the "
                   "overnight fixing: enter the term deposit rates for accuracy.")

    with c_terms:
        st.markdown("### FX swap terms")
        direction = st.radio("Direction", [f"Buy/Sell {base}", f"Sell/Buy {base}"],
                             horizontal=True, key="fxs_dir",
                             help=f"Buy/Sell = buy {base} on the near leg, sell it back on "
                                  "the far leg")
        buy_sell = direction.startswith("Buy")
        a, b = st.columns(2)
        notional = a.number_input(f"Notional ({base})", 1_000.0, 1e11, 10_000_000.0,
                                  1_000_000.0, format="%.0f", key="fxs_notional")
        vdate = b.date_input("Value date", date.today(), key="fxs_vdate")
        a, b = st.columns(2)
        near = a.date_input("Near date", ln.spot_date(date.today()), key="fxs_near",
                            help="Default: spot (T+2)")
        tenor = b.selectbox("Far tenor", list(FXS_TENORS) + ["Custom far date"], index=3,
                            key="fxs_tenor")
        if tenor == "Custom far date":
            far = st.date_input("Far date", ln.add_months(near, 3), key="fxs_far")
        elif tenor == "1W":
            far = ln.adjust(near + timedelta(days=7))
        else:
            far = ln.adjust(ln.add_months(near, FXS_TENORS[tenor]))
        if far <= near or near < vdate:
            st.error("Dates must satisfy value date ≤ near date < far date.")
            return
        dn, dfar = (near - vdate).days, (far - vdate).days
        f_near = ln.fx_forward(S, rd, rf, dn, bd, bf)
        fair_pts = (ln.fx_forward(S, rd, rf, dfar, bd, bf) - f_near) * pip
        a, b = st.columns(2)
        k_near = a.number_input("Near rate", 1e-6, 1e9, round(f_near, dec + 1), step / 10,
                                format=f"%.{dec + 1}f", key=f"fxs_kn_{u['ticker']}",
                                help="Contracted near all-in rate (default: fair outright)")
        pts = b.number_input("Swap points (pips)", -1e6, 1e6, round(fair_pts, 2), 0.1,
                             format="%.2f", key=f"fxs_pts_{u['ticker']}_{tenor}",
                             help=f"Far − near, in pips (1 pip = {1 / pip:g}). Default: fair")
        k_far = k_near + pts / pip
        st.caption(f"Near {near:%d %b %Y} ({dn}d) → far {far:%d %b %Y} ({dfar}d) · far rate "
                   f"{k_far:.{dec + 2}f}")

    spec = ln.FxSwapSpec(float(notional), buy_sell, near, far, float(k_near), float(k_far))
    res = ln.fx_swap_risk(spec, vdate, S, rd, rf, bd, bf, pip)
    mtm = res["mtm"]
    n_quote = notional * S
    with c_out:
        st.markdown("### Valuation")
        price_card(f"MtM (% of notional) · {direction}", f"{mtm / n_quote * 100:+.4f}%",
                   f"{mtm:+,.2f} {quote} = {mtm / S:+,.2f} {base} at spot",
                   "Fair swap points", f"{res['fair_points'] * pip:+.2f} pips",
                   f"Contract {pts:+.2f} pips · difference "
                   f"{pts - res['fair_points'] * pip:+.2f} pips", tag=direction.split()[0].upper())

    st.markdown("### Risk")
    tile_row([
        ("MtM", f"{mtm:+,.0f}", quote, f"{mtm / S:+,.0f} {base}", "Mark-to-market, both legs"),
        ("Fair near", f"{res['fwd_near']:.{dec + 2}f}", f"{quote} per {base}",
         f"{(res['fwd_near'] - S) * pip:+.2f} pips vs spot", "Outright forward at the near date"),
        ("Fair far", f"{res['fwd_far']:.{dec + 2}f}", f"{quote} per {base}",
         f"{(res['fwd_far'] - S) * pip:+.2f} pips vs spot", "Outright forward at the far date"),
        ("Fair points", f"{res['fair_points'] * pip:+.2f}", "pips (far − near)",
         f"contract {pts:+.2f}", "Interest-rate differential between the two dates"),
        ("FX delta", f"{res['delta']:+,.0f}", f"{base} (∂V/∂S)",
         f"{res['delta'] * S:+,.0f} {quote}",
         "Residual spot exposure: N·(DF_f near − DF_f far) — an FX swap is almost FX-neutral"),
        (f"DV01 {quote}", f"{res['dv01_d']:+,.0f}", f"{quote} per +1 bp r_d", "",
         "MtM change for +1 bp on the domestic rate"),
        (f"DV01 {base}", f"{res['dv01_f']:+,.0f}", f"{quote} per +1 bp r_f", "",
         "MtM change for +1 bp on the foreign rate"),
        ("Pip value", f"{res['points_dv01']:+,.2f}", f"{quote} per +1 pip far",
         "", "MtM change for +1 pip on the contracted far rate"),
    ])

    c1, c2 = st.columns([1.2, 1], gap="medium")
    with c1:
        points_chart(S, rd, rf, bd, bf, pip, vdate, near, far, k_near, k_far, u["name"])
    with c2:
        s = 1 if buy_sell else -1
        rows = []
        for lbl, d, days, K, dfd, dff, sg in (
                ("Near", near, dn, k_near, res["df_d_near"], res["df_f_near"], s),
                ("Far", far, dfar, k_far, res["df_d_far"], res["df_f_far"], -s)):
            rows.append({"Leg": lbl, "Date": d, "Days": days, "Rate": round(K, dec + 2),
                         base: round(sg * notional, 2), quote: round(-sg * notional * K, 2),
                         f"DF {base}": round(dff, 6), f"DF {quote}": round(dfd, 6),
                         f"PV ({quote})": round(sg * notional * (S * dff - K * dfd), 2)})
        st.markdown("**Cashflows**")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        kv_grid([("Spot", f"{S:.{dec + 1}f}"), ("Days near / far", f"{dn} / {dfar}"),
                 ("Rate differential", f"{rd - rf:+.3f}%"),
                 ("Implied far−near carry", f"{(k_far / k_near - 1) * 100:+.4f}%")])

    with st.expander("Methodology"):
        st.markdown(
            "- **Interest parity** – outright F(d) = S·(1 + r_d·d/B_d)/(1 + r_f·d/B_f) with "
            "money-market (simple) rates and the currency's day-count basis "
            "(360: EUR, USD, CHF; 365: GBP, JPY, AUD). Swap points = F(far) − F(near), "
            "quoted in pips.\n"
            "- **MtM** – each leg is a forward exchange of N base against N·K quote: "
            "± N·(S·DF_f − K·DF_d), in quote currency. A swap struck at fair near rate and "
            "fair points has zero MtM.\n"
            "- **Simplifications** – discounting from the value date (spot lag ignored), flat "
            "rates per currency (the same rate for near and far), no cross-currency basis.")


@safe("Swap points chart")
def points_chart(S, rd, rf, bd, bf, pip, vdate, near, far, k_near, k_far, name):
    horizon = max((far - vdate).days, 400)
    days = np.linspace(1, horizon, 200)
    pts = [(ln.fx_forward(S, rd, rf, int(d), bd, bf) - S) * pip for d in days]
    fig = go.Figure(go.Scatter(x=days, y=pts, name="Fair forward points vs spot",
                               line=dict(color=BLUE, width=2)))
    fig.add_trace(go.Scatter(x=[(near - vdate).days, (far - vdate).days],
                             y=[(k_near - S) * pip, (k_far - S) * pip], mode="markers+lines",
                             name="Contract (near → far)",
                             line=dict(color=AMBER, dash="dot"), marker=dict(size=9)))
    fig.add_hline(y=0, line=dict(color=DIM, width=1))
    fig.update_layout(template=TEMPLATE, height=CHART_H, hovermode="x unified",
                      title=dict(text=f"{name} forward points term structure (pips)", x=0,
                                 font=dict(size=13)),
                      margin=dict(l=10, r=10, t=40, b=10),
                      legend=dict(orientation="h", y=-0.15, x=0),
                      xaxis_title="Days from value date", yaxis_title="pips")
    st.plotly_chart(fig, width="stretch", key="fxs_points_chart")


def render():
    st.caption("Linear rates & FX · OIS curve bootstrap, Interest Rate Swap, FX Swap")
    kind = st.radio("Product", ["Interest Rate Swap (IRS)", "FX Swap (FXS)"], horizontal=True,
                    key="sw_kind")
    if kind.startswith("Interest"):
        irs_page()
    else:
        fxs_page()
