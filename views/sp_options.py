"""Smart Pricing · Vanillas & Exotics Options (Equity, Index, FX). UI only: models in
pricing/options.py."""
import math
from dataclasses import asdict, replace
from datetime import date, timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.ui import BLUE, DIM, GREEN, RED, TEMPLATE, safe
from pricing import DEFAULT_RATE
from pricing import options as op
from views.sp_common import (AMBER, ASSET_CLASSES, EQUITIES, FX_PAIRS, INDICES, RATE_FALLBACK,
                             default_rate, esc, load_history, realised_vol, sig)

DIGITAL_LABEL = {"Vanilla": "Vanilla", "Digital": "Digital (Binary)", "Barrier": "Barrier"}
CHART_H = 420


@st.cache_data(show_spinner=False, max_entries=128)
def compute_greeks(spec: op.OptionSpec, S, T, r, q, v, day) -> dict:
    return asdict(op.greeks(spec, S, T, r, q, v, day))


@st.cache_data(show_spinner=False, max_entries=64)
def compute_curve(spec: op.OptionSpec, lo, hi, T, r, q, v) -> tuple[np.ndarray, np.ndarray]:
    x = np.linspace(lo, hi, 161)
    return x, op.price_curve(spec, x, T, r, q, v)


def render():
    st.caption("Vanilla & light-exotic options · BSM / Garman-Kohlhagen, Rubinstein-Reiner "
               "barriers, CRR tree / Barone-Adesi-Whaley · Greeks by central finite "
               "differences")
    asset = st.radio("Asset class (underlying)", ASSET_CLASSES, index=1, horizontal=True,
                     key="vo_asset")
    fx = asset == "FX"
    c_terms, c_mkt, c_out = st.columns([1, 1, 1.15], gap="medium")

    # ----------------------------------------------------------------------
    # Underlying & market data
    # ----------------------------------------------------------------------
    with c_mkt:
        st.markdown("### Underlying & market")
        if fx:
            choice = st.selectbox("Currency pair", list(FX_PAIRS) + ["Custom pair…"],
                                  key="vo_pair")
            if choice == "Custom pair…":
                a, b = st.columns(2)
                ccys = list(RATE_FALLBACK)
                base = a.selectbox("Base (foreign)", ccys, index=0, key="vo_base")
                quote = b.selectbox("Quote (domestic)", ccys, index=1, key="vo_quote")
                ticker, name = f"{base}{quote}=X", f"{base}/{quote}"
            else:
                (ticker, base, quote), name = FX_PAIRS[choice], choice
            ccy = quote
        else:
            universe = EQUITIES if asset == "Single Equity" else INDICES
            choice = st.selectbox("Underlying", list(universe) + ["Custom ticker…"],
                                  key=f"vo_under_{asset}")
            if choice == "Custom ticker…":
                a, b = st.columns([2, 1])
                ticker = a.text_input("Yahoo ticker", "SAN.PA", key="vo_tk").strip().upper()
                ccy = b.selectbox("Currency", list(DEFAULT_RATE), key="vo_tk_ccy")
                name = ticker
            else:
                (ticker, ccy), name = universe[choice], choice
            base = quote = ccy

        try:
            hist = load_history(ticker)
        except Exception:  # noqa: BLE001
            hist = pd.Series(dtype=float)
        dec = (2 if quote == "JPY" else 4) if fx else 2
        last = float(hist.iloc[-1]) if not hist.empty else (1.0 if fx else 100.0)
        rvol = realised_vol(hist) if not hist.empty else (8.0 if fx else 20.0)
        if hist.empty:
            st.warning(f"No price history for {ticker}: default spot and vol used.")
        step = 10.0 ** -dec * (10 if fx else 100)
        a, b = st.columns(2)
        S0 = a.number_input("Spot price S₀", 1e-6, 1e9, round(last, dec), step,
                            format=f"%.{dec}f", key=f"vo_spot_{ticker}",
                            help="Default: Yahoo last close (editable)")
        vol = b.number_input("Implied volatility σ (%)", 0.5, 200.0, round(rvol, 1), 0.5,
                             key=f"vo_vol_{ticker}",
                             help="Defaults to 1Y realised vol as a proxy")
        a, b = st.columns(2)
        if fx:
            rd0, rd_src = default_rate(quote)
            rf0, rf_src = default_rate(base)
            r = a.number_input(f"Domestic rate r_d {quote} (%)", -5.0, 50.0, rd0, 0.01,
                               format="%.3f", key=f"vo_rd_{quote}",
                               help=f"Continuous. Default: {rd_src}")
            q = b.number_input(f"Foreign rate r_f {base} (%)", -5.0, 50.0, rf0, 0.01,
                               format="%.3f", key=f"vo_rf_{base}",
                               help=f"Continuous; plays the role of q (Garman-Kohlhagen). "
                                    f"Default: {rf_src}")
            vccy = st.selectbox("Valuation currency", [quote, base], key=f"vo_vccy_{ticker}",
                                help=f"Premium in {quote} (domestic, natural GK unit) or "
                                     f"converted at spot into {base}")
            st.caption(f"Garman-Kohlhagen · S = {quote} per 1 {base} · r_d {rd_src} · "
                       f"r_f {rf_src}")
        else:
            r0, r_src = default_rate(ccy)
            r = a.number_input(f"Risk-free rate r {ccy} (%)", -5.0, 50.0, r0, 0.01,
                               format="%.3f", key=f"vo_r_{ccy}",
                               help=f"Continuous. Default: {r_src}")
            q = b.number_input("Dividend yield q (%)", 0.0, 25.0, 2.0, 0.1,
                               key=f"vo_q_{ticker}", help="Continuous dividend yield")
            vccy = st.selectbox("Valuation currency", [ccy], disabled=True,
                                key=f"vo_vccy_{ticker}",
                                help="Premium in the underlying currency (no quanto)")
            st.caption(f"Black-Scholes-Merton · r default: {r_src}")
        conv = 1 / S0 if vccy != quote else 1.0      # quote → valuation currency

    # ----------------------------------------------------------------------
    # Contract terms
    # ----------------------------------------------------------------------
    with c_terms:
        st.markdown("### Contract")
        a, b = st.columns(2)
        cp = a.radio("Option type", ["Call", "Put"], horizontal=True, key="vo_cp")
        side = b.radio("Position", ["Long", "Short"], horizontal=True, key="vo_side")
        sign = 1 if side == "Long" else -1
        a, b = st.columns(2)
        kind = a.selectbox("Product type", op.KINDS, format_func=DIGITAL_LABEL.get,
                           key="vo_kind")
        exercise = b.selectbox("Exercise", ["European", "American"] if kind == "Vanilla"
                               else ["European"], key=f"vo_ex_{kind}",
                               help="American exercise is offered on vanillas; digitals and "
                                    "barriers are priced European")
        a, b = st.columns(2)
        K = a.number_input("Strike K", 1e-6, 1e9, round(S0, dec), step, format=f"%.{dec}f",
                           key=f"vo_k_{ticker}")
        notional = b.number_input(f"Notional ({base})" if fx else f"Notional ({ccy})",
                                  1.0, 1e10, 1_000_000.0, 10_000.0, format="%.0f",
                                  key="vo_notional",
                                  help=f"FX: amount of {base} · Equity / Index: amount in "
                                       f"{ccy}, i.e. N / S₀ units of the underlying")
        a, b = st.columns(2)
        vdate = a.date_input("Value date", date.today(), key="vo_vdate")
        edate = b.date_input("Expiry date", date.today() + timedelta(days=365),
                             key="vo_edate")
        if fx:
            basis = int(st.radio("Day count", ["Act/365", "Act/360"], horizontal=True,
                                 key="vo_dc")[-3:])
        else:
            basis = 365
        days = (edate - vdate).days
        T = days / basis

        spec_kw = {}
        if kind == "Digital":
            a, b = st.columns(2)
            dstyle = a.selectbox("Digital type", op.DIGITALS, key="vo_dig")
            spec_kw["digital"] = dstyle
            if dstyle == "Cash-or-Nothing":
                spec_kw["payout"] = b.number_input(
                    f"Payout Q ({quote} per unit)", 0.0, 1e9, round(0.1 * S0, dec), step,
                    format=f"%.{dec}f", key=f"vo_payout_{ticker}")
            else:
                b.caption("Pays S_T if in the money at expiry")
        if kind == "Barrier":
            a, b = st.columns(2)
            btype = a.selectbox("Barrier type", list(op.BARRIERS),
                                format_func=lambda k: f"{op.BARRIERS[k]} ({k})",
                                key="vo_btype")
            H = b.number_input("Barrier H", 1e-6, 1e9,
                               round(S0 * (0.8 if btype[0] == "D" else 1.2), dec), step,
                               format=f"%.{dec}f", key=f"vo_h_{ticker}_{btype[0]}")
            a, b = st.columns(2)
            R = a.number_input(f"Rebate R ({quote} per unit)", 0.0, 1e9, 0.0, step,
                               format=f"%.{dec}f", key=f"vo_rebate_{ticker}",
                               help="Knock-in: paid at expiry if never activated · "
                                    "Knock-out: paid when the barrier is hit")
            mon = b.selectbox("Monitoring", list(op.MONITORING), key="vo_mon",
                              help="Discrete monitoring uses the Broadie-Glasserman-Kou "
                                   "barrier shift H·exp(±0.5826·σ·√Δt)")
            spec_kw.update(barrier_type=btype, barrier=float(H), rebate=float(R),
                           monitoring=mon)
        if kind == "Vanilla" and exercise == "American":
            a, b = st.columns(2)
            method = a.selectbox("American model", op.AMERICAN_METHODS, key="vo_am")
            steps = 200
            if method == "CRR binomial":
                steps = int(b.selectbox("Tree steps N", [100, 200, 500, 1000], index=1,
                                        key="vo_steps"))
            spec_kw.update(american_method=method, steps=steps)

        spec = op.OptionSpec(cp=cp, strike=float(K), kind=kind, exercise=exercise, **spec_kw)

        ok = True
        if days <= 0:
            st.error("Expiry date must be after the value date.")
            ok = False
        else:
            st.caption(f"T = {days} days / {basis} = **{T:.4f} years** (Act/{basis})")
        if kind == "Barrier":
            if op.breached(S0, spec.barrier, spec.barrier_type):
                st.info("Spot is already through the barrier: "
                        + ("the knock-in is activated, i.e. a plain vanilla."
                           if btype[1] == "I" else
                           "the knock-out is extinguished; only the rebate R remains."))
            elif btype[1] == "O" and ((btype[0] == "D" and cp == "Put" and K <= H)
                                      or (btype[0] == "U" and cp == "Call" and K >= H)):
                st.warning("Strike beyond the knock-out barrier: the option can never pay "
                           "its vanilla payoff (value = rebate only).")

    # ----------------------------------------------------------------------
    # Valuation & Greeks
    # ----------------------------------------------------------------------
    rr, qq, vv, day = r / 100, q / 100, vol / 100, 1 / basis
    g = None
    if ok:
        try:
            g = compute_greeks(spec, float(S0), T, rr, qq, vv, day)
        except (ValueError, OverflowError, ZeroDivisionError) as e:
            with c_out:
                st.error(f"Pricing failed: {e}")
    qty = notional if fx else notional / S0

    with c_out:
        st.markdown("### Valuation")
        if g is None:
            st.markdown('<div class="sp-price"><div class="k">Unit price</div>'
                        '<div class="v na">—</div></div>', unsafe_allow_html=True)
            return
        unit = g["price"]
        total = sign * unit * qty * conv
        # Premium in % of the notional (= unit price / S0 for Equity, Index and FX alike)
        pct = unit / S0 * 100
        st.markdown(
            f'<div class="sp-price"><div class="k">Price (% of notional) · {esc(cp)} '
            f'{esc(DIGITAL_LABEL[kind].lower())}<span class="sp-tag ok">{esc(side.upper())}'
            f'</span></div><div class="v">{pct:.3f}%</div>'
            f'<div class="sub">Unit price {sig(unit * conv, 5, False)} {esc(vccy)} per 1 '
            f'{esc(base if fx else "unit")} of underlying</div>'
            f'<div class="k" style="margin-top:12px">Total valuation (signed)</div>'
            f'<div class="v2">{total:+,.2f} {esc(vccy)}</div>'
            f'<div class="sub">Notional {notional:,.0f} {esc(base if fx else ccy)} = '
            + (f'{notional * S0:,.0f} {esc(quote)} at spot' if fx else f'{qty:,.2f} units')
            + ' · premium '
            f'{"paid" if sign > 0 else "received"}</div></div>',
            unsafe_allow_html=True)

    # ----------------------------------------------------------------------
    # Greeks & pricing details (full-width rows)
    # ----------------------------------------------------------------------
    st.markdown("### Greeks")
    money = qty * conv * sign
    unit_ccy = "units" if not fx else base
    rho_f_name = "Rho f" if fx else "Rho q"
    tiles = [
        ("Delta", g["delta"] * sign, "∂V/∂S", f"{g['delta'] * qty * sign:+,.0f} {unit_ccy}",
         "Change in unit value for a 1-unit move in spot; position in units of underlying"),
        ("Gamma", g["gamma"] * sign, "∂²V/∂S²",
         f"Δ/1%: {g['gamma'] * S0 * S0 / 100 * qty * sign:+,.0f}",
         "Change in delta per 1-unit spot move; position = change in delta (units) "
         "for a +1% spot move"),
        ("Vega", g["vega"] * sign * conv, "per +1 vol pt",
         f"{g['vega'] * money:+,.0f} {vccy}", "Value change for +1% implied vol"),
        ("Theta", g["theta"] * sign * conv, "per calendar day",
         f"{g['theta'] * money:+,.0f} {vccy}",
         f"Value change after one calendar day (1/{basis} year), all else equal"),
        ("Rho d" if fx else "Rho", g["rho"] * sign * conv, "per +1% rate",
         f"{g['rho'] * money:+,.0f} {vccy}",
         "Value change for +1% on the domestic rate r_d" if fx
         else "Value change for +1% on the risk-free rate r"),
        (rho_f_name, g["rho_f"] * sign * conv, "per +1% " + ("r_f" if fx else "q"),
         f"{g['rho_f'] * money:+,.0f} {vccy}",
         "Value change for +1% on the foreign rate r_f" if fx
         else "Value change for +1% on the dividend yield q"),
        ("Vanna", g["vanna"] * sign, "∂Δ per +1 vol pt",
         f"{g['vanna'] * qty * sign:+,.0f} {unit_ccy}",
         "∂²V/∂S∂σ: change in delta for +1% implied vol"),
        ("Volga", g["volga"] * sign * conv, "∂Vega per +1 vol pt",
         f"{g['volga'] * money:+,.0f} {vccy}",
         "∂²V/∂σ²: change in vega for +1% implied vol"),
    ]
    html_tiles = "".join(
        f'<div class="vo-tile" title="{esc(d)}"><span class="k">{esc(k)}</span>'
        f'<span class="v">{sig(val)}</span><span class="u">{esc(u)}</span>'
        f'<span class="p">{esc(p)}</span></div>' for k, val, u, p, d in tiles)
    st.markdown(f'<div class="vo-greeks">{html_tiles}</div>', unsafe_allow_html=True)
    st.caption("Greeks per unit (signed by position) · second line = position. "
               "Vega, Theta, Rho, Volga in valuation currency.")

    kv = details(spec, kind, fx, S0, T, rr, qq, vv, unit, quote, dec)
    st.markdown("### Pricing details")
    st.markdown('<div class="vo-kv">' + "".join(
        f'<div><span class="k">{esc(k)}</span><span class="v">{esc(v)}</span></div>'
        for k, v in kv) + "</div>", unsafe_allow_html=True)

    # ----------------------------------------------------------------------
    # Payoff & value profile
    # ----------------------------------------------------------------------
    st.markdown("### Payoff & value profile")
    profile_chart(spec, S0, T, rr, qq, vv, sign, conv, vccy, unit, name)

    with st.expander("Methodology"):
        st.markdown(
            "- **European vanilla** – Black-Scholes-Merton closed form "
            "C = S₀e^(−qT)N(d₁) − Ke^(−rT)N(d₂), P = Ke^(−rT)N(−d₂) − S₀e^(−qT)N(−d₁); "
            "for FX (Garman-Kohlhagen) r → r_d and q → r_f.\n"
            "- **American vanilla** – Cox-Ross-Rubinstein tree with max(intrinsic, "
            "continuation) at every node and the BSM control variate "
            "(V = V_tree,Am − V_tree,Eu + V_BSM); Delta/Gamma/Theta are read on an extended "
            "tree whose root sits two steps before t = 0 (no lattice noise). Alternative: "
            "Barone-Adesi & Whaley (1987) quadratic approximation, critical price S* by "
            "Newton iteration.\n"
            "- **Digitals** – cash-or-nothing Qe^(−rT)N(±d₂), asset-or-nothing "
            "S₀e^(−qT)N(±d₁).\n"
            "- **Barriers** – Rubinstein & Reiner (1991) continuous-monitoring formulas "
            "(factors A–F, μ = (r − q − σ²/2)/σ², λ = √(μ² + 2r/σ²)); KI rebate paid at "
            "expiry if never hit, KO rebate paid at the hit. In-Out parity holds exactly "
            "for R = 0 (shown in the details). Discrete monitoring: Broadie-Glasserman-Kou "
            "H·exp(±0.5826σ√Δt), Δt = 1/252 (daily), 1/52, 1/12. Spot through the "
            "barrier: KI = vanilla, KO = R.\n"
            "- **Greeks** – central finite differences of the pricer (same method for every "
            "product): Vega and Vanna/Volga per vol point, Rho per +1% rate, Theta = "
            "V(T − 1 day) − V(T) with one calendar day = 1/365 (1/360 under Act/360).\n"
            "- **Time to expiry** – T = (expiry − value date) / 365 (Act/365) for Equity & "
            "Index; Act/365 or Act/360 for FX. Spot = Yahoo last close; rates default to "
            "the latest €STR / SOFR / TONA fixing (flat curve).")


def details(spec, kind, fx, S0, T, r, q, v, unit, quote, dec):
    """Model details shown under the Greeks (key, formatted value)."""
    F = S0 * math.exp((r - q) * T)
    kv = [("Time to expiry T", f"{T:.4f} y"),
          ("Forward F", f"{F:,.{dec + 2}f}"),
          ("Discount factor e^(−rT)", f"{math.exp(-r * T):.5f}")]
    d1, d2 = op.d1d2(S0, spec.strike, T, r, q, v)
    phi = spec.phi
    euro = op.bsm(S0, spec.strike, T, r, q, v, phi)
    if kind in ("Vanilla", "Digital"):
        kv += [("d₁ / d₂", f"{d1:+.4f} / {d2:+.4f}"),
               ("N(d₁) / N(d₂)", f"{op.N(d1):.4f} / {op.N(d2):.4f}")]
    if kind == "Vanilla":
        intrinsic = max(phi * (S0 - spec.strike), 0.0)
        kv += [("Intrinsic / time value", f"{sig(intrinsic, 5, False)} / "
                                          f"{sig(unit - intrinsic, 5, False)} {quote}")]
        if spec.is_american:
            kv.append(("European (BSM) price", f"{sig(euro, 5, False)} {quote}"))
            kv.append(("Early-exercise premium", f"{sig(unit - euro, 4)} {quote}"))
            if spec.american_method == "CRR binomial":
                other = op.baw(S0, spec.strike, T, r, q, v, phi)
                kv.append(("Cross-check BAW", f"{sig(other, 5, False)} {quote}"))
            else:
                other = op.crr_cv(S0, spec.strike, T, r, q, v, phi, 500)
                kv.append(("Cross-check CRR (500)", f"{sig(other, 5, False)} {quote}"))
            s_star = op.baw_critical_price(spec.strike, T, r, q, v, phi)
            kv.append(("Critical price S* (BAW)",
                       "none (no early exercise)" if s_star is None else f"{s_star:,.{dec}f}"))
        else:
            other = op.bsm(S0, spec.strike, T, r, q, v, -phi)
            lhs = euro - other if phi == 1 else other - euro
            resid = lhs - (S0 * math.exp(-q * T) - spec.strike * math.exp(-r * T))
            kv.append(("Put-call parity residual", f"{resid:+.2e}"))
    if kind == "Digital" and spec.digital == "Cash-or-Nothing":
        kv.append(("Risk-neutral P(ITM) = N(±d₂)", f"{op.N(phi * d2) * 100:.2f}%"))
    if kind == "Barrier":
        bt = spec.barrier_type
        h_adj = op.bgk_barrier(spec.barrier, v, bt, op.MONITORING[spec.monitoring])
        hit = op.breached(S0, spec.barrier, bt)
        kv.append(("Status", "barrier hit (" + ("activated" if bt[1] == "I" else "knocked out")
                   + ")" if hit else "barrier not hit"))
        if spec.monitoring != "Continuous":
            kv.append(("BGK adjusted barrier", f"{h_adj:,.{dec}f}"))
        din = op.price(replace(spec, barrier_type=bt[0] + "I", rebate=0.0), S0, T, r, q, v)
        dout = op.price(replace(spec, barrier_type=bt[0] + "O", rebate=0.0), S0, T, r, q, v)
        kv += [("Vanilla (BSM) price", f"{sig(euro, 5, False)} {quote}"),
               (f"{bt[0]}I + {bt[0]}O (R = 0)",
                f"{sig(din, 5, False)} + {sig(dout, 5, False)} = {sig(din + dout, 5, False)}"),
               ("In-Out parity residual", f"{din + dout - euro:+.2e}")]
    return kv


@safe("Payoff chart")
def profile_chart(spec, S0, T, r, q, v, sign, conv, vccy, unit, name):
    width = max(3 * v * math.sqrt(T), 0.15)
    lo, hi = S0 * math.exp(-width), S0 * math.exp(width)
    levels = [spec.strike] + ([spec.barrier] if spec.kind == "Barrier" else [])
    lo, hi = min(lo, 0.9 * min(levels)), max(hi, 1.1 * max(levels))
    x, val = compute_curve(spec, lo, hi, T, r, q, v)
    pay = op.payoff(spec, x)

    show_pnl = st.toggle("Show P&L at expiry (net of premium)", key="vo_pnl")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=sign * pay * conv, mode="lines", name="Payoff at expiry",
                             line=dict(color=AMBER, width=2)))
    fig.add_trace(go.Scatter(x=x, y=sign * val * conv, mode="lines", name="Value today (t = 0)",
                             line=dict(color=BLUE, width=2)))
    if show_pnl:
        fig.add_trace(go.Scatter(x=x, y=sign * (pay - unit) * conv, mode="lines",
                                 name="P&L at expiry", line=dict(color=DIM, width=1.5,
                                                                 dash="dash")))
    fig.add_trace(go.Scatter(x=[S0], y=[sign * unit * conv], mode="markers", name="Current",
                             marker=dict(color=GREEN, size=9)))

    def vline(xv, label, color, dash):
        fig.add_vline(x=xv, line=dict(color=color, dash=dash, width=1.2),
                      annotation_text=label, annotation_position="top",
                      annotation_font=dict(color=color, size=10))

    vline(spec.strike, f"K {spec.strike:,.4g}", DIM, "dash")
    vline(S0, "S₀", GREEN, "dot")
    if spec.kind == "Barrier":
        vline(spec.barrier, f"H {spec.barrier:,.4g}", RED, "dash")
        h_adj = op.bgk_barrier(spec.barrier, v, spec.barrier_type,
                               op.MONITORING[spec.monitoring])
        if spec.monitoring != "Continuous":
            vline(h_adj, "H adj.", RED, "dot")
    fig.add_hline(y=0, line=dict(color=DIM, width=1))
    title = f"{name} · {spec.cp} {spec.kind.lower()} · per unit, in {vccy}"
    if spec.kind == "Barrier":
        title += " · expiry payoff assumes H not crossed before expiry"
    fig.update_layout(template=TEMPLATE, height=CHART_H, hovermode="x unified",
                      title=dict(text=title, x=0, font=dict(size=13)),
                      margin=dict(l=10, r=10, t=50, b=10),
                      legend=dict(orientation="h", y=-0.12, x=0),
                      xaxis_title="Spot", yaxis_title=f"Value per unit ({vccy})")
    fig.update_xaxes(showgrid=False)
    st.plotly_chart(fig, width="stretch", key="vo_profile")
