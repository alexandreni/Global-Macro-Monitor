"""Smart Pricing · Structured Products (Reverse Convertible, RC Autocallable, Athena,
Phoenix). UI only: pricing models live in pricing/*.py."""
import math
from dataclasses import asdict
from datetime import date

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.ui import BLUE, DIM, GREEN, RED, TEMPLATE, safe
from pricing import (DEFAULT_RATE, FIELDS, FREQUENCIES, GREEKS, PRODUCTS, UNDERLYINGS,
                     DividendCurve, MarketData, ModelSettings, ProductTerms, bootstrap,
                     dividend_curve_from_points, dividend_points_from_curve, flat_curve,
                     observation_schedule)
from pricing.curves import Curve, rate_integral
from views.sp_common import (AMBER, CHART_H, default_div_yield, esc, load_history,
                             market_quotes, realised_vol)

TERMS_COLS = [1, 1, 1.15]
DIV_MODES = ["Dividend points", "Forward yield (%)"]


def _safe_bootstrap(quotes: dict[str, float], ccy: str) -> tuple[Curve, str | None]:
    try:
        return bootstrap(quotes), None
    except ValueError as e:
        return flat_curve(DEFAULT_RATE.get(ccy, 2.0)), f"{e}: flat {DEFAULT_RATE.get(ccy, 2.0)}% used."


def rates_block(pccy: str, ccy: str, shift_bp: float) -> tuple[Curve, Curve, str]:
    """Editable OIS quotes of the product currency → bootstrapped curve.
    Returns (pricing curve incl. scenario shift, underlying-currency curve used to turn
    dividend points into yields, source label)."""
    quotes, src = market_quotes(pccy)
    df = pd.DataFrame({"Tenor": list(quotes), "Rate (%)": list(quotes.values())})
    ed = st.data_editor(df, key=f"sp_ois_{pccy}", hide_index=True, disabled=["Tenor"],
                        width="stretch",
                        column_config={"Rate (%)": st.column_config.NumberColumn(
                            format="%.4f", step=0.0001)})
    edited = {t: float(r) for t, r in zip(ed["Tenor"], ed["Rate (%)"]) if pd.notna(r)}
    curve, err = _safe_bootstrap(edited, pccy)
    if err:
        st.error(err)
    st.caption(f"{src}. ≤1Y money-market rates, >1Y par OIS swap rates; bootstrapped, "
               "zero rates linear in r·t (piecewise-flat forwards).")
    if ccy == pccy:
        und = curve
    else:   # quanto: dividends live in the underlying currency → its own (default) curve
        und, _ = _safe_bootstrap(market_quotes(ccy)[0], ccy)
    return (curve.shifted(shift_bp) if shift_bp else curve), und, src


def dividends_block(ticker: str, ccy: str, spot: float, tenor: float,
                    und_curve: Curve) -> tuple[DividendCurve, str]:
    """Editable dividend forward curve on annual buckets up to maturity."""
    n = max(1, math.ceil(tenor - 1e-9))
    times = [float(k) for k in range(1, n + 1)]
    labels = [f"Y{k} · {k - 1}–{k}Y" for k in range(1, n + 1)]
    q0, q_src = default_div_yield(ticker, spot)
    flat = DividendCurve(tuple(times), (q0 / 100,) * n)
    mode = st.radio("Quote", DIV_MODES, horizontal=True, key="sp_div_mode",
                    help="Dividend points: expected dividends paid in each year (index points "
                         "or currency per share, dividend-futures style), converted into "
                         "forward yields. Forward yield: continuous yield q_k on each bucket.")
    if mode == DIV_MODES[0]:
        unit = "pts" if ticker.startswith("^") else f"{ccy}/sh"
        col = f"Dividend ({unit})"
        # Defaults from the market (unedited) curve so that editing rates keeps the table.
        base_curve, _ = _safe_bootstrap(market_quotes(ccy)[0], ccy)
        pts = dividend_points_from_curve(flat, spot, base_curve)
        df = pd.DataFrame({"Period": labels, col: np.round(pts, 2)})
        ed = st.data_editor(df, key=f"sp_divpts_{ticker}_{n}", hide_index=True,
                            disabled=["Period"], width="stretch",
                            column_config={col: st.column_config.NumberColumn(
                                format="%.2f", min_value=0.0, step=0.01)})
        try:
            curve = dividend_curve_from_points([float(x) if pd.notna(x) else 0.0
                                                for x in ed[col]], times, spot, und_curve)
        except ValueError as e:
            st.error(f"{e}: flat {q0:.2f}% used.")
            curve = flat
    else:
        col = "Fwd yield (%)"
        df = pd.DataFrame({"Period": labels, col: [q0] * n})
        ed = st.data_editor(df, key=f"sp_divyld_{ticker}_{n}", hide_index=True,
                            disabled=["Period"], width="stretch",
                            column_config={col: st.column_config.NumberColumn(
                                format="%.2f", min_value=0.0, max_value=30.0, step=0.05)})
        curve = DividendCurve(tuple(times), tuple(float(x) / 100 if pd.notna(x) else 0.0
                                                  for x in ed[col]))
    implied = " · ".join(f"{q * 100:.2f}%" for q in curve.yields)
    st.caption(f"Default: flat {q0:.2f}% ({q_src}). Implied forward yields q_k: {implied}. "
               "Flat extrapolation beyond the last bucket.")
    return curve, f"flat {q0:.2f}% default ({q_src})"


@st.cache_data(ttl=3600, show_spinner=False)
def fx_stats(ticker: str, pair: str) -> tuple[float, float]:
    """(1Y realised FX vol %, correlation underlying/FX) for the quanto defaults."""
    try:
        fx = load_history(f"{pair}=X")
        s = load_history(ticker)
        rets = pd.concat([np.log(s).diff(), np.log(fx).diff()], axis=1).dropna().tail(252)
        if len(rets) < 20:
            raise ValueError("not enough history")
        return (float(rets.iloc[:, 1].std() * np.sqrt(252) * 100),
                float(rets.iloc[:, 0].corr(rets.iloc[:, 1])))
    except Exception:  # noqa: BLE001
        return 8.0, 0.0


def render():
    st.caption("Structured products pricer · prices in % of notional · "
               "Greeks by bump-and-reprice")
    # --------------------------------------------------------------------------
    # 1. Product selection
    # --------------------------------------------------------------------------
    product = st.radio("Product", list(PRODUCTS), horizontal=True, key="sp_product")
    pricer = PRODUCTS[product]
    fields = FIELDS[product]
    st.markdown(f'<div class="sp-desc"><b>{esc(pricer.name)}</b> — {esc(pricer.description)}'
                f'</div>', unsafe_allow_html=True)

    c_terms, c_mkt, c_out = st.columns(TERMS_COLS, gap="medium")

    # Underlying is chosen first (rendered in the market column) so the product currency
    # can default to the underlying currency.
    with c_mkt:
        st.markdown("### Underlying & market")
        choice = st.selectbox("Underlying", list(UNDERLYINGS) + ["Custom ticker…"],
                              key="sp_under")
        if choice == "Custom ticker…":
            a, b = st.columns([2, 1])
            ticker = a.text_input("Yahoo ticker", "SAN.PA", key="sp_tk").strip().upper()
            ccy = b.selectbox("Underlying ccy", list(DEFAULT_RATE), key="sp_ccy")
            name = ticker
        else:
            ticker, ccy = UNDERLYINGS[choice]
            name = choice

    # --------------------------------------------------------------------------
    # 2. Product terms
    # --------------------------------------------------------------------------
    with c_terms:
        st.markdown("### Product terms")
        a, b = st.columns(2)
        ccys = list(DEFAULT_RATE)
        pccy = a.selectbox("Currency", ccys, index=ccys.index(ccy) if ccy in ccys else 0,
                           key=f"sp_pccy_{ccy}",
                           help="Product (payment) currency. Defaults to the underlying "
                                "currency; a different currency makes the product quanto.")
        funding = b.number_input("Funding spread (bp)", -100.0, 1_000.0, 0.0, 5.0,
                                 format="%.0f", key="sp_fund",
                                 help="Issuer funding spread over the OIS curve of the product "
                                      "currency, used for discounting only")
        a, b = st.columns(2)
        notional = a.number_input("Nominal (N)", 1_000.0, 1e9, 1_000_000.0, 10_000.0,
                                  format="%.0f", key="sp_notional")
        issue_price = b.number_input("Issue price (% of N)", 50.0, 150.0, 100.0, 0.05,
                                     key="sp_issue")
        a, b = st.columns(2)
        tenor = a.number_input("Tenor (years)", 0.25, 15.0, 3.0, 0.25, key="sp_tenor")
        coupon = b.number_input("Coupon (% p.a.)", 0.0, 50.0, 8.0, 0.25, key="sp_coupon")
        freq = st.selectbox("Observation frequency", list(FREQUENCIES), key="sp_freq")
        period_m = 12 // FREQUENCIES[freq]

        autocall = non_call = coupon_barrier = None
        snowball = False
        if "autocall" in fields:
            a, b = st.columns(2)
            autocall = a.number_input("Autocall barrier (%)", 50.0, 150.0, 100.0, 1.0,
                                      key="sp_ac")
            non_call = int(b.number_input("Non-call period (months)", 0, 180, 12, period_m,
                                          key="sp_nc"))
        if "coupon_barrier" in fields:
            a, b = st.columns(2)
            coupon_barrier = a.number_input("Coupon barrier (%)", 0.0, 150.0, 70.0, 1.0,
                                            key="sp_cb")
            snowball = b.radio("Snowball (memory)", ["Yes", "No"], index=1, horizontal=True,
                               key="sp_snow") == "Yes"
        if product == "Athena":
            coupon_barrier, snowball = autocall, True
            st.caption(f"Athena: conditional coupon barrier = autocall barrier ({autocall:.0f}%), "
                       "with memory – accumulated coupons are paid at the call or at maturity.")
        a, b = st.columns(2)
        capital_barrier = a.number_input("Capital barrier (%)", 0.0, 100.0, 60.0, 1.0,
                                         key="sp_kib",
                                         help="Knock-in / protection barrier, % of initial level")
        barrier_type = b.selectbox("Barrier observation", ["European", "American"], key="sp_kit",
                                   help="European = at maturity only · American = daily")

        terms = ProductTerms(product=product, tenor_years=float(tenor), coupon_pa=float(coupon),
                             frequency=freq, capital_barrier=float(capital_barrier),
                             barrier_type=barrier_type, autocall_barrier=autocall,
                             non_call_months=non_call or 0, coupon_barrier=coupon_barrier,
                             snowball=snowball, notional=float(notional),
                             issue_price=float(issue_price), currency=pccy,
                             funding_spread=float(funding))

        checks = []
        if abs(tenor * FREQUENCIES[freq] - round(tenor * FREQUENCIES[freq])) > 1e-9:
            checks.append(f"Tenor is not a whole number of {freq.lower()} periods.")
        if non_call is not None and non_call >= tenor * 12:
            checks.append("Non-call period ≥ tenor: the product can never autocall.")
        if non_call is not None and non_call % period_m:
            checks.append("Non-call period is not a multiple of the observation period.")
        if coupon_barrier is not None and autocall is not None and coupon_barrier > autocall:
            checks.append("Coupon barrier above the autocall barrier.")
        if coupon_barrier is not None and capital_barrier > coupon_barrier:
            checks.append("Capital barrier above the coupon barrier.")
        for c in checks:
            st.warning(c, icon="⚠️")

    # --------------------------------------------------------------------------
    # 3. Underlying & market data
    # --------------------------------------------------------------------------
    with c_mkt:
        try:
            hist = load_history(ticker)
        except Exception:  # noqa: BLE001
            hist = pd.Series(dtype=float)
        spot = float(hist.iloc[-1]) if not hist.empty else 100.0
        rvol = realised_vol(hist) if not hist.empty else 20.0
        if hist.empty:
            st.warning(f"No price history for {ticker}: spot set to 100, vol to 20%.")

        a, b = st.columns(2)
        a.metric("Spot", f"{spot:,.2f} {ccy}",
                 f"{(spot / hist.iloc[-2] - 1) * 100:+.2f}%" if len(hist) > 1 else None)
        b.metric("Realised vol 1Y", f"{rvol:.1f}%")
        a, b = st.columns(2)
        vol = a.number_input("Implied volatility σ (%)", 1.0, 150.0, round(rvol, 1), 0.5,
                             key=f"sp_vol_{ticker}",
                             help="Enter the implied vol (defaults to 1Y realised as a proxy)")
        shift = b.number_input("OIS curve shift (bp)", -500.0, 500.0, 0.0, 5.0,
                               format="%.0f", key="sp_ois_shift",
                               help="Parallel scenario shift of the zero rates of the OIS curve")
        quanto = pccy != ccy
        tab_r, tab_d = st.tabs([f"{pccy} OIS curve", "Dividend forwards"])
        with tab_r:
            rate_curve, und_curve, ois_src = rates_block(pccy, ccy, shift)
        with tab_d:
            div_curve, div_src = dividends_block(ticker, ccy, spot, tenor, und_curve)

        fx_vol = fx_corr = 0.0
        if quanto:
            pair = f"{ccy}{pccy}"
            fx_rvol, fx_rcorr = fx_stats(ticker, pair)
            a, b = st.columns(2)
            fx_vol = a.number_input(f"FX vol {pair} (%)", 0.0, 50.0, round(fx_rvol, 1), 0.5,
                                    key=f"sp_fxvol_{pair}",
                                    help="Default: 1Y realised vol of the FX rate (Yahoo)")
            fx_corr = b.number_input(f"Correlation ρ(S, {pair})", -1.0, 1.0, round(fx_rcorr, 2),
                                     0.05, key=f"sp_fxcorr_{ticker}_{pair}",
                                     help=f"Correlation between the underlying and {pair} "
                                          f"({pccy} per 1 {ccy}). Default: 1Y realised")
            st.caption(f"Quanto: underlying in {ccy}, paid in {pccy} · drift adjustment "
                       f"−ρσσ_FX = {-fx_corr * vol * fx_vol / 100:+.2f}%")
        with st.expander("Model settings"):
            a, b = st.columns(2)
            n_paths = int(a.selectbox("Paths (M)", [2 ** 12, 2 ** 14, 2 ** 16, 2 ** 18], index=2,
                                      format_func=lambda m: f"2^{int(np.log2(m))} = {m:,}",
                                      key="sp_paths"))
            seed = int(b.number_input("Sobol scramble seed", 0, 10_000, 42, 1, key="sp_seed"))
            st.caption("Black-Scholes, Quasi-Monte Carlo (scrambled Sobol, Z = Φ⁻¹(U)), "
                       "daily steps to maturity. Same seed across Greek bumps.")
        st.caption(f"S0 = {spot:,.2f} (Yahoo last close) · OIS: {ois_src} · "
                   f"dividends: {div_src}")

        T = float(tenor)
        rate = float(rate_integral(rate_curve, T)) / T * 100      # zero rate to maturity
        div = div_curve.average(T) * 100                          # average yield to maturity
        market = MarketData(underlying=name, ticker=ticker, currency=ccy, spot=spot,
                            volatility=float(vol), rate=rate, dividend_yield=div,
                            fx_vol=float(fx_vol), fx_corr=float(fx_corr),
                            rate_curve=rate_curve, div_curve=div_curve)
        model = ModelSettings(n_paths=n_paths, seed=seed)

    # --------------------------------------------------------------------------
    # 4. Valuation
    # --------------------------------------------------------------------------
    signature = (asdict(terms), asdict(market), asdict(model))


    def fmt(v, nd=3, suffix=""):
        return "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:+.{nd}f}{suffix}"


    with c_out:
        st.markdown("### Valuation")
        if st.button("▶  Price product", type="primary", width="stretch", key="sp_go"):
            with st.spinner("Pricing…"):
                st.session_state["sp_result"] = (signature, pricer.run(terms, market, model))
        sig, res = st.session_state.get("sp_result", (None, None))
        if res is not None and sig[0]["product"] != product:
            res = None
        stale = res is not None and sig != signature

        if res is None:
            tag, price_txt, sub = ('<span class="sp-tag stale">NOT PRICED</span>', "—",
                                   "Set the terms and press Price")
        elif res.status == "pending":
            tag, price_txt, sub = ('<span class="sp-tag pending">PRICER PENDING</span>', "—",
                                   esc(res.message))
        else:
            cls = "error" if res.status == "error" else ("stale" if stale else "ok")
            label = {"error": "PARTIAL", "stale": "INPUTS CHANGED", "ok": "PRICED"}[cls]
            tag = f'<span class="sp-tag {cls}">{label}</span>'
            price_txt = f"{res.price:.2f}%"
            sub = (f"FV {res.price / 100 * notional:,.0f} {pccy} · "
                   f"margin vs issue price {issue_price:.2f}%: {issue_price - res.price:+.2f}%")
            if res.message:
                sub += f" · {esc(res.message)}"
        na = " na" if price_txt == "—" else ""
        st.markdown(f'<div class="sp-price"><div class="k">Price (% of notional){tag}</div>'
                    f'<div class="v{na}">{price_txt}</div><div class="sub">{sub}</div></div>',
                    unsafe_allow_html=True)

        greeks = res.greeks if res is not None else {g: None for g in GREEKS}
        nd = {"Delta": 3, "Gamma": 4, "Vega": 3, "Rho": 4, "Duration": 2}

        def tile(g, unit, defn):
            v = greeks.get(g)
            txt = fmt(v, nd[g]) if g != "Duration" else ("—" if v is None else f"{v:.2f}")
            na = " na" if txt == "—" else ""
            return (f'<div title="{esc(defn)}"><div class="k">{g}</div>'
                    f'<div class="v{na}">{txt}</div><div class="u">{esc(unit)}</div></div>')

        tiles = "".join(tile(g, u, d) for g, (u, d) in GREEKS.items())
        st.markdown(f'<div class="sp-greeks">{tiles}</div>', unsafe_allow_html=True)

        if res is not None and res.extras:
            def xfmt(k, v):
                if k.startswith("Paths"):
                    return f"{v:,.0f}"
                if k.startswith("Discount"):
                    return f"{v:.5f}"
                if "(years)" in k or "(#)" in k:
                    return f"{v:.2f}"
                return f"{v:.4f}%" if k.startswith("Std") else f"{v:.2f}%"
            st.markdown('<div class="sp-kv">' + "".join(
                f"<span>{esc(k)}</span><b>{esc(xfmt(k, v))}</b>"
                for k, v in res.extras.items() if isinstance(v, (int, float)))
                + "</div>", unsafe_allow_html=True)

        sched = observation_schedule(terms)
        n_ac = sum(r["autocallable"] for r in sched)
        kv = [("Nominal", f"{notional:,.0f} {pccy} · issue {issue_price:.2f}%"),
              ("Currency", f"{pccy} · quanto (underlying in {ccy})" if quanto else pccy),
              ("Funding spread", f"{funding:+.0f} bp over {pccy} OIS"),
              ("Underlying", f"{market.underlying} ({ticker})"),
              ("Maturity", f"{tenor:g}Y · {len(sched)} obs. ({freq.lower()})"),
              ("Coupon", f"{coupon:.2f}% p.a. · {terms.coupon_per_period:.2f}% / period")]
        if autocall is not None:
            kv.append(("Autocall", f"{autocall:.0f}% · {n_ac} callable dates from M{non_call}"))
        if coupon_barrier is not None:
            kv.append(("Coupon barrier", f"{coupon_barrier:.0f}% · memory {'on' if snowball else 'off'}"))
        kv.append(("Capital barrier", f"{capital_barrier:.0f}% · {barrier_type.lower()}"))
        mkt = f"σ {vol:.1f}% · r(0,T) {rate:.2f}% · q(0,T) {div:.2f}%"
        if quanto:
            mkt += f" · σFX {fx_vol:.1f}% · ρ {fx_corr:+.2f}"
        kv.append(("Market", mkt))
        st.markdown('<div class="sp-kv">' + "".join(f"<span>{esc(k)}</span><b>{esc(v)}</b>"
                                                     for k, v in kv) + "</div>",
                    unsafe_allow_html=True)

    # --------------------------------------------------------------------------
    # 5. Barriers & observation schedule
    # --------------------------------------------------------------------------
    st.markdown("### Barriers & observation schedule")
    c1, c2, c3 = st.columns([1.2, 1, 1.1], gap="medium")


    @safe("Underlying chart")
    def underlying_chart():
        s = hist.tail(252)
        if s.empty:
            st.info("No price history.")
            return
        fig = go.Figure(go.Scatter(x=s.index, y=s.values, mode="lines", name=name,
                                   line=dict(color=BLUE, width=1.8)))
        levels = [("Autocall", autocall, GREEN, "dash"),
                  ("Coupon barrier", coupon_barrier, AMBER, "dot"),
                  ("Capital barrier", capital_barrier, RED, "dash")]
        for lbl, lvl, col, dash in levels:
            if lvl is None:
                continue
            y = spot * lvl / 100
            fig.add_hline(y=y, line=dict(color=col, dash=dash, width=1.2),
                          annotation_text=f"{lbl} {lvl:.0f}%", annotation_position="top left",
                          annotation_font=dict(color=col, size=10))
        fig.update_layout(template=TEMPLATE, height=CHART_H, showlegend=False,
                          title=dict(text=f"{name} · 1Y with barriers (strike = spot)", x=0,
                                     font=dict(size=13)),
                          margin=dict(l=10, r=10, t=40, b=10))
        fig.update_xaxes(showgrid=False)
        st.plotly_chart(fig, width="stretch", key="sp_under_chart")


    @safe("Schedule chart")
    def schedule_chart():
        x = [r["month"] for r in sched]
        fig = go.Figure()
        if autocall is not None:
            ac = [autocall if r["autocallable"] else None for r in sched]
            fig.add_trace(go.Scatter(x=x, y=ac, mode="markers+lines", name="Autocall",
                                     line=dict(color=GREEN, width=1.5, shape="hv"),
                                     marker=dict(size=7, symbol="triangle-up")))
        if coupon_barrier is not None:
            fig.add_trace(go.Scatter(x=x, y=[coupon_barrier] * len(x), mode="markers+lines",
                                     name="Coupon barrier",
                                     line=dict(color=AMBER, width=1.5, dash="dot")))
        kx = [0, x[-1]] if barrier_type == "American" else [x[-1]]
        fig.add_trace(go.Scatter(x=kx, y=[capital_barrier] * len(kx),
                                 mode="lines+markers" if len(kx) > 1 else "markers",
                                 name="Capital barrier", line=dict(color=RED, width=1.5, dash="dash"),
                                 marker=dict(size=9, symbol="x")))
        fig.add_hline(y=100, line=dict(color=DIM, width=1))
        fig.update_layout(template=TEMPLATE, height=CHART_H,
                          title=dict(text="Barrier levels by observation (% of initial)", x=0,
                                     font=dict(size=13)),
                          margin=dict(l=10, r=10, t=40, b=10),
                          legend=dict(orientation="h", y=-0.15, x=0),
                          xaxis_title="Month", yaxis_title="% of initial")
        fig.update_xaxes(tickvals=x, showgrid=False)
        st.plotly_chart(fig, width="stretch", key="sp_sched_chart")


    def schedule_table():
        today = pd.Timestamp(date.today())
        probs = (res.extras.get("call_probs") if res is not None and not stale else None)
        if probs is not None and len(probs) != len(sched):
            probs = None
        rows = []
        for r in sched:
            d = today + pd.DateOffset(months=r["month"])
            if product == "Athena":
                cpn = f"{terms.coupon_per_period * r['n']:.2f}% (memory) if ≥ {coupon_barrier:.0f}%"
            elif product == "Phoenix":
                cpn = f"{terms.coupon_per_period:.2f}%{' (memory)' if snowball else ''} if ≥ {coupon_barrier:.0f}%"
            else:
                cpn = f"{terms.coupon_per_period:.2f}%"
            call = (f'<span class="pos">≥ {autocall:.0f}%</span>' if r["autocallable"]
                    else ('<span class="muted">maturity</span>' if r["final"]
                          else '<span class="muted">non-call</span>' if autocall is not None
                          else '<span class="muted">–</span>'))
            p = (f"<td>{probs[r['n'] - 1]:.1f}%</td>" if probs is not None else "")
            rows.append(f'<tr><td>{r["n"]}</td><td class="l">{d:%b %Y}</td><td>M{r["month"]}</td>'
                        f"<td>{call}</td><td class='l'>{esc(cpn)}</td>{p}</tr>")
        p_head = "<th>P(call)</th>" if probs is not None else ""
        st.markdown(
            f'<div class="gmm-table-wrap" style="max-height:{CHART_H + 14}px;overflow-y:auto">'
            '<table class="gmm-table"><thead><tr><th>#</th><th class="l">Date</th><th>Month</th>'
            f'<th>Autocall</th><th class="l">Coupon</th>{p_head}</tr></thead><tbody>'
            + "".join(rows) + "</tbody></table></div>", unsafe_allow_html=True)


    with c1:
        underlying_chart()
    with c2:
        schedule_chart()
    with c3:
        schedule_table()

    # --------------------------------------------------------------------------
    # 6. Rate & dividend term structures used by the pricer
    # --------------------------------------------------------------------------
    st.markdown("### Rate & dividend curves")
    d1, d2 = st.columns(2, gap="medium")
    obs_t = np.array([r["t"] for r in sched])

    @safe("OIS curve chart")
    def ois_chart():
        horizon = max(T, 1.0) * 1.15
        t = np.linspace(1 / 52, horizon, 200)
        z = rate_integral(rate_curve, t) / t * 100
        h = 0.25
        fwd = (rate_integral(rate_curve, t + h) - rate_integral(rate_curve, t)) / h * 100
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=t, y=z, name="Zero rate (cont.)",
                                 line=dict(color=BLUE, width=2)))
        fig.add_trace(go.Scatter(x=t, y=fwd, name="3M forward (cont.)",
                                 line=dict(color=AMBER, width=1.5, dash="dot")))
        fig.add_trace(go.Scatter(x=obs_t, y=rate_integral(rate_curve, obs_t) / obs_t * 100,
                                 mode="markers", name="Observation dates",
                                 marker=dict(color=GREEN, size=7)))
        fig.add_vline(x=T, line=dict(color=DIM, dash="dash", width=1),
                      annotation_text="maturity", annotation_font=dict(color=DIM, size=10))
        fig.update_layout(template=TEMPLATE, height=CHART_H, hovermode="x unified",
                          title=dict(text=f"{pccy} OIS curve"
                                          + (f" (shift {shift:+.0f} bp)" if shift else ""),
                                     x=0, font=dict(size=13)),
                          margin=dict(l=10, r=10, t=40, b=10),
                          legend=dict(orientation="h", y=-0.15, x=0),
                          xaxis_title="Years", yaxis_title="%")
        st.plotly_chart(fig, width="stretch", key="sp_ois_chart")

    @safe("Dividend curve chart")
    def div_chart():
        times = np.array(div_curve.times)
        starts = np.concatenate(([0.0], times[:-1]))
        pts = dividend_points_from_curve(div_curve, spot, und_curve)
        fig = go.Figure()
        fig.add_trace(go.Bar(x=(starts + times) / 2, y=pts, width=(times - starts) * 0.6,
                             name=f"Dividends / year ({ccy})", marker_color=BLUE,
                             opacity=0.75))
        fig.add_trace(go.Scatter(x=np.column_stack([starts, times]).ravel(),
                                 y=np.repeat(np.array(div_curve.yields) * 100, 2),
                                 name="Forward yield q_k (%)", yaxis="y2",
                                 line=dict(color=AMBER, width=2)))
        t = np.linspace(0, max(T, 1.0), 120)
        fig.add_trace(go.Scatter(x=t, y=market.forward(t) / spot * 100 - 100, yaxis="y2",
                                 name=f"Forward F(0,t)/S − 1 ({pccy} measure, %)",
                                 line=dict(color=GREEN, width=1.5, dash="dot")))
        fig.update_layout(template=TEMPLATE, height=CHART_H, hovermode="x unified",
                          title=dict(text=f"{name} · dividend forwards & equity forward",
                                     x=0, font=dict(size=13)),
                          margin=dict(l=10, r=10, t=40, b=10),
                          legend=dict(orientation="h", y=-0.15, x=0),
                          xaxis_title="Years",
                          yaxis=dict(title=f"Dividends ({ccy})", showgrid=False),
                          yaxis2=dict(title="%", overlaying="y", side="right"))
        st.plotly_chart(fig, width="stretch", key="sp_div_chart")

    with d1:
        ois_chart()
    with d2:
        div_chart()

    with st.expander("Methodology & pricer files"):
        st.markdown(
            "- One module per product in `pricing/`: `reverse_convertible.py`, "
            "`rc_autocallable.py`, `athena.py`, `phoenix.py`. Each implements "
            "`price(terms, market, model)` returning the price in % of notional.\n"
            "- Greeks (`pricing/base.py`) by bump-and-reprice: Delta & Gamma ±1% spot, "
            "Vega +1 vol pt, Rho +1 bp, Duration = −(1/P)·∂P/∂r.\n"
            "- Barriers are expressed in % of the initial fixing S0 (= Yahoo last close). "
            "S0 is held fixed while spot is bumped for Delta/Gamma.\n"
            "- **OIS curve** (product currency): editable quotes, ≤1Y money-market rates and "
            ">1Y par OIS swap rates (defaults: overnight fixing €STR/SOFR/TONA at the short "
            "end, ECB AAA / US Treasury par yields as proxies beyond 1Y), bootstrapped as on "
            "the Swaps page. R(t) = ∫₀ᵗ r(u)du = z(t)·t, interpolation linear in z·t "
            "(piecewise-flat forwards), flat-zero extrapolation. Each cash flow is discounted "
            "at its own date: DF(0,t) = e^{−R(t) − s_f·t}, s_f = issuer funding spread "
            "(discounting only, not in the drift). Rho / Duration = +1 bp parallel shift of "
            "the zero curve; the 'OIS curve shift' input is a scenario shift.\n"
            "- **Dividend forward curve**: piecewise-constant continuous yields q_k on annual "
            "buckets up to maturity, Q(t) = ∫₀ᵗ q(u)du, flat extrapolation. Quoted either as "
            "forward yields, or as dividend points D_k (expected dividends paid in year k, "
            "dividend-futures style), converted by solving "
            "D_k = q_k·F(0,t_{k−1})·(e^{(r_k−q_k)Δ} − 1)/(r_k − q_k) with r_k the forward "
            "rate of the underlying-currency OIS curve and F the forward. Defaults: trailing "
            "12M dividends / spot (stocks, Yahoo), indicative yields (indices; DAX is a "
            "total-return index, q = 0). Yields are kept fixed when spot is bumped.\n"
            "- **Drift**: on each simulation step [t_{j−1}, t_j] the log-drift is "
            "ΔR − ΔQ − (ρ·σ·σ_FX + σ²/2)·Δt, i.e. the forward F(0,t) = S·e^{R(t) − Q(t) − "
            "ρσσ_FX·t} is matched at every date (flat curves give back r − q − ρσσ_FX). "
            "Quanto (product currency ≠ underlying currency): R from the product-currency "
            "curve, σ_FX, ρ defaulting to 1Y realised values (Yahoo FX).\n"
            "- Reverse Convertible: Black-Scholes with deterministic r(t), q(t), Quasi-Monte "
            "Carlo with a scrambled Sobol sequence (one dimension per daily step, "
            "Z = Φ⁻¹(U)), FV = Σ C·DF(0,t_k) + DF(0,T)·mean(N[1 − I(1 − S_T/S0)⁺]).\n"
            "- RC Autocallable: exact BSM steps between observation dates with the curve "
            "drift of each period (Sobol dimension d = n dates, daily grid if American "
            "barrier); first autocall date τ per path, Price = mean of Σ DF(0,t_i)·CF_i.\n"
            "- Athena & Phoenix: same engine (`pricing/autocall.py`) with conditional coupons – "
            "Athena: coupon barrier = autocall barrier, memory; Phoenix: coupon barrier between "
            "capital and autocall barriers, memory if snowball = Yes.\n"
            f"- Pricer status: " + ", ".join(
                f"{k} {'✅' if v.implemented else '⏳'}" for k, v in PRODUCTS.items()))
