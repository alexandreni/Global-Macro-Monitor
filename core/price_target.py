"""12-month price target & model rating (Equity › Screener) – pure functions.

Methodology (sell-side style, three pillars)
--------------------------------------------
1. Fundamental value (anchor, ~90% of the signal)
   a. Intrinsic value
      • industrial companies: 2-stage DCF on free cash flow to the firm (FCFF)
        – base FCFF = average FCF margin of the last fiscal years × last revenue
          + after-tax interest (levered FCF → FCFF), so one-off capex years are smoothed;
        – growth: blend of 3Y revenue CAGR and Yahoo consensus revenue growth, clipped,
          fading linearly to the terminal growth rate over 10 years;
        – WACC = E/V·ke + D/V·kd·(1−t); ke = local 10Y yield + Blume-adjusted β × ERP
          + a specific risk premium from the balance-sheet fragility score;
        – equity = EV − net debt − minorities.
      • banks / insurers: residual-income (justified P/B) model,
        P/B = (ROE − g) / (ke − g), on a 3-year average ROE.
      The 1Y value = intrinsic value × (1 + ke) − next 12M dividend (value accretes at the
      cost of equity, minus what is paid out).
   b. Relative value: target multiple = 50% peer median forward P/E (P/B for financials)
      adjusted ±30% for the company's quality vs peers (ROIC, growth, margins, FCF margin,
      fragility) + 50% the stock's own current multiple (franchise-specific anchor: limits
      re-ratings driven only by an imperfect peer set), applied to forward EPS rolled one
      year ahead (book value grown at g for financials).
   Fundamental value = 50% intrinsic + 50% relative (100% of the one available).
2. Momentum overlay (±6% max): 12-1M return (Jegadeesh-Titman), 6M return, distance to
   the 200-day MA – momentum persists over 3-12 months, so it tilts the 1Y target.
3. Macro overlay (±6% max): Equity › Sectors macro score of the company's sector in its
   home economy (factor betas × macro factors + regime tilt) and the Global Economy
   equity view of that economy. Macro also enters the valuation through the risk-free rate.

Target = fundamental value × (1 + momentum tilt + macro tilt). Bear / bull scenarios
re-run the valuation with shocked growth, discount rate, multiple and overlays; the
probability-weighted target uses 25 / 50 / 25.
Rating on expected total return (price + dividend): BUY ≥ +10%, SELL ≤ −10%, else HOLD.
Rules-based illustration from free data, not investment advice.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

NAN = np.nan
ERP = 4.5                 # equity risk premium (%), mature-market implied ERP (Damodaran-type)
TILT_MAX = 6.0            # max overlay (%) for momentum and for macro, each
BUY, SELL = 10.0, -10.0   # expected total return thresholds (%)
SCENARIOS = {"Bear": {"dg": -3.0, "dw": 1.0, "dm": -0.15, "ov": -1.0, "p": 0.25},
             "Base": {"dg": 0.0, "dw": 0.0, "dm": 0.0, "ov": 0.0, "p": 0.50},
             "Bull": {"dg": 3.0, "dw": -1.0, "dm": 0.15, "ov": 1.0, "p": 0.25}}

# Yahoo sector → GICS (Equity › Sectors engine)
YAHOO_TO_GICS = {"Technology": "Information Technology", "Financial Services": "Financials",
                 "Healthcare": "Health Care", "Consumer Cyclical": "Consumer Discretionary",
                 "Consumer Defensive": "Consumer Staples", "Basic Materials": "Materials",
                 "Communication Services": "Communication Services", "Energy": "Energy",
                 "Industrials": "Industrials", "Utilities": "Utilities",
                 "Real Estate": "Real Estate"}
EURO_AREA = {"France", "Germany", "Italy", "Spain", "Netherlands", "Belgium", "Austria",
             "Finland", "Ireland", "Portugal", "Greece", "Luxembourg", "Slovakia", "Slovenia",
             "Estonia", "Latvia", "Lithuania", "Croatia", "Cyprus", "Malta", "Bulgaria"}
OTHER_EUROPE = {"United Kingdom", "Switzerland", "Sweden", "Denmark", "Norway", "Poland",
                "Czech Republic", "Hungary", "Jersey", "Guernsey", "Isle of Man"}
TERMINAL_G = {"United States": 2.5, "Eurozone": 2.0, "France": 2.0, "Japan": 1.0, "China": 3.0}


def home_economy(country: str) -> tuple[str, str, str]:
    """(macro economy, Equity › Sectors universe, note) for a company's country."""
    c = country or ""
    if c in ("United States", "Canada"):
        return "United States", "US / S&P 500", "" if c == "United States" else \
            "Canada mapped to the US cycle."
    if c == "France":
        return "France", "Europe / Stoxx 600", ""
    if c in EURO_AREA:
        return "Eurozone", "Europe / Stoxx 600", ""
    if c in OTHER_EUROPE:
        return "Eurozone", "Europe / Stoxx 600", f"{c} mapped to the euro-area cycle."
    if c == "Japan":
        return "Japan", "Japan / TOPIX", ""
    if c in ("China", "Hong Kong", "Macau"):
        return "China", "China / CSI 300", ""
    return "United States", "US / S&P 500", \
        f"{c or 'Unknown country'}: no dedicated macro model, global (US) cycle used."


def _clip(x: float, lo: float, hi: float) -> float:
    return float(np.clip(x, lo, hi)) if x is not None and np.isfinite(x) else NAN


def _row(df: pd.DataFrame, names: list[str]) -> pd.Series:
    from core.fundamentals import row
    return row(df, names).dropna()


def _last(df, names) -> float:
    s = _row(df, names)
    return float(s.iloc[-1]) if len(s) else NAN


# --------------------------------------------------------------------------
# 1. Discount rate
# --------------------------------------------------------------------------
def cost_of_capital(rf: float, beta: float, frag_bs: float, mcap: float, debt: float,
                    interest: float, tax_rate: float) -> dict:
    """WACC components (all in %). rf = local 10Y yield."""
    rf = _clip(rf, 0.5, 12) if np.isfinite(rf) else 4.0
    b_raw = beta if beta is not None and np.isfinite(beta) else 1.0
    b = 0.67 * _clip(b_raw, 0.3, 2.5) + 0.33          # Blume adjustment toward 1
    srp = 1.5 * frag_bs / 100 if np.isfinite(frag_bs) else 0.5
    ke = rf + b * ERP + srp
    t = _clip(tax_rate, 0, 35) / 100 if np.isfinite(tax_rate) else 0.25
    kd = interest / debt * 100 if debt and debt > 0 and np.isfinite(interest) else rf + 1.5
    kd = _clip(kd, rf, rf + 6)
    d = debt if np.isfinite(debt) and debt > 0 else 0.0
    e = mcap if np.isfinite(mcap) and mcap > 0 else NAN
    wd = d / (d + e) if np.isfinite(e) else 0.2
    wacc = max((1 - wd) * ke + wd * kd * (1 - t), 6.0)
    return {"rf": rf, "beta": b_raw, "beta_adj": b, "srp": srp, "ke": ke, "kd": kd,
            "tax": t * 100, "wd": wd * 100, "wacc": wacc}


# --------------------------------------------------------------------------
# 2. Intrinsic value
# --------------------------------------------------------------------------
def dcf_inputs(fin: dict, rev_g_consensus: float) -> dict:
    inc, bs, cf = fin.get("income"), fin.get("balance"), fin.get("cashflow")
    rev = _row(inc, ["Total Revenue", "Operating Revenue"])
    ocf = _row(cf, ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities"])
    capex = _row(cf, ["Capital Expenditure", "Purchase Of PPE"])
    fcf = _row(cf, ["Free Cash Flow"])
    if fcf.empty:
        fcf = (ocf + capex).dropna()
    margins = (fcf / rev.reindex(fcf.index)).dropna().iloc[-4:]
    interest = abs(_last(inc, ["Interest Expense", "Interest Expense Non Operating"]))
    cagr = NAN
    if len(rev) >= 4 and rev.iloc[-4] > 0 and rev.iloc[-1] > 0:
        cagr = ((rev.iloc[-1] / rev.iloc[-4]) ** (1 / 3) - 1) * 100
    parts = [x for x in (cagr, rev_g_consensus) if np.isfinite(x)]
    g0 = _clip(np.mean(parts), -5, 20) if parts else 3.0
    return {
        "rev": float(rev.iloc[-1]) if len(rev) else NAN,
        "fcf_margin": float(margins.mean() * 100) if len(margins) else NAN,
        "interest": interest if np.isfinite(interest) else 0.0,
        "debt": _last(bs, ["Total Debt"]),
        "cash": _last(bs, ["Cash Cash Equivalents And Short Term Investments",
                           "Cash And Cash Equivalents"]),
        "minority": _last(bs, ["Minority Interest"]),
        "equity": _last(bs, ["Stockholders Equity", "Common Stock Equity"]),
        "g0": g0, "cagr": cagr,
    }


def dcf(inp: dict, wacc: float, g_term: float, tax: float, dg: float = 0.0,
        years: int = 10) -> dict:
    """2-stage FCFF DCF → equity value (reporting currency). Growth fades linearly from
    g0 (+dg) to g_term over `years`."""
    rev, m = inp["rev"], inp["fcf_margin"]
    if not (np.isfinite(rev) and np.isfinite(m)) or m <= 0 or wacc <= g_term + 1:
        return {"equity": NAN}
    fcff0 = rev * m / 100 + inp["interest"] * (1 - tax / 100)
    g0 = inp["g0"] + dg
    w, gt = wacc / 100, g_term / 100
    pv, f, flows = 0.0, fcff0, []
    for y in range(1, years + 1):
        g = (g0 + (g_term - g0) * (y - 1) / (years - 1)) / 100
        f *= 1 + g
        pv += f / (1 + w) ** y
        flows.append(f)
    tv = flows[-1] * (1 + gt) / (w - gt)
    pv_tv = tv / (1 + w) ** years
    ev = pv + pv_tv
    net_debt = np.nan_to_num(inp["debt"]) - np.nan_to_num(inp["cash"])
    eq = ev - net_debt - np.nan_to_num(inp["minority"])
    return {"equity": eq if eq > 0 else NAN, "ev": ev, "fcff0": fcff0, "tv_share": pv_tv / ev * 100,
            "net_debt": net_debt}


def residual_income(fin: dict, ke: float, g_term: float, roe_hist: pd.Series) -> dict:
    """Justified P/B for financials: P/B = (ROE − g) / (ke − g) on a 3Y average ROE."""
    bs = fin.get("balance")
    equity = _last(bs, ["Stockholders Equity", "Common Stock Equity"])
    roe = float(roe_hist.dropna().iloc[-3:].mean()) if roe_hist is not None and \
        roe_hist.dropna().size else NAN
    if not (np.isfinite(equity) and np.isfinite(roe)) or equity <= 0 or ke <= g_term + 0.5:
        return {"equity": NAN}
    roe = _clip(roe, 0, 30)
    pb = max((roe - g_term) / (ke - g_term), 0.2)
    return {"equity": equity * pb, "pb": pb, "roe": roe}


# --------------------------------------------------------------------------
# 3. Relative value
# --------------------------------------------------------------------------
def quality_adjustment(t: pd.DataFrame, frag: dict) -> tuple[float, list[str]]:
    """Premium / discount (−30%..+30%) to the peer multiple from the company's percentile
    rank vs peers on value drivers, minus a fragility penalty."""
    keys = [("roic", "ROIC"), ("rev_cagr", "3Y growth"), ("ebit_m", "EBIT margin"),
            ("fcf_m", "FCF margin"), ("roe", "ROE")]
    pcts, why = [], []
    for k, lbl in keys:
        if k in t.index and np.isfinite(t.loc[k, "pct"]):
            p = float(t.loc[k, "pct"])
            pcts.append(p)
            if p >= 75 or p <= 25:
                why.append(f"{lbl} {'top' if p >= 75 else 'bottom'} quartile")
    if not pcts:
        return 0.0, []
    adj = (np.mean(pcts) - 50) / 50 * 0.30
    sc = [f["score"] for f in frag.values() if np.isfinite(f["score"])]
    if sc:
        pen = max(np.mean(sc) - 30, 0) / 70 * 0.10        # up to −10% for fragile names
        adj -= pen
        if pen > 0.02:
            why.append("fragility discount")
    return float(np.clip(adj, -0.30, 0.30)), why


def peer_multiple(quotes: pd.DataFrame, field: str, lo: float, hi: float) -> tuple[float, int]:
    if quotes is None or quotes.empty or field not in quotes:
        return NAN, 0
    v = pd.to_numeric(quotes[field], errors="coerce")
    v = v[(v > lo) & (v < hi)]
    return (float(v.median()), int(len(v))) if len(v) >= 3 else (NAN, int(len(v)))


# --------------------------------------------------------------------------
# 4. Overlays
# --------------------------------------------------------------------------
def momentum_signal(close: pd.Series) -> dict:
    """Score in [-1, 1] from 12-1M return, 6M return and distance to the 200-day MA."""
    s = close.dropna()
    if len(s) < 210:
        return {"score": 0.0, "parts": {}, "ok": False}
    px = float(s.iloc[-1])

    def ret(months: int, skip: int = 0) -> float:
        end = s[s.index <= s.index[-1] - pd.DateOffset(months=skip)]
        start = s[s.index <= s.index[-1] - pd.DateOffset(months=months)]
        return (float(end.iloc[-1]) / float(start.iloc[-1]) - 1) * 100 \
            if len(end) and len(start) else NAN

    r12_1, r6 = ret(12, 1), ret(6)
    ma200 = float(s.iloc[-200:].mean())
    d200 = (px / ma200 - 1) * 100
    vol = float(np.log(s).diff().iloc[-252:].std() * np.sqrt(252) * 100)
    # scale each signal by the stock's own volatility (a 20% move is noise for a 60%-vol name)
    v = max(vol, 15.0)
    comp = [(0.5, _clip(r12_1 / v, -1, 1)), (0.25, _clip(r6 / (v * 0.7), -1, 1)),
            (0.25, _clip(d200 / (v * 0.5), -1, 1))]
    comp = [(w, x) for w, x in comp if np.isfinite(x)]
    score = sum(w * x for w, x in comp) / sum(w for w, _ in comp) if comp else 0.0
    return {"score": float(score), "ok": True, "vol": vol,
            "parts": {"12-1M return": r12_1, "6M return": r6, "vs 200-day MA": d200}}


def macro_signal(sector_raw: float, equity_view: float) -> float:
    """Score in [-1, 1]: 70% sector macro score (raw ≈ −1.2..+1.2), 30% economy equity view."""
    parts = []
    if np.isfinite(sector_raw):
        parts.append((0.7, _clip(sector_raw / 1.2, -1, 1)))
    if np.isfinite(equity_view):
        parts.append((0.3, _clip(equity_view, -1, 1)))
    return float(sum(w * x for w, x in parts) / sum(w for w, _ in parts)) if parts else 0.0


# --------------------------------------------------------------------------
# 5. Assembly
# --------------------------------------------------------------------------
def build(*, fin: dict, info: dict, price: float, fx: float, shares: float, mcap_rep: float,
          financial: bool, t: pd.DataFrame, frag: dict, roe_hist: pd.Series,
          peer_quotes: pd.DataFrame, close: pd.Series, rf: float, economy: str,
          sector_macro_raw: float, equity_view: float) -> dict:
    """Price target, scenarios, rating and pillar breakdown. Values per share in the
    listing currency. fx = reporting-currency units per 1 listing-currency unit."""
    to_px = lambda eq: eq / shares / fx if np.isfinite(eq) and shares and fx else NAN  # noqa: E731
    g_term = TERMINAL_G.get(economy, 2.5)
    g_term = min(g_term, max(rf - 0.5, 1.0)) if np.isfinite(rf) else g_term
    inp = dcf_inputs(fin, (info.get("revenueGrowth") or NAN) * 100
                     if info.get("revenueGrowth") is not None else NAN)
    tax_r = t.loc["tax_rate", "value"] if "tax_rate" in t.index else NAN
    coc = cost_of_capital(rf, info.get("beta") or NAN,
                          frag.get("balance", {}).get("score", NAN), mcap_rep, inp["debt"],
                          inp["interest"], tax_r)
    div_ps = info.get("dividendRate") or 0.0
    fpe = info.get("forwardPE")
    eps_fwd = price / fpe if fpe and fpe > 0 else NAN
    g_eps = _clip(inp["g0"], 0, 15)
    q_adj, q_why = quality_adjustment(t, frag)
    if financial:
        peer_mult, n_mult = peer_multiple(peer_quotes, "priceToBook", 0.1, 8)
        mult_name = "P/B"
        bvps = to_px(inp["equity"])
        own = price / bvps if np.isfinite(bvps) and bvps > 0 else NAN
        own = own if 0.1 < own < 8 else NAN
    else:
        peer_mult, n_mult = peer_multiple(peer_quotes, "forwardPE", 3, 80)
        mult_name = "forward P/E"
        own = fpe if fpe and 3 < fpe < 80 else NAN
    # target multiple: quality-adjusted peer median and the stock's own multiple, 50/50
    parts = [x for x in (peer_mult * (1 + q_adj) if np.isfinite(peer_mult) else NAN, own)
             if np.isfinite(x)]
    tgt_mult = float(np.mean(parts)) if parts else NAN
    mom = momentum_signal(close)
    mac = macro_signal(sector_macro_raw, equity_view)

    def scenario(dg: float, dw: float, dm: float, ov: float) -> dict:
        ke = coc["ke"] + dw
        if financial:
            intr = to_px(residual_income(fin, ke, g_term, roe_hist)["equity"])
            rel = tgt_mult * (1 + dm) * bvps * (1 + g_term / 100) \
                if np.isfinite(tgt_mult) and np.isfinite(bvps) else NAN
        else:
            intr = to_px(dcf(inp, coc["wacc"] + dw, g_term, coc["tax"], dg)["equity"])
            rel = tgt_mult * (1 + dm) * eps_fwd * (1 + (g_eps + dg) / 100) \
                if np.isfinite(tgt_mult) and np.isfinite(eps_fwd) and eps_fwd > 0 else NAN
        intr_1y = intr * (1 + ke / 100) - div_ps if np.isfinite(intr) else NAN
        vals = [(0.5, intr_1y), (0.5, rel)]
        vals = [(w, x) for w, x in vals if np.isfinite(x) and x > 0]
        fund = sum(w * x for w, x in vals) / sum(w for w, _ in vals) if vals else NAN
        tilt_m = TILT_MAX / 100 * float(np.clip(mom["score"] + 0.5 * ov, -1, 1))
        tilt_x = TILT_MAX / 100 * float(np.clip(mac + 0.5 * ov, -1, 1))
        tgt = fund * (1 + tilt_m + tilt_x) if np.isfinite(fund) else NAN
        return {"intrinsic": intr, "intrinsic_1y": intr_1y, "relative": rel,
                "fundamental": fund, "tilt_mom": tilt_m * 100, "tilt_macro": tilt_x * 100,
                "target": tgt}

    sc = {k: scenario(v["dg"], v["dw"], v["dm"], v["ov"]) for k, v in SCENARIOS.items()}
    base = sc["Base"]["target"]
    tg = [(SCENARIOS[k]["p"], sc[k]["target"]) for k in sc if np.isfinite(sc[k]["target"])]
    pw = sum(p * x for p, x in tg) / sum(p for p, _ in tg) if tg else NAN
    upside = (base / price - 1) * 100 if np.isfinite(base) and price else NAN
    dy = div_ps / price * 100 if price else 0.0
    etr = upside + dy if np.isfinite(upside) else NAN
    rating = ("n/a" if not np.isfinite(etr) else "BUY" if etr >= BUY else
              "SELL" if etr <= SELL else "HOLD")
    # pillar signs and conviction
    fund_up = (sc["Base"]["fundamental"] / price - 1) * 100 \
        if np.isfinite(sc["Base"]["fundamental"]) and price else NAN
    signs = [np.sign(fund_up) if np.isfinite(fund_up) and abs(fund_up) >= 5 else 0,
             np.sign(mom["score"]) if abs(mom["score"]) >= 0.2 else 0,
             np.sign(mac) if abs(mac) >= 0.2 else 0]
    direction = np.sign(etr) if np.isfinite(etr) else 0
    agree = sum(1 for s in signs if s == direction and s != 0)
    conviction = "High" if agree == 3 else "Medium" if agree == 2 else "Low"
    b0 = sc["Base"]
    n_methods = sum(np.isfinite(x) for x in (b0["intrinsic_1y"], b0["relative"]))
    if n_methods < 2 and conviction == "High":     # a single valuation method: cap conviction
        conviction = "Medium"
    # DCF sensitivity (WACC × terminal g), base case
    sens = None
    if not financial and np.isfinite(sc["Base"]["intrinsic"]):
        ws = [coc["wacc"] + d for d in (-1, -0.5, 0, 0.5, 1)]
        gs = [g_term + d for d in (-1, -0.5, 0, 0.5, 1)]
        sens = pd.DataFrame([[to_px(dcf(inp, w, g, coc["tax"])["equity"]) for g in gs]
                             for w in ws],
                            index=[f"{w:.1f}%" for w in ws], columns=[f"{g:.1f}%" for g in gs])
    return {
        "scenarios": sc, "target": base, "pw_target": pw, "upside": upside, "div_yield": dy,
        "etr": etr, "rating": rating, "conviction": conviction, "pillar_signs": signs,
        "n_methods": n_methods,
        "fund_upside": fund_up, "coc": coc, "g_term": g_term, "inputs": inp,
        "eps_fwd": eps_fwd, "g_eps": g_eps, "peer_mult": peer_mult, "n_mult": n_mult,
        "mult_name": mult_name, "own_mult": own, "tgt_mult": tgt_mult, "q_adj": q_adj * 100, "q_why": q_why, "momentum": mom,
        "macro": mac, "sens": sens, "financial": financial,
        "method": "Residual income (justified P/B)" if financial else "DCF (FCFF, 2-stage)",
    }


def consensus(info: dict, recs: pd.DataFrame | None, price: float) -> dict:
    """Street consensus from Yahoo: mean / median / high / low target, rating mix."""
    mean = info.get("targetMeanPrice")
    n = info.get("numberOfAnalystOpinions") or 0
    counts = {}
    if recs is not None and not recs.empty:
        r0 = recs[recs["period"] == "0m"] if "period" in recs else recs.head(1)
        if len(r0):
            r0 = r0.iloc[0]
            counts = {k: int(r0.get(c, 0) or 0) for k, c in
                      (("Strong buy", "strongBuy"), ("Buy", "buy"), ("Hold", "hold"),
                       ("Sell", "sell"), ("Strong sell", "strongSell"))}
    rm = info.get("recommendationMean")
    label = ("n/a" if not rm else "Strong buy" if rm <= 1.5 else "Buy" if rm <= 2.5 else
             "Hold" if rm <= 3.5 else "Sell" if rm <= 4.5 else "Strong sell")
    return {"mean": mean, "median": info.get("targetMedianPrice"),
            "high": info.get("targetHighPrice"), "low": info.get("targetLowPrice"),
            "n": n, "rec_mean": rm, "label": label, "counts": counts,
            "upside": (mean / price - 1) * 100 if mean and price else NAN}


def narrative(pt: dict, cons: dict, name: str, ccy: str, price: float) -> list[tuple[str, str]]:
    """Investment-case paragraphs (title, html-safe text)."""
    f = lambda x, nd=2: "n/a" if x is None or not np.isfinite(x) else f"{x:,.{nd}f}"  # noqa: E731
    b = pt["scenarios"]["Base"]
    out = []
    txt = (f"Our 12-month target of <b>{f(pt['target'])} {ccy}</b> implies "
           f"{f(pt['upside'], 1)}% price upside and {f(pt['etr'], 1)}% expected total return "
           f"including a {f(pt['div_yield'], 1)}% dividend yield, hence a "
           f"<b>{pt['rating']}</b> rating ({pt['conviction'].lower()} conviction: "
           f"{sum(1 for s in pt['pillar_signs'] if s)} of 3 pillars give a clear signal).")
    out.append(("Investment view", txt))
    c = pt["coc"]
    if pt["financial"]:
        ri = f"residual-income value {f(b['intrinsic'])} {ccy} (justified P/B on a " \
             f"cost of equity of {f(c['ke'], 1)}%)"
    else:
        inp = pt["inputs"]
        ri = (f"DCF value {f(b['intrinsic'])} {ccy} (WACC {f(c['wacc'], 1)}%, growth "
              f"{f(inp['g0'], 1)}% fading to {f(pt['g_term'], 1)}%, normalised FCF margin "
              f"{f(inp['fcf_margin'], 1)}%)")
    rel = (f"target {pt['mult_name']} {f(pt['tgt_mult'], 1)}x = average of the peer median "
           f"{f(pt['peer_mult'], 1)}x {'+' if pt['q_adj'] >= 0 else '−'}{abs(pt['q_adj']):.0f}% "
           "quality adjustment" + (f" ({', '.join(pt['q_why'])})" if pt["q_why"] else "")
           + f" and the stock's own {f(pt['own_mult'], 1)}x → {f(b['relative'])} {ccy}") \
        if np.isfinite(b["relative"]) else \
        "relative valuation unavailable (not enough peer multiples)"
    if np.isfinite(b["intrinsic_1y"]):
        ri += f", rolled forward at the cost of equity to {f(b['intrinsic_1y'])} {ccy}"
    else:
        ri = ("intrinsic value not computable (negative normalised free cash flow or "
              "earnings) – relative valuation only, so conviction is capped")
    out.append(("Fundamental value",
                f"Fundamental fair value in 12 months {f(b['fundamental'])} {ccy} "
                f"({f(pt['fund_upside'], 1)}% vs the current {f(price)}): {ri}; {rel}."))
    m = pt["momentum"]
    if m["ok"]:
        p = m["parts"]
        out.append(("Momentum",
                    f"12-1M return {f(p['12-1M return'], 1)}%, 6M {f(p['6M return'], 1)}%, "
                    f"price {f(p['vs 200-day MA'], 1)}% vs its 200-day average (volatility "
                    f"{f(m['vol'], 0)}%): momentum score {m['score']:+.2f} → "
                    f"{b['tilt_mom']:+.1f}% on the target."))
    out.append(("Macro",
                f"Macro score {pt['macro']:+.2f} (sector sensitivity to the current growth, "
                f"inflation, rates, USD, commodities and credit factors + the economy's equity "
                f"view) → {b['tilt_macro']:+.1f}%. The local 10Y yield of {f(c['rf'], 2)}% "
                "sets the risk-free rate of the discount rate."))
    if cons["mean"]:
        gap = (pt["target"] / cons["mean"] - 1) * 100 if np.isfinite(pt["target"]) else NAN
        out.append(("Vs Street consensus",
                    f"{cons['n']} analysts: mean target {f(cons['mean'])} {ccy} "
                    f"({f(cons['upside'], 1)}%), consensus <b>{cons['label']}</b>. Our target is "
                    f"{f(abs(gap), 1)}% {'above' if gap >= 0 else 'below'} the Street"
                    + (" – a material divergence worth investigating (estimates, cycle "
                       "assumptions)." if np.isfinite(gap) and abs(gap) >= 15 else ".")))
    return out
