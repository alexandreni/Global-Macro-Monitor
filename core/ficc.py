"""FICC macro link & allocation engine – pure functions (no network, no Streamlit).

Inputs: core.macro_store.load_ficc_market() (yields, policy rates, credit OAS, FX, fiscal)
+ the Global Economy indicator matrix M and its regime assessments (macro_store.assess).

1. market_overview(mk, M, A)  → Block A: curve regimes, CB restriction, peripheral spreads,
                                 credit valuation / momentum, FX vs rate differentials
2. macro_signals(...)          → Global Economy variables standardised to [-1, 1]
   transmission(signals)       → Block B: contribution of each variable to each FICC segment
3. allocation(mk, M, A, ...)   → Block C: OVERWEIGHT / NEUTRAL / UNDERWEIGHT per segment
Every sensitivity and threshold is a constant below. Rules-based illustration, not advice.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

NAN = np.nan
EMPTY = pd.Series(dtype=float)
M1, M3 = pd.DateOffset(months=1), pd.DateOffset(months=3)


# --------------------------------------------------------------------------
# Series helpers
# --------------------------------------------------------------------------
def last(s: pd.Series | None) -> float:
    s = EMPTY if s is None else s.dropna()
    return float(s.iloc[-1]) if len(s) else NAN


def chg(s: pd.Series | None, off=M1, scale: float = 100.0) -> float:
    """Level change over `off` (default in bp for a % series)."""
    s = EMPTY if s is None else s.dropna()
    if len(s) < 2:
        return NAN
    ref = s[s.index <= s.index[-1] - off]
    return (float(s.iloc[-1]) - float(ref.iloc[-1])) * scale if len(ref) else NAN


def pct_chg(s: pd.Series | None, off=M3) -> float:
    return chg(s, off, 1.0) / abs(_ref(s, off)) * 100 if pd.notna(_ref(s, off)) else NAN


def _ref(s, off) -> float:
    s = EMPTY if s is None else s.dropna()
    if len(s) < 2:
        return NAN
    ref = s[s.index <= s.index[-1] - off]
    return float(ref.iloc[-1]) if len(ref) and ref.iloc[-1] != 0 else NAN


def pctile(s: pd.Series | None, years: int = 3) -> float:
    """Percentile of the last value within its trailing `years` window (0-100)."""
    s = EMPTY if s is None else s.dropna()
    if len(s) < 20:
        return NAN
    w = s[s.index >= s.index[-1] - pd.DateOffset(years=years)]
    return float((w <= w.iloc[-1]).mean() * 100)


def spread(a: pd.Series | None, b: pd.Series | None) -> pd.Series:
    if a is None or b is None or a.empty or b.empty:
        return EMPTY
    both = pd.concat({"a": a, "b": b}, axis=1, sort=True).ffill(limit=5).dropna()
    return both["a"] - both["b"]


def clip(v: float, scale: float) -> float:
    return float(np.clip(v / scale, -1, 1)) if v is not None and pd.notna(v) else NAN


def nanmean(xs) -> float:
    xs = [x for x in xs if x is not None and pd.notna(x)]
    return float(np.mean(xs)) if xs else NAN


def _obs_chg(o: dict, months: int) -> float:
    s = o.get("s", EMPTY) if o else EMPTY
    if s is not None and len(s) > 1:
        ref = s[s.index <= s.index[-1] - pd.DateOffset(months=months)]
        if len(ref):
            return float(s.iloc[-1] - ref.iloc[-1])
    if o and pd.notna(o.get("previous", NAN)) and pd.notna(o.get("value", NAN)):
        return float(o["value"] - o["previous"])
    return NAN


def _v(m: dict, k: str) -> float:
    return m.get(k, {}).get("value", NAN) if m else NAN


# --------------------------------------------------------------------------
# Block A · FICC market overview
# --------------------------------------------------------------------------
def curve_regime(y2: pd.Series, y10: pd.Series) -> dict:
    """1M curve move classified as bull/bear steepening/flattening."""
    c = spread(y10, y2)
    c1m, s1m, l1m = chg(c), chg(y2), chg(y10)
    if pd.isna(c1m) or pd.isna(s1m):
        return {"label": "n/a", "level": last(c) * 100, "d_curve": c1m, "d2": s1m, "d10": l1m}
    if abs(c1m) < 3:
        label = "Parallel shift" if abs(s1m) >= 5 else "Stable curve"
    elif c1m > 0:
        label = "Bull steepening" if s1m < 0 else "Bear steepening"
    else:
        label = "Bear flattening" if s1m > 0 else "Bull flattening"
    return {"label": label, "level": last(c) * 100, "d_curve": c1m, "d2": s1m, "d10": l1m,
            "pctile": pctile(c)}


CURVE_MEANING = {
    "Bull steepening": "front end rallying on rate-cut expectations",
    "Bear steepening": "term premium rising, long end under pressure (supply / inflation risk)",
    "Bear flattening": "front end repricing to a more hawkish policy path",
    "Bull flattening": "long end bid on growth worries or safe-haven demand",
    "Parallel shift": "the whole curve moving together",
    "Stable curve": "little change in the curve shape",
    "n/a": "insufficient data",
}


def restriction(real: float) -> str:
    if pd.isna(real):
        return "n/a"
    return ("very restrictive" if real > 2 else "restrictive" if real > 1 else
            "neutral" if real > -0.25 else "accommodative")


def central_banks(mk: dict, M: dict) -> list[dict]:
    fr, on, cv = mk["fred"], mk["on"], mk["curves"]
    fed = (fr["fed_u"] + fr["fed_l"].reindex(fr["fed_u"].index).ffill()) / 2 \
        if len(fr["fed_u"]) else EMPTY
    banks = [("Fed", fed, "United States", "United States"),
             ("ECB", fr["ecb"], "Germany", "Eurozone"),
             ("BoE", on.get("SONIA", EMPTY), "United Kingdom", None),
             ("BoJ", on.get("TONAR", EMPTY), "Japan", "Japan")]
    out = []
    for name, pol, country, econ in banks:
        p = last(pol)
        y2 = last(cv.get(country, {}).get("2Y"))
        core = _v(M.get(econ, {}), "core") if econ else NAN
        real = p - core if pd.notna(p) and pd.notna(core) else NAN
        priced = (y2 - p) * 100 if pd.notna(y2) and pd.notna(p) else NAN
        out.append({"bank": name, "policy": p, "core": core, "real": real, "y2": y2,
                    "priced": priced, "stance": restriction(real),
                    "moves": (f"≈{abs(priced) / 25:.1f} {'cut' if priced < 0 else 'hike'}s priced"
                              if pd.notna(priced) and abs(priced) >= 12.5 else "on hold priced"
                              if pd.notna(priced) else "n/a")})
    return out


def market_overview(mk: dict, M: dict) -> dict:
    cv, fr, fx = mk["curves"], mk["fred"], mk["fx"]
    us, de = cv["United States"], cv["Germany"]
    curves = {"US": curve_regime(us.get("2Y"), us.get("10Y")),
              "Germany": curve_regime(de.get("2Y"), de.get("10Y"))}
    periph = {}
    for name, c in (("OAT–Bund", "France"), ("BTP–Bund", "Italy")):
        s = spread(cv[c].get("10Y"), de.get("10Y")) * 100
        periph[name] = {"s": s, "level": last(s), "d1m": chg(s, M1, 1), "d3m": chg(s, M3, 1),
                        "pctile": pctile(s)}
    credit = {}
    for key, name, ykey in (("us_ig", "US IG", "us_ig_y"), ("us_hy", "US HY", "us_hy_y"),
                            ("eu_hy", "Euro HY", "eu_hy_y")):
        s = fr[key] * 100
        credit[name] = {"s": s, "level": last(s), "d1m": chg(s, M1, 1), "d3m": chg(s, M3, 1),
                        "pctile": pctile(s), "yield": last(fr[ykey])}
    ratio = (fr["us_hy"] / fr["us_ig"]).dropna() if len(fr["us_hy"]) else EMPTY
    credit["ratio"] = {"level": last(ratio), "avg": float(ratio.tail(756).mean())
                       if len(ratio) else NAN, "pctile": pctile(ratio)}
    us_de_2y = spread(us.get("2Y"), de.get("2Y")) * 100
    us_de_10y = spread(us.get("10Y"), de.get("10Y")) * 100
    de_core = _v(M.get("Eurozone", {}), "core")
    real_diff = (last(fr["real10"]) - (last(de.get("10Y")) - de_core)) \
        if pd.notna(de_core) else NAN
    eur = fx["eurusd"]
    corr = NAN
    if len(eur) > 60 and len(us_de_2y) > 60:
        j = pd.concat({"fx": eur, "d": -us_de_2y}, axis=1).ffill(limit=3).dropna()
        j = j[j.index >= j.index[-1] - pd.DateOffset(months=6)]
        if len(j) > 40:
            corr = float(j["fx"].corr(j["d"]))
    fxo = {"dxy": last(fx["dxy"]), "dxy_1m": pct_chg(fx["dxy"], M1), "dxy_3m": pct_chg(fx["dxy"], M3),
           "eurusd": last(eur), "eurusd_1m": pct_chg(eur, M1), "eurusd_3m": pct_chg(eur, M3),
           "usdjpy": last(fx["usdjpy"]), "usdjpy_1m": pct_chg(fx["usdjpy"], M1),
           "usdjpy_3m": pct_chg(fx["usdjpy"], M3),
           "us_de_2y": last(us_de_2y), "d_us_de_2y": chg(us_de_2y, M3, 1),
           "us_de_10y": last(us_de_10y), "us_jp_2y": last(spread(us.get("2Y"), cv["Japan"].get("2Y"))) * 100,
           "real_diff": real_diff, "corr": corr, "dxy_pctile": pctile(fx["dxy"])}
    return {"curves": curves, "cbs": central_banks(mk, M), "periph": periph, "credit": credit,
            "fx": fxo, "us_de_2y_s": us_de_2y}


# --------------------------------------------------------------------------
# Block B · macro → FICC transmission
# --------------------------------------------------------------------------
MACRO_VARS = ["inflation", "growth", "labour", "fiscal", "oil", "policy"]
MACRO_LABEL = {"inflation": "Inflation & wages", "growth": "Growth / PMI",
               "labour": "Labour market", "fiscal": "Deficits & issuance",
               "oil": "Oil & commodities", "policy": "Real policy rate"}
MACRO_TEXT = {  # (signal +, signal −)
    "inflation": ("inflation & wages running hot", "disinflation"),
    "growth": ("growth / PMIs firming", "growth / PMIs slowing"),
    "labour": ("a tightening labour market", "a loosening labour market"),
    "fiscal": ("large deficits and heavy issuance", "fiscal consolidation"),
    "oil": ("rising oil & commodities", "falling oil & commodities"),
    "policy": ("a restrictive real policy rate", "accommodative real rates"),
}
SEGMENTS = ["front", "long", "steep", "be", "ig", "hy", "sov", "ccy"]
SEG_LABEL = {"front": "Front end (2Y)", "long": "Long end (10–30Y)",
             "steep": "2s10s steepener", "be": "Breakevens", "ig": "IG credit",
             "hy": "HY credit", "sov": "Sovereign spreads", "ccy": "Home currency"}
# Response of each segment's *holder return* to a +1 macro signal
# (+ = supportive: yields / spreads lower, breakevens wider, currency stronger, curve steeper)
BETA = pd.DataFrame({
    "front": [-1.0, -0.5, -0.7, 0.0, -0.4, 0.6],
    "long":  [-0.7, -0.6, -0.3, -1.0, -0.3, 0.4],
    "steep": [-0.3, 0.4, -0.3, 0.8, -0.1, 0.5],
    "be":    [1.0, 0.3, 0.3, 0.2, 0.8, -0.5],
    "ig":    [-0.3, 0.5, 0.2, -0.2, -0.1, -0.2],
    "hy":    [-0.3, 1.0, 0.3, 0.0, 0.2, -0.5],
    "sov":   [-0.3, 0.6, 0.0, -1.0, -0.2, -0.3],
    "ccy":   [0.5, 0.5, 0.3, -0.3, 0.0, 0.6],
}, index=MACRO_VARS)
TRANSMISSION_TEXT = {
    "inflation": "Pushes central-bank pricing up (front end 2Y sells off) and widens breakevens.",
    "growth": "Lower default risk compresses HY more than IG; firmer growth steepens 2s10s.",
    "labour": "Tight labour markets keep wage-driven inflation and hawkish front-end pricing.",
    "fiscal": "Larger deficits / issuance lift the term premium (10–30Y) and widen sovereign "
              "spreads (OAT–Bund, BTP–Bund).",
    "oil": "Energy prices feed headline inflation and breakevens; help energy-heavy HY.",
    "policy": "A restrictive real rate means room to cut: supports the front end and bull "
              "steepening, tightens financial conditions for HY.",
}


def macro_signals(m: dict, a: dict, fiscal_bal: float, fiscal_debt: float,
                  brent_3m: float) -> dict:
    """Global Economy variables of one economy → signals in [-1, 1] + readings."""
    core, cpi, wages = _v(m, "core"), _v(m, "cpi"), _v(m, "wages")
    pmi_m, pmi_s = _v(m, "pmi_m"), _v(m, "pmi_s")
    d_une = _obs_chg(m.get("une", {}), 6)
    inflation = nanmean([a.get("i_score"), clip(core - 2.5, 1.5), clip(cpi - 2.5, 2),
                         clip(wages - 3.5, 1.5)])
    growth = nanmean([a.get("g_score"), clip(pmi_m - 50, 4), clip(pmi_s - 50, 4)])
    labour = clip(-d_une, 0.3)
    fiscal = nanmean([clip(-fiscal_bal - 3, 3), clip(fiscal_debt - 90, 40)])
    sig = {"inflation": inflation, "growth": growth, "labour": labour, "fiscal": fiscal,
           "oil": clip(brent_3m, 15), "policy": clip(a.get("real", NAN), 2)}
    sig = {k: (0.0 if pd.isna(v) else float(np.clip(v, -1, 1))) for k, v in sig.items()}
    read = {"cpi": cpi, "core": core, "wages": wages, "pmi_m": pmi_m, "pmi_s": pmi_s,
            "gdp": _v(m, "gdp_yoy"), "une": _v(m, "une"), "d_une": d_une, "deficit": fiscal_bal,
            "debt": fiscal_debt, "brent_3m": brent_3m, "real": a.get("real", NAN),
            "policy": _v(m, "policy"), "regime": a.get("regime", "n/a")}
    return {"signals": sig, "readings": read}


def transmission(signals: dict) -> pd.DataFrame:
    """Contribution (β × signal) of each macro variable to each FICC segment."""
    s = pd.Series(signals).reindex(MACRO_VARS).fillna(0.0)
    return BETA.mul(s, axis=0)


# --------------------------------------------------------------------------
# Block C · tactical allocation
# --------------------------------------------------------------------------
WEIGHTS = {"macro": 0.45, "valuation": 0.30, "momentum": 0.25}
STANCE = {1: "OVERWEIGHT", 0: "NEUTRAL", -1: "UNDERWEIGHT"}
THRESHOLD = 0.5


def _notch(x: float) -> float:
    return float(np.clip(np.round(x * 2) / 2, -2, 2)) if pd.notna(x) else NAN


def _val_from_pctile(p: float, cheap_high: bool = True) -> float:
    """Percentile → valuation score −2..+2 (cheap = +)."""
    if pd.isna(p):
        return NAN
    x = (p - 50) / 25
    return float(np.clip(x if cheap_high else -x, -2, 2))


def _ord(x: float) -> str:
    if pd.isna(x):
        return "n/a"
    n = int(round(x))
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def _lead(tm: pd.DataFrame, seg: str, scale: float = 1.0) -> tuple[str, float]:
    col = tm[seg] * scale
    k = col.abs().idxmax()
    return k, float(col[k])


def _sentence(var: str, contrib: float, signal: float, target: str, extra: str,
              agree: bool, mom: str = "") -> str:
    desc = MACRO_TEXT[var][0 if signal >= 0 else 1]
    effect = "supportive for" if contrib >= 0 else "a headwind for"
    joint = "; " if agree else " – but "
    out = f"{desc[0].upper()}{desc[1:]}: {effect} {target}"
    if extra:
        out += joint + extra
    if mom:
        out += f"; {mom}"
    return out + "."


def _mom_text(d3m: float, noun: str, scale: float) -> str:
    """'yields +45 bp over 3M' when the move is material (|d3m| ≥ scale)."""
    if pd.isna(d3m) or abs(d3m) < scale:
        return ""
    return f"{noun} {'up' if d3m > 0 else 'down'} {abs(d3m):.0f} bp over 3M"


def allocation(mk: dict, ov: dict, sig: dict[str, dict], tms: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """sig / tms keyed by 'United States', 'Eurozone', 'Japan'. Returns one row per segment."""
    cv, fx = mk["curves"], mk["fx"]
    us, de, jp = cv["United States"], cv["Germany"], cv["Japan"]
    net ={e: tm.sum() for e, tm in tms.items()}
    cb = {c["bank"]: c for c in ov["cbs"]}
    rows = []

    def add(group, seg, carry, val_p, val_lbl, macro, valuation, momentum, driver):
        parts = {"macro": macro, "valuation": valuation, "momentum": momentum}
        w = {k: WEIGHTS[k] for k, v in parts.items() if pd.notna(v)}
        comp = (sum(parts[k] * w[k] for k in w) / sum(w.values())) if w else NAN
        stance = 0 if pd.isna(comp) else (1 if comp >= THRESHOLD else -1 if comp <= -THRESHOLD else 0)
        rows.append({"group": group, "segment": seg, "stance": stance, "label": STANCE[stance],
                     "carry": carry, "val_pctile": val_p, "val_label": val_lbl,
                     "macro": _notch(macro), "valuation": _notch(valuation),
                     "momentum": _notch(momentum), "composite": comp, "driver": driver})

    def bond(group, seg, s, econ, seg_key, bank, extra_macro=0.0, target=None):
        y = last(s)
        p = pctile(s)
        mac = float(np.clip(net[econ][seg_key] * 1.6 + extra_macro, -2, 2))
        val = _val_from_pctile(p, cheap_high=True)          # high yield = cheap
        mom = clip(-chg(s, M3), 40) * 2 if pd.notna(chg(s, M3)) else NAN
        c = cb.get(bank, {})
        carry = (f"{y:.2f}% · vs policy {(y - c.get('policy', NAN)) * 100:+.0f} bp"
                 if pd.notna(y) and pd.notna(c.get("policy", NAN)) else f"{y:.2f}%" if pd.notna(y) else "n/a")
        var, contrib = _lead(tms[econ], seg_key)
        extra = (f"yields at the {_ord(p)} percentile of their 3Y range"
                 + (f", {c['moves']}" if seg_key == "front" and c.get("moves") else ""))
        agree = (contrib >= 0) == (val >= 0) if pd.notna(val) else True
        add(group, seg, carry, p, "yield", mac, val, mom,
            _sentence(var, contrib, sig[econ]["signals"][var], target or seg, extra, agree,
                      _mom_text(chg(s, M3), "yields", 25)))

    g = "Duration / Sovereign"
    bond(g, "US Treasuries · short (2Y)", us.get("2Y"), "United States", "front", "Fed",
         target="the UST front end")
    long_us = us.get("10Y")
    bond(g, "US Treasuries · long (10Y+)", long_us, "United States", "long", "Fed",
         target="long-dated USTs")
    bond(g, "Euro core · Bund 10Y", de.get("10Y"), "Eurozone", "long", "ECB", target="Bunds")
    # semi-core / periphery: spread vs Bund (wide = cheap), sovereign + fiscal channel
    for seg, name, country in (("Euro semi-core · OAT 10Y vs Bund", "OAT–Bund", "France"),
                               ("Euro periphery · BTP 10Y vs Bund", "BTP–Bund", "Italy")):
        pr = ov["periph"][name]
        bal, debt = mk["fiscal"]["balance"].get(country, NAN), mk["fiscal"]["debt"].get(country, NAN)
        fisc = nanmean([clip(-bal - 3, 3), clip(debt - 100, 40)])
        mac = float(np.clip(net["Eurozone"]["sov"] * 1.6 - (fisc if pd.notna(fisc) else 0) * 1.0, -2, 2))
        val = _val_from_pctile(pr["pctile"], cheap_high=True)
        mom = clip(-pr["d3m"], 20) * 2 if pd.notna(pr["d3m"]) else NAN
        y10 = last(cv[country].get("10Y"))
        carry = f"{y10:.2f}% · +{pr['level']:.0f} bp vs Bund" if pd.notna(y10) and pd.notna(pr["level"]) else "n/a"
        fis_txt = (f"{country} deficit {abs(bal):.1f}% of GDP, debt {debt:.0f}%"
                   if pd.notna(bal) and pd.notna(debt) else "fiscal data n/a")
        if pd.notna(fisc) and fisc > 0.3:
            cause = ("Fiscal slippage" if pd.notna(bal) and bal < -4 else "High public debt")
            lead = f"{cause} ({fis_txt}) keeps a risk premium on {name.split('–')[0]}s"
        else:
            var, contrib = _lead(tms["Eurozone"], "sov")
            lead = (f"{MACRO_TEXT[var][0 if sig['Eurozone']['signals'][var] >= 0 else 1].capitalize()} "
                    f"{'supports' if contrib >= 0 else 'weighs on'} {name} ({fis_txt})")
        driver = (f"{lead}; spread {pr['level']:.0f} bp at the {_ord(pr['pctile'])} percentile "
                  f"of its 3Y range ({pr['d3m']:+.0f} bp over 3M).")
        add(g, seg, carry, pr["pctile"], "spread", mac, val, mom, driver)
    jp10 = jp.get("10Y")
    boj_norm = -0.6 if pd.notna(cb.get("BoJ", {}).get("policy", NAN)) and cb["BoJ"]["policy"] >= 0.5 else 0.0
    bond(g, "JGBs (10Y)", jp10, "Japan", "long", "BoJ", extra_macro=boj_norm, target="JGBs")
    if boj_norm:
        rows[-1]["driver"] = rows[-1]["driver"][:-1] + "; BoJ normalisation keeps upward pressure on JGB yields."

    # ---- credit -----------------------------------------------------------------------
    g = "Credit"
    cr = ov["credit"]
    for seg, name, econ, key in (("US Investment Grade", "US IG", "United States", "ig"),
                                 ("US High Yield", "US HY", "United States", "hy"),
                                 ("Euro Investment Grade", None, "Eurozone", "ig"),
                                 ("Euro High Yield", "Euro HY", "Eurozone", "hy")):
        proxy = name is None
        c = cr["US IG"] if proxy else cr[name]
        mom_src = cr["Euro HY"] if proxy else c
        mac = float(np.clip(net[econ][key] * 1.8, -2, 2))
        val = _val_from_pctile(c["pctile"], cheap_high=True)       # wide spreads = cheap
        mom = clip(-mom_src["d3m"], 60 if key == "hy" or proxy else 25) * 2 \
            if pd.notna(mom_src["d3m"]) else NAN
        if proxy:
            bund5 = last(de.get("5Y"))
            carry = f"n/a (no free Euro IG OAS) · Bund 5Y {bund5:.2f}%" if pd.notna(bund5) else "n/a"
        else:
            carry = f"OAS {c['level']:.0f} bp · yield {c['yield']:.2f}%"
        var, contrib = _lead(tms[econ], key)
        tight = c["pctile"] < 30
        extra = (f"spreads {'tight' if tight else 'wide' if c['pctile'] > 70 else 'mid-range'} "
                 f"({_ord(c['pctile'])} pctile{' of US IG, proxy' if proxy else ''})")
        if key == "hy" and pd.notna(c.get("yield", NAN)) and tight:
            extra += f", carry of {c['yield']:.1f}% cushions"
        if key == "hy" and econ == "United States" and pd.notna(cr["ratio"]["level"]):
            extra += f"; HY/IG ratio {cr['ratio']['level']:.1f}x vs 3Y avg {cr['ratio']['avg']:.1f}x"
        agree = (contrib >= 0) == (val >= 0) if pd.notna(val) else True
        add(g, seg, carry, c["pctile"], "spread" + (" (proxy)" if proxy else ""), mac, val, mom,
            _sentence(var, contrib, sig[econ]["signals"][var],
                      f"{'European' if econ == 'Eurozone' else 'US'} {key.upper()} credit",
                      extra, agree,
                      _mom_text(mom_src["d3m"], ("Euro HY spreads (momentum proxy)" if proxy
                                                 else "spreads"), 40 if key == "hy" or proxy else 12)))

    # ---- FX majors (vs USD; USD vs a basket) ----------------------------------------------
    g = "FX majors"
    fo = ov["fx"]
    ccy_us, ccy_ez, ccy_jp = (net[e]["ccy"] for e in ("United States", "Eurozone", "Japan"))
    global_growth = nanmean([sig[e]["signals"]["growth"] for e in sig])
    risk_off = -global_growth if pd.notna(global_growth) else 0.0
    d_diff = fo["d_us_de_2y"]

    def fx_row(seg, macro, lvl_s, cheap_high, mom_pct, carry, driver):
        p = pctile(lvl_s)
        add(g, seg, carry, p, "level", float(np.clip(macro, -2, 2)),
            _val_from_pctile(p, cheap_high), clip(mom_pct, 3) * 2 if pd.notna(mom_pct) else NAN,
            driver)

    fed_ecb = cb.get("Fed", {}).get("priced", NAN) - cb.get("ECB", {}).get("priced", NAN)
    div_txt = (f"Fed/ECB policy divergence ({fed_ecb:+.0f} bp of relative pricing over 2Y)"
               if pd.notna(fed_ecb) else "policy divergence n/a")
    rate_dir = ("widening in favour of the USD" if pd.notna(d_diff) and d_diff > 10 else
                "narrowing against the USD" if pd.notna(d_diff) and d_diff < -10 else "stable")
    usd_mac = (ccy_us - (ccy_ez + ccy_jp) / 2) * 1.5 + clip(d_diff, 40) + 0.3 * risk_off
    fx_row("USD (DXY)", usd_mac, fx["dxy"], False, fo["dxy_3m"],
           f"US 2Y {last(us.get('2Y')):.2f}% · vs Bund 2Y {fo['us_de_2y']:+.0f} bp",
           f"{div_txt}; US–DE 2Y spread {fo['us_de_2y']:.0f} bp, {rate_dir} over 3M; "
           f"DXY at the {_ord(pctile(fx['dxy']))} percentile of its 3Y range.")
    eur_mac = (ccy_ez - ccy_us) * 1.5 - clip(d_diff, 40)
    corr_txt = (f"EURUSD tracks the 2Y rate differential (6M corr {fo['corr']:+.2f})"
                if pd.notna(fo["corr"]) and abs(fo["corr"]) >= 0.4 else
                "EURUSD is decoupled from rate differentials (flows / risk drive it)"
                if pd.notna(fo["corr"]) else "rate-differential link n/a")
    fx_row("EUR", eur_mac, fx["eurusd"], False, fo["eurusd_3m"],
           f"Bund 2Y {last(de.get('2Y')):.2f}% · vs UST {-fo['us_de_2y']:+.0f} bp",
           f"{corr_txt}; real 10Y differential US−DE {fo['real_diff']:+.1f}% "
           f"({'favours the USD' if pd.notna(fo['real_diff']) and fo['real_diff'] > 0 else 'favours the EUR'}).")
    jpy = (1 / fx["usdjpy"]).dropna() if len(fx["usdjpy"]) else EMPTY
    boj = cb.get("BoJ", {})
    jpy_mac = (ccy_jp - ccy_us) * 1.5 + 0.8 * risk_off + (0.4 if pd.notna(boj.get("priced", NAN)) and boj["priced"] > 10 else 0)
    fx_row("JPY", jpy_mac, jpy, False, -fo["usdjpy_3m"] if pd.notna(fo["usdjpy_3m"]) else NAN,
           f"JGB 2Y {last(jp.get('2Y')):.2f}% · vs UST {-fo['us_jp_2y']:+.0f} bp (negative carry)",
           f"{'Slowing global growth adds safe-haven demand' if risk_off > 0.2 else 'Risk-on backdrop keeps the yen as a funding currency'}"
           f"; BoJ {boj.get('moves', 'n/a')}; USDJPY {fo['usdjpy']:.1f} "
           f"({'cheap yen' if pctile(jpy) < 30 else 'yen fairly valued' if pctile(jpy) < 70 else 'strong yen'} vs 3Y).")
    chf = (1 / fx["usdchf"]).dropna() if len(fx["usdchf"]) else EMPTY
    chf_mac = 0.9 * risk_off - 0.5 * (ccy_us - ccy_ez) * 0.5 - 0.3
    fx_row("CHF", chf_mac, chf, False, pct_chg(chf, M3),
           "SNB near zero rates (negative carry vs USD / EUR)",
           f"{'Safe-haven bid as growth slows' if risk_off > 0.2 else 'Little safe-haven demand while growth holds'}"
           f"; zero-rate SNB caps carry appeal; CHF at the {_ord(pctile(chf))} percentile of its "
           "3Y range vs USD (SNB resists excessive strength).")
    return pd.DataFrame(rows)
