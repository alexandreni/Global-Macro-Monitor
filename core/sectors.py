"""Sector analytics for Equity › Sectors – pure functions (no network, no Streamlit).

Pipeline
--------
1. sector_performance(close, universe)        → perf / relative strength / trend per sector
2. rotation_summary(perf, horizon)             → leaders, laggards, regime, dispersion
3. macro_factors(m, assessment, drivers, univ) → standardised macro factor signals in [-1, 1]
4. macro_scores(factors, regime, universe)     → per-sector macro score (−2..+2) + drivers
5. allocation(perf, pe, macro, …)              → OVERWEIGHT / NEUTRAL / UNDERWEIGHT + rationale

Every threshold / sensitivity lives in the constants below so the framework can be tuned
without touching the logic. Rules-based illustration, not investment advice.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from core.analytics import perf_extended

# --------------------------------------------------------------------------
# Universe: 11 GICS sectors, ETF proxies, style group, long-run forward P/E
# --------------------------------------------------------------------------
SECTORS = ["Information Technology", "Financials", "Health Care", "Industrials",
           "Consumer Discretionary", "Communication Services", "Consumer Staples", "Energy",
           "Utilities", "Real Estate", "Materials"]
SHORT = {"Information Technology": "Tech", "Financials": "Financials",
         "Health Care": "Health Care", "Industrials": "Industrials",
         "Consumer Discretionary": "Cons. Disc.", "Communication Services": "Comm. Svcs",
         "Consumer Staples": "Cons. Staples", "Energy": "Energy", "Utilities": "Utilities",
         "Real Estate": "Real Estate", "Materials": "Materials"}
GROUP = {"Financials": "Cyclical", "Industrials": "Cyclical", "Consumer Discretionary": "Cyclical",
         "Materials": "Cyclical", "Energy": "Cyclical",
         "Information Technology": "Growth", "Communication Services": "Growth",
         "Consumer Staples": "Defensive", "Health Care": "Defensive", "Utilities": "Defensive",
         "Real Estate": "Defensive"}

UNIVERSES = {
    "US / S&P 500": {
        "key": "SPX", "economy": "United States", "index": ("S&P 500", "SPY"),
        "etf": {"Information Technology": "XLK", "Financials": "XLF", "Health Care": "XLV",
                "Industrials": "XLI", "Consumer Discretionary": "XLY",
                "Communication Services": "XLC", "Consumer Staples": "XLP", "Energy": "XLE",
                "Utilities": "XLU", "Real Estate": "XLRE", "Materials": "XLB"},
        # approx. 15-20Y average forward P/E (static reference, edit to taste)
        "pe_avg": {"Information Technology": 20.0, "Financials": 13.0, "Health Care": 16.0,
                   "Industrials": 17.5, "Consumer Discretionary": 21.0,
                   "Communication Services": 18.0, "Consumer Staples": 19.0, "Energy": 14.0,
                   "Utilities": 16.5, "Real Estate": 36.0, "Materials": 16.0, "_index": 16.5},
        "note": "Select Sector SPDR ETFs (GICS).",
    },
    "Europe / Stoxx 600": {
        "key": "SXXP", "economy": "Eurozone", "index": ("Stoxx Europe 600", "EXSA.DE"),
        # iShares STOXX Europe 600 supersector ETFs (ICB), closest match to each GICS sector
        "etf": {"Information Technology": "EXV3.DE", "Financials": "EXV1.DE",
                "Health Care": "EXV4.DE", "Industrials": "EXH4.DE",
                "Consumer Discretionary": "EXV5.DE", "Communication Services": "EXV2.DE",
                "Consumer Staples": "EXH3.DE", "Energy": "EXH1.DE", "Utilities": "EXH9.DE",
                "Real Estate": "EXI5.DE", "Materials": "EXV6.DE"},
        "pe_avg": {"Information Technology": 21.0, "Financials": 10.5, "Health Care": 16.0,
                   "Industrials": 16.0, "Consumer Discretionary": 13.0,
                   "Communication Services": 14.0, "Consumer Staples": 17.0, "Energy": 10.0,
                   "Utilities": 13.5, "Real Estate": 15.0, "Materials": 12.5, "_index": 13.5},
        "note": "iShares STOXX Europe 600 supersector ETFs (ICB) as GICS proxies: Banks for "
                "Financials, Autos for Cons. Disc., Telecom for Comm. Svcs, Food & Beverage "
                "for Staples, Basic Resources for Materials.",
    },
    "Japan / TOPIX": {
        "key": "N225", "economy": "Japan", "index": ("TOPIX", "1306.T"),
        # NEXT FUNDS TOPIX-17 sector ETFs (Nomura), closest match to each GICS sector
        "etf": {"Information Technology": "1625.T", "Financials": "1631.T",
                "Health Care": "1621.T", "Industrials": "1624.T",
                "Consumer Discretionary": "1622.T", "Communication Services": "1626.T",
                "Consumer Staples": "1617.T", "Energy": "1618.T", "Utilities": "1627.T",
                "Real Estate": "1633.T", "Materials": "1620.T"},
        "pe_avg": {"Information Technology": 20.0, "Financials": 10.0, "Health Care": 22.0,
                   "Industrials": 15.5, "Consumer Discretionary": 11.5,
                   "Communication Services": 16.0, "Consumer Staples": 18.5, "Energy": 8.5,
                   "Utilities": 11.0, "Real Estate": 14.0, "Materials": 13.0, "_index": 14.5},
        "note": "NEXT FUNDS TOPIX-17 sector ETFs as GICS proxies: Electric Appliances & "
                "Precision for Tech, Banks for Financials, Machinery for Industrials, "
                "Automobiles & Transport Equipment for Cons. Disc., IT & Services for Comm. "
                "Svcs, Foods for Staples, Energy Resources for Energy, Electric Power & Gas for "
                "Utilities, Raw Materials & Chemicals for Materials. Benchmark = TOPIX ETF (1306).",
    },
    "China / CSI 300": {
        "key": "CSI300", "economy": "China", "index": ("CSI 300", "510300.SS"),
        # onshore A-share sector ETFs (CSI All Share sector indices where available)
        "etf": {"Information Technology": "159939.SZ", "Financials": "159931.SZ",
                "Health Care": "159929.SZ", "Industrials": "159886.SZ",
                "Consumer Discretionary": "159936.SZ", "Communication Services": "512980.SS",
                "Consumer Staples": "159928.SZ", "Energy": "159930.SZ", "Utilities": "159611.SZ",
                "Real Estate": "512200.SS", "Materials": "159944.SZ"},
        "pe_avg": {"Information Technology": 35.0, "Financials": 7.0, "Health Care": 28.0,
                   "Industrials": 20.0, "Consumer Discretionary": 18.0,
                   "Communication Services": 30.0, "Consumer Staples": 25.0, "Energy": 10.0,
                   "Utilities": 16.0, "Real Estate": 10.0, "Materials": 15.0, "_index": 12.5},
        "note": "Onshore A-share sector ETFs (Shanghai / Shenzhen, CNY): CSI All Share IT, "
                "Financials, Health, Cons. Disc., Staples, Energy and Materials; CSI Machinery "
                "for Industrials (since 2021), CSI Media for Comm. Svcs, CSI All Share Power & "
                "Grid for Utilities (since 2021), CSI 300 Real Estate. Benchmark = CSI 300 ETF "
                "(510300).",
    },
}

# ICB / Yahoo sector names -> GICS (constituent-level forward P/E aggregation)
TO_GICS = {"Technology": "Information Technology", "Telecommunications": "Communication Services",
           "Basic Materials": "Materials", "Financial Services": "Financials",
           "Healthcare": "Health Care", "Consumer Defensive": "Consumer Staples",
           "Consumer Cyclical": "Consumer Discretionary", **{s: s for s in SECTORS}}

HORIZONS = ["1D", "1W", "1M", "YTD", "1Y"]
# rotation / dispersion thresholds (pp) scale with the horizon
ROT_THRESHOLD = {"1D": 0.3, "1W": 0.75, "1M": 1.5, "3M": 2.5, "YTD": 3.0, "1Y": 4.0}


# --------------------------------------------------------------------------
# 0. Price cleaning (Yahoo glitches on some Asian ETFs)
# --------------------------------------------------------------------------
SPIKE = np.log(1.6)       # |move| ≥ +60% / −37.5% that reverts next period = bad print
JUMP = np.log(1.8)        # |move| ≥ +80% / −44% that does not revert = unadjusted split


def clean_prices(close: pd.DataFrame) -> pd.DataFrame:
    """Remove isolated bad prints (spike then reversal) and neutralise unadjusted
    splits / unit changes (one-off jumps: earlier history rescaled). Sector ETFs never
    move that much in one period, so genuine moves are untouched."""
    out = close.copy()
    for c in out.columns:
        s = out[c].dropna()
        s = s[s > 0]
        if len(s) < 3:
            continue
        for _ in range(20):                        # a few passes: glitches can cluster
            lr = np.log(s).diff()
            nxt = lr.shift(-1)
            spike = (lr.abs() >= SPIKE) & ((lr + nxt).abs() < 0.2)
            if spike.any():
                s = s[~spike]
                continue
            jump = lr.abs() >= JUMP
            if not jump.any():
                break
            t = jump[jump].index[0]
            s = s.copy()
            s[s.index < t] *= float(np.exp(lr[t]))   # rescale history before the jump
        out[c] = s.reindex(out.index)
        out.loc[out.index >= s.index[0], c] = out.loc[out.index >= s.index[0], c].ffill()
    return out


# --------------------------------------------------------------------------
# 1. Performance & relative strength
# --------------------------------------------------------------------------
def sector_performance(close: pd.DataFrame, universe: str) -> pd.DataFrame:
    """One row per sector (+ '_index'): 1D..1Y %, relative perf vs index (pp), trend."""
    u = UNIVERSES[universe]
    tickers = {**u["etf"], "_index": u["index"][1]}
    rows = {}
    for sec, tk in tickers.items():
        s = close[tk].dropna() if tk in close else pd.Series(dtype=float)
        p = perf_extended(s)
        ma200 = s.tail(200).mean() if len(s) >= 150 else np.nan
        rows[sec] = {"etf": tk, **p,
                     "vs_ma200": (s.iloc[-1] / ma200 - 1) * 100 if pd.notna(ma200) else np.nan}
    df = pd.DataFrame.from_dict(rows, orient="index")
    for h in ["1D", "1W", "1M", "3M", "6M", "YTD", "1Y"]:
        df[f"rel_{h}"] = df[h] - df.loc["_index", h]
    df["group"] = df.index.map(GROUP)
    return df


def rotation_summary(perf: pd.DataFrame, horizon: str) -> dict:
    """Leaders / laggards, cyclical-vs-defensive regime, dispersion and breadth."""
    sec = perf.drop(index="_index").dropna(subset=[horizon])
    if sec.empty:
        return {}
    ranked = sec[horizon].sort_values(ascending=False)
    grp = sec.groupby("group")[horizon].mean()
    cyc, dfn = grp.get("Cyclical", np.nan), grp.get("Defensive", np.nan)
    spread = cyc - dfn if pd.notna(cyc) and pd.notna(dfn) else np.nan
    thr = ROT_THRESHOLD[horizon]
    if pd.isna(spread):
        regime, kind = "Undetermined", "mixed"
    elif spread > thr:
        regime, kind = "Risk-On / Cyclical Rotation", "bull"
    elif spread < -thr:
        regime, kind = "Risk-Off / Defensive Flight", "bear"
    else:
        regime, kind = "Balanced / No Clear Rotation", "mixed"
    disp = float(sec[horizon].std(ddof=0))
    disp_lbl = ("high" if disp > 1.5 * thr else "low" if disp < 0.6 * thr else "moderate")
    return {"leaders": list(ranked.index[:3]), "laggards": list(ranked.index[-3:][::-1]),
            "ranked": ranked, "cyc": cyc, "def": dfn, "growth": grp.get("Growth", np.nan),
            "spread": spread, "regime": regime, "kind": kind, "dispersion": disp,
            "dispersion_lbl": disp_lbl, "breadth": int((sec[horizon] > 0).sum()),
            "beat": int((sec[f"rel_{horizon}"] > 0).sum()), "n": len(sec),
            "index": perf.loc["_index", horizon]}


# --------------------------------------------------------------------------
# 2. Valuation: cap-weighted (harmonic) forward P/E from constituents
# --------------------------------------------------------------------------
MIN_PE_COVERAGE = 0.6   # share of a sector's members with a forward P/E to publish it


def aggregate_forward_pe(cons: pd.DataFrame) -> pd.Series:
    """cons: ticker, sector, weight, fwd_pe → aggregate fwd P/E per GICS sector + '_index'.
    P/E_agg = Σw / Σ(w / P/E_i) (i.e. total cap / total forward earnings). A sector is
    published only if ≥ MIN_PE_COVERAGE of its members have a P/E (else NaN → fallback)."""
    allc = cons.assign(sector=cons["sector"].map(TO_GICS),
                       fwd_pe=pd.to_numeric(cons["fwd_pe"], errors="coerce"),
                       weight=pd.to_numeric(cons["weight"], errors="coerce"))
    n_all = allc.groupby("sector").size()
    df = allc[allc["fwd_pe"].notna() & (allc["fwd_pe"].abs() < 500) & (allc["weight"] > 0)].copy()
    out = pd.Series(np.nan, index=[*SECTORS, "_index"], dtype=float)
    if df.empty:
        return out
    df["earn"] = df["weight"] / df["fwd_pe"]
    for sec, g in df.dropna(subset=["sector"]).groupby("sector"):
        e = g["earn"].sum()
        if sec in out.index and e > 0 and len(g) >= MIN_PE_COVERAGE * n_all.get(sec, 0):
            out[sec] = g["weight"].sum() / e
    e = df["earn"].sum()
    if e > 0 and len(df) >= MIN_PE_COVERAGE * len(allc):
        out["_index"] = df["weight"].sum() / e
    return out


# --------------------------------------------------------------------------
# 3. Macro factors (from the Global Economy store)
# --------------------------------------------------------------------------
FACTORS = ["growth", "inflation", "rates", "curve", "usd", "oil", "metals", "credit"]
FACTOR_LABEL = {"growth": "Growth / PMI", "inflation": "Inflation", "rates": "Rates (10Y)",
                "curve": "Curve 2s10s", "usd": "US dollar", "oil": "Oil", "metals": "Ind. metals",
                "credit": "Credit spreads"}
FACTOR_TEXT = {  # (factor rising, factor falling)
    "growth": ("improving growth / PMI momentum", "slowing growth / PMI momentum"),
    "inflation": ("firm inflation", "cooling inflation"),
    "rates": ("rising bond yields", "falling bond yields"),
    "curve": ("a steepening yield curve", "a flattening yield curve"),
    "usd": ("a strong dollar", "a weaker dollar"),
    "oil": ("rising oil prices", "falling oil prices"),
    "metals": ("firm industrial metals", "soft industrial metals"),
    "credit": ("tightening credit spreads", "widening credit spreads"),
}

# Sector sensitivity (beta) to each factor rising, in [-1, 1]
SENSITIVITY = pd.DataFrame({
    #                          growth infl  rates curve  usd   oil  metals credit
    "Information Technology": [0.5, -0.3, -0.8, 0.0, -0.3, 0.0, 0.2, 0.5],
    "Financials":             [0.6, 0.2, 0.4, 0.9, 0.0, 0.0, 0.0, 0.6],
    "Health Care":            [-0.3, 0.0, -0.2, 0.0, -0.1, 0.0, 0.0, -0.2],
    "Industrials":            [0.9, 0.1, -0.1, 0.3, -0.3, 0.0, 0.4, 0.5],
    "Consumer Discretionary": [0.8, -0.6, -0.4, 0.2, -0.2, -0.4, 0.0, 0.6],
    "Communication Services": [0.3, -0.2, -0.5, 0.0, -0.2, 0.0, 0.0, 0.3],
    "Consumer Staples":       [-0.5, -0.5, 0.0, 0.0, -0.3, -0.3, 0.0, -0.3],
    "Energy":                 [0.4, 0.8, 0.2, 0.1, -0.3, 1.0, 0.2, 0.2],
    "Utilities":              [-0.5, -0.2, -0.9, -0.2, 0.0, 0.0, 0.0, -0.2],
    "Real Estate":            [-0.1, -0.2, -1.0, -0.2, 0.0, 0.0, 0.0, 0.3],
    "Materials":              [0.7, 0.6, 0.0, 0.2, -0.6, 0.2, 1.0, 0.4],
}, index=FACTORS).T

# Europe / Japan / China: a strong dollar = weak local currency → translation /
# competitiveness gain for exporters (used for every non-US universe)
USD_BETA_EUROPE = {"Information Technology": 0.3, "Financials": 0.0, "Health Care": 0.4,
                   "Industrials": 0.4, "Consumer Discretionary": 0.5,
                   "Communication Services": -0.1, "Consumer Staples": 0.3, "Energy": 0.2,
                   "Utilities": -0.1, "Real Estate": -0.1, "Materials": -0.2}


def sensitivity(universe: str) -> pd.DataFrame:
    beta = SENSITIVITY.copy()
    if UNIVERSES[universe]["economy"] != "United States":
        beta["usd"] = pd.Series(USD_BETA_EUROPE)
    return beta


# Transmission channel shown in the rationale, by (sector, factor)
CHANNEL = {("Financials", "curve"): "net interest margins",
           ("Financials", "rates"): "net interest margins",
           ("Real Estate", "rates"): "cap rates / bond-proxy duration",
           ("Utilities", "rates"): "bond-proxy duration",
           ("Information Technology", "rates"): "long-duration cash-flow valuations",
           ("Communication Services", "rates"): "long-duration valuations",
           ("Information Technology", "growth"): "the semiconductor cycle",
           ("Industrials", "growth"): "the capex / PMI cycle",
           ("Materials", "metals"): "commodity pricing", ("Energy", "oil"): "upstream earnings",
           ("Consumer Staples", "inflation"): "input-cost margins",
           ("Consumer Discretionary", "inflation"): "real household income",
           ("Consumer Discretionary", "oil"): "consumer purchasing power",
           ("Materials", "usd"): "dollar-priced commodities",
           ("Health Care", "credit"): "flight to quality",
           ("Consumer Staples", "credit"): "flight to quality",
           ("Utilities", "credit"): "flight to quality"}
CHANNEL_FX = {"Eurozone": "euro translation for exporters",
              "Japan": "yen translation for exporters",
              "China": "renminbi competitiveness for exporters"}

# Regime tilt (added to the factor score), per detected macro regime
REGIME_TILT = {
    "Goldilocks": {"Information Technology": 1, "Consumer Discretionary": 1,
                   "Communication Services": 1, "Industrials": 0.5, "Financials": 0.5,
                   "Consumer Staples": -1, "Utilities": -1, "Energy": -0.5},
    "Reflation": {"Energy": 1, "Materials": 1, "Financials": 1, "Industrials": 1,
                  "Information Technology": -0.5, "Utilities": -1, "Consumer Staples": -0.5,
                  "Real Estate": -1},
    "Stagflation": {"Energy": 1, "Consumer Staples": 0.5, "Health Care": 0.5, "Utilities": 0.5,
                    "Consumer Discretionary": -1, "Information Technology": -0.5,
                    "Industrials": -1, "Financials": -0.5},
    "Slowdown / Contraction": {"Health Care": 1, "Consumer Staples": 1, "Utilities": 1,
                               "Real Estate": 0.5, "Energy": -1, "Materials": -1,
                               "Industrials": -1, "Financials": -1,
                               "Consumer Discretionary": -0.5},
}
REGIME_DESC = {
    "Goldilocks": "Growth improving with inflation cooling: favours long-duration growth "
                  "(Tech, Comm. Svcs) and consumer cyclicals; defensives lag.",
    "Reflation": "Growth and inflation both accelerating: favours Energy, Materials, "
                 "Financials (steeper curve) and Industrials; bond proxies suffer.",
    "Stagflation": "Inflation rising while growth slows: margins squeezed; favour pricing "
                   "power (Energy) and defensives, avoid consumer cyclicals and Industrials.",
    "Slowdown / Contraction": "Growth and inflation both decelerating: falling yields help "
                              "defensives and bond proxies (Health Care, Staples, Utilities); "
                              "deep cyclicals underperform.",
}


def _clip(v: float, scale: float) -> float:
    return float(np.clip(v / scale, -1, 1)) if v is not None and pd.notna(v) else np.nan


def _chg(s: pd.Series, months: int = 3, pct: bool = False) -> float:
    s = s.dropna() if s is not None else pd.Series(dtype=float)
    if len(s) < 2:
        return np.nan
    ref = s[s.index <= s.index[-1] - pd.DateOffset(months=months)]
    if not len(ref):
        return np.nan
    a, b = float(s.iloc[-1]), float(ref.iloc[-1])
    return (a / b - 1) * 100 if pct else a - b


def _last(s: pd.Series) -> float:
    s = s.dropna() if s is not None else pd.Series(dtype=float)
    return float(s.iloc[-1]) if len(s) else np.nan


def equity_regime(assessment: dict) -> str:
    """Map the Global Economy investment-clock regime to the 4 sector regimes
    ('Disinflationary slowdown' → 'Slowdown / Contraction')."""
    r = assessment.get("regime", "")
    return r if r in ("Goldilocks", "Reflation", "Stagflation") else "Slowdown / Contraction"


def macro_factors(m: dict, assessment: dict, drivers: dict[str, pd.Series],
                  universe: str) -> dict:
    """Macro readings + standardised factor signals in [-1, 1] (+ = factor rising)."""
    us = UNIVERSES[universe]["economy"] == "United States"
    v = lambda k: m.get(k, {}).get("value", np.nan)       # noqa: E731
    pmi, cpi, core = v("pmi_m"), v("cpi"), v("core")
    y2, y10 = v("y2Y"), v("y10Y")
    curve_now = (y10 - y2) * 100 if pd.notna(y2) and pd.notna(y10) else np.nan
    if us:
        us2, us10 = drivers.get("us2y"), drivers.get("us10y")
        curve = (us10 - us2).dropna() * 100 if us2 is not None and len(us2) else pd.Series(dtype=float)
        d_curve, d10 = _chg(curve), _chg(us10) * 100
        curve_now = _last(curve) if len(curve) else curve_now
        y10 = _last(us10) if us10 is not None and len(us10.dropna()) else y10
    else:
        # Japan / China: local 10Y history (drivers["local10y"]); Eurozone: Bund (OECD)
        loc = drivers.get("local10y")
        if UNIVERSES[universe]["economy"] in ("Japan", "China") and loc is not None:
            d_curve, d10 = np.nan, _chg(loc) * 100
        else:
            d_curve, d10 = np.nan, _chg(drivers.get("de10y")) * 100
    readings = {
        "regime": equity_regime(assessment),"g_score": assessment.get("g_score", 0.0),
        "i_score": assessment.get("i_score", 0.0), "strength": assessment.get("strength"),
        "policy": v("policy"), "real_policy": assessment.get("real", np.nan),
        "y2": y2, "y10": y10, "curve": curve_now, "d_curve": d_curve, "d10": d10,
        "real10": _last(drivers.get("us10y_real")), "d_real10": _chg(drivers.get("us10y_real")) * 100,
        "cpi": cpi, "core": core, "core_pce": _last(drivers.get("core_pce")) if us else np.nan,
        "gdp": v("gdp_yoy"), "pmi": pmi, "pmi_s": v("pmi_s"),
        "dxy": _last(drivers.get("dxy")), "d_dxy": _chg(drivers.get("dxy"), pct=True),
        "brent": _last(drivers.get("brent")), "d_brent": _chg(drivers.get("brent"), pct=True),
        "copper": _last(drivers.get("copper")), "d_copper": _chg(drivers.get("copper"), pct=True),
        "hy": _last(drivers.get("hy_oas")), "d_hy": _chg(drivers.get("hy_oas")) * 100,
    }
    r = readings
    growth_parts = [r["g_score"], _clip(pmi - 50, 4) if pd.notna(pmi) else np.nan]
    infl_parts = [r["i_score"], _clip(core - 2.5, 1.5) if pd.notna(core) else np.nan]
    f = {
        "growth": np.nanmean(growth_parts) if any(pd.notna(growth_parts)) else 0.0,
        "inflation": np.nanmean(infl_parts) if any(pd.notna(infl_parts)) else 0.0,
        "rates": _clip(r["d10"], 50),                               # ±50 bp over 3M = ±1
        "curve": np.nanmean([_clip(r["d_curve"], 40), _clip(r["curve"], 100)])
        if pd.notna(r["curve"]) or pd.notna(r["d_curve"]) else np.nan,
        "usd": _clip(r["d_dxy"], 4),                                # + = dollar strengthening
        "oil": _clip(r["d_brent"], 15),
        "metals": _clip(r["d_copper"], 12),
        "credit": _clip(-r["d_hy"], 75),                            # spreads tightening = +
    }
    f = {k: (0.0 if pd.isna(x) else float(np.clip(x, -1, 1))) for k, x in f.items()}
    return {"readings": readings, "factors": f}


def macro_scores(factors: dict, regime: str, universe: str) -> pd.DataFrame:
    """Per-sector macro contributions (beta × factor) + regime tilt → score −2..+2."""
    fvec = pd.Series(factors).reindex(FACTORS).fillna(0.0)
    contrib = sensitivity(universe).mul(fvec, axis=1)
    tilt = pd.Series(REGIME_TILT.get(regime, {})).reindex(SECTORS).fillna(0.0)
    raw = contrib.sum(axis=1) + 0.6 * tilt
    out = contrib.copy()
    out["tilt"] = tilt
    out["raw"] = raw
    out["score"] = np.clip(np.round(raw / 0.6), -2, 2).astype(int)
    return out


# --------------------------------------------------------------------------
# 4. Tactical allocation
# --------------------------------------------------------------------------
def _zscore(s: pd.Series) -> pd.Series:
    sd = s.std(ddof=0)
    return (s - s.mean()) / sd if sd and pd.notna(sd) else s * 0


def momentum_scores(perf: pd.DataFrame) -> pd.DataFrame:
    """Momentum / technicals: relative 1M & 3M perf vs index + distance to the 200-day MA."""
    sec = perf.drop(index="_index")
    comp = pd.concat([_zscore(sec["rel_1M"]), _zscore(sec["rel_3M"]),
                      _zscore(sec["vs_ma200"])], axis=1)
    comp = comp.mul([0.35, 0.45, 0.20], axis=1).sum(axis=1, min_count=1)
    return pd.DataFrame({"raw": comp,
                         "score": np.clip(np.round(comp * 1.6), -2, 2).fillna(0).astype(int)})


def valuation_scores(pe: pd.Series, universe: str) -> pd.DataFrame:
    """Forward P/E premium vs the long-run average (cheap → positive score)."""
    avg = pd.Series(UNIVERSES[universe]["pe_avg"]).reindex(SECTORS)
    cur = pe.reindex(SECTORS) if pe is not None else pd.Series(np.nan, index=SECTORS)
    prem = (cur / avg - 1) * 100
    score = np.clip(np.round(-prem / 12), -2, 2)
    return pd.DataFrame({"pe": cur, "avg": avg, "premium": prem, "score": score})


STANCE = {1: "OVERWEIGHT", 0: "NEUTRAL", -1: "UNDERWEIGHT"}
WEIGHTS = {"macro": 0.45, "momentum": 0.35, "valuation": 0.20}


def _rationale(sec: str, macro_row: pd.Series, factors: dict, mom: pd.Series,
               val: pd.Series, perf_row: pd.Series, stance: int, universe: str) -> str:
    contrib = macro_row[FACTORS]
    want = 1 if stance >= 0 else -1                          # explain the call's direction
    cands = contrib[np.sign(contrib) == want] if stance != 0 else contrib
    k = (cands if len(cands) and cands.abs().max() > 0 else contrib).abs().idxmax()
    c, fv = contrib[k], factors[k]
    txt = FACTOR_TEXT[k][0 if fv >= 0 else 1]
    chan = CHANNEL.get((sec, k))
    econ = UNIVERSES[universe]["economy"]
    if econ != "United States" and k == "usd":
        chan = CHANNEL_FX.get(econ, chan)
    lead_sign = 1 if c >= 0 else -1
    text = f"{'Tailwind' if c >= 0 else 'Headwind'} from {txt}" + (f" ({chan})" if chan else "")
    extras = []                                              # (text, +1 supportive / -1)
    if pd.notna(val["pe"]) and pd.notna(val["premium"]) and abs(val["premium"]) >= 10:
        extras.append((f"{'an attractive' if val['premium'] < 0 else 'a rich'} forward P/E "
                       f"({val['pe']:.1f}x vs {val['avg']:.0f}x avg)",
                       1 if val["premium"] < 0 else -1))
    r3 = perf_row.get("rel_3M", np.nan)
    if pd.notna(r3) and abs(mom["score"]) >= 1:
        extras.append((f"{'strong' if r3 > 0 else 'weak'} relative momentum ({r3:+.1f} pp 3M)",
                       1 if r3 > 0 else -1))
    for t, sgn in extras[:2]:
        text += f" and {t}" if sgn == lead_sign else f", {'offset' if stance == 0 else 'partly offset'} by {t}"
    return text + "."


def allocation(perf: pd.DataFrame, pe: pd.Series, mscores: pd.DataFrame, factors: dict,
               universe: str) -> pd.DataFrame:
    mom = momentum_scores(perf)
    val = valuation_scores(pe, universe)
    rows = []
    for sec in SECTORS:
        parts = {"macro": mscores.loc[sec, "score"], "momentum": mom.loc[sec, "score"],
                 "valuation": val.loc[sec, "score"]}
        w = {k: WEIGHTS[k] for k, x in parts.items() if pd.notna(x)}
        total = sum(parts[k] * w[k] for k in w) / sum(w.values())
        stance = 1 if total >= 0.55 else -1 if total <= -0.55 else 0
        rows.append({
            "sector": sec, "etf": perf.loc[sec, "etf"], "group": GROUP[sec],
            "stance": stance, "label": STANCE[stance], "composite": total,
            "macro": int(parts["macro"]), "momentum": int(parts["momentum"]),
            "valuation": parts["valuation"], "pe": val.loc[sec, "pe"],
            "rationale": _rationale(sec, mscores.loc[sec], factors, mom.loc[sec],
                                    val.loc[sec], perf.loc[sec], stance, universe),
        })
    return pd.DataFrame(rows).sort_values(["stance", "composite"], ascending=False)


# --------------------------------------------------------------------------
# 6. Sector rotation in the Growth × Inflation matrix (historical, data-driven)
# --------------------------------------------------------------------------
# Quadrant = sign of (growth momentum, inflation momentum)
QUADRANT = {(1, -1): "Goldilocks", (1, 1): "Reflation", (-1, 1): "Stagflation",
            (-1, -1): "Slowdown / Contraction"}
QUADRANTS = ["Goldilocks", "Reflation", "Stagflation", "Slowdown / Contraction"]
QUAD_SHORT = {"Goldilocks": "Growth ↑ · Inflation ↓", "Reflation": "Growth ↑ · Inflation ↑",
              "Stagflation": "Growth ↓ · Inflation ↑",
              "Slowdown / Contraction": "Growth ↓ · Inflation ↓ (deflationary)"}
CLOCK_SMOOTH, CLOCK_LAG = 3, 6        # 3M average of YoY rates, change over 6 months
# Macro series per universe: (activity index, price index) – monthly levels
CLOCK_SERIES = {"US / S&P 500": ("US industrial production (FRED INDPRO)", "US CPI (FRED CPIAUCSL)"),
                "Europe / Stoxx 600": ("Euro area industrial production (Eurostat)",
                                       "Euro area HICP (FRED)"),
                "Japan / TOPIX": ("Japan industrial production (OECD KEI)",
                                  "Japan CPI YoY (BIS)"),
                "China / CSI 300": ("China OECD composite leading indicator, trend-restored YoY "
                                    "(no free industrial-production index)", "China CPI YoY (BIS)")}
# which clock inputs are already YoY rates (else monthly levels → YoY computed)
CLOCK_RATES = {"Japan / TOPIX": (False, True), "China / CSI 300": (True, True)}


def _monthly(s: pd.Series) -> pd.Series:
    s = s.dropna()
    s.index = pd.to_datetime(s.index).to_period("M").to_timestamp()
    return s.groupby(level=0).last()


def macro_clock(activity: pd.Series, prices: pd.Series,
                rates: tuple[bool, bool] = (False, False)) -> pd.DataFrame:
    """Monthly growth / inflation momentum and quadrant.
    growth = 3M avg of activity YoY %, inflation = 3M avg of CPI YoY %;
    momentum = change of each over 6 months (pp); quadrant = signs of the two momenta.
    rates: (activity, prices) already expressed as YoY % (no YoY transform)."""
    def yoy(s, is_rate):
        m = _monthly(s)
        return m if is_rate else m.pct_change(12, fill_method=None) * 100
    g = yoy(activity, rates[0]).rolling(CLOCK_SMOOTH).mean()
    i = yoy(prices, rates[1]).rolling(CLOCK_SMOOTH).mean()
    df = pd.concat({"growth": g, "inflation": i}, axis=1).dropna()
    df["d_growth"] = df["growth"] - df["growth"].shift(CLOCK_LAG)
    df["d_inflation"] = df["inflation"] - df["inflation"].shift(CLOCK_LAG)
    df = df.dropna()
    df["regime"] = [QUADRANT[(1 if a >= 0 else -1, 1 if b >= 0 else -1)]
                    for a, b in zip(df["d_growth"], df["d_inflation"])]
    return df


def regime_sector_stats(monthly_close: pd.DataFrame, clock: pd.DataFrame,
                        universe: str) -> dict:
    """Sector excess returns vs the index by quadrant (months classified with the
    contemporaneous macro regime). Returns {'excess': annualised mean excess % (sector ×
    quadrant), 'hit': % of months beating the index, 'months': n per quadrant,
    'since': first month}."""
    u = UNIVERSES[universe]
    m = monthly_close.copy()
    m.index = pd.to_datetime(m.index).to_period("M").to_timestamp()
    m = m.groupby(level=0).last()
    rets = m.pct_change(fill_method=None) * 100
    idx = rets.get(u["index"][1])
    if idx is None:
        raise ValueError("index series missing")
    excess = pd.DataFrame({s: rets[tk] - idx for s, tk in u["etf"].items() if tk in rets})
    excess = excess.join(clock["regime"], how="inner")
    if excess.empty:
        raise ValueError("no overlap between sector returns and macro history")
    g = excess.groupby("regime")
    mean = (g.mean() * 12).T.reindex(index=SECTORS, columns=QUADRANTS)
    hit = (g.agg(lambda x: (x.dropna() > 0).mean() * 100 if x.notna().any() else np.nan)
           .T.reindex(index=SECTORS, columns=QUADRANTS))
    months = excess["regime"].value_counts().reindex(QUADRANTS).fillna(0).astype(int)
    first = excess.drop(columns="regime").dropna(how="all").index.min()
    return {"excess": mean, "hit": hit, "months": months, "since": first}


def regime_leaders(stats: dict, n: int = 3) -> dict[str, tuple[list[str], list[str]]]:
    """Best / worst n sectors (historical excess return) in each quadrant."""
    out = {}
    for q in QUADRANTS:
        col = stats["excess"][q].dropna().sort_values(ascending=False)
        out[q] = (col.index[:n].tolist(), col.index[::-1][:n].tolist())
    return out


def cyclical_defensive_ratio(monthly_close: pd.DataFrame, universe: str) -> pd.Series:
    """Equal-weight cyclicals vs equal-weight defensives, cumulative relative index (=100)."""
    u = UNIVERSES[universe]
    rets = monthly_close.pct_change(fill_method=None)
    by = {g: [u["etf"][s] for s in SECTORS if GROUP[s] == g and u["etf"][s] in rets]
          for g in ("Cyclical", "Defensive")}
    if not by["Cyclical"] or not by["Defensive"]:
        return pd.Series(dtype=float)
    spread = rets[by["Cyclical"]].mean(axis=1) - rets[by["Defensive"]].mean(axis=1)
    spread = spread.dropna()
    return (1 + spread).cumprod() * 100


def rotation_check(stats: dict, perf: pd.DataFrame, regime: str) -> pd.DataFrame:
    """Expected (historical excess in the current quadrant) vs realised 3M relative perf."""
    df = pd.DataFrame({"expected": stats["excess"][regime],
                       "realised": perf["rel_3M"].reindex(SECTORS)}).dropna()
    df["group"] = df.index.map(GROUP)
    return df
