"""Global Economy data store, shared by the Global Economy page and the Equity › Sectors tab.

Every loader is cached with st.cache_data, so both pages read the same cache and the
"Refresh data" button (st.cache_data.clear()) refreshes them together.

    bundle = load_all()            # raw datasets (growth, inflation, monetary, labour, cycle)
    M = build_matrix(bundle)       # {economy: {indicator: obs-dict}}
    a = assess(M, "United States") # growth / inflation momentum, regime, asset views
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import date

import numpy as np
import pandas as pd
import streamlit as st

from core import data
from core.config import CURVE_TENORS, GOVT_BONDS, IMF_CODES, cnbc_bond_symbol

ECON = ["Eurozone", "France", "United States", "China", "Japan"]
EMPTY = pd.Series(dtype=float)
NAN = np.nan
YEAR = date.today().year
NA = {"value": NAN, "previous": NAN, "period": pd.NaT, "src": "n/a", "s": EMPTY, "freq": "M"}


# --------------------------------------------------------------------------
# Observation helpers: every indicator is a dict {value, previous, period, src, s, freq}
# --------------------------------------------------------------------------
def obs(s: pd.Series | None, src: str, freq: str = "M") -> dict:
    s = EMPTY if s is None else s.dropna()
    if s.empty:
        return {**NA, "freq": freq}
    return {"value": float(s.iloc[-1]), "previous": float(s.iloc[-2]) if len(s) > 1 else NAN,
            "period": s.index[-1], "src": src, "s": s, "freq": freq}


def te(path: str, related: str | None = None, src: str = "Trading Economics",
       freq: str = "M") -> dict:
    try:
        d = data.te_latest(path, related)
        return {**d, "src": src, "s": EMPTY, "freq": freq}
    except Exception:
        return {**NA, "freq": freq}


def first(*cands: dict) -> dict:
    for c in cands:
        if pd.notna(c["value"]):
            return c
    return cands[-1] if cands else NA


def fred(sid: str, start: str = "2010-01-01") -> pd.Series:
    try:
        return data.fred_series(sid, start).dropna()
    except Exception:
        return EMPTY


def yoy(s: pd.Series) -> pd.Series:
    return data._yoy(s) if len(s) > 13 else EMPTY


EA_FR = tuple(("geo", g) for g in (*data.EUROSTAT_EA_GEOS, "FR"))


def es_pair(dataset: str, filters: tuple, since: str) -> tuple[pd.Series, pd.Series]:
    """(Eurozone, France) series of one Eurostat dataset."""
    try:
        df = data.eurostat(dataset, filters + EA_FR, since)
    except Exception:
        return EMPTY, EMPTY
    return data._es_euro_area(df), data._es_series(df[df["geo"] == "FR"])


# ==========================================================================
# DATA LOADERS (cached)
# ==========================================================================
IMF_ALL = tuple(IMF_CODES.values()) + ("WEOWORLD",)


@st.cache_data(ttl=3600, show_spinner=False)
def load_growth():
    gdp = data.gdp_series()
    out = {}
    for ind in ("NGDPD", "NGDP_RPCH"):
        try:
            out[ind] = data.imf_weo(ind, IMF_ALL)
        except Exception:
            out[ind] = pd.DataFrame()
    return gdp, out["NGDPD"], out["NGDP_RPCH"]


@st.cache_data(ttl=3600, show_spinner=False)
def load_inflation():
    cpi = data.cpi_series()
    try:
        cn_core = data.china_core_cpi_latest()
    except Exception:
        cn_core = None
    us_5y5y = fred("T5YIFR", "2015-01-01")
    try:
        spf = data.ecb_sdw("SPF", "Q.U2.HICP.POINT.LT.Q.AVG", "2015")
    except Exception:
        spf = EMPTY
    weights = {}
    try:
        df = data.eurostat("prc_hicp_inw", (("coicop", "FOOD"), ("coicop", "NRG"),
                                            ("coicop", "IGD_NNRG"), ("coicop", "SERV"))
                           + EA_FR, str(YEAR - 3))
        for e, geos in (("Eurozone", data.EUROSTAT_EA_GEOS), ("France", ("FR",))):
            sub = df[df["geo"].isin(geos)]
            if len(sub):
                last = sub["time"].max()
                sub = sub[sub["time"] == last].drop_duplicates("coicop")
                weights[e] = (str(last), dict(zip(sub["coicop"], sub["value"])))
    except Exception:
        pass
    return cpi, cn_core, us_5y5y, spf, weights


BENCH = {"Eurozone": "Germany", "France": "France", "United States": "United States",
         "China": "China", "Japan": "Japan"}
BONDS = {b[0]: b for b in GOVT_BONDS}


def curve_symbols(country: str) -> dict[str, str]:
    _, p, sfx, _, _ = BONDS[country]
    return {t: cnbc_bond_symbol(p, sfx, t) for t in CURVE_TENORS}


@st.cache_data(ttl=900, show_spinner=False)
def load_monetary():
    fed_u, fed_l = fred("DFEDTARU", "2008-01-01"), fred("DFEDTARL", "2008-01-01")
    dfr, mro = fred("ECBDFR", "2008-01-01"), fred("ECBMRRFR", "2008-01-01")
    boj = te("japan/interest-rate", freq="D")
    pboc = te("china/interest-rate", freq="D")
    on = data.overnight_rate_series()
    syms = tuple(s for c in BENCH.values() for s in curve_symbols(c).values())
    try:
        quotes = data.cnbc_quotes(syms)
    except Exception:
        quotes = pd.DataFrame(columns=["last", "chg", "time"])
    bs = {"Fed": fred("WALCL", "2015-01-01") / 1e6,           # USD mn -> tn
          "ECB": fred("ECBASSETSW", "2015-01-01") / 1e6,      # EUR mn -> tn
          "BoJ": fred("JPNASSETS", "2015-01-01") / 1e4}       # JPY 100 mn -> tn
    fed_mix = {"Treasuries": fred("WSHOTSL", "2024-01-01"),
               "Agency MBS": fred("WSHOMCB", "2024-01-01")}
    return fed_u, fed_l, dfr, mro, boj, pboc, on, quotes, bs, fed_mix


PAYROLL_SECTORS = {"Mining & logging": "USMINE", "Construction": "USCONS",
                   "Manufacturing": "MANEMP", "Trade, transport & utilities": "USTPU",
                   "Information": "USINFO", "Financial activities": "USFIRE",
                   "Professional & business svcs": "USPBS", "Education & health": "USEHS",
                   "Leisure & hospitality": "USLAH", "Other services": "USSERV",
                   "Government": "USGOVT"}


@st.cache_data(ttl=3600, show_spinner=False)
def load_labour():
    une = data.unemployment_series()
    try:
        cn_une = data.china_unemployment_latest()
    except Exception:
        cn_une = None
    since = f"{YEAR - 12}"
    emp_ez, emp_fr = es_pair("namq_10_pe", (("unit", "PCH_PRE_PER"), ("s_adj", "SCA"),
                                            ("na_item", "EMP_DC")), f"{since}-Q1")
    lci_ez, lci_fr = es_pair("lc_lci_r2_q", (("unit", "PCH_SM"), ("s_adj", "SCA"),
                                             ("lcstruct", "D11"), ("nace_r2", "B-S")),
                             f"{since}-Q1")
    payems = fred("PAYEMS", "2012-01-01")
    ahe = fred("CES0500000003", "2012-01-01")
    jp_emp = fred("LFEMTTTTJPM647S", "2012-01-01")
    jp_wage = te("japan/wage-growth")
    with ThreadPoolExecutor(6) as ex:
        sectors = dict(zip(PAYROLL_SECTORS, ex.map(lambda sid: fred(sid, "2025-01-01"),
                                                   PAYROLL_SECTORS.values())))
    return une, cn_une, emp_ez, emp_fr, lci_ez, lci_fr, payems, ahe, jp_emp, jp_wage, sectors


MFG = {"Eurozone": "HCOB Manufacturing", "France": "HCOB Manufacturing",
       "United States": "ISM Manufacturing", "China": "NBS Manufacturing (official)",
       "Japan": "S&P Global Manufacturing"}
SVC = {"Eurozone": "HCOB Services", "France": "HCOB Services",
       "United States": "ISM Services", "China": "NBS Non-Manufacturing (official)",
       "Japan": "S&P Global Services"}


@st.cache_data(ttl=3600, show_spinner=False)
def load_cycle():
    try:
        pmi = data.pmi_latest()
    except Exception:
        pmi = pd.DataFrame(columns=["economy", "survey", "value", "previous", "period"])
    since = f"{YEAR - 12}-01"
    ip = es_pair("sts_inpr_m", (("unit", "PCH_SM"), ("s_adj", "CA"), ("nace_r2", "B-D"),
                                ("indic_bt", "PRD")), since)
    retail = es_pair("sts_trtu_m", (("unit", "PCH_SM"), ("s_adj", "CA"), ("nace_r2", "G47"),
                                    ("indic_bt", "VOL_SLS")), since)
    cons = es_pair("ei_bsco_m", (("indic", "BS-CSMCI"), ("s_adj", "SA"), ("unit", "BAL")), since)
    ind = es_pair("ei_bsin_m_r2", (("indic", "BS-ICI"), ("s_adj", "SA"), ("unit", "BAL")), since)
    us = {"ip": yoy(fred("INDPRO", "2012-01-01")), "retail": yoy(fred("RSAFS", "2012-01-01")),
          "cons": fred("UMCSENT", "2012-01-01")}
    tes = {k: te(*v) for k, v in {
        "jp_ip": ("japan/industrial-production",), "cn_ip": ("china/industrial-production",),
        "jp_retail": ("japan/retail-sales-annual",), "cn_retail": ("china/retail-sales-annual",),
        "jp_cons": ("japan/consumer-confidence",),
        "cn_cons": ("china/consumer-confidence", "Consumer Confidence"),
        "us_nfib": ("united-states/nfib-business-optimism-index",),
        "fr_bus": ("france/business-confidence", "Business Confidence"),
        "us_ism": ("united-states/business-confidence", "ISM Manufacturing PMI"),
        "cn_nbs": ("china/business-confidence", "NBS Manufacturing PMI"),
    }.items()}
    tes["jp_tankan"] = te("japan/business-confidence", freq="Q")
    if pmi.dropna(subset=["value"]).empty:            # ForexFactory blocked: TE fallbacks
        for code, path in (("ez", "euro-area"), ("fr", "france"), ("jp", "japan")):
            src = ("HCOB" if code != "jp" else "S&P Global") + " via Trading Economics"
            tes[f"{code}_pmi_m"] = {**te(f"{path}/composite-pmi",
                                         "S&P Global Manufacturing PMI"), "src": src}
            tes[f"{code}_pmi_s"] = {**te(f"{path}/composite-pmi", "S&P Global Services PMI"),
                                    "src": src}
        tes["us_ism_s"] = {**te("united-states/non-manufacturing-pmi",
                                "ISM Services Business Activity"),
                           "src": "ISM services business activity via TE"}
    return pmi, ip, retail, cons, ind, us, tes


# ==========================================================================
# Shared store: raw bundle + indicator matrix
# ==========================================================================
LOADERS = {"g": load_growth, "i": load_inflation, "m": load_monetary, "l": load_labour,
           "c": load_cycle}


def load_all() -> dict[str, tuple]:
    """Every Global Economy dataset, loaded in parallel (each loader is cached).
    Keys: g growth, i inflation, m monetary, l labour, c business cycle."""
    with ThreadPoolExecutor(len(LOADERS)) as ex:
        futures = {k: ex.submit(fn) for k, fn in LOADERS.items()}
        return {k: f.result() for k, f in futures.items()}


def macro_snapshot() -> tuple[dict, dict]:
    """(raw bundle, indicator matrix M): the single entry point used by other pages."""
    bundle = load_all()
    return bundle, build_matrix(bundle)


def pmi_obs(CYC: tuple, econ: str, survey: str) -> dict:
    pmi = CYC[0]
    hit = pmi[(pmi["economy"] == econ) & (pmi["survey"] == survey)].dropna(subset=["value"])
    if len(hit):
        r = hit.iloc[0]
        return {"value": r["value"], "previous": r["previous"], "period": r["period"],
                "src": "ForexFactory", "s": EMPTY, "freq": "M"}
    tes = CYC[6]
    if econ == "United States" and survey.startswith("ISM Manufacturing"):
        return {**tes["us_ism"], "src": "ISM via Trading Economics"}
    if econ == "China" and survey.startswith("NBS Manufacturing"):
        return {**tes["cn_nbs"], "src": "NBS via Trading Economics"}
    key = PMI_TE.get((econ, "m" if "Manufacturing" in survey else "s"))
    return tes.get(key, NA) if key else NA


# Trading Economics fallbacks when the ForexFactory calendar is unreachable
PMI_TE = {("Eurozone", "m"): "ez_pmi_m", ("Eurozone", "s"): "ez_pmi_s",
          ("France", "m"): "fr_pmi_m", ("France", "s"): "fr_pmi_s",
          ("Japan", "m"): "jp_pmi_m", ("Japan", "s"): "jp_pmi_s",
          ("United States", "s"): "us_ism_s"}


def build_matrix(bundle: dict[str, tuple]) -> dict[str, dict[str, dict]]:
    G, INF, MON, LAB, CYC = (bundle[k] for k in ("g", "i", "m", "l", "c"))
    gdp, ngdpd, rgdp = G
    cpi, cn_core, us_5y5y, spf, _ = INF
    fed_u, fed_l, dfr, mro, boj, pboc, on, quotes, bs, _ = MON
    une, cn_une, emp_ez, emp_fr, lci_ez, lci_fr, payems, ahe, jp_emp, jp_wage, _ = LAB
    pmi, ip, retail, cons, ind, us, tes = CYC
    M = {e: {} for e in ECON}
    for e in ECON:
        imf = IMF_CODES[e]
        lvl = ngdpd[imf].dropna() if imf in ngdpd else EMPTY
        g_now = lvl.get(YEAR, NAN) / 1000 if len(lvl) else NAN
        M[e]["gdp_usd"] = {"value": g_now, "previous": lvl.get(YEAR - 1, NAN) / 1000,
                           "period": pd.Timestamp(YEAR, 1, 1), "src": "IMF WEO",
                           "s": EMPTY, "freq": "A"}
        ys, ysrc = gdp[e]["YoY"]
        qs, qsrc = gdp[e]["QoQ"]
        M[e]["gdp_yoy"] = obs(ys, ysrc, "Q")
        M[e]["gdp_qoq"] = obs(qs, qsrc, "Q")
        rg = rgdp[imf].dropna() if imf in rgdp else EMPTY
        M[e]["imf_now"], M[e]["imf_next"] = rg.get(YEAR, NAN), rg.get(YEAR + 1, NAN)
        hs, hsrc = cpi[e].get("Headline", (EMPTY, "n/a"))
        cs, csrc = cpi[e].get("Core", (EMPTY, "n/a"))
        M[e]["cpi"] = obs(hs, hsrc)
        M[e]["core"] = obs(cs, csrc)
    if cn_core and pd.isna(M["China"]["core"]["value"]):
        M["China"]["core"] = {**cn_core, "src": "NBS via Trading Economics", "s": EMPTY,
                              "freq": "M"}
    spf_o = obs(spf, "ECB SPF (survey, 5Y ahead)", "Q")
    for e in ECON:
        M[e]["5y5y"] = (obs(us_5y5y, "FRED 5Y5Y fwd breakeven", "D") if e == "United States"
                        else spf_o if e in ("Eurozone", "France") else NA)
    # monetary policy
    ecb = obs(dfr, "ECB deposit rate (FRED)", "D")
    fed = obs((fed_u + fed_l.reindex(fed_u.index).ffill()) / 2, "Fed target midpoint (FRED)", "D")
    M["United States"]["policy"] = fed
    M["Eurozone"]["policy"] = M["France"]["policy"] = ecb
    M["Japan"]["policy"] = {**boj, "src": "BoJ via Trading Economics"}
    M["China"]["policy"] = {**pboc, "src": "PBoC 1Y LPR via Trading Economics"}
    on_map = {"Eurozone": "€STR", "France": "€STR", "United States": "SOFR", "Japan": "TONAR"}
    for e in ECON:
        s, src = on.get(on_map.get(e, ""), (EMPTY, "n/a"))
        M[e]["overnight"] = obs(s, src, "D")
        for t in ("2Y", "10Y", "30Y"):
            sym = curve_symbols(BENCH[e])[t]
            v = quotes.loc[sym, "last"] if sym in quotes.index else NAN
            ch = quotes.loc[sym, "chg"] if sym in quotes.index else NAN
            M[e][f"y{t}"] = {"value": v, "previous": v - ch if pd.notna(ch) else NAN,
                             "period": pd.Timestamp.today(), "src": "CNBC", "s": EMPTY,
                             "freq": "D"}
    bank = {"Eurozone": "ECB", "France": "ECB", "United States": "Fed", "Japan": "BoJ"}
    for e in ECON:
        s = bs.get(bank.get(e, ""), EMPTY)
        M[e]["bs"] = obs(s, "FRED", "D")
    # labour
    for e in ECON:
        s, src = une.get(e, (EMPTY, "n/a"))
        M[e]["une"] = obs(s, src)
    if cn_une:
        M["China"]["une"] = {**cn_une, "src": "NBS via Trading Economics", "s": EMPTY, "freq": "M"}
    nfp = payems.diff().dropna()
    M["United States"]["emp"] = obs(nfp, "BLS via FRED (k, MoM)")
    M["United States"]["nfp"] = M["United States"]["emp"]
    M["Eurozone"]["emp"] = obs(emp_ez, "Eurostat (% QoQ)", "Q")
    M["France"]["emp"] = obs(emp_fr, "Eurostat (% QoQ)", "Q")
    M["Japan"]["emp"] = obs(jp_emp.diff().dropna() / 1000, "MIC via FRED (k, MoM)")
    M["China"]["emp"] = NA
    for e in ECON:
        M[e].setdefault("nfp", NA)
    M["United States"]["wages"] = obs(yoy(ahe), "BLS AHE via FRED")
    M["Eurozone"]["wages"] = obs(lci_ez, "Eurostat LCI wages", "Q")
    M["France"]["wages"] = obs(lci_fr, "Eurostat LCI wages", "Q")
    M["Japan"]["wages"] = {**jp_wage, "src": "MHLW via Trading Economics"}
    M["China"]["wages"] = NA
    # business cycle
    for e in ECON:
        M[e]["pmi_m"] = pmi_obs(CYC, e, MFG[e])
        M[e]["pmi_s"] = pmi_obs(CYC, e, SVC[e])
    M["Eurozone"]["ip"], M["France"]["ip"] = obs(ip[0], "Eurostat"), obs(ip[1], "Eurostat")
    M["United States"]["ip"] = obs(us["ip"], "Fed via FRED")
    M["Japan"]["ip"], M["China"]["ip"] = tes["jp_ip"], tes["cn_ip"]
    M["Eurozone"]["retail"] = obs(retail[0], "Eurostat (volume)")
    M["France"]["retail"] = obs(retail[1], "Eurostat (volume)")
    M["United States"]["retail"] = obs(us["retail"], "Census via FRED (nominal)")
    M["Japan"]["retail"], M["China"]["retail"] = tes["jp_retail"], tes["cn_retail"]
    M["Eurozone"]["cons"] = obs(cons[0], "EC survey (balance)")
    M["France"]["cons"] = obs(cons[1], "EC survey (balance)")
    M["United States"]["cons"] = obs(us["cons"], "U. Michigan")
    M["Japan"]["cons"] = {**tes["jp_cons"], "src": "Cabinet Office via TE"}
    M["China"]["cons"] = {**tes["cn_cons"], "src": "NBS via TE"}
    M["Eurozone"]["bus"] = obs(ind[0], "EC industrial confidence")
    M["France"]["bus"] = first({**tes["fr_bus"], "src": "INSEE business climate via TE"},
                               obs(ind[1], "EC industrial confidence"))
    M["United States"]["bus"] = {**tes["us_nfib"], "src": "NFIB optimism via TE"}
    M["Japan"]["bus"] = {**tes["jp_tankan"], "src": "Tankan large mfg via TE"}
    M["China"]["bus"] = {**tes["cn_nbs"], "src": "NBS mfg PMI via TE"}
    return M




REGIMES = {  # (growth up?, inflation up?) -> name, badge class, base views
    (True, False): ("Goldilocks", "bull",
                    {"Equities": 1, "Govt bonds": 0, "Credit": 1, "Commodities / gold": 0,
                     "Cash": -1}),
    (True, True): ("Reflation", "mixed",
                   {"Equities": 1, "Govt bonds": -1, "Credit": 0, "Commodities / gold": 1,
                    "Cash": -1}),
    (False, True): ("Stagflation", "bear",
                    {"Equities": -1, "Govt bonds": -1, "Credit": -1, "Commodities / gold": 1,
                     "Cash": 1}),
    (False, False): ("Disinflationary slowdown", "mixed",
                     {"Equities": -1, "Govt bonds": 1, "Credit": 0, "Commodities / gold": -1,
                      "Cash": 0}),
}
REGIME_TEXT = {   # implication of each regime (the intro is built from the actual momentum)
    "Goldilocks": "the best mix for risk assets. Earnings momentum supports equities and "
                  "credit; the central bank has room to stay accommodative.",
    "Reflation": "favour cyclical equities and real assets, keep duration short as yields "
                 "tend to rise and policy may tighten.",
    "Stagflation": "the most hostile regime. Margins are squeezed and the central bank cannot "
                   "ease; protect capital with cash, gold / commodities and short-dated "
                   "inflation-linked bonds.",
    "Disinflationary slowdown": "the central bank can cut. Government bonds (duration) and "
                                "quality IG credit outperform; prefer defensive equity sectors.",
}



def _chg(o: dict, months: int = 3) -> float:
    """Change of a series over ~months (falls back to vs previous print)."""
    s = o["s"]
    if len(s) > 1:
        ref = s[s.index <= s.index[-1] - pd.DateOffset(months=months)]
        if len(ref):
            return s.iloc[-1] - ref.iloc[-1]
    return o["value"] - o["previous"] if pd.notna(o["previous"]) else NAN


def _sgn(v: float, tol: float = 0.0) -> float:
    return NAN if pd.isna(v) else (1.0 if v > tol else -1.0 if v < -tol else 0.0)


def assess(M: dict, e: str) -> dict:
    m = M[e]
    # growth momentum signals (+1 improving, -1 deteriorating)
    g = {"Real GDP growth": _sgn(_chg(m["gdp_yoy"], 3), 0.05),
         "Manufacturing PMI": _sgn(_chg(m["pmi_m"], 1), 0.1),
         "Services PMI": _sgn(_chg(m["pmi_s"], 1), 0.1),
         "Industrial production": _sgn(_chg(m["ip"], 3), 0.2),
         "Retail sales": _sgn(_chg(m["retail"], 3), 0.2),
         "Consumer confidence": _sgn(_chg(m["cons"], 3), 0.2),
         "Unemployment": -_sgn(_chg(m["une"], 3), 0.05)}
    g = {k: v for k, v in g.items() if pd.notna(v)}
    g_score = float(np.mean(list(g.values()))) if g else 0.0
    # inflation momentum: headline and core over 3 months
    i = {"Headline inflation": _sgn(_chg(m["cpi"], 3), 0.1),
         "Core inflation": _sgn(_chg(m["core"], 3), 0.1)}
    i = {k: v for k, v in i.items() if pd.notna(v)}
    i_score = float(np.mean(list(i.values()))) if i else 0.0
    # strength (levels): growth vs trend, PMI, labour market, activity
    gdp, trend = m["gdp_yoy"]["value"], m["imf_next"]
    parts = []
    if pd.notna(gdp):
        parts.append(np.clip((gdp - (trend if pd.notna(trend) else 1.5)) / 1.0, -2, 2) * 9)
    pmi = m["pmi_m"]["value"]
    if pd.notna(pmi):
        parts.append(np.clip((pmi - 50) / 2.5, -2, 2) * 7)
    pmis = m["pmi_s"]["value"]
    if pd.notna(pmis):
        parts.append(np.clip((pmis - 50) / 2.5, -2, 2) * 5)
    du = _chg(m["une"], 12)
    if pd.notna(du):
        parts.append(np.clip(-du / 0.3, -2, 2) * 6)
    for k in ("ip", "retail"):
        v = m[k]["value"]
        if pd.notna(v):
            parts.append(np.clip(v / 2, -1.5, 1.5) * 4)
    strength = float(np.clip(50 + sum(parts), 5, 95))
    g_up, i_up = g_score >= 0, i_score > 0
    regime, kind, base = REGIMES[(g_up, i_up)]
    views = dict(base)
    notes = []
    # refinements from policy and markets
    pol, core, y2 = m["policy"]["value"], m["core"]["value"], m["y2Y"]["value"]
    real = pol - core if pd.notna(pol) and pd.notna(core) else NAN
    priced = (y2 - pol) * 100 if pd.notna(y2) and pd.notna(pol) else NAN
    if pd.notna(real):
        if real > 1.5 and not i_up:
            views["Govt bonds"] = min(1, views["Govt bonds"] + 1)
            notes.append(f"a restrictive real policy rate ({real:+.1f}%) leaves room for cuts, "
                         "supportive for duration")
        elif real < 0 and i_up:
            views["Govt bonds"] = max(-1, views["Govt bonds"] - 1)
            notes.append(f"a negative real policy rate ({real:+.1f}%) with rising inflation is "
                         "a risk for bonds")
    if pd.notna(priced) and priced > 50 and not g_up:
        views["Govt bonds"] = min(1, views["Govt bonds"] + 1)
        notes.append(f"the curve prices ~{priced:.0f} bp of hikes despite slowing growth: "
                     "front-end yields look attractive")
    if e == "France":
        ob = (m["y10Y"]["value"] - M["Eurozone"]["y10Y"]["value"]) * 100
        if pd.notna(ob) and ob > 80:
            views["Govt bonds"] = min(views["Govt bonds"], 0)
            notes.append(f"the OAT–Bund spread at {ob:.0f} bp reflects fiscal / political risk: "
                         "prefer Bunds to OATs")
    if e == "China" and pd.notna(m["cpi"]["value"]) and m["cpi"]["value"] < 1:
        views["Govt bonds"] = 1
        notes.append(f"inflation near zero ({m['cpi']['value']:.1f}%) keeps PBoC easing and "
                     "CGB yields low")
    if e == "Japan" and pd.notna(pol) and pd.notna(m["policy"]["previous"]) and pol >= 0.5:
        views["Govt bonds"] = min(views["Govt bonds"], 0)
        notes.append("BoJ normalisation keeps upward pressure on JGB yields")
    if pmi is not NAN and pd.notna(pmi) and pmi < 48 and views["Equities"] > 0:
        views["Equities"] = 0
        notes.append(f"manufacturing PMI in contraction ({pmi:.1f}) tempers the equity view")
    return {"g": g, "g_score": g_score, "i": i, "i_score": i_score, "strength": strength,
            "regime": regime, "kind": kind, "views": views, "notes": notes, "real": real,
            "priced": priced}


# ==========================================================================
# Market drivers used by the macro -> sector link (US-centric, daily / monthly)
# ==========================================================================
DRIVER_FRED = {"us2y": "DGS2", "us10y": "DGS10", "us10y_real": "DFII10",
               "de10y": "IRLTLT01DEM156N",          # Bund 10Y (OECD, monthly)
               "core_pce": "PCEPILFE", "hy_oas": "BAMLH0A0HYM2"}
DRIVER_YAHOO = {"dxy": "DX-Y.NYB", "brent": "BZ=F", "copper": "HG=F", "gold": "GC=F"}


@st.cache_data(ttl=900, show_spinner=False)
def load_market_drivers() -> dict[str, pd.Series]:
    """Daily rates (FRED), core PCE YoY, dollar index and commodity prices (Yahoo)."""
    with ThreadPoolExecutor(len(DRIVER_FRED)) as ex:
        out = dict(zip(DRIVER_FRED, ex.map(lambda sid: fred(sid, "2018-01-01"),
                                           DRIVER_FRED.values())))
    out["core_pce"] = yoy(out["core_pce"])
    try:
        px_ = data.yf_close(tuple(DRIVER_YAHOO.values()), period="2y", interval="1d")
    except Exception:
        px_ = pd.DataFrame()
    for k, tk in DRIVER_YAHOO.items():
        out[k] = px_[tk].dropna() if tk in px_ else EMPTY
    return out


# ==========================================================================
# Long macro history for the sector-rotation (Growth x Inflation) matrix
# ==========================================================================
@st.cache_data(ttl=6 * 3600, show_spinner=False)
def load_clock_inputs(economy: str) -> tuple[pd.Series, pd.Series]:
    """(activity, prices), monthly since the 1990s.
    US: industrial production + CPI (FRED). Euro area: industrial production (Eurostat
    sts_inpr_m, B-D, SCA) + HICP (FRED). Japan: industrial production index (OECD KEI)
    + CPI YoY % (BIS). China: OECD composite leading indicator, trend-restored YoY % (no
    free industrial-production index) + CPI YoY % (BIS). See sectors.CLOCK_RATES."""
    if economy == "United States":
        with ThreadPoolExecutor(2) as ex:
            ip, cpi = ex.map(lambda sid: fred(sid, "1995-01-01"), ("INDPRO", "CPIAUCSL"))
        return ip, cpi
    if economy in ("Japan", "China"):
        area = "JP" if economy == "Japan" else "CN"
        try:
            cpi = data.bis_cpi_yoy(area, "1996-01")
        except Exception:
            cpi = EMPTY
        try:
            if economy == "Japan":
                df = data.oecd_sdmx("OECD.SDD.STES,DSD_KEI@DF_KEI,4.0", "JPN.M.PRVM....",
                                    "1997-01")
                act = data._oecd_series(df, UNIT_MEASURE="IX", ACTIVITY="BTE",
                                        TRANSFORMATION="_Z")
            else:
                df = data.oecd_sdmx("OECD.SDD.STES,DSD_STES@DF_CLI,4.1", "CHN.M.LI......",
                                    "1998-01")
                act = data._oecd_series(df, ADJUSTMENT="TR", TRANSFORMATION="GY")
        except Exception:
            act = EMPTY
        return act, cpi
    cpi = fred("CP0000EZ19M086NEST", "1997-01-01")
    ip = EMPTY
    for geo in ("EA20", "EA19"):
        try:
            df = data.eurostat("sts_inpr_m", (("geo", geo), ("s_adj", "SCA"), ("unit", "I21"),
                                              ("nace_r2", "B-D"), ("indic_bt", "PRD")), "1998")
            ip = data._es_series(df)
        except Exception:
            continue
        if len(ip):
            break
    return ip, cpi


@st.cache_data(ttl=3600, show_spinner=False)
def local_10y(economy: str) -> pd.Series:
    """Daily 10Y government yield history (%) of an economy's benchmark (CNBC)."""
    sym = curve_symbols(BENCH[economy])["10Y"]
    try:
        return data.cnbc_history((sym,)).get(sym, EMPTY).dropna()
    except Exception:
        return EMPTY


# ==========================================================================
# Fixed income & FX market inputs for the FICC macro link / allocation engine
# ==========================================================================
FICC_FRED = {"fed_u": "DFEDTARU", "fed_l": "DFEDTARL", "ecb": "ECBDFR",
             "us_ig": "BAMLC0A0CM", "us_hy": "BAMLH0A0HYM2", "eu_hy": "BAMLHE00EHYIOAS",
             "us_ig_y": "BAMLC0A0CMEY", "us_hy_y": "BAMLH0A0HYM2EY", "eu_hy_y": "BAMLHE00EHYIEY",
             "be10": "T10YIE", "be5y5y": "T5YIFR", "real10": "DFII10",
             "us2y": "DGS2", "us10y": "DGS10", "us30y": "DGS30"}
FICC_CURVES = {"United States": ("2Y", "5Y", "10Y", "30Y"), "Germany": ("2Y", "5Y", "10Y", "30Y"),
               "France": ("2Y", "10Y", "30Y"), "Italy": ("2Y", "10Y", "30Y"),
               "Japan": ("2Y", "10Y", "30Y"), "United Kingdom": ("2Y", "10Y", "30Y")}
FICC_FX = {"dxy": "DX-Y.NYB", "eurusd": "EURUSD=X", "usdjpy": "JPY=X", "usdchf": "CHF=X",
           "eurchf": "EURCHF=X"}
FISCAL_CODES = {"United States": "USA", "Germany": "DEU", "France": "FRA", "Italy": "ITA",
                "Japan": "JPN", "United Kingdom": "GBR"}


def _govt_history(country: str, tenors: tuple[str, ...], live: pd.DataFrame) -> dict:
    """{tenor: daily yield % series} from CNBC history (+ today's live quote)."""
    b = BONDS[country]
    syms = {t: cnbc_bond_symbol(b[1], b[2], t) for t in tenors}
    try:
        hist = data.cnbc_history(tuple(syms.values()))
    except Exception:
        hist = {}
    out = {}
    today = pd.Timestamp.today().normalize()
    for t, sym in syms.items():
        s = hist.get(sym, EMPTY).dropna()
        if len(s) and sym in live.index and pd.notna(live.loc[sym, "last"]) and s.index[-1] < today:
            s = pd.concat([s, pd.Series([float(live.loc[sym, "last"])], index=[today])])
        out[t] = s
    return out


@st.cache_data(ttl=900, show_spinner=False)
def load_ficc_market() -> dict:
    """Yields (6 sovereigns), policy / overnight rates, credit OAS & yields, breakevens,
    FX levels (3Y daily) and IMF fiscal balance / debt. One dict, cached 15 min."""
    with ThreadPoolExecutor(8) as ex:
        fr = dict(zip(FICC_FRED, ex.map(lambda sid: fred(sid, "2015-01-01"), FICC_FRED.values())))
    syms = tuple(cnbc_bond_symbol(BONDS[c][1], BONDS[c][2], t)
                 for c, ts in FICC_CURVES.items() for t in ts)
    try:
        live = data.cnbc_quotes(syms)
    except Exception:
        live = pd.DataFrame(columns=["last", "chg", "time"])
    with ThreadPoolExecutor(6) as ex:
        curves = dict(zip(FICC_CURVES, ex.map(lambda c: _govt_history(c, FICC_CURVES[c], live),
                                              FICC_CURVES)))
    # US: FRED daily as a fallback for missing CNBC history
    for t, k in (("2Y", "us2y"), ("10Y", "us10y"), ("30Y", "us30y")):
        if curves["United States"].get(t, EMPTY).empty:
            curves["United States"][t] = fr[k]
    try:
        on = {k: v[0] for k, v in data.overnight_rate_series().items()}
    except Exception:
        on = {}
    try:
        px_ = data.yf_close(tuple(FICC_FX.values()), period="3y", interval="1d")
    except Exception:
        px_ = pd.DataFrame()
    fx = {k: px_[t].dropna() if t in px_ else EMPTY for k, t in FICC_FX.items()}
    fiscal = {}
    for ind, key in (("GGXCNL_NGDP", "balance"), ("GGXWDG_NGDP", "debt")):
        try:
            df = data.imf_weo(ind, tuple(FISCAL_CODES.values()))
            fiscal[key] = {c: df[code].dropna().get(YEAR, NAN) if code in df else NAN
                           for c, code in FISCAL_CODES.items()}
        except Exception:
            fiscal[key] = {c: NAN for c in FISCAL_CODES}
    return {"fred": fr, "curves": curves, "on": on, "fx": fx, "fiscal": fiscal}
