"""Commodities & Digital Assets: crypto / liquidity data and the macro allocation engine.

Data (cached, cleared by “Refresh data” like every other loader):
    load_crypto()      5Y daily closes of the major cryptos + IBIT
    crypto_mcaps()     Yahoo market caps
    load_liquidity()   Fed net liquidity, G3 central-bank balance sheets (from the Global
                       Economy store), US M2, US 10Y real yield

Engine (Overview & Allocation sub-tab):
    macro_inputs(gm, mk, liq)  -> readings + signals in [-1, +1] from the Global Economy store
                                  (gm = global_macro.snapshot()) and the Fixed Income & FX
                                  store (mk = macro_store.load_ficc_market())
    allocation(inp, leads)     -> OW / NEUTRAL / UW per segment with trend regime and driver
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import streamlit as st

from core import data
from core.analytics import perf_stats

EMPTY = pd.Series(dtype=float)

CRYPTO = [  # (name, Yahoo ticker, short code)
    ("Bitcoin", "BTC-USD", "BTC"), ("Ethereum", "ETH-USD", "ETH"), ("Solana", "SOL-USD", "SOL"),
    ("BNB", "BNB-USD", "BNB"), ("XRP", "XRP-USD", "XRP"), ("Avalanche", "AVAX-USD", "AVAX"),
    ("Chainlink", "LINK-USD", "LINK"), ("iShares Bitcoin Trust", "IBIT", "IBIT"),
]
CRYPTO_TK = {code: tk for _, tk, code in CRYPTO}
CRYPTO_NAME = {code: name for name, _, code in CRYPTO}
ETF = {"IBIT"}                      # trades on weekdays only (252-day annualisation)


# ==========================================================================
# Data
# ==========================================================================
@st.cache_data(ttl=900, show_spinner=False)
def load_crypto() -> pd.DataFrame:
    """5Y daily closes (7 days a week for coins, weekdays for IBIT), columns = short code."""
    close = data.yf_close(tuple(CRYPTO_TK.values()), period="5y", interval="1d")
    return close.rename(columns={tk: c for c, tk in CRYPTO_TK.items()})


def crypto(code: str) -> pd.Series:
    c = load_crypto()
    return c[code].dropna() if code in c else EMPTY


def crypto_mcaps() -> pd.Series:
    try:
        q = data.yf_quotes(tuple(CRYPTO_TK.values()))
    except Exception:  # noqa: BLE001
        return pd.Series(dtype=float)
    return pd.Series({c: q["marketCap"].get(tk, np.nan) for c, tk in CRYPTO_TK.items()},
                     dtype=float)


def realised_vol(s: pd.Series, days: int = 30, etf: bool = False) -> float:
    r = np.log(s.dropna()).diff().dropna().tail(days)
    return float(r.std() * np.sqrt(252 if etf else 365) * 100) if len(r) > 5 else np.nan


def _fred(sid: str, start: str = "2018-01-01") -> pd.Series:
    try:
        return data.fred_series(sid, start).dropna()
    except Exception:  # noqa: BLE001
        return EMPTY


@st.cache_data(ttl=3600, show_spinner=False)
def load_liquidity() -> dict[str, pd.Series]:
    """FRED liquidity proxies: Fed net liquidity = WALCL − TGA − RRP (USD tn, weekly), US M2
    (USD tn, monthly), US 10Y real yield (DFII10, %, daily) and the EUR / JPY rates used to
    convert the G3 balance sheets (see g3_balance_sheets)."""
    ids = {"walcl": "WALCL", "tga": "WTREGEN", "rrp": "RRPONTSYD", "m2": "M2SL",
           "real10": "DFII10", "eurusd": "DEXUSEU", "usdjpy": "DEXJPUS"}
    with ThreadPoolExecutor(len(ids)) as ex:
        f = dict(zip(ids, ex.map(_fred, ids.values())))
    out = {"real10": f["real10"], "m2": f["m2"] / 1e3,                 # USD bn -> tn
           "eurusd": f["eurusd"], "usdjpy": f["usdjpy"]}
    if len(f["walcl"]):
        wk = f["walcl"].index
        tga = f["tga"].reindex(wk, method="ffill") if len(f["tga"]) else 0
        rrp = f["rrp"].reindex(wk, method="ffill").fillna(0) if len(f["rrp"]) else 0
        # WALCL and WTREGEN are in USD mn, RRPONTSYD in USD bn
        out["net_liq"] = (f["walcl"] / 1e6 - tga / 1e6 - rrp / 1e3).dropna()  # USD tn
    return out


def g3_balance_sheets(M: dict, liq: dict) -> pd.Series:
    """Fed + ECB + BoJ total assets in USD tn, from the Global Economy store (M[e]['bs'],
    local-currency tn) converted at FRED spot rates."""
    try:
        fed = M["United States"]["bs"]["s"]
        ecb = M["Eurozone"]["bs"]["s"]
        boj = M["Japan"]["bs"]["s"]
    except Exception:  # noqa: BLE001
        return EMPTY
    eur, jpy = liq.get("eurusd", EMPTY), liq.get("usdjpy", EMPTY)
    if not (len(fed) and len(ecb) and len(boj) and len(eur) and len(jpy)):
        return EMPTY
    idx = fed.index
    ff = lambda s: s.reindex(s.index.union(idx)).ffill().reindex(idx)  # noqa: E731
    return (fed + ff(ecb) * ff(eur) + ff(boj) / ff(jpy)).dropna()


# ==========================================================================
# Small helpers
# ==========================================================================
def clip(v: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return float(np.clip(v, lo, hi)) if pd.notna(v) else np.nan


def chg(s: pd.Series, months: int = 3) -> float:
    """Absolute change over ~months."""
    s = s.dropna() if s is not None else EMPTY
    if len(s) < 2:
        return np.nan
    ref = s[s.index <= s.index[-1] - pd.DateOffset(months=months)]
    return float(s.iloc[-1] - ref.iloc[-1]) if len(ref) else np.nan


def pct(s: pd.Series, months: int = 3) -> float:
    s = s.dropna() if s is not None else EMPTY
    if len(s) < 2:
        return np.nan
    ref = s[s.index <= s.index[-1] - pd.DateOffset(months=months)]
    return float((s.iloc[-1] / ref.iloc[-1] - 1) * 100) if len(ref) and ref.iloc[-1] else np.nan


def last(s: pd.Series) -> float:
    return float(s.dropna().iloc[-1]) if s is not None and len(s.dropna()) else np.nan


def basket(series: list[pd.Series]) -> pd.Series:
    """Equal-weight daily-rebalanced basket, 100 = first common date."""
    s = [x for x in series if len(x)]
    if not s:
        return EMPTY
    close = pd.concat(s, axis=1, sort=True).ffill().dropna(how="all")
    rets = close.pct_change(fill_method=None).mean(axis=1).fillna(0)
    return (1 + rets).cumprod() * 100


def trend(s: pd.Series) -> dict:
    """Score in −3..+3: price vs 50D / 200D averages + sign of 1M momentum (same rule as the
    trend badge of the market-summary cards)."""
    s = s.dropna()
    if len(s) < 60:
        return {"score": np.nan, "regime": "n/a"}
    lv = s.iloc[-1]
    ma50, ma200 = s.tail(50).mean(), s.tail(200).mean()
    m1 = perf_stats(s)["1M %"]
    score = float(np.sign(lv - ma50) + np.sign(lv - ma200) + (np.sign(m1) if pd.notna(m1) else 0))
    regime = "Bullish" if score >= 2 else "Bearish" if score <= -2 else "Range"
    return {"score": score, "regime": regime, "ma50": ma50, "ma200": ma200, "m1": m1,
            "above200": lv >= ma200}


# ==========================================================================
# Engine · macro inputs
# ==========================================================================
CORE_ECON = ["United States", "Eurozone", "China", "Japan"]     # France is in the euro area
CB_OF = {"United States": "Fed", "Eurozone": "ECB", "China": "PBoC", "Japan": "BoJ"}
INFL_REGIMES = ("Reflation", "Stagflation")


def macro_inputs(gm: dict, mk: dict, liq: dict) -> dict:
    """Readings and signals (−1..+1, + = rising / hot / loose) for the five channels."""
    eco = gm["economies"]
    w = pd.Series({e: eco[e]["gdp_usd"] for e in CORE_ECON}, dtype=float)
    w = w.fillna(w.mean()) if w.notna().any() else pd.Series(1.0, index=CORE_ECON)
    w = w / w.sum()

    def wavg(key):
        v = pd.Series({e: eco[e][key] for e in CORE_ECON}, dtype=float)
        ok = v.notna()
        return float((v[ok] * w[ok]).sum() / w[ok].sum()) if ok.any() else np.nan

    # 1 · inflation (Global Economy): level gap to target + share of economies with rising CPI
    gap = wavg("infl_gap")
    infl_share = float(sum(w[e] for e in CORE_ECON if eco[e]["regime"] in INFL_REGIMES))
    stag = [e for e in CORE_ECON if eco[e]["regime"] == "Stagflation"]
    be10 = mk["fred"].get("be10", EMPTY) if mk else EMPTY
    be_d = chg(be10, 3) * 100
    s_infl = clip(0.45 * clip(gap / 1.5) + 0.35 * (2 * infl_share - 1)
                  + 0.20 * (clip(be_d / 25) if pd.notna(be_d) else 0))

    # 2 · global growth (Global Economy): momentum score + strength level
    g_mom, strength = wavg("g_score"), wavg("strength")
    s_growth = clip(0.5 * g_mom + 0.5 * clip((strength - 50) / 25))

    # 3 · manufacturing PMI US / China + China cycle (industrial-metals demand)
    pmis = {e: eco[e]["pmi_m"] for e in ("United States", "China")}
    lv = [clip((v - 50) / 3) for v in pmis.values() if pd.notna(v)]
    pmi_mom = [gm["assess"][e]["g"].get("Manufacturing PMI", np.nan) for e in pmis]
    pmi_mom = [v for v in pmi_mom if pd.notna(v)]
    s_pmi = clip(0.6 * (np.mean(lv) if lv else 0) + 0.4 * (np.mean(pmi_mom) if pmi_mom else 0))
    cn = eco["China"]
    s_china = clip(0.6 * clip((cn["strength"] - 50) / 25) + 0.4 * cn["g_score"]
                   + (0.3 if cn["cb_stance"] in ("easing", "accommodative") else 0))

    # 4 · US 10Y real yield (FI & FX store) – falling = + for non-yielding assets
    real = mk["fred"].get("real10", EMPTY) if mk else EMPTY
    if real is None or real.empty:
        real = liq.get("real10", EMPTY)
    real_lv, real_d = last(real), chg(real, 3) * 100
    r3 = real[real.index >= real.index[-1] - pd.DateOffset(years=3)] if len(real) else EMPTY
    real_pct = float((r3 <= real_lv).mean() * 100) if len(r3) else np.nan
    s_real = clip(-real_d / 40) if pd.notna(real_d) else np.nan        # + = real yields falling

    # 5 · US dollar (FI & FX store) – weaker USD = + for USD-priced commodities / crypto
    dxy = mk["fx"].get("dxy", EMPTY) if mk else EMPTY
    dxy_lv, dxy_d = last(dxy), pct(dxy, 3)
    s_usd = clip(-dxy_d / 3) if pd.notna(dxy_d) else np.nan            # + = dollar weakening

    # 6 · liquidity: Fed net liquidity / G3 balance sheets + central-bank stance
    nl, g3, m2 = liq.get("net_liq", EMPTY), liq.get("g3", EMPTY), liq.get("m2", EMPTY)
    nl_d, g3_d, m2_y = pct(nl, 3), pct(g3, 3), pct(m2, 12)
    parts = [clip(nl_d / 4), clip(g3_d / 3), clip((m2_y - 4) / 4)]
    parts = [p for p in parts if pd.notna(p)]
    s_liq = clip(float(np.mean(parts))) if parts else np.nan
    stance = {CB_OF[e]: eco[e]["cb_stance"] for e in CORE_ECON}
    easing = [b for b, s in stance.items() if s in ("easing", "accommodative")]
    tight = [b for b, s in stance.items() if s in ("hawkish", "restrictive hold")]
    s_policy = clip((len(easing) - len(tight)) / 3)

    readings = {
        "gap": gap, "infl_share": infl_share, "stag": stag, "be10": last(be10), "be_d": be_d,
        "g_mom": g_mom, "strength": strength, "pmi": pmis, "china": cn,
        "real": real_lv, "real_d": real_d, "real_pct": real_pct, "dxy": dxy_lv, "dxy_d": dxy_d,
        "nl": last(nl), "nl_d": nl_d, "g3": last(g3), "g3_d": g3_d, "m2_y": m2_y,
        "stance": stance, "easing": easing, "tight": tight,
        "regimes": {e: eco[e]["regime"] for e in CORE_ECON},
        "strengths": {e: eco[e]["strength"] for e in CORE_ECON},
        "weights": w.to_dict(),
    }
    signals = {"infl": s_infl, "growth": s_growth, "pmi": s_pmi, "china": s_china,
               "real": s_real, "usd": s_usd, "liq": s_liq, "policy": s_policy}
    return {"readings": readings, "signals": signals}


SIGNAL_LABEL = {"infl": "Inflation / stagflation", "growth": "Global growth",
                "pmi": "Mfg PMI US / China", "china": "China cycle", "real": "US real yields",
                "usd": "US dollar", "liq": "Liquidity (CB balance sheets)",
                "policy": "Central-bank stance"}
SIGNAL_SRC = {"infl": "Global Economy", "growth": "Global Economy", "pmi": "Global Economy",
              "china": "Global Economy", "real": "Fixed Income & FX", "usd": "Fixed Income & FX",
              "liq": "Global Economy + FRED", "policy": "Global Economy"}

# Static sensitivities of each segment to the signals (+ = the segment benefits when the
# signal is positive, i.e. inflation hot, growth up, real yields falling, dollar weaker,
# liquidity expanding, central banks easing).
SEGMENTS = {
    "Energy (Crude & Gas)": {"infl": 0.8, "growth": 0.6, "china": 0.3, "usd": 0.2},
    "Precious Metals (Gold/Silver)": {"real": 0.9, "usd": 0.5, "infl": 0.4, "policy": 0.3},
    "Industrial Metals (Copper)": {"pmi": 0.9, "china": 0.6, "growth": 0.3, "usd": 0.3},
    "Softs & Grains": {"infl": 0.7, "usd": 0.4, "growth": 0.2},
    "Major Cryptos (BTC/ETH)": {"liq": 0.8, "real": 0.6, "usd": 0.4, "policy": 0.4,
                                "growth": 0.3},
}
WEIGHTS = {"macro": 0.6, "trend": 0.4}
THRESHOLD = 0.5


def segment_macro(sig: dict, betas: dict) -> tuple[float, dict]:
    """Σβ·signal / Σβ scaled to −2..+2, plus each channel's contribution."""
    contrib = {k: b * sig[k] for k, b in betas.items() if pd.notna(sig.get(k))}
    if not contrib:
        return np.nan, {}
    tot = sum(betas[k] for k in contrib)
    return float(np.clip(2 * sum(contrib.values()) / tot, -2, 2)), contrib


# ==========================================================================
# Engine · driver sentences
# ==========================================================================
def _ord(n: float) -> str:
    n = int(round(n))
    suf = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suf}"


def fact(k: str, r: dict) -> str:
    """One live-data clause per channel."""
    if k == "infl":
        stag = f"; stagflation in {', '.join(r['stag'])}" if r["stag"] else ""
        return (f"GDP-weighted CPI {r['gap']:+.1f} pp vs target, {r['infl_share']:.0%} of GDP "
                f"with rising inflation{stag}")
    if k == "growth":
        top = max(r["strengths"], key=r["strengths"].get)
        return (f"global growth momentum {r['g_mom']:+.2f}, strength {r['strength']:.0f}/100 "
                f"(lead: {top} {r['strengths'][top]:.0f})")
    if k == "pmi":
        p = r["pmi"]
        txt = " / ".join(f"{'US' if e == 'United States' else e} {v:.1f}"
                         for e, v in p.items() if pd.notna(v))
        return f"manufacturing PMI {txt or 'n/a'}"
    if k == "china":
        c = r["china"]
        return f"China in {c['regime']} ({c['strength']:.0f}/100, PBoC {c['cb_stance']})"
    if k == "real":
        return (f"US 10Y real yield {r['real']:.2f}% ({r['real_d']:+.0f} bp 3M, "
                f"{_ord(r['real_pct'])} pctile 3Y)")
    if k == "usd":
        return f"DXY {r['dxy']:.1f} ({r['dxy_d']:+.1f}% 3M)"
    if k == "liq":
        bits = []
        if pd.notna(r["nl_d"]):
            bits.append(f"Fed net liquidity {r['nl_d']:+.1f}% 3M")
        if pd.notna(r["g3_d"]):
            bits.append(f"G3 CB balance sheets {r['g3_d']:+.1f}% 3M")
        if pd.notna(r["m2_y"]):
            bits.append(f"US M2 {r['m2_y']:+.1f}% YoY")
        return ", ".join(bits) or "liquidity n/a"
    if k == "policy":
        e = ", ".join(r["easing"]) or "none"
        t = ", ".join(r["tight"]) or "none"
        return f"CBs easing: {e}; tightening / restrictive: {t}"
    return k


def driver_sentence(contrib: dict, r: dict, tr: dict, stance: int) -> str:
    top = sorted(contrib, key=lambda k: abs(contrib[k]), reverse=True)[:2]
    parts = [f"{fact(k, r)} ({'tailwind' if contrib[k] > 0 else 'headwind' if contrib[k] < 0 else 'neutral'})"
             for k in top]
    t = tr.get("regime", "n/a")
    if t == "n/a":
        tail = ""
    elif t == "Range":
        tail = (" Price is range-bound: no trend confirmation yet." if stance
                else " Price is range-bound.")
    elif stance == 0:
        tail = f" {t} price trend, but the composite stays inside the neutral band."
    else:
        agree = (t == "Bullish") == (stance > 0)
        tail = f" {t} price trend {'confirms' if agree else 'contradicts'} the macro signal."
    return "; ".join(parts) + "." + tail


# ==========================================================================
# Engine · allocation table
# ==========================================================================
def allocation(inp: dict, leads: dict[str, pd.Series]) -> pd.DataFrame:
    """leads: segment -> price series (basket) used for the trend regime."""
    sig, r = inp["signals"], inp["readings"]
    rows = []
    for seg, betas in SEGMENTS.items():
        macro, contrib = segment_macro(sig, betas)
        tr = trend(leads.get(seg, EMPTY))
        tscore = tr["score"] / 1.5 if pd.notna(tr["score"]) else np.nan   # −2..+2
        parts = {"macro": macro, "trend": tscore}
        ok = {k: v for k, v in parts.items() if pd.notna(v)}
        comp = (sum(WEIGHTS[k] * v for k, v in ok.items()) / sum(WEIGHTS[k] for k in ok)
                if ok else np.nan)
        stance = 0 if pd.isna(comp) else 1 if comp >= THRESHOLD else -1 if comp <= -THRESHOLD else 0
        rows.append({"segment": seg, "trend": tr["regime"], "trend_score": tr["score"],
                     "macro": macro, "composite": comp, "stance": stance,
                     "label": {1: "OVERWEIGHT", 0: "NEUTRAL", -1: "UNDERWEIGHT"}[stance],
                     "contrib": contrib,
                     "driver": driver_sentence(contrib, r, tr, stance) if contrib else "n/a"})
    return pd.DataFrame(rows)


def crypto_regime(btc_trend: dict, liq_d: float, real_d: float) -> str:
    """Headline regime of the digital-asset complex (overview card): BTC trend + 3M change
    of Fed net liquidity (%) and of the US 10Y real yield (bp)."""
    t = btc_trend.get("regime", "n/a")
    if t == "Bullish":
        return ("Risk-on · liquidity driven" if pd.notna(liq_d) and liq_d > 0
                else "Risk-on · momentum driven")
    if t == "Bearish":
        return ("Risk-off · real-rate squeeze" if pd.notna(real_d) and real_d > 0
                else "Risk-off · deleveraging")
    return "Range-bound · awaiting liquidity"
