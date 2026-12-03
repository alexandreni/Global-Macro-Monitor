"""Global macro store – the computed outputs of the Global Economy tab, shared with the
Equity › Sectors and Fixed Income & FX › Overview engines (the Streamlit equivalent of a
`useGlobalMacroStore` hook).

    snapshot() -> {
        "M":         indicator matrix (macro_store.build_matrix),
        "assess":    {economy: regime assessment (macro_store.assess)},
        "economies": {economy: flat dict of headline outputs – strength, regime, inflation
                      gap, 2s10s, PMI, policy rate, real rate, priced path, CB stance},
        "matrix":    cross-asset allocation (asset class × region + global consensus),
        "asof":      computation time,
    }

Everything is derived from the cached Global Economy loaders, so the “Refresh data”
button (st.cache_data.clear) refreshes this store and every consumer at once.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from core import macro_store as ms

ECON = ms.ECON
SHORT = {"Eurozone": "Eurozone", "France": "France", "United States": "US", "China": "China",
         "Japan": "Japan"}
CB_NAME = {"Eurozone": "ECB", "France": "ECB", "United States": "Fed", "China": "PBoC",
           "Japan": "BoJ"}
INFL_TARGET = {"China": 3.0}               # official targets; 2% elsewhere
ASSETS = ["Equities", "Govt bonds", "Credit", "Commodities / gold", "Cash"]
ASSET_LABEL = {"Equities": "Equities", "Govt bonds": "Govt bonds / duration",
               "Credit": "Credit IG / HY", "Commodities / gold": "Commodities & gold",
               "Cash": "Cash / money market"}
CONSENSUS_BAND = 0.33                      # |GDP-weighted view| above which consensus is OW/UW
VIEW = {1: "OVERWEIGHT", 0: "NEUTRAL", -1: "UNDERWEIGHT"}


def _val(o: dict) -> float:
    return o.get("value", np.nan) if o else np.nan


def cb_stance(m: dict, a: dict) -> str:
    """'easing' / 'hawkish' / 'restrictive hold' / 'on hold' / 'accommodative' from the
    6-month policy-rate change, the path priced by the 2Y yield and the real policy rate."""
    d6 = ms._chg(m["policy"], 6)
    priced, real = a.get("priced", np.nan), a.get("real", np.nan)
    if (pd.notna(d6) and d6 <= -0.1) or (pd.notna(priced) and priced <= -25):
        return "easing"
    if (pd.notna(d6) and d6 >= 0.1) or (pd.notna(priced) and priced >= 25):
        return "hawkish"
    if pd.notna(real) and real > 1:
        return "restrictive hold"
    if pd.notna(real) and real < -0.5:
        return "accommodative"
    return "on hold"


def economy_outputs(M: dict, e: str, a: dict) -> dict:
    m = M[e]
    cpi, core = _val(m["cpi"]), _val(m["core"])
    tgt = INFL_TARGET.get(e, 2.0)
    y2, y10 = _val(m["y2Y"]), _val(m["y10Y"])
    return {
        "economy": e, "strength": a["strength"], "regime": a["regime"], "kind": a["kind"],
        "g_score": a["g_score"], "i_score": a["i_score"], "views": a["views"],
        "notes": a["notes"], "gdp_yoy": _val(m["gdp_yoy"]), "cpi": cpi, "core": core,
        "target": tgt, "infl_gap": cpi - tgt if pd.notna(cpi) else np.nan,
        "core_gap": core - tgt if pd.notna(core) else np.nan,
        "curve_2s10s": (y10 - y2) * 100 if pd.notna(y2) and pd.notna(y10) else np.nan,
        "y2": y2, "y10": y10, "pmi_m": _val(m["pmi_m"]), "pmi_s": _val(m["pmi_s"]),
        "une": _val(m["une"]), "policy": _val(m["policy"]), "real": a["real"],
        "priced": a["priced"], "cb": CB_NAME[e], "cb_stance": cb_stance(m, a),
        "gdp_usd": _val(m["gdp_usd"]),
    }


def _join(xs: list[str]) -> str:
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " & " + xs[-1] if xs else ""


def region_catalyst(o: dict) -> str:
    """'Reflation → OW Equities & Commodities / UW Govt bonds'."""
    short = {"Equities": "Equities", "Govt bonds": "Govt bonds", "Credit": "Credit",
             "Commodities / gold": "Commodities/Gold", "Cash": "Cash"}
    ow = [short[k] for k in ASSETS if o["views"].get(k) == 1]
    uw = [short[k] for k in ASSETS if o["views"].get(k) == -1]
    parts = [p for p in (f"OW {_join(ow)}" if ow else "", f"UW {_join(uw)}" if uw else "") if p]
    return f"{o['regime']} → {' / '.join(parts) or 'neutral across assets'}"


def allocation_matrix(eco: dict[str, dict]) -> pd.DataFrame:
    """Asset class × region views (−1/0/+1) + GDP-weighted global consensus + catalyst."""
    w = pd.Series({e: eco[e]["gdp_usd"] for e in ECON}, dtype=float)
    # France is part of the euro area: weight it out of the Eurozone aggregate
    if pd.notna(w.get("France")) and pd.notna(w.get("Eurozone")):
        w["Eurozone"] = max(w["Eurozone"] - w["France"], 0)
    w = w.fillna(w.mean() if w.notna().any() else 1.0)
    rows = []
    for k in ASSETS:
        v = pd.Series({e: eco[e]["views"].get(k, 0) for e in ECON}, dtype=float)
        score = float((v * w).sum() / w.sum())
        cons = 1 if score >= CONSENSUS_BAND else -1 if score <= -CONSENSUS_BAND else 0
        ow = [e for e in ECON if v[e] > 0]
        uw = [e for e in ECON if v[e] < 0]

        def grp(es):
            by = {}
            for e in es:
                by.setdefault(eco[e]["regime"], []).append(SHORT[e])
            return "; ".join(f"{r} in {_join(x)}" for r, x in by.items())
        if ow and uw:
            cat = f"{grp(ow)} → OW vs {grp(uw)} → UW"
        elif ow:
            cat = f"{grp(ow)} → OW" + ("" if len(ow) == len(ECON) else "; neutral elsewhere")
        elif uw:
            cat = f"{grp(uw)} → UW" + ("" if len(uw) == len(ECON) else "; neutral elsewhere")
        else:
            cat = "No region with a directional view."
        rows.append({"asset": k, "label": ASSET_LABEL[k], **{e: int(v[e]) for e in ECON},
                     "score": score, "consensus": cons, "catalyst": cat})
    df = pd.DataFrame(rows).set_index("asset")
    df.attrs["weights"] = (w / w.sum()).to_dict()
    return df


def divergence(eco: dict[str, dict]) -> dict:
    """Facts for the executive summary: growth and policy divergence across economies."""
    ranked = sorted(ECON, key=lambda e: eco[e]["strength"], reverse=True)
    expanding = [e for e in ranked if eco[e]["regime"] in ("Goldilocks", "Reflation")
                 or eco[e]["strength"] >= 60]
    slowing = [e for e in ranked if e not in expanding]
    gap = eco[ranked[0]]["strength"] - eco[ranked[-1]]["strength"]
    easing = [e for e in ECON if eco[e]["cb_stance"] in ("easing", "accommodative")]
    tight = [e for e in ECON if eco[e]["cb_stance"] in ("hawkish", "restrictive hold")]
    hot = [e for e in ECON if pd.notna(eco[e]["infl_gap"]) and eco[e]["infl_gap"] > 0.5]
    cold = [e for e in ECON if pd.notna(eco[e]["infl_gap"]) and eco[e]["infl_gap"] < -0.5]
    return {"ranked": ranked, "expanding": expanding, "slowing": slowing, "gap": gap,
            "easing": easing, "tight": tight, "hot": hot, "cold": cold}


def snapshot() -> dict:
    """Single entry point for every consumer of the Global Economy outputs."""
    _, M = ms.macro_snapshot()
    A = {e: ms.assess(M, e) for e in ECON}
    eco = {e: economy_outputs(M, e, A[e]) for e in ECON}
    return {"M": M, "assess": A, "economies": eco, "matrix": allocation_matrix(eco),
            "divergence": divergence(eco), "asof": pd.Timestamp.now()}
