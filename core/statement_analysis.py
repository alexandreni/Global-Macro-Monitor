"""Statement-by-statement ratio analysis vs industry peers (Equity › Screener).

Pure functions (no network, no Streamlit). Input: Yahoo annual statements as returned by
core.data.yf_financials (rows = line items, columns = fiscal year ends, ascending).

1. statement_ratios(fin)              → latest value + annual history of every ratio
2. industry_stats(company, peers)     → industry average (trimmed mean), median, rank
3. fragility(kind, table, hist, ...)  → fragility score + generated diagnostic
                                         (fragility points / resilience factors)

All ratios use the last fiscal year for both the company and its peers so that the
comparison is like-for-like. Ratios are dimensionless, so peers reporting in other
currencies are comparable. Rules-based illustration, not investment advice.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from core.fundamentals import _avg, _cagr, _series_div, row

NAN = np.nan

# (key, label, statement, unit, higher_is_better, good, poor)
# higher_is_better None = context-dependent: shown and compared, but not scored.
DEFS = [
    # ---- income statement: margins, growth, cost structure, earnings sensitivity
    ("gross_m", "Gross margin", "income", "%", True, 45, 20),
    ("ebitda_m", "EBITDA margin", "income", "%", True, 25, 10),
    ("ebit_m", "Operating (EBIT) margin", "income", "%", True, 18, 6),
    ("net_m", "Net margin", "income", "%", True, 12, 3),
    ("rev_g", "Revenue growth (YoY)", "income", "%", True, 8, 0),
    ("rev_cagr", "Revenue CAGR (3Y)", "income", "%", True, 8, 0),
    ("ebit_g", "EBIT growth (YoY)", "income", "%", True, 8, 0),
    ("rnd_s", "R&D / sales", "income", "%", None, None, None),
    ("sga_s", "SG&A / sales", "income", "%", None, None, None),
    ("int_burden", "Interest / EBIT", "income", "%", False, 10, 30),
    ("tax_rate", "Effective tax rate", "income", "%", None, None, None),
    ("margin_vol", "EBIT margin volatility (σ, pts)", "income", "pt", False, 2, 6),
    ("shock", "EBIT hit if sales −10% (fixed opex)", "income", "%", False, 25, 60),
    # ---- balance sheet: liquidity, leverage, refinancing, asset quality, returns
    ("current", "Current ratio", "balance", "x", True, 1.5, 1.0),
    ("quick", "Quick ratio", "balance", "x", True, 1.0, 0.6),
    ("cash_ratio", "Cash ratio (cash / current liab.)", "balance", "x", True, 0.5, 0.2),
    ("de", "Debt / equity", "balance", "x", False, 0.5, 1.5),
    ("nd_ebitda", "Net debt / EBITDA", "balance", "x", False, 1.0, 3.0),
    ("debt_assets", "Debt / total assets", "balance", "%", False, 20, 45),
    ("equity_ratio", "Equity / total assets", "balance", "%", True, 40, 20),
    ("int_cov", "Interest coverage (EBIT / interest)", "balance", "x", True, 8, 3),
    ("st_debt", "Short-term debt / total debt", "balance", "%", False, 20, 50),
    ("cash_std", "Cash / short-term debt", "balance", "x", True, 1.5, 0.75),
    ("gw_eq", "Goodwill & intangibles / equity", "balance", "%", False, 50, 150),
    ("roe", "Return on equity (ROE)", "balance", "%", True, 15, 7),
    ("roic", "Return on invested capital (ROIC)", "balance", "%", True, 12, 6),
    ("asset_turn", "Asset turnover", "balance", "x", True, 0.9, 0.4),
    ("dso", "Days sales outstanding", "balance", "d", False, 45, 90),
    ("dio", "Days inventory outstanding", "balance", "d", False, 60, 120),
    ("dpo", "Days payables outstanding", "balance", "d", None, None, None),
    ("ccc", "Cash conversion cycle", "balance", "d", False, 30, 90),
    # ---- cash-flow statement: cash generation, earnings quality, reinvestment, funding
    ("ocf_m", "Operating cash flow / sales", "cashflow", "%", True, 15, 5),
    ("fcf_m", "FCF margin", "cashflow", "%", True, 12, 3),
    ("cash_conv", "Cash conversion (OCF / net income)", "cashflow", "x", True, 1.0, 0.7),
    ("accruals", "Accruals ((NI − OCF) / assets)", "cashflow", "%", False, 0, 5),
    ("capex_s", "Capex / sales", "cashflow", "%", None, None, None),
    ("capex_da", "Capex / D&A", "cashflow", "x", None, None, None),
    ("sbc_s", "Stock-based comp. / sales", "cashflow", "%", False, 2, 6),
    ("fcf_debt", "FCF / total debt", "cashflow", "%", True, 25, 10),
    ("payout_fcf", "Shareholder payout / FCF", "cashflow", "%", False, 70, 110),
    ("neg_fcf", "Years with negative FCF", "cashflow", "n", False, 0, 2),
]
META = {d[0]: d for d in DEFS}
KINDS = {"income": "Income statement", "balance": "Balance sheet", "cashflow": "Cash flow statement"}
# Ratios that are meaningless for banks / insurers (deposits, float, no COGS / current assets)
FINANCIAL_SKIP = {"gross_m", "ebitda_m", "ebit_m", "ebit_g", "int_burden", "margin_vol", "shock",
                  "current", "quick", "cash_ratio", "de", "nd_ebitda", "debt_assets", "int_cov",
                  "st_debt", "cash_std", "roic", "asset_turn", "dso", "dio", "dpo", "ccc",
                  "ocf_m", "fcf_m", "cash_conv", "accruals", "capex_s", "capex_da", "fcf_debt",
                  "payout_fcf", "neg_fcf", "rnd_s", "sga_s", "sbc_s"}


# --------------------------------------------------------------------------
# Ratios
# --------------------------------------------------------------------------
def _hist(fin: dict) -> pd.DataFrame:
    """Annual history of every ratio (rows = keys, columns = fiscal years)."""
    inc, bs, cf = fin.get("income"), fin.get("balance"), fin.get("cashflow")
    if inc is None or inc.empty:
        return pd.DataFrame()
    cols = inc.columns
    g = lambda df, n: row(df, n).reindex(cols)  # noqa: E731
    rev = g(inc, ["Total Revenue", "Operating Revenue"])
    gp = g(inc, ["Gross Profit"])
    ebit = g(inc, ["Operating Income", "EBIT"])
    ebitda = g(inc, ["EBITDA", "Normalized EBITDA"])
    ni = g(inc, ["Net Income Common Stockholders", "Net Income"])
    rnd = g(inc, ["Research And Development"])
    sga = g(inc, ["Selling General And Administration"])
    interest = g(inc, ["Interest Expense", "Interest Expense Non Operating"]).abs()
    tax, pretax = g(inc, ["Tax Provision"]), g(inc, ["Pretax Income"])
    cogs = g(inc, ["Cost Of Revenue", "Reconciled Cost Of Revenue"]).abs()
    assets = g(bs, ["Total Assets"])
    equity = g(bs, ["Stockholders Equity", "Common Stock Equity"])
    debt = g(bs, ["Total Debt"])
    st_debt = g(bs, ["Current Debt And Capital Lease Obligation", "Current Debt"])
    cash = g(bs, ["Cash Cash Equivalents And Short Term Investments", "Cash And Cash Equivalents"])
    ca, cl = g(bs, ["Current Assets"]), g(bs, ["Current Liabilities"])
    inv, rec = g(bs, ["Inventory"]), g(bs, ["Receivables", "Accounts Receivable"])
    pay = g(bs, ["Accounts Payable", "Payables"])
    gw = g(bs, ["Goodwill And Other Intangible Assets", "Goodwill"])
    ocf = g(cf, ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities"])
    capex = g(cf, ["Capital Expenditure", "Purchase Of PPE"])
    fcf = g(cf, ["Free Cash Flow"]).fillna(ocf + capex)
    da = g(cf, ["Depreciation And Amortization", "Depreciation Amortization Depletion",
                "Reconciled Depreciation"])
    sbc = g(cf, ["Stock Based Compensation"])
    divs = g(cf, ["Cash Dividends Paid", "Common Stock Dividend Paid"]).abs().fillna(0)
    buyb = g(cf, ["Repurchase Of Capital Stock", "Common Stock Payments"]).abs().fillna(0)
    tax_rate = _series_div(tax, pretax.where(pretax > 0), 100)
    invested = equity + debt.fillna(0) - cash.fillna(0)
    dso = _series_div(rec, rev, 365)
    dio = _series_div(inv, cogs, 365)
    dpo = _series_div(pay, cogs, 365)
    # fixed-opex shock: a 10% sales drop removes 10% of gross profit, opex unchanged
    # EBIT-based sensitivities are meaningless near break-even (division by ~0)
    ebit_pos = ebit.where(ebit > 0.01 * rev.abs())
    shock = _series_div(gp * 0.10, ebit_pos, 100)
    return pd.DataFrame({
        "gross_m": _series_div(gp, rev, 100), "ebitda_m": _series_div(ebitda, rev, 100),
        "ebit_m": _series_div(ebit, rev, 100), "net_m": _series_div(ni, rev, 100),
        "rev_g": rev.pct_change(fill_method=None) * 100,
        "ebit_g": ebit.pct_change(fill_method=None).where(ebit.shift(1) > 0) * 100,
        "rnd_s": _series_div(rnd, rev, 100), "sga_s": _series_div(sga, rev, 100),
        "int_burden": _series_div(interest, ebit_pos, 100),
        "tax_rate": tax_rate.where(tax_rate.between(-50, 100)),
        "shock": shock,
        "current": _series_div(ca, cl), "quick": _series_div(ca - inv.fillna(0), cl),
        "cash_ratio": _series_div(cash, cl),
        "de": _series_div(debt, equity.where(equity > 0)),
        "nd_ebitda": _series_div(debt - cash, ebitda.where(ebitda > 0)),
        "debt_assets": _series_div(debt, assets, 100),
        "equity_ratio": _series_div(equity, assets, 100),
        "int_cov": _series_div(ebit, interest.where(interest > 0)),
        "st_debt": _series_div(st_debt, debt.where(debt > 0), 100),
        "cash_std": _series_div(cash, st_debt.where(st_debt > 0)),
        "gw_eq": _series_div(gw, equity.where(equity > 0), 100),
        "roe": _series_div(ni, _avg(equity).where(_avg(equity) > 0), 100),
        "roic": _series_div(ebit * (1 - (tax_rate / 100).clip(0, 0.4).fillna(0.21)),
                            _avg(invested).where(_avg(invested) > 0), 100),
        "asset_turn": _series_div(rev, _avg(assets)),
        "dso": dso, "dio": dio, "dpo": dpo, "ccc": dso + dio.fillna(0) - dpo.fillna(0),
        "ocf_m": _series_div(ocf, rev, 100), "fcf_m": _series_div(fcf, rev, 100),
        "cash_conv": _series_div(ocf, ni.where(ni > 0.01 * rev.abs())),
        "accruals": _series_div(ni - ocf, _avg(assets), 100),
        "capex_s": _series_div(capex.abs(), rev, 100),
        "capex_da": _series_div(capex.abs(), da.where(da > 0)),
        "sbc_s": _series_div(sbc, rev, 100),
        "fcf_debt": _series_div(fcf, debt.where(debt > 0), 100),
        "payout_fcf": _series_div(divs + buyb, fcf.where(fcf > 0), 100),
    }).T


def statement_ratios(fin: dict) -> tuple[pd.Series, pd.DataFrame]:
    """(latest value per ratio key, annual history). Latest = last fiscal year with a
    reported revenue: never an older year, so a ratio that is undefined today (e.g. cash
    conversion on a net loss) stays n/a instead of showing a stale figure."""
    h = _hist(fin)
    if h.empty:
        return pd.Series(NAN, index=list(META), dtype=float), h
    rev = row(fin.get("income"), ["Total Revenue", "Operating Revenue"]).reindex(h.columns)
    yrs = rev.dropna().index
    h = h.loc[:, h.columns <= yrs[-1]] if len(yrs) else h
    last = h.iloc[:, -1]
    latest = {k: float(last.get(k, NAN)) for k in META}
    em = h.loc["ebit_m"].dropna()
    latest["margin_vol"] = float(em.std()) if len(em) >= 3 else NAN
    inc = fin.get("income")
    latest["rev_cagr"] = _cagr(row(inc, ["Total Revenue", "Operating Revenue"]), 3)
    fcf = h.loc["fcf_m"].dropna()
    latest["neg_fcf"] = float((fcf < 0).sum()) if len(fcf) >= 2 else NAN
    # the CCC needs receivables; without them the figure is not a cycle
    if not np.isfinite(latest["dso"]):
        latest["ccc"] = NAN
    return pd.Series(latest, dtype=float), h


# --------------------------------------------------------------------------
# Industry comparison
# --------------------------------------------------------------------------
def _robust_mean(x: np.ndarray) -> float:
    """Mean of the peers inside Tukey's fences (Q1 − 1.5·IQR, Q3 + 1.5·IQR): a peer with a
    near-zero denominator (e.g. OCF / tiny net income) would otherwise drive the average."""
    x = x[np.isfinite(x)]
    if len(x) >= 5:
        q1, q3 = np.percentile(x, [25, 75])
        iqr = q3 - q1
        x = x[(x >= q1 - 1.5 * iqr) & (x <= q3 + 1.5 * iqr)]
    return float(x.mean()) if len(x) else NAN


def rate(v: float, hib, good, poor) -> int:
    """+1 good / 0 neutral / −1 poor vs generic thresholds (NaN-safe)."""
    if hib is None or not np.isfinite(v):
        return 0
    if hib:
        return 1 if v >= good else -1 if v <= poor else 0
    return 1 if v <= good else -1 if v >= poor else 0


def industry_stats(company: pd.Series, peers: dict[str, pd.Series],
                   financial: bool = False) -> pd.DataFrame:
    """One row per ratio: company, industry avg (trimmed mean), median, n peers,
    percentile (share of peers the company beats, direction-aware), ratings."""
    peer_df = pd.DataFrame(peers).reindex(company.index) if peers else pd.DataFrame(
        index=company.index)
    out = []
    for key, label, kind, unit, hib, good, poor in DEFS:
        if financial and key in FINANCIAL_SKIP:
            continue
        v = float(company.get(key, NAN))
        pv = peer_df.loc[key].to_numpy(dtype=float) if key in peer_df.index else np.array([])
        pv = pv[np.isfinite(pv)]
        avg = _robust_mean(pv) if len(pv) >= 3 else NAN
        med = float(np.median(pv)) if len(pv) >= 3 else NAN
        pct = NAN
        if len(pv) >= 3 and np.isfinite(v):
            below = (pv < v).mean() + 0.5 * (pv == v).mean()
            pct = 100 * (below if hib in (True, None) else 1 - below)
        rel = 0
        if hib is not None and np.isfinite(pct):
            rel = 1 if pct >= 75 else -1 if pct <= 25 else 0
        out.append({"key": key, "label": label, "kind": kind, "unit": unit, "hib": hib,
                    "value": v, "avg": avg, "median": med, "n": len(pv), "pct": pct,
                    "abs": 0 if financial and key == "equity_ratio" else rate(v, hib, good, poor),
                    "rel": rel, "peer_values": pv})
    return pd.DataFrame(out).set_index("key")


# --------------------------------------------------------------------------
# Fragility diagnostic
# --------------------------------------------------------------------------
def fmt(v: float, unit: str, nd: int = 1) -> str:
    if v is None or not np.isfinite(v):
        return "n/a"
    return {"%": f"{v:.{nd}f}%", "pt": f"{v:.{nd}f} pts", "d": f"{v:.0f} d",
            "n": f"{v:.0f}"}.get(unit, f"{v:.{2 if abs(v) < 10 else nd}f}x")


def _vs(t: pd.DataFrame, k: str) -> str:
    """' vs industry 14.2% (bottom quartile)' – empty if no peer data."""
    if k not in t.index or not np.isfinite(t.loc[k, "avg"]):
        return ""
    x = t.loc[k]
    pos = ""
    if np.isfinite(x["pct"]) and x["hib"] is not None:
        pos = (" – bottom quartile" if x["pct"] <= 25 else " – top quartile" if x["pct"] >= 75
               else " – in line" if 40 <= x["pct"] <= 60 else "")
    return f" (industry {fmt(x['avg'], x['unit'])}{pos})"


def _slope(h: pd.DataFrame, k: str, n: int = 3) -> float:
    """Change of a ratio over the last n fiscal years (last − first), NaN if too short."""
    if k not in h.index:
        return NAN
    s = h.loc[k].dropna().iloc[-n:]
    return float(s.iloc[-1] - s.iloc[0]) if len(s) >= 2 else NAN


def fragility(kind: str, t: pd.DataFrame, h: pd.DataFrame, financial: bool = False) -> dict:
    """Fragility score (0 = robust, 100 = fragile) + diagnostic for one statement.
    Returns {'score', 'label', 'notes': [(severity, title, text)], 'n_rated'}.
    severity: 'high' | 'medium' | 'ok' (resilience factor) | 'info'."""
    sub = t[(t["kind"] == kind) & t["hib"].notna() & t["value"].notna()]
    pts = ((sub["abs"] == -1).astype(int) + (sub["rel"] == -1).astype(int)
           - 0.5 * ((sub["abs"] == 1) & (sub["rel"] == 1)).astype(int))
    rated = len(sub)
    score = float(np.clip(100 * pts.sum() / (2 * rated), 0, 100)) if rated >= 3 else NAN
    label = ("n/a" if not np.isfinite(score) else "Low" if score < 20 else
             "Moderate" if score < 40 else "Elevated" if score < 60 else "High")
    v = lambda k: float(t.loc[k, "value"]) if k in t.index else NAN  # noqa: E731
    rel = lambda k: int(t.loc[k, "rel"]) if k in t.index else 0  # noqa: E731
    notes: list[tuple[str, str, str]] = []
    add = lambda sev, title, txt: notes.append((sev, title, txt))  # noqa: E731

    if kind == "income":
        gm, om, nm = v("gross_m"), v("ebit_m"), v("net_m")
        g, cagr, eg = v("rev_g"), v("rev_cagr"), v("ebit_g")
        if np.isfinite(om):
            if om < 0.5:
                add("high", "No operating profit",
                    f"EBIT margin {fmt(om, '%')}{_vs(t, 'ebit_m')}: the business does not cover "
                    "its operating costs; it depends on cash reserves or external funding.")
            elif om < 6 or rel("ebit_m") == -1:
                add("high" if om < 6 and rel("ebit_m") == -1 else "medium", "Thin margin buffer",
                    f"EBIT margin {fmt(om, '%')}{_vs(t, 'ebit_m')}: little room to absorb cost "
                    "inflation, price pressure or a volume shock before profits disappear.")
            elif om >= 18 and rel("ebit_m") >= 0:
                add("ok", "Comfortable margins",
                    f"EBIT margin {fmt(om, '%')}{_vs(t, 'ebit_m')} gives a cushion against "
                    "cost or pricing shocks.")
        if np.isfinite(gm) and rel("gross_m") == -1 and not financial:
            add("medium", "Weak pricing power",
                f"Gross margin {fmt(gm, '%')}{_vs(t, 'gross_m')}: below-peer product economics "
                "suggest less ability to pass on input-cost increases.")
        d_om = _slope(h, "ebit_m")
        if np.isfinite(d_om) and d_om <= -2:
            add("medium", "Margin erosion",
                f"EBIT margin down {abs(d_om):.1f} pts over the last fiscal years: check "
                "whether this is cyclical (volume) or structural (competition, mix, costs).")
        sh = v("shock")
        if np.isfinite(sh):
            sev = "high" if sh >= 60 else "medium" if sh >= 35 else "ok"
            add(sev, "Operating leverage",
                f"With operating costs held fixed, a 10% fall in sales would cut EBIT by "
                f"~{sh:.0f}%{_vs(t, 'shock')}. "
                + ("Earnings are highly geared to the top line." if sh >= 60 else
                   "Earnings are moderately sensitive to volumes." if sh >= 35 else
                   "Earnings would weather a volume shock reasonably well."))
        mv = v("margin_vol")
        if np.isfinite(mv) and (mv >= 6 or rel("margin_vol") == -1):
            add("medium", "Volatile profitability",
                f"EBIT margin swings by {fmt(mv, 'pt')} (std. dev.){_vs(t, 'margin_vol')}: "
                "earnings are hard to forecast and more exposed to the cycle.")
        if np.isfinite(g):
            if g < 0:
                add("high" if np.isfinite(cagr) and cagr < 0 else "medium", "Shrinking revenue",
                    f"Revenue {fmt(g, '%')} YoY{_vs(t, 'rev_g')}"
                    + (f", {fmt(cagr, '%')} a year over 3 years" if np.isfinite(cagr) else "")
                    + ": a falling top line puts pressure on fixed-cost absorption.")
            elif rel("rev_g") == 1 and g >= 8:
                add("ok", "Growth ahead of peers",
                    f"Revenue {fmt(g, '%', 1)} YoY{_vs(t, 'rev_g')}: taking market share or "
                    "exposed to faster-growing niches.")
        if np.isfinite(eg) and np.isfinite(g) and eg < g - 10 and g >= 0:
            add("medium", "Profits lagging sales",
                f"EBIT growth {fmt(eg, '%')} vs revenue {fmt(g, '%')}: growth is being bought "
                "with lower margins.")
        ib = v("int_burden")
        if np.isfinite(ib) and ib >= 20:
            add("high" if ib >= 35 else "medium", "Interest eats operating profit",
                f"Interest absorbs {fmt(ib, '%')} of EBIT{_vs(t, 'int_burden')}: a rise in "
                "rates or a dip in EBIT would hit net income disproportionately.")
        tr = v("tax_rate")
        if np.isfinite(tr) and (tr < 10 or tr > 35):
            add("medium", "Unusual tax rate",
                f"Effective tax rate {fmt(tr, '%')}{_vs(t, 'tax_rate')}: net income may be "
                + ("flattered by one-offs, losses carried forward or tax incentives that may "
                   "not last." if tr < 10 else "depressed by one-offs or a high-tax footprint."))
        rd = v("rnd_s")
        if np.isfinite(rd) and k_finite(t, "rnd_s") and t.loc["rnd_s", "avg"] > 3 \
                and rd < 0.6 * t.loc["rnd_s", "avg"]:
            add("medium", "Under-investment in R&D",
                f"R&D at {fmt(rd, '%')} of sales{_vs(t, 'rnd_s')}: below-peer innovation "
                "spend may support today's margins at the expense of future competitiveness.")
        if np.isfinite(nm) and nm < 0:
            add("high", "Net loss", f"Net margin {fmt(nm, '%')}{_vs(t, 'net_m')}.")

    elif kind == "balance":
        if financial:
            er = v("equity_ratio")
            add("info", "Financial company",
                "Leverage is structural (deposits, policy reserves): liquidity and leverage "
                "ratios of industrial companies do not apply. Equity / assets "
                f"{fmt(er, '%')}{_vs(t, 'equity_ratio')}; judge solvency on regulatory capital "
                "(CET1, solvency ratio) disclosed by the company.")
            if rel("equity_ratio") == -1:
                add("medium", "Thinner capital than peers",
                    f"Equity / assets {fmt(er, '%')}{_vs(t, 'equity_ratio')}: less loss-absorbing "
                    "capital per unit of balance sheet than comparable institutions.")
        cr, qr, cash_r = v("current"), v("quick"), v("cash_ratio")
        if np.isfinite(cr):
            if cr < 1:
                add("high" if np.isfinite(qr) and qr < 0.6 else "medium", "Tight liquidity",
                    f"Current ratio {fmt(cr, 'x')}{_vs(t, 'current')}"
                    + (f", quick ratio {fmt(qr, 'x')}" if np.isfinite(qr) else "")
                    + ": short-term liabilities exceed short-term assets; the company relies "
                    "on continuous cash generation or credit lines to meet its obligations.")
            elif cr >= 1.5 and rel("current") >= 0:
                add("ok", "Comfortable liquidity",
                    f"Current ratio {fmt(cr, 'x')}{_vs(t, 'current')}.")
        if np.isfinite(cash_r) and cash_r < 0.2:
            add("medium", "Thin cash cushion",
                f"Cash covers only {fmt(cash_r, 'x')} of current liabilities{_vs(t, 'cash_ratio')}.")
        nd, de, ic = v("nd_ebitda"), v("de"), v("int_cov")
        if np.isfinite(nd):
            if nd < 0:
                add("ok", "Net cash", "Cash exceeds financial debt: no refinancing dependency.")
            elif nd >= 3 or (nd >= 2 and rel("nd_ebitda") == -1):
                add("high" if nd >= 4 else "medium", "High leverage",
                    f"Net debt / EBITDA {fmt(nd, 'x')}{_vs(t, 'nd_ebitda')}: "
                    f"a 20% EBITDA drop would take it to {nd / 0.8:.1f}x, close to typical "
                    "covenant levels (3.5–4.5x).")
        elif np.isfinite(de) and de > 1.5:
            add("medium", "High gearing", f"Debt / equity {fmt(de, 'x')}{_vs(t, 'de')}.")
        if np.isfinite(ic):
            if ic < 3:
                add("high" if ic < 1.5 else "medium", "Weak interest coverage",
                    f"EBIT covers interest only {fmt(ic, 'x')}{_vs(t, 'int_cov')}: "
                    "vulnerable to higher rates at refinancing or to a profit dip.")
            elif ic >= 10:
                add("ok", "Debt service secure",
                    f"Interest coverage {fmt(ic, 'x')}{_vs(t, 'int_cov')}.")
        sd, csd = v("st_debt"), v("cash_std")
        if np.isfinite(sd) and sd >= 35:
            add("high" if np.isfinite(csd) and csd < 0.75 else "medium", "Refinancing wall",
                f"{fmt(sd, '%', 0)} of debt is due within a year{_vs(t, 'st_debt')}"
                + (f" and cash covers {fmt(csd, 'x')} of it" if np.isfinite(csd) else "")
                + ": exposure to credit-market conditions at rollover.")
        gw = v("gw_eq")
        if np.isfinite(gw) and gw >= 100:
            add("high" if gw >= 200 else "medium", "Goodwill-heavy equity",
                f"Goodwill & intangibles = {fmt(gw, '%', 0)} of equity{_vs(t, 'gw_eq')}: an "
                "impairment (failed acquisition, lower outlook) could wipe out book value "
                "and trigger covenant or rating issues.")
        if k_finite(t, "equity_ratio") and v("equity_ratio") <= 0:
            add("high", "Negative equity",
                "Liabilities exceed assets (often from buybacks or accumulated losses): "
                "only sustainable with strong, stable cash flows.")
        roic = v("roic")
        if np.isfinite(roic) and not financial:
            if roic < 6:
                add("medium", "Returns below cost of capital",
                    f"ROIC {fmt(roic, '%')}{_vs(t, 'roic')}: the capital base does not earn "
                    "its cost; growth would destroy rather than create value.")
            elif roic >= 15 and rel("roic") >= 0:
                add("ok", "High return on capital", f"ROIC {fmt(roic, '%')}{_vs(t, 'roic')}.")
        ccc, d_ccc = v("ccc"), _slope(h, "ccc")
        if np.isfinite(ccc) and (rel("ccc") == -1 or (np.isfinite(d_ccc) and d_ccc >= 15)):
            add("medium", "Working capital drag",
                f"Cash conversion cycle {fmt(ccc, 'd')}{_vs(t, 'ccc')}"
                + (f", up {d_ccc:.0f} days recently" if np.isfinite(d_ccc) and d_ccc >= 15 else "")
                + ": cash is tied up in receivables / inventory (risk of write-downs or "
                "customer payment stress).")
        roe, de2 = v("roe"), v("de")
        if np.isfinite(roe) and np.isfinite(de2) and roe >= 15 and de2 >= 1.5:
            add("medium", "Leverage-driven ROE",
                f"ROE {fmt(roe, '%')} is boosted by debt / equity of {fmt(de2, 'x')}: "
                "returns would fall sharply if borrowing costs rise.")

    else:  # cash flow
        ocf_m, fm, cc, acc = v("ocf_m"), v("fcf_m"), v("cash_conv"), v("accruals")
        if np.isfinite(fm):
            if fm < 0:
                add("high", "Cash burn",
                    f"Free cash flow margin {fmt(fm, '%')}{_vs(t, 'fcf_m')}: the company "
                    "consumes cash and depends on its balance sheet or capital markets.")
            elif fm < 3 or rel("fcf_m") == -1:
                add("medium", "Weak free cash flow",
                    f"FCF margin {fmt(fm, '%')}{_vs(t, 'fcf_m')}: little internally generated "
                    "cash for debt reduction, dividends or a downturn.")
            elif fm >= 12:
                add("ok", "Strong cash generation", f"FCF margin {fmt(fm, '%')}{_vs(t, 'fcf_m')}.")
        nf = v("neg_fcf")
        n_years = h.loc["fcf_m"].notna().sum() if "fcf_m" in h.index else 0
        if np.isfinite(nf) and nf >= 2:
            add("high" if nf >= 3 else "medium", "Recurrent negative FCF",
                f"Free cash flow was negative in {nf:.0f} of the last {n_years} fiscal years.")
        if np.isfinite(cc):
            if cc < 0.7:
                add("high" if cc < 0.4 else "medium", "Low earnings quality",
                    f"Operating cash flow is only {fmt(cc, 'x')} net income{_vs(t, 'cash_conv')}: "
                    "reported profits are not turning into cash (working-capital build-up, "
                    "aggressive revenue recognition or non-cash gains).")
            elif cc >= 1.1:
                add("ok", "Cash-backed earnings",
                    f"OCF / net income {fmt(cc, 'x')}{_vs(t, 'cash_conv')}.")
        if np.isfinite(acc) and acc >= 5:
            add("medium", "High accruals",
                f"Accruals = {fmt(acc, '%')} of assets{_vs(t, 'accruals')}: historically "
                "associated with weaker future earnings (Sloan effect).")
        cda = v("capex_da")
        if np.isfinite(cda):
            if cda < 0.8:
                add("medium", "Under-investment",
                    f"Capex is {fmt(cda, 'x')} depreciation{_vs(t, 'capex_da')}: the asset base "
                    "is shrinking; today's FCF may be flattered at the expense of future capacity.")
            elif cda > 2.5:
                add("medium", "Heavy investment phase",
                    f"Capex is {fmt(cda, 'x')} depreciation{_vs(t, 'capex_da')}: FCF is "
                    "depressed now; the payoff depends on the returns of these projects.")
        po = v("payout_fcf")
        if np.isfinite(po) and po >= 100:
            add("high" if po >= 150 else "medium", "Payout exceeds free cash flow",
                f"Dividends + buybacks = {fmt(po, '%', 0)} of FCF{_vs(t, 'payout_fcf')}: "
                "shareholder returns are partly funded by debt or cash reserves – not "
                "sustainable if FCF does not rise.")
        fd = v("fcf_debt")
        if np.isfinite(fd):
            if 0 <= fd < 10:
                add("medium", "Slow debt payback",
                    f"FCF covers {fmt(fd, '%')} of debt a year{_vs(t, 'fcf_debt')}, i.e. "
                    f"~{100 / fd:.0f} years to repay it from free cash flow." if fd > 0 else
                    "Free cash flow barely covers any debt repayment.")
            elif fd >= 40:
                add("ok", "Debt repayable from FCF",
                    f"FCF = {fmt(fd, '%', 0)} of total debt{_vs(t, 'fcf_debt')}.")
        sbc = v("sbc_s")
        if np.isfinite(sbc) and sbc >= 4:
            add("medium", "Stock-based comp. flatters FCF",
                f"SBC = {fmt(sbc, '%')} of sales{_vs(t, 'sbc_s')}: a real cost (dilution) not "
                "deducted from free cash flow.")
        if np.isfinite(ocf_m) and np.isfinite(_slope(h, "ocf_m")) and _slope(h, "ocf_m") <= -4:
            add("medium", "Declining cash generation",
                f"OCF / sales down {abs(_slope(h, 'ocf_m')):.1f} pts over recent years.")

    order = {"high": 0, "medium": 1, "ok": 2, "info": 3}
    notes.sort(key=lambda n: order[n[0]])
    return {"score": score, "label": label, "notes": notes, "n_rated": rated}


def k_finite(t: pd.DataFrame, k: str, col: str = "avg") -> bool:
    return k in t.index and np.isfinite(t.loc[k, col])


def summary(frag: dict[str, dict]) -> str:
    """One-sentence synthesis across the three statements."""
    scored = {k: f["score"] for k, f in frag.items() if np.isfinite(f["score"])}
    if not scored:
        return "Not enough data for a fragility diagnostic."
    worst = max(scored, key=scored.get)
    best = min(scored, key=scored.get)
    n_high = sum(sev == "high" for f in frag.values() for sev, _, _ in f["notes"])
    txt = (f"Main area of fragility: <b>{KINDS[worst].lower()}</b> "
           f"({frag[worst]['label'].lower()}, {scored[worst]:.0f}/100)")
    if best != worst:
        txt += f"; most robust: {KINDS[best].lower()} ({scored[best]:.0f}/100)"
    txt += f". {n_high} high-severity point{'s' if n_high != 1 else ''} flagged."
    return txt
