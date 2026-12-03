"""Company fundamentals for Equity › Screener – pure functions (no network, no Streamlit).

Input: Yahoo statements as returned by core.data.yf_financials (rows = line items,
columns = period ends, ascending) + a few market fields (price, market cap).

1. statement_view(df, kind)        → curated line items of one statement
2. compute_ratios(fin, mkt)        → ratio table (valuation, profitability, growth,
                                     health, cash flow, efficiency) with history
3. piotroski(fin) / altman_z(...)  → quality / distress scores
4. analysis(ratios, scores, …)     → generated fundamental analysis (sections, strengths,
                                     watch points, verdict)
Rules-based illustration from free data, not investment advice.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

NAN = np.nan

# --------------------------------------------------------------------------
# Curated line items: (label, Yahoo row candidates, emphasis)
# --------------------------------------------------------------------------
INCOME_ITEMS = [
    ("Revenue", ["Total Revenue", "Operating Revenue"], True),
    ("Cost of revenue", ["Cost Of Revenue", "Reconciled Cost Of Revenue"], False),
    ("Gross profit", ["Gross Profit"], True),
    ("R&D", ["Research And Development"], False),
    ("SG&A", ["Selling General And Administration"], False),
    ("Operating expenses", ["Operating Expense"], False),
    ("Operating income (EBIT)", ["Operating Income", "EBIT"], True),
    ("EBITDA", ["EBITDA", "Normalized EBITDA"], False),
    ("Interest expense", ["Interest Expense", "Interest Expense Non Operating"], False),
    ("Pre-tax income", ["Pretax Income"], False),
    ("Income tax", ["Tax Provision"], False),
    ("Net income (group share)", ["Net Income Common Stockholders", "Net Income"], True),
    ("Diluted EPS", ["Diluted EPS", "Basic EPS"], True),
    ("Diluted shares", ["Diluted Average Shares", "Basic Average Shares"], False),
]
BALANCE_ITEMS = [
    ("Cash & short-term investments", ["Cash Cash Equivalents And Short Term Investments",
                                       "Cash And Cash Equivalents"], True),
    ("Receivables", ["Receivables", "Accounts Receivable"], False),
    ("Inventory", ["Inventory"], False),
    ("Current assets", ["Current Assets"], False),
    ("Net PP&E", ["Net PPE"], False),
    ("Goodwill & intangibles", ["Goodwill And Other Intangible Assets", "Goodwill"], False),
    ("Total assets", ["Total Assets"], True),
    ("Accounts payable", ["Accounts Payable", "Payables"], False),
    ("Current liabilities", ["Current Liabilities"], False),
    ("Total debt", ["Total Debt"], True),
    ("Total liabilities", ["Total Liabilities Net Minority Interest"], False),
    ("Minority interests", ["Minority Interest"], False),
    ("Shareholders' equity", ["Stockholders Equity", "Common Stock Equity"], True),
    ("Working capital", ["Working Capital"], False),
    ("Retained earnings", ["Retained Earnings"], False),
]
CASHFLOW_ITEMS = [
    ("Operating cash flow", ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities"], True),
    ("  of which D&A", ["Depreciation And Amortization", "Depreciation Amortization Depletion",
                        "Reconciled Depreciation"], False),
    ("  of which stock-based comp.", ["Stock Based Compensation"], False),
    ("  of which change in WC", ["Change In Working Capital"], False),
    ("Capital expenditure", ["Capital Expenditure", "Purchase Of PPE"], False),
    ("Free cash flow", ["Free Cash Flow"], True),
    ("Acquisitions", ["Purchase Of Business", "Net Business Purchase And Sale"], False),
    ("Investing cash flow", ["Investing Cash Flow", "Cash Flow From Continuing Investing Activities"], False),
    ("Dividends paid", ["Cash Dividends Paid", "Common Stock Dividend Paid"], False),
    ("Share buybacks", ["Repurchase Of Capital Stock", "Common Stock Payments"], False),
    ("Net debt issuance", ["Net Issuance Payments Of Debt"], False),
    ("Financing cash flow", ["Financing Cash Flow", "Cash Flow From Continuing Financing Activities"], False),
    ("Net change in cash", ["Changes In Cash"], True),
]
ITEMS = {"income": INCOME_ITEMS, "balance": BALANCE_ITEMS, "cashflow": CASHFLOW_ITEMS}
PER_SHARE = {"Diluted EPS"}
NOT_MONEY = {"Diluted shares"}


def row(df: pd.DataFrame, names: list[str]) -> pd.Series:
    """First available Yahoo row among candidates (NaN series if none)."""
    if df is None or df.empty:
        return pd.Series(dtype=float)
    for n in names:
        if n in df.index and df.loc[n].notna().any():
            return df.loc[n].astype(float)
    return pd.Series(NAN, index=df.columns, dtype=float)


def statement_view(df: pd.DataFrame, kind: str) -> pd.DataFrame:
    """Curated statement: one row per label, columns = periods (ascending)."""
    if df is None or df.empty:
        return pd.DataFrame()
    out = {lbl: row(df, names) for lbl, names, _ in ITEMS[kind]}
    view = pd.DataFrame(out).T
    if kind == "cashflow":  # FCF fallback = OCF + capex (capex is negative)
        fcf = view.loc["Free cash flow"]
        alt = view.loc["Operating cash flow"] + view.loc["Capital expenditure"]
        view.loc["Free cash flow"] = fcf.fillna(alt)
    if kind == "balance":
        view.loc["Net debt"] = (view.loc["Total debt"] - view.loc["Cash & short-term investments"])
        order = [lbl for lbl, _, _ in BALANCE_ITEMS]
        order.insert(order.index("Total debt") + 1, "Net debt")
        view = view.reindex(order)
    view = view.dropna(how="all")
    return view.loc[:, view.notna().sum() >= 2]


def emphasis(kind: str) -> set[str]:
    out = {lbl for lbl, _, e in ITEMS[kind] if e}
    return out | ({"Net debt"} if kind == "balance" else set())


# --------------------------------------------------------------------------
# Building blocks
# --------------------------------------------------------------------------
def _ttm(q: pd.DataFrame, a: pd.DataFrame, names: list[str]) -> tuple[float, str]:
    """Trailing-12-month flow: sum of the last 4 quarters if available, else last FY."""
    s = row(q, names).dropna()
    if len(s) >= 4 and (s.index[-1] - s.index[-4]).days < 330:
        return float(s.iloc[-4:].sum()), "TTM"
    s = row(a, names).dropna()
    return (float(s.iloc[-1]), "FY") if len(s) else (NAN, "–")


def _last(s: pd.Series, k: int = 1) -> float:
    s = s.dropna()
    return float(s.iloc[-k]) if len(s) >= k else NAN


def _div(a, b) -> float:
    try:
        a, b = float(a), float(b)
    except (TypeError, ValueError):
        return NAN
    if not np.isfinite(a) or not np.isfinite(b) or b == 0:
        return NAN
    return a / b


def _series_div(a: pd.Series, b: pd.Series, scale: float = 1.0) -> pd.Series:
    out = (a / b.replace(0, np.nan)) * scale
    return out.replace([np.inf, -np.inf], np.nan)


def _avg(s: pd.Series) -> pd.Series:
    """Average of opening and closing balance (falls back to closing)."""
    return ((s + s.shift(1)) / 2).fillna(s)


def _cagr(s: pd.Series, years: int) -> float:
    s = s.dropna()
    if len(s) <= years:
        return NAN
    a, b = float(s.iloc[-1 - years]), float(s.iloc[-1])
    if a <= 0 or b <= 0:
        return NAN
    return ((b / a) ** (1 / years) - 1) * 100


def is_financial(info: dict, fin: dict) -> bool:
    """Banks / insurers / asset managers: industrial ratios do not apply."""
    sec = (info.get("sector") or "").lower()
    ind = (info.get("industry") or "").lower()
    if "financial" in sec and not any(k in ind for k in ("data", "exchange", "software")):
        return True
    bs = fin.get("balance")
    return bs is not None and not bs.empty and "Current Assets" not in bs.index


# --------------------------------------------------------------------------
# Ratios
# --------------------------------------------------------------------------
# (key, label, group, unit, higher_is_better, good, poor) – thresholds for the colour
RATIO_DEFS = [
    ("pe", "P/E (TTM)", "Valuation", "x", False, 15, 30),
    ("fwd_pe", "P/E (forward)", "Valuation", "x", False, 14, 28),
    ("pb", "Price / book", "Valuation", "x", False, 1.5, 5),
    ("ps", "Price / sales", "Valuation", "x", False, 1.5, 6),
    ("ev_ebitda", "EV / EBITDA", "Valuation", "x", False, 8, 18),
    ("ev_sales", "EV / sales", "Valuation", "x", False, 1.5, 6),
    ("fcf_yield", "FCF yield", "Valuation", "%", True, 5, 2),
    ("div_yield", "Dividend yield", "Valuation", "%", True, 3, 0.5),
    ("sh_yield", "Shareholder yield (div. + buybacks)", "Valuation", "%", True, 4, 1),
    ("gross_m", "Gross margin", "Profitability", "%", True, 45, 20),
    ("ebitda_m", "EBITDA margin", "Profitability", "%", True, 25, 10),
    ("ebit_m", "Operating (EBIT) margin", "Profitability", "%", True, 18, 6),
    ("net_m", "Net margin", "Profitability", "%", True, 12, 3),
    ("roe", "Return on equity (ROE)", "Profitability", "%", True, 15, 7),
    ("roa", "Return on assets (ROA)", "Profitability", "%", True, 7, 2),
    ("roic", "Return on invested capital (ROIC)", "Profitability", "%", True, 12, 6),
    ("rev_g", "Revenue growth (YoY)", "Growth", "%", True, 8, 0),
    ("rev_cagr", "Revenue CAGR (3Y)", "Growth", "%", True, 8, 0),
    ("ebit_g", "EBIT growth (YoY)", "Growth", "%", True, 8, 0),
    ("eps_g", "EPS growth (YoY)", "Growth", "%", True, 8, 0),
    ("fcf_g", "FCF growth (YoY)", "Growth", "%", True, 8, 0),
    ("current", "Current ratio", "Financial health", "x", True, 1.5, 1.0),
    ("quick", "Quick ratio", "Financial health", "x", True, 1.0, 0.6),
    ("de", "Debt / equity", "Financial health", "x", False, 0.5, 1.5),
    ("nd_ebitda", "Net debt / EBITDA", "Financial health", "x", False, 1.0, 3.0),
    ("int_cov", "Interest coverage (EBIT / interest)", "Financial health", "x", True, 8, 3),
    ("equity_ratio", "Equity / total assets", "Financial health", "%", True, 40, 20),
    ("fcf_m", "FCF margin", "Cash flow", "%", True, 12, 3),
    ("cash_conv", "Cash conversion (OCF / net income)", "Cash flow", "x", True, 1.0, 0.7),
    ("capex_s", "Capex / sales", "Cash flow", "%", None, None, None),
    ("sbc_s", "Stock-based comp. / sales", "Cash flow", "%", False, 2, 6),
    ("payout", "Payout ratio (dividends / NI)", "Cash flow", "%", None, None, None),
    ("asset_turn", "Asset turnover", "Efficiency", "x", True, 0.9, 0.4),
    ("dso", "Days sales outstanding", "Efficiency", "d", False, 45, 90),
    ("dio", "Days inventory outstanding", "Efficiency", "d", False, 60, 120),
    ("dpo", "Days payables outstanding", "Efficiency", "d", None, None, None),
]
GROUPS = ["Valuation", "Profitability", "Growth", "Financial health", "Cash flow", "Efficiency"]
# Ratios that do not apply to banks / insurers (deposits & float distort cash flow / leverage)
FINANCIAL_SKIP = {"current", "quick", "nd_ebitda", "int_cov", "gross_m", "ebitda_m", "ev_ebitda",
                  "ev_sales", "roic", "dso", "dio", "dpo", "asset_turn", "capex_s", "cash_conv",
                  "fcf_m", "fcf_yield", "fcf_g", "de", "sbc_s", "ebit_m", "ebit_g", "sh_yield"}


def history(fin: dict) -> pd.DataFrame:
    """Annual ratio history (one column per fiscal year)."""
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
    eps = g(inc, ["Diluted EPS", "Basic EPS"])
    if eps.dropna().size < 2:  # not reported: net income / diluted (or outstanding) shares
        shares = g(inc, ["Diluted Average Shares", "Basic Average Shares"])
        if shares.dropna().size < 2:
            shares = g(bs, ["Ordinary Shares Number", "Share Issued"])
        eps = _series_div(ni, shares)
    interest = g(inc, ["Interest Expense", "Interest Expense Non Operating"]).abs()
    tax, pretax = g(inc, ["Tax Provision"]), g(inc, ["Pretax Income"])
    cogs = g(inc, ["Cost Of Revenue", "Reconciled Cost Of Revenue"])
    assets = g(bs, ["Total Assets"])
    equity = g(bs, ["Stockholders Equity", "Common Stock Equity"])
    debt = g(bs, ["Total Debt"])
    cash = g(bs, ["Cash Cash Equivalents And Short Term Investments", "Cash And Cash Equivalents"])
    ca, cl = g(bs, ["Current Assets"]), g(bs, ["Current Liabilities"])
    inv, rec = g(bs, ["Inventory"]), g(bs, ["Receivables", "Accounts Receivable"])
    pay = g(bs, ["Accounts Payable", "Payables"])
    ocf = g(cf, ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities"])
    capex = g(cf, ["Capital Expenditure", "Purchase Of PPE"])
    fcf = g(cf, ["Free Cash Flow"]).fillna(ocf + capex)
    sbc = g(cf, ["Stock Based Compensation"])
    divs = g(cf, ["Cash Dividends Paid", "Common Stock Dividend Paid"]).abs()
    tax_rate = _series_div(tax, pretax).clip(0, 0.4).fillna(0.21)
    invested = (equity + debt - cash)
    h = pd.DataFrame({
        "gross_m": _series_div(gp, rev, 100), "ebitda_m": _series_div(ebitda, rev, 100),
        "ebit_m": _series_div(ebit, rev, 100), "net_m": _series_div(ni, rev, 100),
        "roe": _series_div(ni, _avg(equity), 100), "roa": _series_div(ni, _avg(assets), 100),
        "roic": _series_div(ebit * (1 - tax_rate), _avg(invested).where(_avg(invested) > 0), 100),
        "rev_g": rev.pct_change(fill_method=None) * 100,
        "ebit_g": ebit.pct_change(fill_method=None).where(ebit.shift(1) > 0) * 100,
        "eps_g": eps.pct_change(fill_method=None).where(eps.shift(1) > 0) * 100,
        "fcf_g": fcf.pct_change(fill_method=None).where(fcf.shift(1) > 0) * 100,
        "current": _series_div(ca, cl), "quick": _series_div(ca - inv.fillna(0), cl),
        "de": _series_div(debt, equity.where(equity > 0)),
        "nd_ebitda": _series_div(debt - cash, ebitda.where(ebitda > 0)),
        "int_cov": _series_div(ebit, interest.where(interest > 0)),
        "equity_ratio": _series_div(equity, assets, 100),
        "fcf_m": _series_div(fcf, rev, 100), "cash_conv": _series_div(ocf, ni.where(ni > 0)),
        "capex_s": _series_div(capex.abs(), rev, 100), "sbc_s": _series_div(sbc, rev, 100),
        "payout": _series_div(divs, ni.where(ni > 0), 100),
        "asset_turn": _series_div(rev, _avg(assets)),
        "dso": _series_div(rec, rev, 365), "dio": _series_div(inv, cogs.abs(), 365),
        "dpo": _series_div(pay, cogs.abs(), 365),
    }).T
    return h


def compute_ratios(fin: dict, mkt: dict) -> pd.DataFrame:
    """Latest ratio per RATIO_DEFS + annual history. mkt: price, mcap (both in the
    reporting currency), fwd_pe, div_yield (%)."""
    inc, bs, cf = fin.get("income"), fin.get("balance"), fin.get("cashflow")
    q_inc, q_cf = fin.get("income_q"), fin.get("cashflow_q")
    hist = history(fin)
    rev, basis = _ttm(q_inc, inc, ["Total Revenue", "Operating Revenue"])
    ni, _ = _ttm(q_inc, inc, ["Net Income Common Stockholders", "Net Income"])
    ebitda, _ = _ttm(q_inc, inc, ["EBITDA", "Normalized EBITDA"])
    ocf, _ = _ttm(q_cf, cf, ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities"])
    capex, _ = _ttm(q_cf, cf, ["Capital Expenditure", "Purchase Of PPE"])
    fcf, _ = _ttm(q_cf, cf, ["Free Cash Flow"])
    fcf = fcf if np.isfinite(fcf) else ocf + capex
    divs, _ = _ttm(q_cf, cf, ["Cash Dividends Paid", "Common Stock Dividend Paid"])
    buyb, _ = _ttm(q_cf, cf, ["Repurchase Of Capital Stock", "Common Stock Payments"])
    bsq = fin.get("balance_q")
    bal = bsq if bsq is not None and not bsq.empty else bs
    equity = _last(row(bal, ["Stockholders Equity", "Common Stock Equity"]))
    debt = _last(row(bal, ["Total Debt"]))
    cash = _last(row(bal, ["Cash Cash Equivalents And Short Term Investments",
                           "Cash And Cash Equivalents"]))
    minority = _last(row(bal, ["Minority Interest"]))
    mcap = mkt.get("mcap", NAN)
    ev = mcap + np.nan_to_num(debt) - np.nan_to_num(cash) + np.nan_to_num(minority) \
        if np.isfinite(mcap) else NAN
    latest = {
        "pe": _div(mcap, ni) if ni and ni > 0 else NAN,
        "fwd_pe": mkt.get("fwd_pe", NAN),
        "pb": _div(mcap, equity) if equity and equity > 0 else NAN,
        "ps": _div(mcap, rev), "ev_ebitda": _div(ev, ebitda) if ebitda and ebitda > 0 else NAN,
        "ev_sales": _div(ev, rev), "fcf_yield": _div(fcf, mcap) * 100,
        "div_yield": mkt.get("div_yield", NAN),
        "sh_yield": _div(abs(np.nan_to_num(divs)) + abs(np.nan_to_num(buyb)), mcap) * 100,
        "rev_cagr": _cagr(row(inc, ["Total Revenue", "Operating Revenue"]), 3),
    }
    out = []
    for key, label, group, unit, hib, good, poor in RATIO_DEFS:
        hs = hist.loc[key].dropna() if key in hist.index else pd.Series(dtype=float)
        v = latest.get(key, NAN)
        if (v is None or not np.isfinite(v)) and len(hs):
            v = float(hs.iloc[-1])
        v = float(v) if v is not None and np.isfinite(v) else NAN
        out.append({"key": key, "label": label, "group": group, "unit": unit, "value": v,
                    "prev": float(hs.iloc[-2]) if len(hs) >= 2 else NAN,
                    "avg": float(hs.mean()) if len(hs) >= 2 else NAN,
                    "hist": hs, "rating": rate(v, hib, good, poor)})
    df = pd.DataFrame(out).set_index("key")
    df.attrs.update({"basis": basis, "ev": ev, "mcap": mcap})
    return df


def rate(v: float, hib, good, poor) -> int:
    """+1 good / 0 neutral / −1 poor (NaN-safe)."""
    if hib is None or v is None or not np.isfinite(v):
        return 0
    if hib:
        return 1 if v >= good else -1 if v <= poor else 0
    if v < 0:  # negative multiple (loss-making) is not "cheap"
        return -1
    return 1 if v <= good else -1 if v >= poor else 0


# --------------------------------------------------------------------------
# Quality scores
# --------------------------------------------------------------------------
def piotroski(fin: dict) -> tuple[int | None, list[tuple[str, bool | None]]]:
    """Piotroski F-score (0-9) on the last two fiscal years."""
    inc, bs, cf = fin.get("income"), fin.get("balance"), fin.get("cashflow")
    if any(x is None or x.empty or x.shape[1] < 2 for x in (inc, bs)) or cf is None or cf.empty:
        return None, []
    yrs = inc.columns
    g = lambda df, n: row(df, n).reindex(yrs)  # noqa: E731
    ni = g(inc, ["Net Income Common Stockholders", "Net Income"])
    assets = g(bs, ["Total Assets"])
    ocf = g(cf, ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities"])
    ltd = g(bs, ["Long Term Debt", "Long Term Debt And Capital Lease Obligation", "Total Debt"])
    ca, cl = g(bs, ["Current Assets"]), g(bs, ["Current Liabilities"])
    shares = g(bs, ["Ordinary Shares Number", "Share Issued"])
    gp, rev = g(inc, ["Gross Profit"]), g(inc, ["Total Revenue", "Operating Revenue"])
    roa = ni / assets
    cr = ca / cl
    gm = gp / rev
    at = rev / assets

    def up(s, strict=True):
        a, b = _last(s, 2), _last(s, 1)
        if not (np.isfinite(a) and np.isfinite(b)):
            return None
        return b > a if strict else b <= a

    tests = [
        ("Positive net income", bool(_last(ni) > 0) if np.isfinite(_last(ni)) else None),
        ("Positive operating cash flow", bool(_last(ocf) > 0) if np.isfinite(_last(ocf)) else None),
        ("ROA improving", up(roa)),
        ("Cash flow > net income (accruals)", bool(_last(ocf) > _last(ni))
         if np.isfinite(_last(ocf)) and np.isfinite(_last(ni)) else None),
        ("Leverage (LT debt / assets) falling", up(ltd / assets, strict=False)),
        ("Current ratio improving", up(cr)),
        ("No dilution (shares not up)", up(shares, strict=False)),
        ("Gross margin improving", up(gm)),
        ("Asset turnover improving", up(at)),
    ]
    known = [t for t in tests if t[1] is not None]
    if len(known) < 6:
        return None, tests
    return sum(bool(t[1]) for t in known), tests


def altman_z(fin: dict, mcap: float) -> float:
    """Altman Z-score (original, for non-financial companies)."""
    inc, bs = fin.get("income"), fin.get("balance")
    if inc is None or inc.empty or bs is None or bs.empty or not np.isfinite(mcap):
        return NAN
    ta = _last(row(bs, ["Total Assets"]))
    wc = _last(row(bs, ["Working Capital"]))
    if not np.isfinite(wc):
        wc = _last(row(bs, ["Current Assets"])) - _last(row(bs, ["Current Liabilities"]))
    re_ = _last(row(bs, ["Retained Earnings"]))
    ebit = _last(row(inc, ["Operating Income", "EBIT"]))
    tl = _last(row(bs, ["Total Liabilities Net Minority Interest"]))
    sales = _last(row(inc, ["Total Revenue", "Operating Revenue"]))
    parts = [_div(wc, ta), _div(re_, ta), _div(ebit, ta), _div(mcap, tl), _div(sales, ta)]
    if not all(np.isfinite(p) for p in parts):
        return NAN
    return 1.2 * parts[0] + 1.4 * parts[1] + 3.3 * parts[2] + 0.6 * parts[3] + 1.0 * parts[4]


# --------------------------------------------------------------------------
# Generated analysis
# --------------------------------------------------------------------------
def fmt(v: float, unit: str, nd: int = 1) -> str:
    if v is None or not np.isfinite(v):
        return "n/a"
    if unit == "%":
        return f"{v:.{nd}f}%"
    if unit == "d":
        return f"{v:.0f} days"
    return f"{v:.{nd}f}x"


def _trend(r: pd.Series) -> str:
    v, p = r["value"], r["prev"]
    if not (np.isfinite(v) and np.isfinite(p)):
        return ""
    d = v - p
    if abs(d) < (0.5 if r["unit"] == "%" else 0.05 * max(abs(p), 1)):
        return "stable"
    return "up" if d > 0 else "down"


def analysis(r: pd.DataFrame, f_score, f_tests, z: float, financial: bool,
             name: str) -> dict:
    """Narrative fundamental analysis: {'sections': [(title, text)], 'strengths': [...],
    'watch': [...], 'score': 0-100, 'verdict': str}."""
    if financial:
        r = r[~r.index.isin(FINANCIAL_SKIP)]
    v = lambda k: r.loc[k, "value"] if k in r.index else NAN  # noqa: E731
    t = lambda k: _trend(r.loc[k]) if k in r.index else ""  # noqa: E731
    sec, strengths, watch = [], [], []

    # Growth
    g, cagr, eg = v("rev_g"), v("rev_cagr"), v("eps_g")
    if np.isfinite(g):
        pace = ("strong" if g >= 10 else "solid" if g >= 5 else "modest" if g >= 0 else "negative")
        txt = f"Revenue growth is {pace} at {fmt(g, '%')} YoY"
        if np.isfinite(cagr):
            txt += f" ({fmt(cagr, '%')} a year over 3 years"
            txt += (", accelerating)" if g > cagr + 2 else ", decelerating)" if g < cagr - 2 else ")")
        if np.isfinite(eg):
            txt += f"; EPS {'grew' if eg >= 0 else 'fell'} {fmt(abs(eg), '%')}"
            if np.isfinite(g):
                txt += (" – operating leverage at work" if eg > g + 3 and g >= 0 else
                        " – margin compression amplified the decline" if eg < g - 3 and g < 0
                        else " – margins diluted the top-line growth" if eg < g - 3 else "")
        sec.append(("Growth", txt + "."))
        (strengths if g >= 8 else watch if g < 0 else []).append(
            f"Revenue {'growth' if g >= 0 else 'decline'} {fmt(g, '%')} YoY")

    # Profitability
    gm, om, nm, roe, roic = v("gross_m"), v("ebit_m"), v("net_m"), v("roe"), v("roic")
    if np.isfinite(om) or np.isfinite(roe):
        parts = []
        if np.isfinite(gm) and not financial:
            parts.append(f"gross margin {fmt(gm, '%')} ({'pricing power' if gm >= 50 else 'moderate pricing power' if gm >= 30 else 'commodity-like economics'})")
        if np.isfinite(om):
            parts.append(f"operating margin {fmt(om, '%')}{' (' + t('ebit_m') + ')' if t('ebit_m') else ''}")
        if np.isfinite(nm):
            parts.append(f"net margin {fmt(nm, '%')}")
        txt = "Profitability: " + ", ".join(parts) + "."
        if np.isfinite(roe):
            txt += f" ROE of {fmt(roe, '%')}"
            if np.isfinite(roic) and not financial:
                txt += f" and ROIC of {fmt(roic, '%')}"
                txt += (" – well above a typical 8–10% cost of capital, i.e. value-creating growth"
                        if roic >= 12 else " – around the cost of capital" if roic >= 7
                        else " – below the cost of capital")
            txt += "."
            if np.isfinite(v("de")) and v("de") > 1.5 and roe > 15:
                txt += " Part of the ROE comes from leverage (high debt / equity)."
        sec.append(("Profitability & returns", txt))
        if np.isfinite(roic) and roic >= 15 and not financial:
            strengths.append(f"High ROIC ({fmt(roic, '%')})")
        elif np.isfinite(roe) and roe >= 15:
            strengths.append(f"High ROE ({fmt(roe, '%')})")
        if np.isfinite(om) and om < 5:
            watch.append(f"Thin operating margin ({fmt(om, '%')})")
        if t("ebit_m") == "down" and np.isfinite(om):
            watch.append("Operating margin contracting YoY")

    # Balance sheet
    if financial:
        er = v("equity_ratio")
        sec.append(("Balance sheet", "Financial company: leverage is structural (deposits, "
                    "policy reserves), so industrial ratios (current ratio, net debt / EBITDA) "
                    f"do not apply. Equity / assets {fmt(er, '%')}; judge solvency on regulatory "
                    "capital (CET1, solvency ratio) published by the company."))
    else:
        nd, ic, cr, de = v("nd_ebitda"), v("int_cov"), v("current"), v("de")
        if np.isfinite(nd) and nd < 0:
            lev = "a <b>net cash</b> position"
        elif np.isfinite(nd):
            lev = (f"net debt / EBITDA of {fmt(nd, 'x')} "
                   f"({'conservative' if nd < 1 else 'moderate' if nd < 2.5 else 'elevated' if nd < 4 else 'high'})")
        else:
            lev = f"debt / equity of {fmt(de, 'x')}"
        txt = f"The balance sheet shows {lev}"
        if np.isfinite(ic):
            txt += f", interest coverage {fmt(ic, 'x')}"
        if np.isfinite(cr):
            txt += f" and a current ratio of {fmt(cr, 'x', 2)} ({'comfortable' if cr >= 1.5 else 'adequate' if cr >= 1 else 'tight'} liquidity)"
        txt += "."
        if np.isfinite(z):
            zone = "safe" if z >= 2.99 else "grey" if z >= 1.81 else "distress"
            txt += f" Altman Z-score {z:.2f} ({zone} zone)."
        sec.append(("Balance sheet & solvency", txt))
        if np.isfinite(nd) and nd < 1:
            strengths.append("Low leverage" if nd >= 0 else "Net cash balance sheet")
        if np.isfinite(nd) and nd > 3:
            watch.append(f"High leverage (net debt / EBITDA {fmt(nd, 'x')})")
        if np.isfinite(ic) and ic < 3:
            watch.append(f"Weak interest coverage ({fmt(ic, 'x')})")
        if np.isfinite(z) and z < 1.81:
            watch.append(f"Altman Z in distress zone ({z:.2f})")

    # Cash flow
    fm, cc, sbc, cap = v("fcf_m"), v("cash_conv"), v("sbc_s"), v("capex_s")
    if np.isfinite(fm) or np.isfinite(cc):
        txt = f"Free cash flow margin {fmt(fm, '%')}"
        if np.isfinite(cc):
            txt += (f"; operating cash flow is {fmt(cc, 'x', 2)} net income "
                    f"({'high-quality, cash-backed earnings' if cc >= 1 else 'earnings only partly converted into cash' if cc >= 0.7 else 'weak cash conversion – check working capital and accruals'})")
        if np.isfinite(cap):
            txt += f"; capex absorbs {fmt(cap, '%')} of sales ({'capital-light' if cap < 4 else 'capital-intensive' if cap > 10 else 'moderate intensity'})"
        if np.isfinite(sbc) and sbc > 3:
            txt += f". Stock-based comp. is material ({fmt(sbc, '%')} of sales) and flatters FCF"
        sec.append(("Cash flow", txt + "."))
        if np.isfinite(fm) and fm >= 15:
            strengths.append(f"Strong FCF margin ({fmt(fm, '%')})")
        if np.isfinite(fm) and fm < 0:
            watch.append("Negative free cash flow")
        if np.isfinite(cc) and cc < 0.7:
            watch.append(f"Low cash conversion ({fmt(cc, 'x', 2)})")

    # Valuation
    pe, fpe, ev, fy = v("pe"), v("fwd_pe"), v("ev_ebitda"), v("fcf_yield")
    parts = []
    if np.isfinite(pe):
        parts.append(f"P/E {fmt(pe, 'x')}")
    if np.isfinite(fpe):
        parts.append(f"forward P/E {fmt(fpe, 'x')}"
                     + (" (earnings expected to grow)" if np.isfinite(pe) and fpe < pe * 0.92 else
                        " (earnings expected to fall)" if np.isfinite(pe) and fpe > pe * 1.08 else ""))
    if np.isfinite(ev) and not financial:
        parts.append(f"EV/EBITDA {fmt(ev, 'x')}")
    if np.isfinite(fy):
        parts.append(f"FCF yield {fmt(fy, '%')}")
    if parts:
        txt = "The stock trades on " + ", ".join(parts) + "."
        peg = _div(fpe if np.isfinite(fpe) else pe, cagr if np.isfinite(cagr) and cagr >= 3 else NAN)
        if np.isfinite(cagr) and cagr < 3:
            txt += (f" With revenue growing only {fmt(cagr, '%')} a year over 3 years, the "
                    "multiple has to be justified by margins, cash returns or a recovery.")
        elif np.isfinite(peg):
            txt += (f" Growth-adjusted (P/E ÷ 3Y revenue CAGR) ≈ {peg:.1f}: "
                    + ("growth looks reasonably priced." if peg < 1.5 else
                       "a premium for growth." if peg < 3 else "a demanding premium for the growth delivered."))
        sec.append(("Valuation", txt))
        val_r = r.loc[[k for k in ("pe", "ev_ebitda", "fcf_yield") if k in r.index], "rating"]
        if val_r.sum() >= 2:
            strengths.append("Undemanding valuation")
        elif val_r.sum() <= -2:
            watch.append("Rich valuation")

    # Quality
    if f_score is not None:
        txt = (f"Piotroski F-score {f_score}/9 – "
               + ("strong, improving fundamentals." if f_score >= 7 else
                  "average." if f_score >= 4 else "weak, deteriorating fundamentals."))
        fails = [n for n, ok in f_tests if ok is False]
        if fails:
            txt += " Failed: " + "; ".join(fails[:4]).lower() + "."
        if financial:
            txt += " (Designed for industrial companies: read with caution for a financial.)"
        sec.append(("Quality score", txt))
        if f_score >= 7:
            strengths.append(f"Piotroski F-score {f_score}/9")
        elif f_score <= 3:
            watch.append(f"Piotroski F-score {f_score}/9")

    # Overall score: share of rated ratios that are 'good', penalised by 'poor'
    rated = r[r["rating"] != 0]
    known = r["value"].notna().sum()
    score = (50 + 50 * rated["rating"].sum() / max(len(rated), 1)) if known >= 6 else NAN
    if f_score is not None and np.isfinite(score):
        score = 0.8 * score + 0.2 * f_score / 9 * 100
    verdict = ("n/a" if not np.isfinite(score) else
               "Strong fundamentals" if score >= 65 else
               "Sound fundamentals with some weak spots" if score >= 50 else
               "Mixed fundamentals" if score >= 38 else "Weak fundamentals")
    return {"sections": sec, "strengths": strengths[:6], "watch": watch[:6],
            "score": score, "verdict": verdict, "name": name}
