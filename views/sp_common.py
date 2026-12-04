"""Shared helpers and styles for the Smart Pricing sub-pages."""
import html
import math
from datetime import date, timedelta

import numpy as np
import pandas as pd
import streamlit as st

from core import data
from pricing import DEFAULT_RATE, UNDERLYINGS

AMBER = "#f5a524"
CHART_H = 340

CSS = """<style>
.sp-desc { background: var(--panel); border: 1px solid var(--border); border-radius: 3px;
           padding: 10px 14px; font-size: 0.78rem; color: #b4bac2; line-height: 1.5; }
.sp-desc b { color: var(--bright); }
.sp-price { background: var(--panel); border: 1px solid var(--border);
            border-top: 2px solid var(--accent); border-radius: 3px; padding: 14px 16px; }
.sp-price .k { font-size: 0.66rem; color: var(--dim); text-transform: uppercase;
               letter-spacing: 0.1em; font-weight: 600; }
.sp-price .v { font-size: 2.4rem; font-weight: 700; color: var(--bright);
               font-variant-numeric: tabular-nums; line-height: 1.2; margin-top: 4px; }
.sp-price .v.na { color: var(--dim); }
.sp-price .sub { font-size: 0.72rem; color: var(--muted); margin-top: 4px; }
.sp-tag { display: inline-block; border-radius: 2px; padding: 1px 7px; font-size: 0.62rem;
          font-weight: 700; letter-spacing: 0.08em; margin-left: 8px; vertical-align: middle; }
.sp-tag.ok { color: #38bdf8; background: rgba(56,189,248,0.12);
             border: 1px solid rgba(56,189,248,0.4); }
.sp-tag.pending { color: #f5a524; background: rgba(245,165,36,0.10);
                  border: 1px solid rgba(245,165,36,0.35); }
.sp-tag.error { color: #ef4444; background: rgba(239,68,68,0.12);
                border: 1px solid rgba(239,68,68,0.4); }
.sp-tag.stale { color: var(--muted); border: 1px solid var(--border); }
.sp-greeks { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 6px;
             margin-top: 8px; }
.sp-greeks div { background: var(--panel); border: 1px solid var(--border); border-radius: 3px;
                 padding: 8px 8px; text-align: center; }
.sp-greeks .k { font-size: 0.64rem; color: var(--muted); text-transform: uppercase;
                letter-spacing: 0.08em; font-weight: 600; }
.sp-greeks .v { font-size: 1.02rem; font-weight: 700; color: var(--bright);
                font-variant-numeric: tabular-nums; margin: 3px 0 1px 0; }
.sp-greeks .v.na { color: var(--dim); }
.sp-greeks .u { font-size: 0.58rem; color: var(--dim); }
.sp-kv { display: grid; grid-template-columns: 1fr auto; gap: 3px 12px; font-size: 0.74rem;
         color: var(--muted); background: var(--panel); border: 1px solid var(--border);
         border-radius: 3px; padding: 10px 14px; margin-top: 8px; }
.sp-kv b { color: var(--bright); font-weight: 600; text-align: right;
           font-variant-numeric: tabular-nums; }

.vo-greeks { display: grid; grid-template-columns: repeat(8, minmax(0, 1fr)); gap: 6px; }
.vo-greeks.auto { grid-template-columns: repeat(auto-fit, minmax(130px, 1fr)); }
.vo-tile { background: var(--panel); border: 1px solid var(--border); border-radius: 3px;
           padding: 8px 8px; text-align: center; display: flex; flex-direction: column; }
.vo-tile .k { font-size: 0.64rem; color: var(--muted); text-transform: uppercase;
              letter-spacing: 0.08em; font-weight: 600; }
.vo-tile .v { font-size: 1.02rem; font-weight: 700; color: var(--bright);
              font-variant-numeric: tabular-nums; margin: 3px 0 1px 0; }
.vo-tile .u { font-size: 0.58rem; color: var(--dim); }
.vo-tile .p { font-size: 0.66rem; color: var(--muted); margin-top: 4px; padding-top: 4px;
              border-top: 1px solid var(--border); font-variant-numeric: tabular-nums; }
.vo-kv { display: grid; grid-template-columns: repeat(auto-fill, minmax(190px, 1fr));
         gap: 6px; }
.vo-kv > div { background: var(--panel); border: 1px solid var(--border); border-radius: 3px;
               padding: 7px 10px; display: flex; flex-direction: column; gap: 2px; }
.vo-kv .k { font-size: 0.62rem; color: var(--muted); text-transform: uppercase;
            letter-spacing: 0.06em; }
.vo-kv .v { font-size: 0.82rem; color: var(--bright); font-weight: 600;
            font-variant-numeric: tabular-nums; }
@media (max-width: 1100px) { .vo-greeks { grid-template-columns: repeat(4, minmax(0, 1fr)); } }
.sp-price .v2 { font-size: 1.35rem; font-weight: 700; color: var(--bright);
                font-variant-numeric: tabular-nums; line-height: 1.2; margin-top: 4px; }
</style>
"""


def apply_css():
    st.markdown(CSS, unsafe_allow_html=True)


def esc(x) -> str:
    return html.escape("" if x is None else str(x))


@st.cache_data(ttl=900, show_spinner=False)
def load_history(ticker: str) -> pd.Series:
    close = data.yf_close((ticker,), period="2y", interval="1d")
    return close[ticker].dropna() if ticker in close else pd.Series(dtype=float)


OIS_SOURCES = {"EUR": "€STR", "USD": "SOFR", "JPY": "TONAR"}


@st.cache_data(ttl=3600, show_spinner=False)
def ois_rate(ccy: str) -> tuple[float | None, str]:
    """Latest overnight fixing used as flat OIS rate (€STR / SOFR / TONA)."""
    try:
        if ccy == "EUR":
            s = data.ecb_estr()
        elif ccy == "USD":
            s = data.fred_series("SOFR", "2024-01-01")
        else:
            s = data.boj_tona()
        s = s.dropna()
        return float(s.iloc[-1]), f"{OIS_SOURCES[ccy]} {s.index[-1]:%d %b %Y}"
    except Exception:  # noqa: BLE001
        return None, "unavailable"


# ---- OIS curve quotes (shared by the Swaps and Structured Products pages) ----------
OIS_INDEX = {"EUR": "€STR", "USD": "SOFR", "GBP": "SONIA", "JPY": "TONA", "CHF": "SARON"}
CURVE_TENORS = ["1M", "3M", "6M", "1Y", "2Y", "3Y", "5Y", "7Y", "10Y", "15Y", "20Y", "30Y"]
USD_FRED = {"3M": "DGS3MO", "6M": "DGS6MO", "1Y": "DGS1", "2Y": "DGS2", "3Y": "DGS3",
            "5Y": "DGS5", "7Y": "DGS7", "10Y": "DGS10", "20Y": "DGS20", "30Y": "DGS30"}


def _overnight(ccy: str) -> tuple[float | None, str]:
    if ccy in ("EUR", "USD", "JPY"):
        return ois_rate(ccy)
    try:
        s = (data.fred_series("IUDSOIA", "2025-01-01") if ccy == "GBP"
             else data.snb_saron("2025-01-01")).dropna()
        return float(s.iloc[-1]), f"{OIS_INDEX[ccy]} {s.index[-1]:%d %b %Y}"
    except Exception:  # noqa: BLE001
        return None, "unavailable"


@st.cache_data(ttl=3600, show_spinner=False)
def market_quotes(ccy: str) -> tuple[dict[str, float], str]:
    """Default curve quotes {tenor: %}: overnight fixing at the short end, government par
    yields as a proxy of OIS par swap rates beyond 1Y (no free swap feed)."""
    on, on_src = _overnight(ccy)
    if on is None:
        on, on_src = RATE_FALLBACK.get(ccy, 2.0), "default"
    q = {t: on for t in CURVE_TENORS}
    src = f"flat {on_src} fixing"
    start = (date.today() - timedelta(days=45)).isoformat()
    try:
        if ccy == "EUR":
            long_t = tuple(t for t in CURVE_TENORS if t.endswith("Y"))
            row = data.ecb_yield_curve(long_t, start).dropna(how="all").iloc[-1]
            q.update({t: float(row[t]) for t in long_t if t in row and np.isfinite(row[t])})
            src = f"≤6M: {on_src} · ≥1Y: ECB AAA govt par yields {row.name:%d %b} (proxy)"
        elif ccy == "USD":
            last = {}
            for t, sid in USD_FRED.items():
                s = data.fred_series(sid, start).dropna()
                if not s.empty:
                    last[t] = float(s.iloc[-1])
            if "10Y" in last and "20Y" in last:
                last["15Y"] = (last["10Y"] + last["20Y"]) / 2
            q.update(last)
            src = f"1M: {on_src} · ≥3M: US Treasury CMT (proxy)"
    except Exception:  # noqa: BLE001
        pass
    return {k: round(v, 4) for k, v in q.items()}, src


# ---- Dividend defaults -------------------------------------------------------------
# Indicative dividend yields (%) for the index underlyings: no free dividend-futures feed.
# The DAX (^GDAXI) is a total-return index: dividends are reinvested, so q = 0.
INDEX_DIV_YIELD = {"^STOXX50E": 3.0, "^FCHI": 3.0, "^GDAXI": 0.0, "^GSPC": 1.3,
                   "^NDX": 0.7, "^N225": 1.8}


@st.cache_data(ttl=12 * 3600, show_spinner=False)
def default_div_yield(ticker: str, spot: float) -> tuple[float, str]:
    """(dividend yield %, source): trailing 12M cash dividends / spot for single stocks
    (Yahoo), indicative level for indices, 2.5% otherwise."""
    if ticker in INDEX_DIV_YIELD:
        q = INDEX_DIV_YIELD[ticker]
        return q, ("total-return index (q = 0)" if q == 0 else "indicative index yield")
    try:
        import yfinance as yf
        divs = yf.Ticker(ticker).dividends
        if divs is not None and not divs.empty and spot > 0:
            idx = divs.index.tz_localize(None) if divs.index.tz is not None else divs.index
            cutoff = pd.Timestamp.today() - pd.DateOffset(years=1)
            ttm = float(divs[idx >= cutoff].sum())
            if ttm > 0:
                return round(ttm / spot * 100, 2), f"trailing 12M dividends {ttm:,.2f} (Yahoo)"
            return 0.0, "no dividend over the last 12M (Yahoo)"
    except Exception:  # noqa: BLE001
        pass
    return 2.5, "default (editable)"


def realised_vol(s: pd.Series, days: int = 252) -> float:
    r = np.log(s).diff().dropna().tail(days)
    return float(r.std() * np.sqrt(252) * 100) if len(r) > 20 else 20.0


# ---- Underlyings & rate defaults shared by the option / forward / swap pages ----
ASSET_CLASSES = ["Single Equity", "Index", "FX"]
INDEX_NAMES = ["Euro Stoxx 50", "CAC 40", "DAX", "S&P 500", "Nasdaq 100", "Nikkei 225"]
INDICES = {k: v for k, v in UNDERLYINGS.items() if k in INDEX_NAMES}
EQUITIES = {k: v for k, v in UNDERLYINGS.items() if k not in INDEX_NAMES}
FX_PAIRS = {
    # name: (yahoo ticker, base / foreign ccy, quote / domestic ccy)
    "EUR/USD": ("EURUSD=X", "EUR", "USD"),
    "GBP/USD": ("GBPUSD=X", "GBP", "USD"),
    "USD/JPY": ("JPY=X", "USD", "JPY"),
    "USD/CHF": ("CHF=X", "USD", "CHF"),
    "AUD/USD": ("AUDUSD=X", "AUD", "USD"),
    "EUR/GBP": ("EURGBP=X", "EUR", "GBP"),
    "EUR/JPY": ("EURJPY=X", "EUR", "JPY"),
    "EUR/CHF": ("EURCHF=X", "EUR", "CHF"),
}
# Editable defaults when no overnight fixing is fetched (% continuous).
RATE_FALLBACK = {**DEFAULT_RATE, "GBP": 3.75, "CHF": 0.0, "AUD": 3.6}


def default_rate(ccy: str) -> tuple[float, str]:
    if ccy in OIS_SOURCES:
        r, src = ois_rate(ccy)
        if r is not None:
            return round(r, 3), src
    return RATE_FALLBACK.get(ccy, 2.0), "default (editable)"


def sig(x: float, n: int = 4, sign: bool = True) -> str:
    """Compact number: n significant digits, no scientific notation."""
    if x is None or not np.isfinite(x):
        return "—"
    s = "+" if sign else ""
    if abs(x) >= 1000:
        return f"{x:{s},.0f}"
    if x == 0:
        return f"{0:{s}.{n - 1}f}"
    nd = min(max(n - 1 - int(math.floor(math.log10(abs(x)))), 0), 7)
    return f"{x:{s},.{nd}f}"


def pick_underlying(asset: str, key: str) -> dict:
    """Underlying selector (Equity / Index / FX) + Yahoo history. Returns a dict with
    ticker, name, base, quote, ccy, fx, hist, last, rvol, dec (price decimals), step."""
    fx = asset == "FX"
    if fx:
        choice = st.selectbox("Currency pair", list(FX_PAIRS) + ["Custom pair…"],
                              key=f"{key}_pair")
        if choice == "Custom pair…":
            a, b = st.columns(2)
            ccys = list(RATE_FALLBACK)
            base = a.selectbox("Base (foreign)", ccys, index=0, key=f"{key}_base")
            quote = b.selectbox("Quote (domestic)", ccys, index=1, key=f"{key}_quote")
            ticker, name = f"{base}{quote}=X", f"{base}/{quote}"
        else:
            (ticker, base, quote), name = FX_PAIRS[choice], choice
        ccy = quote
    else:
        universe = EQUITIES if asset == "Single Equity" else INDICES
        choice = st.selectbox("Underlying", list(universe) + ["Custom ticker…"],
                              key=f"{key}_under_{asset}")
        if choice == "Custom ticker…":
            a, b = st.columns([2, 1])
            ticker = a.text_input("Yahoo ticker", "SAN.PA", key=f"{key}_tk").strip().upper()
            ccy = b.selectbox("Currency", list(DEFAULT_RATE), key=f"{key}_tk_ccy")
            name = ticker
        else:
            (ticker, ccy), name = universe[choice], choice
        base = quote = ccy
    try:
        hist = load_history(ticker)
    except Exception:  # noqa: BLE001
        hist = pd.Series(dtype=float)
    if hist.empty:
        st.warning(f"No price history for {ticker}: default spot used.")
    dec = (2 if quote == "JPY" else 4) if fx else 2
    return dict(ticker=ticker, name=name, base=base, quote=quote, ccy=ccy, fx=fx, hist=hist,
                last=float(hist.iloc[-1]) if not hist.empty else (1.0 if fx else 100.0),
                rvol=realised_vol(hist) if not hist.empty else (8.0 if fx else 20.0),
                dec=dec, step=10.0 ** -dec * (10 if fx else 100))


def price_card(label: str, big: str, sub: str, label2: str = "", big2: str = "",
               sub2: str = "", tag: str = ""):
    tag_html = f'<span class="sp-tag ok">{esc(tag)}</span>' if tag else ""
    second = (f'<div class="k" style="margin-top:12px">{esc(label2)}</div>'
              f'<div class="v2">{esc(big2)}</div><div class="sub">{esc(sub2)}</div>'
              if label2 else "")
    st.markdown(f'<div class="sp-price"><div class="k">{esc(label)}{tag_html}</div>'
                f'<div class="v">{esc(big)}</div><div class="sub">{esc(sub)}</div>{second}'
                "</div>", unsafe_allow_html=True)


def tile_row(tiles: list[tuple[str, str, str, str, str]]):
    """tiles: (name, value, unit, second line, tooltip)."""
    html_tiles = "".join(
        f'<div class="vo-tile" title="{esc(d)}"><span class="k">{esc(k)}</span>'
        f'<span class="v">{esc(v)}</span><span class="u">{esc(u)}</span>'
        f'<span class="p">{esc(p) if p else "&nbsp;"}</span></div>'
        for k, v, u, p, d in tiles)
    st.markdown(f'<div class="vo-greeks auto">{html_tiles}</div>', unsafe_allow_html=True)


def kv_grid(kv: list[tuple[str, str]]):
    st.markdown('<div class="vo-kv">' + "".join(
        f'<div><span class="k">{esc(k)}</span><span class="v">{esc(v)}</span></div>'
        for k, v in kv) + "</div>", unsafe_allow_html=True)
