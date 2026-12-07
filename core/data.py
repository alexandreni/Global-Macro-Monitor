"""Data layer: every network call lives here, cached with st.cache_data."""
from __future__ import annotations

import io
import json
import re
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

import numpy as np
import pandas as pd
import requests
import streamlit as st
import yfinance as yf

from core.analytics import _naive_index
from core.config import EUROSTAT_EA_GEOS, MACRO_ECONOMIES, OECD_ISO3, PMI_SURVEYS

UA = {"User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                     "(KHTML, like Gecko) Chrome/124.0 Safari/537.36")}
TIMEOUT = 20


# --------------------------------------------------------------------------
# Yahoo Finance
# --------------------------------------------------------------------------
def _extract_close(raw: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    if raw is None or raw.empty:
        return pd.DataFrame()
    if isinstance(raw.columns, pd.MultiIndex):
        lvl0 = raw.columns.get_level_values(0)
        close = raw["Close"] if "Close" in lvl0 else raw.xs("Close", axis=1, level=1)
    else:
        close = raw[["Close"]].rename(columns={"Close": tickers[0]})
    close = close.dropna(how="all")
    return close.loc[:, close.notna().any()]


@st.cache_data(ttl=900, show_spinner=False)
def yf_close(tickers: tuple[str, ...], period: str | None = "1y", interval: str = "1d",
             start: str | None = None, adjusted: bool = False) -> pd.DataFrame:
    """Wide frame of close prices (one column per ticker)."""
    kwargs = dict(interval=interval, auto_adjust=adjusted, progress=False,
                  threads=True, group_by="column")
    if start:
        kwargs["start"] = start
    else:
        kwargs["period"] = period
    raw = yf.download(list(tickers), **kwargs)
    close = _extract_close(raw, list(tickers))
    if interval.endswith("d") or interval.endswith("wk") or interval.endswith("mo"):
        close = _naive_index(close)
    return close


def _info_one(ticker: str) -> dict:
    try:
        info = yf.Ticker(ticker).info or {}
    except Exception:
        info = {}
    return {
        "ticker": ticker,
        "pe": info.get("trailingPE"),
        "fwd_pe": info.get("forwardPE"),
        "currency": info.get("currency"),
        "sector": info.get("sector"),
        "mcap_info": info.get("marketCap"),
    }


@st.cache_data(ttl=12 * 3600, show_spinner=False)
def yf_fundamentals(tickers: tuple[str, ...], workers: int = 12) -> pd.DataFrame:
    """P/E, currency, sector for many tickers (threaded Ticker.info calls)."""
    with ThreadPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(_info_one, tickers))
    return pd.DataFrame(rows).set_index("ticker")


def _mcap_one(ticker: str):
    t = yf.Ticker(ticker)
    try:
        v = float(t.fast_info["market_cap"])
        if v > 0:
            return ticker, v
    except Exception:
        pass
    try:  # fast_info misses some listings (e.g. ML.PA): fall back to the full quote
        info = t.info
        mcap = info.get("marketCap")
        if not mcap:  # Yahoo sometimes reports 0: rebuild from shares x price
            px_ = (info.get("currentPrice") or info.get("regularMarketPrice")
                   or info.get("previousClose"))
            mcap = (info.get("sharesOutstanding") or 0) * (px_ or 0)
        return ticker, float(mcap) if mcap else np.nan
    except Exception:
        return ticker, np.nan


@st.cache_data(ttl=12 * 3600, show_spinner=False)
def yf_market_caps(tickers: tuple[str, ...], workers: int = 12) -> pd.Series:
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return pd.Series(dict(ex.map(_mcap_one, tickers)), dtype=float)


COMPANY_FIELDS = ["longName", "shortName", "symbol", "country", "sector", "industry",
                  "longBusinessSummary", "website", "currency", "exchange", "fullExchangeName",
                  "quoteType", "marketCap", "trailingEps", "forwardEps", "trailingPE",
                  "forwardPE", "fullTimeEmployees", "beta", "dividendYield",
                  "fiftyTwoWeekLow", "fiftyTwoWeekHigh", "financialCurrency",
                  "sharesOutstanding", "enterpriseValue", "dividendRate", "payoutRatio",
                  "targetMeanPrice", "recommendationKey", "numberOfAnalystOpinions",
                  "earningsGrowth", "revenueGrowth", "targetMedianPrice", "targetHighPrice",
                  "targetLowPrice", "recommendationMean"]


@st.cache_data(ttl=3600, show_spinner=False)
def yf_company(ticker: str) -> tuple[dict, pd.Series]:
    """Company profile + key stats (Yahoo Ticker.info) and ~2Y of daily closes."""
    t = yf.Ticker(ticker)
    try:
        info = t.info or {}
    except Exception:
        info = {}
    hist = t.history(period="2y", interval="1d", auto_adjust=False)
    close = _naive_index(hist["Close"]).dropna() if not hist.empty else pd.Series(dtype=float)
    return {k: info.get(k) for k in COMPANY_FIELDS}, close


# --------------------------------------------------------------------------
# Equity universes
# --------------------------------------------------------------------------
@st.cache_data(ttl=6 * 3600, show_spinner=False)
def global_mcap_universe() -> pd.DataFrame:
    """Every listed company ranked by USD market cap (companiesmarketcap.com)."""
    r = requests.get("https://companiesmarketcap.com/?download=csv", headers=UA, timeout=TIMEOUT)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text))
    cols = {}
    for c in df.columns:
        lc = c.lower()
        if lc.startswith("rank"):
            cols[c] = "rank"
        elif lc == "name":
            cols[c] = "name"
        elif lc == "symbol":
            cols[c] = "ticker"
        elif "marketcap" in lc.replace(" ", ""):
            cols[c] = "mcap_usd"
        elif lc.startswith("price"):
            cols[c] = "price_usd"
        elif lc.startswith("country"):
            cols[c] = "country"
    df = df.rename(columns=cols)
    df["mcap_usd"] = pd.to_numeric(df["mcap_usd"], errors="coerce")
    df = df.dropna(subset=["ticker", "mcap_usd"]).sort_values("mcap_usd", ascending=False)
    df = df.drop_duplicates("ticker").reset_index(drop=True)
    df["rank"] = np.arange(1, len(df) + 1)
    return df


# Wikipedia rejects spoofed browser User-Agents (403/429): use a descriptive one.
WIKI_UA = {"User-Agent": "GlobalMacroMonitor/1.0 (personal dashboard; python-requests)"}


def _wiki_tables(page: str) -> list[pd.DataFrame]:
    r = requests.get(f"https://en.wikipedia.org/wiki/{page}", headers=WIKI_UA, timeout=TIMEOUT)
    r.raise_for_status()
    return pd.read_html(io.StringIO(r.text), flavor="lxml")


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def cac40_constituents() -> pd.DataFrame:
    for t in _wiki_tables("CAC_40"):
        if {"Company", "Sector", "Ticker"} <= set(map(str, t.columns)):
            return pd.DataFrame({"ticker": t["Ticker"].astype(str).str.strip(),
                                 "name": t["Company"], "sector": t["Sector"]})
    raise ValueError("CAC 40 composition table not found on Wikipedia")


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def spx_constituents() -> pd.DataFrame:
    t = _wiki_tables("List_of_S%26P_500_companies")[0]
    df = pd.DataFrame({
        "ticker": t["Symbol"].astype(str).str.replace(".", "-", regex=False),
        "name": t["Security"],
        "sector": t["GICS Sector"],
    })
    return df


# Xtrackers STOXX Europe 600 UCITS ETF (physical replication): daily holdings export
STOXX600_HOLDINGS_URL = ("https://etf.dws.com/etfdata/export/GBR/ENG/excel/product/"
                         "constituent/LU0328475792/")
_SECONDARY_EXCHANGES = {"FRA", "STU", "BER", "DUS", "MUN", "HAM", "PNK", "NMS", "NYQ", "NGM"}


@st.cache_data(ttl=7 * 24 * 3600, show_spinner=False)
def yahoo_symbol_for_isin(isin: str) -> dict:
    """Primary-listing Yahoo symbol (+ short name, sector) for an ISIN, via Yahoo search."""
    try:
        quotes = yf.Search(isin, max_results=8, news_count=0).quotes or []
    except Exception:
        quotes = []
    equities = [q for q in quotes if q.get("quoteType") == "EQUITY" and q.get("symbol")]
    primary = [q for q in equities if q.get("exchange") not in _SECONDARY_EXCHANGES]
    q = (primary or equities or [{}])[0]
    return {"ticker": q.get("symbol"), "short_name": q.get("longname") or q.get("shortname"),
            "yahoo_sector": q.get("sector")}


# Yahoo (Morningstar) sector names -> ICB names used in the ETF holdings file
_YAHOO_TO_ICB = {"Financial Services": "Financials", "Healthcare": "Health Care",
                 "Consumer Defensive": "Consumer Staples",
                 "Consumer Cyclical": "Consumer Discretionary",
                 "Communication Services": "Telecommunications"}


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def stoxx600_constituents(workers: int = 12) -> pd.DataFrame:
    """STOXX Europe 600 members from the Xtrackers ETF holdings (name, ISIN, country,
    sector, index weight), mapped ISIN -> Yahoo ticker."""
    r = requests.get(STOXX600_HOLDINGS_URL, headers=UA, timeout=TIMEOUT * 2)
    r.raise_for_status()
    raw = pd.read_excel(io.BytesIO(r.content), header=None)
    hdr = raw.index[raw.iloc[:, 1].astype(str).str.strip() == "Name"][0]
    df = raw.iloc[hdr + 1:].set_axis(raw.iloc[hdr].astype(str).str.strip(), axis=1)
    df = df[df["Type of Security"] == "Equities"].copy()
    df["weight"] = pd.to_numeric(df["Weighting"], errors="coerce")
    df = df[df["weight"] > 0]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        looked = pd.DataFrame(list(ex.map(yahoo_symbol_for_isin, df["ISIN"])), index=df.index)
    df = pd.concat([df, looked], axis=1).dropna(subset=["ticker"])
    sector = df["Industry Classification"].astype(str).replace({"unknown": np.nan, "-": np.nan})
    return pd.DataFrame({
        "ticker": df["ticker"],
        "name": df["short_name"].fillna(df["Name"].astype(str).str.title()),
        "sector": sector.fillna(df["yahoo_sector"].replace(_YAHOO_TO_ICB)).fillna("Other"),
        "country": df["Country"],
        "weight": df["weight"],
    }).drop_duplicates("ticker").reset_index(drop=True)


YAHOO_QUOTE_URL = "https://query1.finance.yahoo.com/v7/finance/quote"
QUOTE_FIELDS = ("forwardPE", "trailingPE", "marketCap", "currency", "priceToBook")


@st.cache_data(ttl=12 * 3600, show_spinner=False)
def yf_quotes(tickers: tuple[str, ...], chunk: int = 150) -> pd.DataFrame:
    """Batch Yahoo quotes (forward / trailing P/E, market cap): ~150 symbols per request,
    via yfinance's authenticated session – far fewer calls than one Ticker.info each.
    Raises if nothing comes back, so a rate-limited attempt is not cached."""
    from yfinance.data import YfData
    yd = YfData()
    rows = []
    for i in range(0, len(tickers), chunk):
        part = tickers[i:i + chunk]
        j = yd.get_raw_json(YAHOO_QUOTE_URL, params={"symbols": ",".join(part),
                                                     "fields": ",".join(QUOTE_FIELDS)})
        rows += (j.get("quoteResponse") or {}).get("result") or []
    if not rows:
        raise ValueError("Yahoo quote endpoint returned no data")
    df = pd.DataFrame(rows).drop_duplicates("symbol").set_index("symbol")
    return df.reindex(columns=list(QUOTE_FIELDS))


# Nikkei industrial classification (36 industries) -> GICS sector
NIKKEI_TO_GICS = {
    "Electric Machinery": "Information Technology", "Precision Instruments": "Health Care",
    "Information and Communications": "Communication Services", "Pharmaceuticals": "Health Care",
    "Chemicals": "Materials", "Nonferrous Metals": "Materials", "Glass & Ceramics": "Materials",
    "Steel": "Materials", "Pulp & Paper": "Materials", "Machinery": "Industrials",
    "Construction": "Industrials", "Services": "Industrials", "Railway & Bus": "Industrials",
    "Trading Companies": "Industrials", "Marine Transport": "Industrials",
    "Land Transport": "Industrials", "Air Transport": "Industrials",
    "Shipbuilding": "Industrials", "Retail": "Consumer Discretionary",
    "Automobiles & Auto parts": "Consumer Discretionary", "Rubber": "Consumer Discretionary",
    "Textiles & Apparel": "Consumer Discretionary", "Other Manufacturing": "Consumer Discretionary",
    "Foods": "Consumer Staples", "Fishery": "Consumer Staples", "Banking": "Financials",
    "Insurance": "Financials", "Securities": "Financials", "Other Financial Services": "Financials",
    "Real Estate": "Real Estate", "Electric Power": "Utilities", "Gas": "Utilities",
    "Petroleum": "Energy", "Mining": "Energy",
}


@st.cache_data(ttl=12 * 3600, show_spinner=False)
def constituent_valuations(index: str) -> pd.DataFrame:
    """ticker, sector, weight, fwd_pe for the S&P 500 ("SPX", weight = market cap), the
    Stoxx Europe 600 ("SXXP", weight = index weight) or the Nikkei 225 ("N225", Nikkei
    industries mapped to GICS, weight = market cap). Forward P/E from Yahoo quotes."""
    if index == "SPX":
        cons = spx_constituents()
    elif index == "SXXP":
        cons = stoxx600_constituents()
    elif index == "N225":
        cons = index_members("N225")
        cons = cons.assign(sector=cons["sector"].map(NIKKEI_TO_GICS))
    else:
        raise ValueError(f"no free constituent list for {index}")
    q = yf_quotes(tuple(cons["ticker"]))
    df = cons.drop(columns=["weight"] if index == "N225" else []).merge(
        q[["forwardPE", "marketCap"]], left_on="ticker", right_index=True,
        how="left").rename(columns={"forwardPE": "fwd_pe"})
    if index in ("SPX", "N225"):
        df["weight"] = pd.to_numeric(df["marketCap"], errors="coerce")
    return df[["ticker", "sector", "weight", "fwd_pe"]]


# --------------------------------------------------------------------------
# Index members for the Equity › Overview constituents table / heatmaps
# --------------------------------------------------------------------------
NIKKEI_WEIGHTS_URL = ("https://indexes.nikkei.co.jp/en/nkave/archives/file/"
                      "nikkei_stock_average_weight_en.csv")
NASDAQ100_URL = "https://api.nasdaq.com/api/quote/list-type/nasdaq100"


def _wiki_members(page: str, ticker_col: str, name_col: str, sector_col: str) -> pd.DataFrame:
    for t in _wiki_tables(page):
        cols = {str(c): c for c in t.columns}
        sec = next((cols[c] for c in cols if c.startswith(sector_col)), None)
        if ticker_col in cols and name_col in cols and sec is not None and len(t) >= 20:
            return pd.DataFrame({"ticker": t[cols[ticker_col]].astype(str).str.strip(),
                                 "name": t[cols[name_col]].astype(str),
                                 "sector": t[sec].astype(str)})
    raise ValueError(f"constituents table not found on Wikipedia page {page}")


def _nasdaq100() -> pd.DataFrame:
    r = requests.get(NASDAQ100_URL, headers={**UA, "Accept": "application/json"}, timeout=TIMEOUT)
    r.raise_for_status()
    rows = r.json()["data"]["data"]["rows"]
    df = pd.DataFrame({"ticker": [x["symbol"].replace(".", "-") for x in rows],
                       "name": [re.sub(r"\s+(Common Stock|Class [A-C].*|Ordinary Shares.*|"
                                       r"American Depositary.*)$", "", x["companyName"])
                                for x in rows]})
    try:  # GICS sector from the S&P 500 list, Yahoo search for the rest
        spx = spx_constituents().set_index("ticker")["sector"]
    except Exception:
        spx = pd.Series(dtype=object)
    df["sector"] = df["ticker"].map(spx)
    for i in df.index[df["sector"].isna()]:
        df.loc[i, "sector"] = yahoo_symbol_for_isin(df.loc[i, "ticker"]).get("yahoo_sector")
    df["sector"] = df["sector"].fillna("Other")
    return df


def _nikkei225() -> pd.DataFrame:
    r = requests.get(NIKKEI_WEIGHTS_URL, headers=UA, timeout=TIMEOUT)
    r.raise_for_status()
    try:
        text = r.content.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = r.content.decode("cp1252", errors="replace")
    df = pd.read_csv(io.StringIO(text))
    return pd.DataFrame({
        "ticker": df["Code"].astype(str).str.strip() + ".T",
        "name": df["Company Name"].astype(str).str.title(),
        "sector": df["Nikkei Industrial Classification"].astype(str),
        "weight": pd.to_numeric(df["Weight"].astype(str).str.rstrip("%"), errors="coerce"),
    })


def _hang_seng() -> pd.DataFrame:
    df = _wiki_members("Hang_Seng_Index", "Ticker", "Name", "Sub-index")
    code = df["ticker"].str.extract(r"(\d+)")[0]
    return df.assign(ticker=code.str.zfill(4) + ".HK").dropna(subset=["ticker"])


def _ftse100() -> pd.DataFrame:
    df = _wiki_members("FTSE_100_Index", "Ticker", "Company", "FTSE industry")
    t = df["ticker"].str.rstrip(".").str.replace(".", "-", regex=False)
    return df.assign(ticker=t + ".L")


def _suffixed(page: str, name_col: str, sector_col: str, sfx: str) -> pd.DataFrame:
    df = _wiki_members(page, "Ticker", name_col, sector_col)
    t = df["ticker"].where(df["ticker"].str.contains(r"\."), df["ticker"] + sfx)
    return df.assign(ticker=t)


INDEX_MEMBERS = {
    "SPX": spx_constituents,
    "NDX": _nasdaq100,
    "SXXP": stoxx600_constituents,
    "CAC": cac40_constituents,
    "DAX": lambda: _suffixed("DAX", "Company", "Prime Standard", ".DE"),
    "UKX": _ftse100,
    "FTSEMIB": lambda: _suffixed("FTSE_MIB", "Company", "ICB Sector", ".MI"),
    "IBEX": lambda: _suffixed("IBEX_35", "Company", "Sector", ".MC"),
    "N225": _nikkei225,
    "HSI": _hang_seng,
}


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def index_members(code: str) -> pd.DataFrame:
    """ticker (Yahoo), name, sector [, weight] of an index (keys of INDEX_MEMBERS)."""
    df = INDEX_MEMBERS[code]()
    df = df[df["ticker"].str.len() > 0].drop_duplicates("ticker").reset_index(drop=True)
    if df.empty:
        raise ValueError(f"no members for {code}")
    return df


YAHOO_SPARK_URL = "https://query1.finance.yahoo.com/v7/finance/spark"


def _spark_chunk(args) -> list[dict]:
    from yfinance.data import YfData
    symbols, rng, interval = args
    try:
        j = YfData().get_raw_json(YAHOO_SPARK_URL, params={
            "symbols": ",".join(symbols), "range": rng, "interval": interval})
    except Exception:
        return []
    out = []
    for r in (j.get("spark") or {}).get("result") or []:
        try:
            resp = r["response"][0]
            meta = resp["meta"]
            closes = resp["indicators"]["quote"][0]["close"]
            ts = resp.get("timestamp") or []
        except (KeyError, IndexError, TypeError):
            continue
        pts = [(t, c) for t, c in zip(ts, closes) if c is not None]
        out.append({
            "ticker": r.get("symbol"), "short_name": meta.get("shortName") or meta.get("longName"),
            "currency": meta.get("currency"), "last": meta.get("regularMarketPrice"),
            "prev": meta.get("chartPreviousClose") or meta.get("previousClose"),
            "chg": meta.get("regularMarketChangePercent"),
            "time": pd.to_datetime(meta.get("regularMarketTime"), unit="s", utc=True)
            if meta.get("regularMarketTime") else pd.NaT,
            "tz": meta.get("exchangeTimezoneName"),
            "ts": [p[0] for p in pts], "close": [p[1] for p in pts]})
    return out


@st.cache_data(ttl=300, show_spinner=False)
def yf_spark(tickers: tuple[str, ...], rng: str = "1d", interval: str = "5m") -> pd.DataFrame:
    """Intraday sparkline + last / previous close / 1D % for many symbols (Yahoo spark
    endpoint, 20 symbols per request, threaded). Raises if nothing comes back."""
    chunks = [(tickers[i:i + 20], rng, interval) for i in range(0, len(tickers), 20)]
    with ThreadPoolExecutor(max_workers=6) as ex:
        rows = [row for part in ex.map(_spark_chunk, chunks) for row in part]
    if not rows:
        raise ValueError("Yahoo spark endpoint returned no data")
    return pd.DataFrame(rows).drop_duplicates("ticker").set_index("ticker")


@st.cache_data(ttl=3600, show_spinner=False)
def symbol_search(query: str, limit: int = 10) -> list[dict]:
    """Equity › Watch-list search: stocks, ETFs, ETCs, crypto by name or ticker (Yahoo
    search), each mapped to its TradingView symbol. Hits that TradingView cannot chart
    (unknown exchange, indices without a mapping) are dropped."""
    from core.watchlist import yahoo_to_tv
    hits = yf.Search(query, max_results=limit * 2, news_count=0, lists_count=0,
                     include_cb=False, recommended=0, enable_fuzzy_query=True).quotes
    out = []
    for h in hits:
        tv = yahoo_to_tv(h.get("symbol") or "", h.get("exchange") or "",
                         h.get("quoteType") or "")
        if not tv:
            continue
        out.append({"tv": tv, "yahoo": h["symbol"],
                    "name": " ".join((h.get("shortname") or h.get("longname") or "").split()),
                    "exch": "Crypto" if h.get("quoteType") == "CRYPTOCURRENCY"
                    else h.get("exchDisp") or tv.partition(":")[0],
                    "type": h.get("typeDisp") or h.get("quoteType") or ""})
    return out[:limit]


# --------------------------------------------------------------------------
# Company financial statements (Equity › Screener)
# --------------------------------------------------------------------------
@st.cache_data(ttl=6 * 3600, show_spinner=False)
def yf_recommendations(ticker: str) -> pd.DataFrame:
    """Analyst rating breakdown (strongBuy … strongSell) for the current and past 3 months."""
    try:
        df = yf.Ticker(ticker).recommendations_summary
        return df if isinstance(df, pd.DataFrame) else pd.DataFrame()
    except Exception:
        return pd.DataFrame()


_STATEMENTS = (("income", "income_stmt"), ("balance", "balance_sheet"), ("cashflow", "cashflow"))
_STATEMENTS_Q = (("income_q", "quarterly_income_stmt"), ("balance_q", "quarterly_balance_sheet"),
                 ("cashflow_q", "quarterly_cashflow"))


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def yf_financials(ticker: str) -> dict[str, pd.DataFrame]:
    """Annual + quarterly income statement, balance sheet and cash-flow statement
    (Yahoo fundamentals timeseries). Rows = line items, columns = period ends (ascending)."""
    return _financials_raw(ticker, quarterly=True)


def _financials_raw(ticker: str, quarterly: bool = True) -> dict[str, pd.DataFrame]:
    """Uncached statement download (thread-safe: used by peer_financials' workers)."""
    t = yf.Ticker(ticker)
    out = {}
    for key, attr in _STATEMENTS + (_STATEMENTS_Q if quarterly else ()):
        try:
            df = getattr(t, attr)
            df = df if isinstance(df, pd.DataFrame) else pd.DataFrame()
        except Exception:
            df = pd.DataFrame()
        if not df.empty:
            df = df.apply(pd.to_numeric, errors="coerce")
            df.columns = pd.to_datetime(df.columns)
            df = df.loc[:, df.notna().sum() > 2].sort_index(axis=1)
        out[key] = df
    return out


def _screener_value(field: str, label: str) -> str | None:
    """Yahoo screener spelling of a sector / industry name ('Banks - Diversified' is
    'Banks—Diversified' in the screener), None if unknown."""
    from yfinance.const import EQUITY_SCREENER_EQ_MAP
    vv = EQUITY_SCREENER_EQ_MAP.get(field, {})
    vals = set().union(*vv.values()) if isinstance(vv, dict) else set(vv)
    norm = lambda s: re.sub(r"\s*[—–-]\s*", "-", s).strip().lower()  # noqa: E731
    return next((v for v in vals if norm(v) == norm(label)), None)


def _screen_symbols(field: str, value: str, pages: int = 4) -> list[str]:
    from yfinance import EquityQuery as Q
    q = Q("and", [Q("eq", [field, value]), Q("gt", ["intradaymarketcap", 3e8])])
    syms: list[str] = []
    for page in range(pages):
        r = yf.screen(q, sortField="intradaymarketcap", sortAsc=False, size=250,
                      offset=250 * page)
        syms += [x.get("symbol") for x in r.get("quotes", []) if x.get("symbol")]
        if 250 * (page + 1) >= (r.get("total") or 0):
            break
    return syms


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def industry_peers(industry: str, sector: str, exclude: str, n: int = 10) -> dict:
    """Largest listed companies of the same Yahoo industry worldwide.
    The Yahoo screener lists every listing (ADRs, CEDEARs, secondary lines) with market
    caps in local currency, so its symbols are matched against the global USD market-cap
    ranking (primary listings) and the n largest are kept. Falls back to the sector when
    the industry has fewer than 4 ranked members.
    Returns {'level': 'industry' | 'sector', 'name': str, 'peers': [(ticker, name), …]}."""
    uni = global_mcap_universe()
    ranked = uni[["ticker", "name"]]
    for level, label in (("industry", industry), ("sector", sector)):
        val = _screener_value(level, label) if label else None
        if not val:
            continue
        try:
            syms = set(_screen_symbols(level, val))
        except Exception:
            continue
        hit = ranked[ranked["ticker"].isin(syms) & (ranked["ticker"] != exclude)]
        if len(hit) >= 4:
            return {"level": level, "name": label,
                    "peers": list(hit.head(n).itertuples(index=False, name=None))}
    return {"level": "none", "name": industry or sector or "", "peers": []}


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def peer_financials(tickers: tuple[str, ...], workers: int = 8) -> dict[str, dict]:
    """Annual statements of several companies (threaded). Failed downloads are left out."""
    def one(tk):
        try:
            return tk, _financials_raw(tk, quarterly=False)
        except Exception:
            return tk, None
    with ThreadPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(one, tickers))
    return {tk: f for tk, f in res if f and not f["income"].empty}


@st.cache_data(ttl=3600, show_spinner=False)
def fx_rate(base: str, quote: str) -> float:
    """Units of `quote` per 1 `base` (Yahoo FX), NaN if unavailable. GBp/ZAc/ILA handled."""
    scale = 1.0
    for minor, major in (("GBp", "GBP"), ("GBX", "GBP"), ("ZAc", "ZAR"), ("ILA", "ILS")):
        if base == minor:
            base, scale = major, 0.01
    if base == quote:
        return scale
    try:
        s = yf_close((f"{base}{quote}=X",), period="5d", interval="1d")
        return float(s.iloc[:, 0].dropna().iloc[-1]) * scale
    except Exception:
        return np.nan


def ytd_start() -> str:
    today = date.today()
    return str(min(date(today.year - 1, 12, 15), today - timedelta(days=45)))


# --------------------------------------------------------------------------
# Power: European day-ahead spot prices (Fraunhofer ISE Energy-Charts, free, no key)
# --------------------------------------------------------------------------
@st.cache_data(ttl=6 * 3600, show_spinner=False)
def power_dayahead(bzn: str, days: int = 400) -> pd.Series:
    """Daily average day-ahead price (EUR/MWh) of one bidding zone (e.g. 'DE-LU', 'FR').
    The API is rate-limited (HTTP 429): one retry after a short pause."""
    import time
    end = date.today() + timedelta(days=1)          # includes tomorrow's auction if out
    params = {"bzn": bzn, "start": str(end - timedelta(days=days)), "end": str(end)}
    for attempt in range(3):
        r = requests.get("https://api.energy-charts.info/price", params=params, timeout=40)
        if r.status_code != 429:
            break
        time.sleep(3 * (attempt + 1))
    r.raise_for_status()
    js = r.json()
    s = pd.Series(js["price"], index=pd.to_datetime(js["unix_seconds"], unit="s", utc=True),
                  dtype=float)
    s = s.tz_convert("Europe/Berlin").dropna()
    daily = s.groupby(s.index.date).mean()
    daily.index = pd.to_datetime(daily.index)
    return daily.rename(bzn)


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def power_prices(bzns: tuple[str, ...], days: int = 400) -> dict[str, pd.Series]:
    """power_dayahead for several zones, spaced out to stay under the API rate limit.
    Zones that fail are left out (and retried on the next cache refresh)."""
    import time
    out = {}
    for i, bzn in enumerate(bzns):
        if i:
            time.sleep(1.2)
        try:
            out[bzn] = power_dayahead(bzn, days)
        except Exception:
            continue
    if not out:
        raise RuntimeError("Energy-Charts unavailable")
    return out


# --------------------------------------------------------------------------
# Rates
# --------------------------------------------------------------------------
@st.cache_data(ttl=3600, show_spinner=False)
def fred_series(series_id: str, start: str = "2000-01-01") -> pd.Series:
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}&cosd={start}"
    # NB: FRED tarpits requests carrying a spoofed browser User-Agent (the
    # connection hangs until timeout); requests' default UA is answered at once.
    r = requests.get(url, timeout=TIMEOUT)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text))
    df.columns = ["date", "value"]
    s = pd.Series(pd.to_numeric(df["value"], errors="coerce").values,
                  index=pd.to_datetime(df["date"]), name=series_id)
    return s.dropna()


@st.cache_data(ttl=3600, show_spinner=False)
def ecb_estr(start: str = "2019-10-01") -> pd.Series:
    url = ("https://data-api.ecb.europa.eu/service/data/EST/B.EU000A2X2A25.WT"
           f"?format=csvdata&startPeriod={start}")
    r = requests.get(url, headers=UA, timeout=TIMEOUT)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text))
    s = pd.Series(df["OBS_VALUE"].astype(float).values,
                  index=pd.to_datetime(df["TIME_PERIOD"]), name="ESTR")
    return s.sort_index()


def _find_boj_values(obj):
    """Walk the BoJ API JSON until we find the dates / values arrays."""
    if isinstance(obj, dict):
        if "SURVEY_DATES" in obj and "VALUES" in obj:
            return obj["SURVEY_DATES"], obj["VALUES"]
        for v in obj.values():
            hit = _find_boj_values(v)
            if hit:
                return hit
    elif isinstance(obj, list):
        for v in obj:
            hit = _find_boj_values(v)
            if hit:
                return hit
    return None


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def ecb_sdw(flow: str, key: str, start: str = "2010") -> pd.Series:
    """Any ECB Data Portal series (e.g. flow 'SPF', key 'Q.U2.HICP.POINT.LT.Q.AVG')."""
    url = f"https://data-api.ecb.europa.eu/service/data/{flow}/{key}"
    r = requests.get(url, params={"format": "csvdata", "startPeriod": start}, timeout=TIMEOUT)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text))
    return _clean(pd.Series(pd.to_numeric(df["OBS_VALUE"], errors="coerce").values,
                            index=_period_index(df["TIME_PERIOD"])))


@st.cache_data(ttl=3600, show_spinner=False)
def boj_tona(start_yyyymm: str = "202001") -> pd.Series:
    """Uncollateralized overnight call rate (TONA) from the BoJ time-series API."""
    url = ("https://www.stat-search.boj.or.jp/api/v1/getDataCode"
           f"?format=json&lang=en&db=FM01&code=STRDCLUCON&startDate={start_yyyymm}")
    r = requests.get(url, headers=UA, timeout=TIMEOUT)
    r.raise_for_status()
    hit = _find_boj_values(r.json())
    if not hit:
        raise ValueError("Unexpected BoJ API payload")
    dates, values = hit
    s = pd.Series(pd.to_numeric(values, errors="coerce"),
                  index=pd.to_datetime([str(d) for d in dates], format="%Y%m%d"),
                  name="TONA")
    return s.dropna().sort_index()


@st.cache_data(ttl=3600, show_spinner=False)
def snb_saron(start: str = "2015-01-01") -> pd.Series:
    """Daily SARON fixing (%) from the SNB data portal (cube snbgwdzid)."""
    url = f"https://data.snb.ch/api/cube/snbgwdzid/data/csv/en?fromDate={start}"
    r = requests.get(url, headers=UA, timeout=TIMEOUT)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text.lstrip("﻿")), sep=";", skiprows=3)
    df = df[df["D0"] == "SARON"]
    s = pd.Series(pd.to_numeric(df["Value"], errors="coerce").values,
                  index=pd.to_datetime(df["Date"]), name="SARON")
    return s.dropna().sort_index()


EURIBOR_TENORS = {"Euribor 1 week": "1W", "Euribor 1 month": "1M", "Euribor 3 months": "3M",
                  "Euribor 6 months": "6M", "Euribor 12 months": "12M"}


@st.cache_data(ttl=3600, show_spinner=False)
def euribor_daily() -> tuple[pd.DataFrame, str]:
    """(last ~5 daily Euribor fixings in %, source site): rows = dates (newest last),
    cols = 1W..12M.
    Euribor is published by EMMI with a 24h delay for free use; scraped from
    euribor-rates.eu, falling back on global-rates.com."""
    last_err = None
    for url, dayfirst in (("https://www.euribor-rates.eu/en/current-euribor-rates/", True),
                          ("https://www.global-rates.com/en/interest-rates/euribor/", False)):
        try:
            r = requests.get(url, headers=UA, timeout=TIMEOUT)
            r.raise_for_status()
            for tb in pd.read_html(io.StringIO(r.text)):
                first = tb.columns[0]
                if not tb[first].astype(str).str.contains("Euribor 3 months").any():
                    continue
                tb = tb.set_index(first)
                tb = tb.loc[tb.index.isin(EURIBOR_TENORS)].rename(index=EURIBOR_TENORS)
                tb = tb.apply(lambda c: pd.to_numeric(
                    c.astype(str).str.replace("%", "").str.strip(), errors="coerce"))
                tb.columns = pd.to_datetime(tb.columns, dayfirst=dayfirst, errors="coerce")
                out = tb.T.sort_index()
                out = out[out.index.notna()]
                cols = [t for t in EURIBOR_TENORS.values() if t in out]
                return out[cols], url.split("/")[2].removeprefix("www.")
        except Exception as e:  # try the next site
            last_err = e
    raise RuntimeError(f"Euribor unavailable: {last_err}")


@st.cache_data(ttl=3600, show_spinner=False)
def ecb_yield_curve(tenors: tuple[str, ...], start: str, curve: str = "G_N_A",
                    kind: str = "PY") -> pd.DataFrame:
    """ECB euro-area government yield curve (daily, %), one column per tenor label
    ('1Y', '2Y', ...). curve G_N_A = AAA-rated issuers; kind PY = par yield, SR = spot."""
    keys = "+".join(f"{kind}_{t}" for t in tenors)
    url = (f"https://data-api.ecb.europa.eu/service/data/YC/B.U2.EUR.4F.{curve}.SV_C_YM.{keys}"
           f"?format=csvdata&startPeriod={start}")
    r = requests.get(url, headers=UA, timeout=TIMEOUT)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text), usecols=["DATA_TYPE_FM", "TIME_PERIOD", "OBS_VALUE"])
    df["tenor"] = df["DATA_TYPE_FM"].str.replace(f"{kind}_", "", regex=False)
    wide = df.pivot(index="TIME_PERIOD", columns="tenor", values="OBS_VALUE")
    wide.index = pd.to_datetime(wide.index)
    return wide[[t for t in tenors if t in wide]].sort_index()


def overnight_rate_series() -> dict[str, tuple[pd.Series, str]]:
    """{name: (series in %, source label)} with fallbacks."""
    out = {}
    attempts = {
        "€STR": [(lambda: ecb_estr(), "ECB Data Portal"),
                 (lambda: fred_series("ECBESTRVOLWGTTRMDMNRT", "2019-10-01"), "FRED")],
        "SOFR": [(lambda: fred_series("SOFR", "2018-04-01"), "FRED / NY Fed")],
        "SONIA": [(lambda: fred_series("IUDSOIA", "2015-01-01"), "FRED / BoE")],
        "TONAR": [(lambda: boj_tona(), "Bank of Japan API"),
                  (lambda: fred_series("IRSTCI01JPM156N", "2015-01-01"),
                   "FRED / OECD (monthly avg.)")],
        "SARON": [(lambda: snb_saron(), "SNB Data Portal"),
                  (lambda: fred_series("IRSTCI01CHM156N", "2015-01-01"),
                   "FRED / OECD (monthly avg.)")],
    }
    for name, fns in attempts.items():
        for fn, label in fns:
            try:
                s = fn()
                if not s.empty:
                    out[name] = (s, label)
                    break
            except Exception:
                continue
    return out


@st.cache_data(ttl=300, show_spinner=False)
def cnbc_quotes(symbols: tuple[str, ...]) -> pd.DataFrame:
    """Live quotes from CNBC's public quote web-service (used for govt yields)."""
    url = "https://quote.cnbc.com/quote-html-webservice/restQuote/symbolType/symbol"
    q = []
    for i in range(0, len(symbols), 40):          # keep each request URL short
        params = {"symbols": "|".join(symbols[i:i + 40]), "requestMethod": "itv",
                  "noform": "1", "partnerId": "2", "fund": "1", "exthrs": "1",
                  "output": "json", "events": "1"}
        r = requests.get(url, params=params, headers=UA, timeout=TIMEOUT)
        r.raise_for_status()
        chunk = r.json()["FormattedQuoteResult"]["FormattedQuote"]
        q += chunk if isinstance(chunk, list) else [chunk]

    def num(x):
        try:
            return float(str(x).replace("%", "").replace(",", "").replace("+", ""))
        except (TypeError, ValueError):
            return np.nan

    rows = []
    for item in q:
        last, prev = num(item.get("last")), num(item.get("previous_day_closing"))
        chg = last - prev if not np.isnan(prev) else num(item.get("change"))
        rows.append({"symbol": item.get("symbol"), "last": last, "chg": chg,
                     "time": item.get("last_time")})
    return pd.DataFrame(rows).set_index("symbol")


def _cnbc_bars(symbol: str, rng: str) -> pd.Series:
    url = f"https://ts-api.cnbc.com/harmony/app/charts/{rng}.json"
    r = requests.get(url, params={"symbol": symbol}, headers=UA, timeout=TIMEOUT)
    r.raise_for_status()
    bars = (r.json().get("barData") or {}).get("priceBars") or []
    if not bars:
        return pd.Series(dtype=float)
    idx = pd.to_datetime([b["tradeTime"][:8] for b in bars], format="%Y%m%d")
    vals = pd.to_numeric([b.get("close") for b in bars], errors="coerce")
    return _clean(pd.Series(vals, index=idx))


def _cnbc_history_one(symbol: str) -> tuple[str, pd.Series]:
    """Daily closes for ~3 years ('6M' chart) spliced onto weekly closes for ~15 years
    ('10Y' chart). CNBC's chart ranges return more history than their label says."""
    parts = []
    for rng in ("10Y", "6M"):
        try:
            parts.append(_cnbc_bars(symbol, rng))
        except Exception:
            continue
    if not parts:
        return symbol, pd.Series(dtype=float)
    s = pd.concat(parts)
    return symbol, s[~s.index.duplicated(keep="last")].sort_index()


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def cnbc_history(symbols: tuple[str, ...], workers: int = 8) -> dict[str, pd.Series]:
    """{symbol: close series} from CNBC's public chart service (used for govt yields)."""
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return dict(ex.map(_cnbc_history_one, symbols))


# --------------------------------------------------------------------------
# Global macro: generic fetchers
# --------------------------------------------------------------------------
_MONTHS = ["jan", "feb", "mar", "apr", "may", "jun",
           "jul", "aug", "sep", "oct", "nov", "dec"]


def _hist_start_year() -> int:
    """First year fetched for macro history: enough for a 10Y chart of YoY rates."""
    return date.today().year - 12


def _num(x) -> float:
    m = re.search(r"-?\d+(?:\.\d+)?", str(x).replace(",", ""))
    return float(m.group()) if m else np.nan


def _period_index(labels) -> pd.DatetimeIndex:
    """'2026-10' / '2026-Q3' -> first day of the period."""
    s = pd.Series([str(x) for x in labels])
    if s.str.contains("Q").any():
        return pd.DatetimeIndex(
            pd.PeriodIndex(s.str.replace("-", "", regex=False), freq="Q").to_timestamp())
    return pd.DatetimeIndex(pd.PeriodIndex(s, freq="M").to_timestamp())


def _clean(s: pd.Series) -> pd.Series:
    s = s.dropna().sort_index()
    return s[~s.index.duplicated(keep="last")]


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def eurostat(dataset: str, filters: tuple[tuple[str, str], ...],
             since: str | None = None) -> pd.DataFrame:
    """Eurostat dissemination API (JSON-stat 2.0) -> long frame: one column per
    dimension plus 'value'."""
    url = f"https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/{dataset}"
    params = [("format", "JSON"), ("lang", "EN"), *filters]
    if since:
        params.append(("sinceTimePeriod", since))
    r = requests.get(url, params=params, timeout=TIMEOUT * 2)
    r.raise_for_status()
    j = r.json()
    ids, sizes, values = j["id"], j["size"], j.get("value") or {}
    if isinstance(values, list):
        values = {i: v for i, v in enumerate(values) if v is not None}
    if not values:
        return pd.DataFrame(columns=[*ids, "value"])
    codes = []
    for d in ids:
        idx = j["dimension"][d]["category"]["index"]
        if isinstance(idx, list):
            idx = {code: pos for pos, code in enumerate(idx)}
        codes.append(np.array(sorted(idx, key=idx.get), dtype=object))
    coords = np.unravel_index(np.array([int(k) for k in values]), sizes)
    df = pd.DataFrame({d: codes[n][coords[n]] for n, d in enumerate(ids)})
    df["value"] = pd.to_numeric(pd.Series(list(values.values())), errors="coerce").values
    return df.dropna(subset=["value"])


def _es_series(sub: pd.DataFrame) -> pd.Series:
    if sub.empty:
        return pd.Series(dtype=float)
    return _clean(pd.Series(sub["value"].values, index=_period_index(sub["time"])))


def _es_euro_area(df: pd.DataFrame) -> pd.Series:
    """Euro-area series with the most recent observation among EUROSTAT_EA_GEOS."""
    best = pd.Series(dtype=float)
    for g in EUROSTAT_EA_GEOS:
        s = _es_series(df[df["geo"] == g])
        if len(s) and (best.empty or s.index[-1] > best.index[-1]):
            best = s
    return best


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def oecd_sdmx(flow: str, key: str, start: str) -> pd.DataFrame:
    """OECD Data Explorer SDMX REST API -> flat frame, one row per observation."""
    url = f"https://sdmx.oecd.org/public/rest/data/{flow}/{key}"
    params = {"startPeriod": start, "dimensionAtObservation": "AllDimensions",
              "format": "csvfile"}
    r = requests.get(url, params=params, timeout=60)
    r.raise_for_status()
    return pd.read_csv(io.StringIO(r.text))


def _oecd_series(df: pd.DataFrame, **match: str) -> pd.Series:
    mask = pd.Series(True, index=df.index)
    for col, val in match.items():
        mask &= df[col].astype(str) == val
    sub = df[mask]
    return _clean(pd.Series(pd.to_numeric(sub["OBS_VALUE"], errors="coerce").values,
                            index=_period_index(sub["TIME_PERIOD"])))


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def bis_cpi_yoy(area: str, start: str) -> pd.Series:
    """BIS long CPI series, year-on-year % (unit code 771). Headline only."""
    url = f"https://stats.bis.org/api/v1/data/WS_LONG_CPI/M.{area}.771"
    r = requests.get(url, params={"startPeriod": start, "format": "csv"}, timeout=TIMEOUT * 2)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text))
    return _clean(pd.Series(pd.to_numeric(df["OBS_VALUE"], errors="coerce").values,
                            index=_period_index(df["TIME_PERIOD"]), name=area))


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def te_latest(path: str, related: str | None = None) -> dict:
    """Latest + previous print of an indicator page on tradingeconomics.com.

    Reads the release-calendar table, or, if `related` is given, that row of the
    page's 'Related' / 'Components' table. Only used where no free API exists.
    """
    r = requests.get(f"https://tradingeconomics.com/{path}", headers=UA, timeout=TIMEOUT)
    r.raise_for_status()
    tables = pd.read_html(io.StringIO(r.text))
    if related:
        for t in tables:
            first = str(t.columns[0])
            if first in ("Related", "Components") and {"Last", "Previous", "Reference"} <= set(t.columns):
                hit = t[t[first].astype(str).str.strip().str.lower() == related.lower()]
                if len(hit):
                    row = hit.iloc[0]
                    return {"value": _num(row["Last"]), "previous": _num(row["Previous"]),
                            "period": pd.to_datetime(str(row["Reference"]), format="%b %Y")}
    else:
        for t in tables:
            if {"Calendar", "Actual", "Previous", "Reference.1"} <= set(t.columns):
                t = t[t["Actual"].notna()]
                if t.empty:
                    continue
                row = t.iloc[-1]
                released = pd.to_datetime(row["Calendar"])
                ref = str(row["Reference.1"]).strip().lower()
                if ref[:3] in _MONTHS:
                    month = _MONTHS.index(ref[:3]) + 1
                    year = released.year - (1 if month > released.month else 0)
                    period = pd.Timestamp(year, month, 1)
                elif re.match(r"q[1-4]", ref):
                    q = int(ref[1])
                    year = released.year - (1 if 3 * q - 2 > released.month else 0)
                    period = pd.Timestamp(year, 3 * q - 2, 1)
                else:                       # e.g. policy-rate decisions: no reference period
                    period = released.normalize()
                return {"value": _num(row["Actual"]), "previous": _num(row["Previous"]),
                        "period": period}
    raise ValueError(f"no data found on tradingeconomics.com/{path}")


@st.cache_data(ttl=3600, show_spinner=False)
def ff_calendar_month(month: str) -> pd.DataFrame:
    """One month ('nov.2026') of the forexfactory.com economic calendar, with actuals."""
    r = requests.get("https://www.forexfactory.com/calendar", params={"month": month},
                     headers=UA, timeout=TIMEOUT)
    r.raise_for_status()
    t = r.text
    i = t.index("calendarComponentStates[1]")
    j = t.index("days:", i) + len("days:")
    days, _ = json.JSONDecoder().raw_decode(t[j:].lstrip())
    rows = [{"name": e.get("prefixedName"), "actual": _num(e.get("actual")),
             "previous": _num(e.get("previous")),
             "released": pd.to_datetime(e.get("dateline"), unit="s")}
            for d in days for e in d.get("events", [])]
    return pd.DataFrame(rows, columns=["name", "actual", "previous", "released"])


def _first_ok(attempts) -> tuple[pd.Series, str]:
    for fn, label in attempts:
        try:
            s = fn()
            if s is not None and len(s.dropna()):
                return s.dropna(), label
        except Exception:
            continue
    return pd.Series(dtype=float), "unavailable"


# --------------------------------------------------------------------------
# Global macro: indicators
# --------------------------------------------------------------------------
_OECD_CPI = "OECD.SDD.TPS,DSD_PRICES@DF_PRICES_ALL,1.0"
_OECD_CPI18 = "OECD.SDD.TPS,DSD_PRICES_COICOP2018@DF_PRICES_C2018_ALL,1.0"
_OECD_QNA = "OECD.SDD.NAD,DSD_NAMAIN1@DF_QNA_EXPENDITURE_GROWTH_OECD,1.1"
_OECD_UNE = "OECD.SDD.TPS,DSD_LFS@DF_IALFS_UNE_M,1.0"
_EA_FR_GEOS = tuple(("geo", g) for g in (*EUROSTAT_EA_GEOS, "FR"))


def _yoy(index_level: pd.Series) -> pd.Series:
    s = _clean(index_level).asfreq("MS")
    return ((s / s.shift(12) - 1) * 100).dropna()


def _hicp(geo: str | None, coicop: str) -> pd.Series:
    """Eurostat HICP annual rate (ECOICOP v2 dataset, live since Feb 2026)."""
    df = eurostat("prc_hicp_minr",
                  (("unit", "RCH_A"), ("coicop18", "TOTAL"), ("coicop18", "TOT_X_NRG_FOOD"),
                   *_EA_FR_GEOS), f"{_hist_start_year()}-01")
    df = df[df["coicop18"] == coicop]
    return _es_euro_area(df) if geo is None else _es_series(df[df["geo"] == geo])


def _oecd_cpi(flow: str, iso3: str, expenditure: str, methodology: str = "N") -> pd.Series:
    df = oecd_sdmx(flow, f"{iso3}.M.{methodology}.CPI.PA._T+_TXCP01_NRG.N.GY",
                   f"{_hist_start_year()}-01")
    return _oecd_series(df, EXPENDITURE=expenditure)


def cpi_series() -> dict[str, dict[str, tuple[pd.Series, str]]]:
    """{economy: {"Headline"|"Core": (YoY % monthly series, source)}}."""
    y0, m0 = f"{_hist_start_year()}-01-01", f"{_hist_start_year()}-01"
    attempts = {
        ("Eurozone", "Headline"): [(lambda: _hicp(None, "TOTAL"), "Eurostat (HICP)")],
        ("Eurozone", "Core"): [(lambda: _hicp(None, "TOT_X_NRG_FOOD"), "Eurostat (HICP)")],
        ("China", "Headline"): [(lambda: _oecd_cpi(_OECD_CPI, "CHN", "_T"), "NBS via OECD"),
                                (lambda: bis_cpi_yoy("CN", m0), "NBS via BIS")],
        ("Japan", "Headline"): [(lambda: _oecd_cpi(_OECD_CPI18, "JPN", "_T"), "MIC via OECD"),
                                (lambda: bis_cpi_yoy("JP", m0), "MIC via BIS")],
        ("Japan", "Core"): [(lambda: _oecd_cpi(_OECD_CPI18, "JPN", "_TXCP01_NRG"), "MIC via OECD")],
        ("United States", "Headline"): [(lambda: _yoy(fred_series("CPIAUCNS", y0)), "BLS via FRED")],
        ("United States", "Core"): [(lambda: _yoy(fred_series("CPILFENS", y0)), "BLS via FRED")],
        ("France", "Headline"): [(lambda: _hicp("FR", "TOTAL"), "Eurostat (HICP)"),
                                 (lambda: _oecd_cpi(_OECD_CPI18, "FRA", "_T", "HICP"), "OECD (HICP)")],
        ("France", "Core"): [(lambda: _hicp("FR", "TOT_X_NRG_FOOD"), "Eurostat (HICP)")],
    }
    out = {e: {} for e in MACRO_ECONOMIES}
    for (econ, measure), fns in attempts.items():
        out[econ][measure] = _first_ok(fns)
    return out


def china_core_cpi_latest() -> dict:
    """China core CPI (ex food & energy): no free history API, latest print only."""
    return te_latest("china/core-inflation-rate", related="Core Inflation Rate")


def _oecd_gdp(iso3: str, transformation: str) -> pd.Series:
    areas = "+".join(OECD_ISO3.values())
    key = ".".join(["Q", "Y", areas, "", "", "B1GQ", "", "", "", "", "", "GY+G1", ""])
    df = oecd_sdmx(_OECD_QNA, key, f"{_hist_start_year()}-Q1")
    return _oecd_series(df, REF_AREA=iso3, TRANSFORMATION=transformation)


def _es_gdp(geo: str | None, unit: str) -> pd.Series:
    df = eurostat("namq_10_gdp",
                  (("unit", "CLV_PCH_SM"), ("unit", "CLV_PCH_PRE"), ("s_adj", "SCA"),
                   ("na_item", "B1GQ"), *_EA_FR_GEOS), f"{_hist_start_year()}-Q1")
    df = df[df["unit"] == unit]
    return _es_euro_area(df) if geo is None else _es_series(df[df["geo"] == geo])


def gdp_series() -> dict[str, dict[str, tuple[pd.Series, str]]]:
    """{economy: {"YoY"|"QoQ": (real GDP growth %, quarterly, source)}}."""
    out = {}
    for econ in MACRO_ECONOMIES:
        if econ == "Eurozone":
            yoy = [(lambda: _es_gdp(None, "CLV_PCH_SM"), "Eurostat")]
            qoq = [(lambda: _es_gdp(None, "CLV_PCH_PRE"), "Eurostat")]
        else:
            iso = OECD_ISO3[econ]
            yoy = [(lambda iso=iso: _oecd_gdp(iso, "GY"), "OECD QNA")]
            qoq = [(lambda iso=iso: _oecd_gdp(iso, "G1"), "OECD QNA")]
            if econ == "France":
                yoy.append((lambda: _es_gdp("FR", "CLV_PCH_SM"), "Eurostat"))
                qoq.append((lambda: _es_gdp("FR", "CLV_PCH_PRE"), "Eurostat"))
        out[econ] = {"YoY": _first_ok(yoy), "QoQ": _first_ok(qoq)}
    return out


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def imf_weo(indicator: str, codes: tuple[str, ...]) -> pd.DataFrame:
    """IMF World Economic Outlook (DataMapper API), annual, incl. IMF projections.
    Returns years (int index) x requested codes; units as published by the IMF."""
    r = requests.get(f"https://www.imf.org/external/datamapper/api/v1/{indicator}",
                     timeout=TIMEOUT * 2)
    r.raise_for_status()
    vals = r.json().get("values", {}).get(indicator, {})
    df = pd.DataFrame({c: pd.Series(vals.get(c, {}), dtype=float) for c in codes})
    df.index = df.index.astype(int)
    return df.sort_index()


def _oecd_une(iso3: str) -> pd.Series:
    areas = "+".join(v for k, v in OECD_ISO3.items() if k != "China")
    df = oecd_sdmx(_OECD_UNE, f"{areas}..._Z.Y._T.Y_GE15..M", f"{_hist_start_year()}-01")
    return _oecd_series(df, REF_AREA=iso3, MEASURE="UNE_LF_M")


def _es_une(geo: str | None) -> pd.Series:
    df = eurostat("une_rt_m",
                  (("s_adj", "SA"), ("age", "TOTAL"), ("sex", "T"), ("unit", "PC_ACT"),
                   *_EA_FR_GEOS), f"{_hist_start_year()}-01")
    return _es_euro_area(df) if geo is None else _es_series(df[df["geo"] == geo])


def unemployment_series() -> dict[str, tuple[pd.Series, str]]:
    """{economy: (unemployment rate %, monthly SA, source)}. China: see china_unemployment_latest."""
    attempts = {
        "Eurozone": [(lambda: _es_une(None), "Eurostat")],
        "Japan": [(lambda: _oecd_une("JPN"), "MIC via OECD")],
        "United States": [(lambda: _oecd_une("USA"), "BLS via OECD"),
                          (lambda: fred_series("UNRATE", f"{_hist_start_year()}-01-01"), "BLS via FRED")],
        "France": [(lambda: _es_une("FR"), "Eurostat"), (lambda: _oecd_une("FRA"), "OECD")],
    }
    return {econ: _first_ok(fns) for econ, fns in attempts.items()}


def china_unemployment_latest() -> dict:
    """China surveyed urban unemployment rate: latest print only."""
    return te_latest("china/unemployment-rate")


NEWS_COLS = ["title", "publisher", "link", "published", "thumbnail", "tickers", "type"]


def _yahoo_search_news(query: str, count: int) -> list[dict]:
    try:
        items = yf.Search(query, news_count=count, max_results=0).news or []
    except Exception:
        return []
    rows = []
    for x in items:
        res = (x.get("thumbnail") or {}).get("resolutions") or []
        rows.append({
            "title": x.get("title"), "publisher": x.get("publisher"), "link": x.get("link"),
            "published": pd.to_datetime(x.get("providerPublishTime"), unit="s", utc=True),
            "thumbnail": res[-1]["url"] if res else None,
            "tickers": tuple(x.get("relatedTickers") or ()), "type": x.get("type"),
        })
    return rows


def _yahoo_rss_news(symbols: tuple[str, ...]) -> list[dict]:
    url = "https://feeds.finance.yahoo.com/rss/2.0/headline"
    r = requests.get(url, params={"s": ",".join(symbols), "region": "US", "lang": "en-US"},
                     headers=UA, timeout=TIMEOUT)
    r.raise_for_status()
    rows = []
    for it in ET.fromstring(r.content).findall(".//item"):
        rows.append({
            "title": it.findtext("title"), "publisher": "Yahoo Finance",
            "link": it.findtext("link"),
            "published": pd.to_datetime(it.findtext("pubDate"), utc=True, errors="coerce"),
            "thumbnail": None, "tickers": (), "type": "STORY",
        })
    return rows


@st.cache_data(ttl=900, show_spinner=False)
def yahoo_news(queries: tuple[str, ...], rss_symbols: tuple[str, ...] = (),
               per_query: int = 10) -> pd.DataFrame:
    """Latest Yahoo Finance headlines for several search queries, de-duplicated,
    newest first. Falls back to the Yahoo RSS headline feed if search returns nothing."""
    with ThreadPoolExecutor(max_workers=min(8, len(queries) or 1)) as ex:
        rows = [r for batch in ex.map(lambda q: _yahoo_search_news(q, per_query), queries)
                for r in batch]
    if not rows and rss_symbols:
        rows = _yahoo_rss_news(rss_symbols)
    df = pd.DataFrame(rows, columns=NEWS_COLS).dropna(subset=["title", "link"])
    if df.empty:
        return df
    key = df["title"].str.lower().str.replace(r"\W+", " ", regex=True).str.strip()
    return (df.assign(_k=key).sort_values("published", ascending=False)
            .drop_duplicates("_k").drop(columns="_k").reset_index(drop=True))


def pmi_latest() -> pd.DataFrame:
    """Latest print of each survey in PMI_SURVEYS from the last 3 calendar months."""
    today = pd.Timestamp.today()
    frames = []
    for k in range(3):
        m = today - pd.DateOffset(months=k)
        try:
            frames.append(ff_calendar_month(f"{_MONTHS[m.month - 1]}.{m.year}"))
        except Exception:
            continue
    if not frames:
        raise RuntimeError("forexfactory.com calendar unreachable")
    cal = (pd.concat(frames).dropna(subset=["actual"])
           .drop_duplicates(["name", "released"]).sort_values("released"))
    rows = []
    for econ, survey, names in PMI_SURVEYS:
        hits = cal[cal["name"].isin(names)]
        row = {"economy": econ, "survey": survey}
        if len(hits):
            h = hits.iloc[-1]
            rel = h["released"]
            # Final / ISM / RatingDog prints come out early the next month
            ref = rel - pd.DateOffset(months=1) if rel.day <= 10 else rel
            row.update(value=h["actual"], previous=h["previous"],
                       period=pd.Timestamp(ref.year, ref.month, 1),
                       release="Flash" if "Flash" in h["name"] else "Final",
                       released=rel.normalize())
        rows.append(row)
    return pd.DataFrame(rows)
