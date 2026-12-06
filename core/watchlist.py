"""Equity › Watch-list: storage (local JSON file) and TradingView → Yahoo symbol mapping.

Document layout (user_data/watchlists.json):
    {"active": "<list name>",
     "lists": {"<list name>": [{"name": "<category>",
                                "items": [{"tv": "EURONEXT:CW8", "yahoo": "CW8.PA",
                                           "label": "Amundi MSCI World"}]}]}}
The chart uses the TradingView symbol; the quotes (last, change) use the Yahoo ticker.
"""
from __future__ import annotations

import copy
import json
import os
import re
import tempfile
from pathlib import Path

STORE = Path(__file__).resolve().parent.parent / "user_data" / "watchlists.json"

TV_SYMBOL_RE = re.compile(r"[A-Z0-9_]+:[A-Z0-9_.!&/-]+|[A-Z0-9_.!/-]+")
YAHOO_TICKER_RE = re.compile(r"[A-Z0-9^=.\-]{1,20}")
MAX_NAME = 40

DEFAULT = {
    "active": "My watch-list",
    "lists": {"My watch-list": [
        {"name": "ETF", "items": [
            {"tv": "EURONEXT:CW8", "yahoo": "CW8.PA", "label": "Amundi MSCI World"},
            {"tv": "AMEX:SPY", "yahoo": "SPY", "label": "SPDR S&P 500"},
        ]},
        {"name": "Stocks", "items": [
            {"tv": "NASDAQ:AAPL", "yahoo": "AAPL", "label": "Apple"},
            {"tv": "EURONEXT:MC", "yahoo": "MC.PA", "label": "LVMH"},
        ]},
        {"name": "Gold ETC", "items": [
            {"tv": "XETR:4GLD", "yahoo": "4GLD.DE", "label": "Xetra-Gold"},
            {"tv": "TVC:GOLD", "yahoo": "GC=F", "label": "Gold spot"},
        ]},
        {"name": "Crypto", "items": [
            {"tv": "BITSTAMP:BTCUSD", "yahoo": "BTC-USD", "label": "Bitcoin"},
            {"tv": "BITSTAMP:ETHUSD", "yahoo": "ETH-USD", "label": "Ether"},
        ]},
    ]},
}

# TradingView exchange prefix -> Yahoo suffix. EURONEXT covers Paris, Amsterdam, Brussels
# and Lisbon on TradingView: Paris is assumed, override the Yahoo ticker for the others.
EXCHANGE_SUFFIX = {
    "NASDAQ": "", "NYSE": "", "AMEX": "", "NYSEARCA": "", "CBOE": "", "BATS": "", "OTC": "",
    "EURONEXT": ".PA", "XETR": ".DE", "FWB": ".F", "LSE": ".L", "SIX": ".SW", "MIL": ".MI",
    "BME": ".MC", "TSE": ".T", "HKEX": ".HK", "TSX": ".TO", "ASX": ".AX", "OMXSTO": ".ST",
    "OMXCOP": ".CO", "OSL": ".OL", "VIE": ".VI", "WSE": ".WA", "SSE": ".SS", "SZSE": ".SZ",
    "NSE": ".NS", "BSE": ".BO", "KRX": ".KS", "TWSE": ".TW", "BMFBOVESPA": ".SA",
}
CRYPTO_EXCHANGES = {"BINANCE", "COINBASE", "BITSTAMP", "KRAKEN", "BYBIT", "OKX", "BITFINEX",
                    "CRYPTO", "GEMINI", "KUCOIN"}
SPECIAL = {"TVC:GOLD": "GC=F", "OANDA:XAUUSD": "GC=F", "FX_IDC:XAUUSD": "GC=F",
           "TVC:SILVER": "SI=F", "OANDA:XAGUSD": "SI=F", "TVC:USOIL": "CL=F",
           "TVC:UKOIL": "BZ=F", "TVC:SPX": "^GSPC", "TVC:CAC40": "^FCHI", "TVC:DXY": "DX-Y.NYB"}


def guess_yahoo(tv: str) -> str:
    """Best-effort Yahoo ticker for a TradingView symbol (empty string if unknown)."""
    tv = tv.strip().upper()
    if tv in SPECIAL:
        return SPECIAL[tv]
    exch, _, tick = tv.rpartition(":")
    if exch in CRYPTO_EXCHANGES:
        for quote, yq in (("USDT", "USD"), ("USDC", "USD"), ("USD", "USD"), ("EUR", "EUR")):
            if tick.endswith(quote) and len(tick) > len(quote):
                return f"{tick[:-len(quote)]}-{yq}"
        return ""
    if not exch:
        return tick
    if exch in EXCHANGE_SUFFIX:
        return tick.replace(".", "-") + EXCHANGE_SUFFIX[exch]
    return ""


# Yahoo exchange code (search results) -> TradingView exchange prefix
YAHOO_EXCHANGE_TV = {
    "NMS": "NASDAQ", "NGM": "NASDAQ", "NCM": "NASDAQ", "NAS": "NASDAQ", "NYQ": "NYSE",
    "PCX": "AMEX", "ASE": "AMEX", "BTS": "CBOE", "PNK": "OTC",
    "PAR": "EURONEXT", "AMS": "EURONEXT", "BRU": "EURONEXT", "LIS": "EURONEXT",
    "GER": "XETR", "FRA": "FWB", "LSE": "LSE", "IOB": "LSE", "EBS": "SIX", "VTX": "SIX",
    "MIL": "MIL", "MCE": "BME", "STO": "OMXSTO", "CPH": "OMXCOP", "HEL": "OMXHEX",
    "OSL": "OSL", "VIE": "VIE", "WSE": "GPW", "JPX": "TSE", "HKG": "HKEX", "SHH": "SSE",
    "SHZ": "SZSE", "NSI": "NSE", "BSE": "BSE", "KSC": "KRX", "KOE": "KRX", "TAI": "TWSE",
    "TOR": "TSX", "ASX": "ASX", "SAO": "BMFBOVESPA", "MEX": "BMV",
}
US_EXCHANGES = {"NMS", "NGM", "NCM", "NAS", "NYQ", "PCX", "ASE", "BTS", "PNK"}
FUTURES_EXCHANGE_TV = {"CMX": "COMEX", "NYM": "NYMEX", "CME": "CME", "CBT": "CBOT"}


def yahoo_to_tv(symbol: str, exchange: str, quote_type: str = "") -> str | None:
    """TradingView symbol for a Yahoo search hit, or None if it cannot be charted."""
    from core.config import TV_SYMBOLS
    s = (symbol or "").upper()
    if s in TV_SYMBOLS:
        return TV_SYMBOLS[s]
    special = {y: tv for tv, y in SPECIAL.items()}
    if s in special:
        return special[s]
    if quote_type == "CRYPTOCURRENCY":
        base, _, quote = s.partition("-")
        return f"CRYPTO:{base}{quote}" if base and quote else None
    if s.endswith("=F"):
        ex = FUTURES_EXCHANGE_TV.get(exchange)
        return f"{ex}:{s[:-2]}1!" if ex else None
    ex = YAHOO_EXCHANGE_TV.get(exchange)
    if not ex or s.startswith("^"):
        return None
    tick = s if exchange in US_EXCHANGES else (s.rpartition(".")[0] or s)
    tick = tick.replace("-", ".")
    if ex == "HKEX":
        tick = tick.lstrip("0") or tick
    return f"{ex}:{tick}" if TV_SYMBOL_RE.fullmatch(f"{ex}:{tick}") else None


# --------------------------------------------------------------------------
# Load / save
# --------------------------------------------------------------------------
def _clean(doc) -> dict:
    """Drop anything malformed from a loaded document (hand edits, older versions)."""
    lists = {}
    for name, cats in (doc.get("lists") or {}).items():
        if not isinstance(name, str) or not isinstance(cats, list):
            continue
        clean_cats = []
        for c in cats:
            if not isinstance(c, dict) or not isinstance(c.get("name"), str):
                continue
            items = [{"tv": str(i["tv"]), "yahoo": str(i.get("yahoo") or ""),
                      "label": str(i.get("label") or "")}
                     for i in c.get("items") or [] if isinstance(i, dict) and i.get("tv")]
            clean_cats.append({"name": c["name"], "items": items})
        lists[name] = clean_cats
    if not lists:
        raise ValueError("no watch-list in file")
    active = doc.get("active")
    return {"active": active if active in lists else next(iter(lists)), "lists": lists}


def load() -> dict:
    try:
        with STORE.open(encoding="utf-8") as f:
            return _clean(json.load(f))
    except (OSError, ValueError, AttributeError, TypeError):
        return copy.deepcopy(DEFAULT)


def save(doc: dict) -> None:
    """Atomic write: a crash mid-save never leaves a half-written file."""
    STORE.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=STORE.parent, prefix=".watchlists-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=2, ensure_ascii=False)
        os.replace(tmp, STORE)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


# --------------------------------------------------------------------------
# Mutations: each raises ValueError with a user-facing message on bad input
# --------------------------------------------------------------------------
def _name(raw: str, what: str) -> str:
    name = " ".join((raw or "").split())
    if not name:
        raise ValueError(f"Enter a {what} name.")
    if len(name) > MAX_NAME:
        raise ValueError(f"{what.capitalize()} name: {MAX_NAME} characters max.")
    return name


def _category(doc: dict, lst: str, cat: str) -> dict:
    for c in doc["lists"][lst]:
        if c["name"] == cat:
            return c
    raise ValueError(f"Category '{cat}' not found.")


def add_list(doc: dict, raw: str) -> str:
    name = _name(raw, "watch-list")
    if name in doc["lists"]:
        raise ValueError(f"A watch-list named '{name}' already exists.")
    doc["lists"][name] = [{"name": "General", "items": []}]
    doc["active"] = name
    return name


def rename_list(doc: dict, old: str, raw: str) -> str:
    name = _name(raw, "watch-list")
    if name != old and name in doc["lists"]:
        raise ValueError(f"A watch-list named '{name}' already exists.")
    doc["lists"] = {(name if k == old else k): v for k, v in doc["lists"].items()}
    if doc["active"] == old:
        doc["active"] = name
    return name


def delete_list(doc: dict, name: str) -> None:
    if len(doc["lists"]) <= 1:
        raise ValueError("Keep at least one watch-list.")
    doc["lists"].pop(name)
    if doc["active"] == name:
        doc["active"] = next(iter(doc["lists"]))


def add_category(doc: dict, lst: str, raw: str) -> str:
    name = _name(raw, "category")
    if any(c["name"] == name for c in doc["lists"][lst]):
        raise ValueError(f"Category '{name}' already exists in this watch-list.")
    doc["lists"][lst].append({"name": name, "items": []})
    return name


def rename_category(doc: dict, lst: str, old: str, raw: str) -> str:
    name = _name(raw, "category")
    if name != old and any(c["name"] == name for c in doc["lists"][lst]):
        raise ValueError(f"Category '{name}' already exists in this watch-list.")
    _category(doc, lst, old)["name"] = name
    return name


def delete_category(doc: dict, lst: str, name: str) -> None:
    doc["lists"][lst].remove(_category(doc, lst, name))


def move_category(doc: dict, lst: str, name: str, step: int) -> None:
    cats = doc["lists"][lst]
    i = cats.index(_category(doc, lst, name))
    j = min(max(i + step, 0), len(cats) - 1)
    cats.insert(j, cats.pop(i))


def add_item(doc: dict, lst: str, cat: str, tv_raw: str, yahoo_raw: str = "",
             label: str = "") -> dict:
    tv = (tv_raw or "").strip().upper()
    if not TV_SYMBOL_RE.fullmatch(tv):
        raise ValueError("TradingView symbol: use the EXCHANGE:TICKER form, e.g. NASDAQ:AAPL.")
    yahoo = (yahoo_raw or "").strip().upper() or guess_yahoo(tv)
    if yahoo and not YAHOO_TICKER_RE.fullmatch(yahoo):
        raise ValueError("Invalid Yahoo ticker, e.g. AAPL, MC.PA, BTC-USD, GC=F.")
    if any(i["tv"] == tv for c in doc["lists"][lst] for i in c["items"]):
        raise ValueError(f"{tv} is already in this watch-list.")
    item = {"tv": tv, "yahoo": yahoo, "label": " ".join((label or "").split())[:60]}
    _category(doc, lst, cat)["items"].append(item)
    return item


def remove_item(doc: dict, lst: str, tv: str) -> None:
    for c in doc["lists"][lst]:
        c["items"] = [i for i in c["items"] if i["tv"] != tv]


def _index(raw, size: int) -> int:
    try:
        return min(max(int(raw), 0), size)
    except (TypeError, ValueError):
        raise ValueError("Invalid position.") from None


def place_category(doc: dict, lst: str, name: str, index) -> None:
    """Drag & drop: put category `name` at position `index` of the list."""
    cats = doc["lists"][lst]
    cat = _category(doc, lst, name)
    cats.remove(cat)
    cats.insert(_index(index, len(cats)), cat)


def place_item(doc: dict, lst: str, tv: str, cat: str, index) -> None:
    """Drag & drop: put symbol `tv` at position `index` of category `cat`."""
    target = _category(doc, lst, cat)
    item = next((i for c in doc["lists"][lst] for i in c["items"] if i["tv"] == tv), None)
    if item is None:
        raise ValueError(f"{tv} not found.")
    remove_item(doc, lst, tv)
    target["items"].insert(_index(index, len(target["items"])), item)


def move_item(doc: dict, lst: str, tv: str, cat: str) -> None:
    target = _category(doc, lst, cat)
    item = next((i for c in doc["lists"][lst] for i in c["items"] if i["tv"] == tv), None)
    if item is None:
        raise ValueError(f"{tv} not found.")
    remove_item(doc, lst, tv)
    target["items"].append(item)
