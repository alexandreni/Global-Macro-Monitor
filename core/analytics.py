"""Pure analytics (no network, no Streamlit) – easy to unit-test."""
from __future__ import annotations

from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd


def market_status(now: datetime, tz: str, sessions: list[tuple[str, str]]) -> dict:
    """Trading status of an exchange at the aware datetime `now`.

    sessions: [("HH:MM", "HH:MM"), ...] in local time, Mon-Fri (holidays ignored).
    Returns {"state": "open" | "lunch" | "closed", "local": local now,
             "closes": local close of the current session (open only),
             "next_open": next session start, aware (lunch / closed)}.
    """
    zone = ZoneInfo(tz)
    local = now.astimezone(zone)

    def at(day, hhmm: str) -> datetime:
        return datetime.combine(day, time.fromisoformat(hhmm), tzinfo=zone)

    out = {"state": "closed", "local": local, "closes": None, "next_open": None}
    if local.weekday() < 5:
        for o, c in sessions:
            if at(local.date(), o) <= local < at(local.date(), c):
                out.update(state="open", closes=at(local.date(), c))
                return out
        if at(local.date(), sessions[0][0]) <= local < at(local.date(), sessions[-1][1]):
            out["state"] = "lunch"
    for d in range(8):
        day = local.date() + timedelta(days=d)
        if day.weekday() >= 5:
            continue
        for o, _ in sessions:
            if at(day, o) > local:
                out["next_open"] = at(day, o)
                return out
    return out


def _naive_index(obj):
    """Drop timezone information so dates from different markets align."""
    idx = pd.DatetimeIndex(obj.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    out = obj.copy()
    out.index = idx
    return out


def _value_on_or_before(s: pd.Series, when: pd.Timestamp) -> float:
    sub = s[s.index <= when]
    return float(sub.iloc[-1]) if len(sub) else np.nan


def perf_stats(close: pd.Series) -> dict:
    """Last price and 1D / 1W / 1M / YTD / 1Y % performance of a daily series."""
    s = _naive_index(close.dropna())
    if len(s) < 2:
        return {"Last": np.nan, "Date": pd.NaT, "1D %": np.nan, "1W %": np.nan,
                "1M %": np.nan, "YTD %": np.nan, "1Y %": np.nan}
    last, last_dt = float(s.iloc[-1]), s.index[-1]

    def pct(ref):
        return (last / ref - 1) * 100 if ref and not np.isnan(ref) else np.nan

    prev_year = s[s.index.year < last_dt.year]
    ytd_ref = float(prev_year.iloc[-1]) if len(prev_year) else np.nan
    return {
        "Last": last,
        "Date": last_dt.normalize(),
        "1D %": pct(float(s.iloc[-2])),
        "1W %": pct(_value_on_or_before(s, last_dt - pd.Timedelta(days=7))),
        "1M %": pct(_value_on_or_before(s, last_dt - pd.DateOffset(months=1))),
        "YTD %": pct(ytd_ref),
        "1Y %": pct(_value_on_or_before(s, last_dt - pd.DateOffset(years=1))),
    }


def perf_extended(close: pd.Series) -> dict:
    """1D / 1W / 1M / 3M / 6M / YTD / 1Y % performance of a daily close series."""
    s = _naive_index(close.dropna())
    keys = ["1D", "1W", "1M", "3M", "6M", "YTD", "1Y"]
    if len(s) < 2:
        return dict.fromkeys(keys, np.nan)
    last, last_dt = float(s.iloc[-1]), s.index[-1]

    def pct(ref):
        return (last / ref - 1) * 100 if ref and not np.isnan(ref) else np.nan

    prev_year = s[s.index.year < last_dt.year]
    refs = {
        "1D": float(s.iloc[-2]),
        "1W": _value_on_or_before(s, last_dt - pd.Timedelta(days=7)),
        "1M": _value_on_or_before(s, last_dt - pd.DateOffset(months=1)),
        "3M": _value_on_or_before(s, last_dt - pd.DateOffset(months=3)),
        "6M": _value_on_or_before(s, last_dt - pd.DateOffset(months=6)),
        "YTD": float(prev_year.iloc[-1]) if len(prev_year) else np.nan,
        "1Y": _value_on_or_before(s, last_dt - pd.DateOffset(years=1)),
    }
    return {k: pct(refs[k]) for k in keys}


def hist_vol(close: pd.Series, window: int = 21, periods_per_year: int = 252) -> float:
    """Annualised historical volatility (%) of daily log returns over the last
    `window` sessions (21 ≈ 1 month)."""
    r = np.log(close.dropna()).diff().dropna().tail(window)
    if len(r) < max(5, window // 2):
        return np.nan
    return float(r.std(ddof=1) * np.sqrt(periods_per_year) * 100)


def trend_facts(close: pd.Series) -> dict:
    """Facts for a one-line market comment on a daily close series:
    streak (signed number of consecutive up / down sessions), distance from the
    52-week high and low (%), position vs the 50-day moving average."""
    s = _naive_index(close.dropna())
    out = {"streak": 0, "from_high": np.nan, "from_low": np.nan, "above_ma50": None}
    if len(s) < 3:
        return out
    signs = np.sign(s.diff().dropna().values)
    last_sign, n = signs[-1], 0
    for x in signs[::-1]:
        if x != last_sign or x == 0:
            break
        n += 1
    out["streak"] = int(n * last_sign)
    year = s[s.index > s.index[-1] - pd.DateOffset(years=1)]
    last = float(s.iloc[-1])
    out["from_high"] = (last / float(year.max()) - 1) * 100
    out["from_low"] = (last / float(year.min()) - 1) * 100
    if len(s) >= 50:
        out["above_ma50"] = bool(last > s.tail(50).mean())
    return out


def perf_table(close_df: pd.DataFrame) -> pd.DataFrame:
    """perf_stats for every column of a wide close-price frame."""
    rows = {c: perf_stats(close_df[c]) for c in close_df.columns}
    return pd.DataFrame.from_dict(rows, orient="index")


def last_session(s: pd.Series) -> pd.Series:
    """Keep only the most recent trading session of an intraday series."""
    s = s.dropna()
    if s.empty:
        return s
    return s[s.index.date == s.index[-1].date()]


def rebase(s: pd.Series, base: float = 100.0) -> pd.Series:
    s = s.dropna()
    return s / s.iloc[0] * base if len(s) else s


def change_bp(s: pd.Series, offset) -> float:
    """Change in basis points of a rate series (in %) over a calendar offset."""
    s = s.dropna()
    if len(s) < 2:
        return np.nan
    if offset == "1obs":
        return (s.iloc[-1] - s.iloc[-2]) * 100
    ref = _value_on_or_before(s, s.index[-1] - offset)
    return (s.iloc[-1] - ref) * 100


def fx_cross_matrix(usd_per_unit: pd.Series) -> pd.DataFrame:
    """Matrix M[base, quote] = units of `quote` for 1 unit of `base`."""
    v = usd_per_unit.astype(float)
    return pd.DataFrame(np.outer(v, 1 / v), index=v.index, columns=v.index)


def synthetic_bond_tr_index(yields_pct: pd.Series, maturity: float = 10.0,
                            freq: int = 2, base: float = 100.0) -> pd.Series:
    """Constant-maturity total-return index rebuilt from a par-yield series.

    Each period we buy a par bond (coupon = yield at t-1, maturity `maturity`),
    reprice it at t with the new yield and the shortened maturity, and add the
    coupon accrued over the period. Standard approach used to rebuild long
    bond return histories (e.g. Swinkels 2019).
    """
    y = _naive_index(yields_pct.dropna().astype(float)) / 100
    y = y[~y.index.duplicated(keep="last")].sort_index()
    if len(y) < 2:
        return pd.Series(dtype=float)
    dt = np.diff(y.index.values).astype("timedelta64[D]").astype(float) / 365.25
    c, y1 = y.values[:-1], y.values[1:]
    t = maturity - dt
    disc = (1 + y1 / freq) ** (-freq * t)
    with np.errstate(divide="ignore", invalid="ignore"):
        price = np.where(np.abs(y1) > 1e-8, c / y1 * (1 - disc) + disc, 1 + c * t)
    ret = price - 1 + c * dt
    idx = base * np.concatenate([[1.0], np.cumprod(1 + ret)])
    return pd.Series(idx, index=y.index, name="TR index")
