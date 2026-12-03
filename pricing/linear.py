"""Linear rates & FX pricers: OIS curve bootstrap, Interest Rate Swap, FX Swap, Forwards.

Conventions
-----------
* Curve time t = Act/365F from the value date. Discount factors are interpolated
  log-linearly (linear in r·t), flat zero-rate extrapolation.
* Curve quotes: tenors ≤ 1Y are money-market simple rates (DF = 1 / (1 + r·t));
  tenors > 1Y are par OIS swap rates (annual fixed vs compounded overnight), bootstrapped
  on an annual grid with linear interpolation of the par rates between quoted pillars.
* Swap schedules: rolled backward from the end date (short front stub), weekends
  adjusted modified-following (no holiday calendar).
* FX swaps / FX forwards: money-market interest parity
  F = S · (1 + r_d·d/B_d) / (1 + r_f·d/B_f), B = 360 or 365 depending on the currency.
* Equity forwards: F = S · e^((r − q − b)·T), continuous rates, T = Act/365.
"""
from __future__ import annotations

import calendar
import math
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np

TENORS = {"1M": 1 / 12, "3M": 0.25, "6M": 0.5, "1Y": 1, "2Y": 2, "3Y": 3, "4Y": 4, "5Y": 5,
          "7Y": 7, "10Y": 10, "12Y": 12, "15Y": 15, "20Y": 20, "25Y": 25, "30Y": 30}
DAY_COUNTS = ("Act/360", "Act/365F", "30/360")
FREQ_MONTHS = {"Annual": 12, "Semi-annual": 6, "Quarterly": 3, "Monthly": 1}
# Money-market day-count basis by currency (FX swaps / forwards).
MM_BASIS = {"EUR": 360, "USD": 360, "CHF": 360, "JPY": 365, "GBP": 365, "AUD": 365,
            "CAD": 365}


# --------------------------------------------------------------------------
# Dates
# --------------------------------------------------------------------------
def add_months(d: date, months: int) -> date:
    y, m = divmod(d.month - 1 + months, 12)
    y += d.year
    m += 1
    return date(y, m, min(d.day, calendar.monthrange(y, m)[1]))


def adjust(d: date) -> date:
    """Modified following on weekends."""
    if d.weekday() < 5:
        return d
    nxt = d + timedelta(days=7 - d.weekday())
    if nxt.month == d.month:
        return nxt
    return d - timedelta(days=d.weekday() - 4)


def year_frac(d1: date, d2: date, dc: str) -> float:
    if dc == "Act/360":
        return (d2 - d1).days / 360
    if dc == "Act/365F":
        return (d2 - d1).days / 365
    # 30/360 bond basis
    a, b = min(d1.day, 30), d2.day
    if b == 31 and a == 30:
        b = 30
    return ((d2.year - d1.year) * 360 + (d2.month - d1.month) * 30 + (b - a)) / 360


def schedule(start: date, end: date, months: int) -> list[tuple[date, date]]:
    """Accrual periods (adjusted start, adjusted end), rolled backward from `end`."""
    rolls = [end]
    k = 1
    while True:
        d = add_months(end, -months * k)
        if d <= start + timedelta(days=7):      # merge tiny stubs into the first period
            break
        rolls.append(d)
        k += 1
    rolls.append(start)
    rolls = [adjust(d) for d in reversed(rolls)]
    return list(zip(rolls[:-1], rolls[1:]))


def spot_date(d: date, lag: int = 2) -> date:
    """d + `lag` business days (weekends only)."""
    while lag:
        d += timedelta(days=1)
        if d.weekday() < 5:
            lag -= 1
    return d


# --------------------------------------------------------------------------
# Curve
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Curve:
    times: tuple[float, ...]       # pillar times, years (> 0, increasing)
    zeros: tuple[float, ...]       # continuously-compounded zero rates (decimals)

    def zero(self, t: float) -> float:
        ts, zs = self.times, self.zeros
        if t <= ts[0]:
            return zs[0]
        if t >= ts[-1]:
            return zs[-1]
        rt = np.interp(t, ts, np.array(zs) * np.array(ts))   # linear in r·t
        return float(rt / t)

    def df(self, t: float) -> float:
        return math.exp(-self.zero(t) * t) if t > 0 else 1.0

    def fwd(self, t1: float, t2: float, tau: float) -> float:
        """Simple forward rate over [t1, t2] with accrual fraction tau."""
        return (self.df(t1) / self.df(t2) - 1) / tau

    def shifted(self, bp: float) -> "Curve":
        return Curve(self.times, tuple(z + bp / 1e4 for z in self.zeros))


def bootstrap(quotes: dict[str, float]) -> Curve:
    """Curve from {tenor: rate %}: money-market rates ≤ 1Y, par OIS swap rates > 1Y."""
    pts = sorted(((TENORS[k], v / 100) for k, v in quotes.items()
                  if k in TENORS and v is not None and np.isfinite(v)), key=lambda x: x[0])
    if not pts:
        raise ValueError("Empty curve")
    times, zeros = [], []
    for t, r in pts:
        if t < 1:
            times.append(t)
            zeros.append(math.log(1 + r * t) / t)
    long_pts = [(t, r) for t, r in pts if t >= 1]
    if long_pts:
        qt, qr = zip(*long_pts)
        if qt[0] > 1:          # 1Y anchor: the longest money-market quote (or first par)
            short = [r for t, r in pts if t < 1]
            qt, qr = (1.0, *qt), (short[-1] if short else qr[0], *qr)
        annuity = 0.0
        for n in range(1, int(round(qt[-1])) + 1):
            s = float(np.interp(n, qt, qr))
            dfn = (1 - s * annuity) / (1 + s)
            if dfn <= 0:
                raise ValueError("Bootstrap failed: negative discount factor")
            annuity += dfn
            times.append(float(n))
            zeros.append(-math.log(dfn) / n)
    return Curve(tuple(times), tuple(zeros))


# --------------------------------------------------------------------------
# Interest Rate Swap
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class SwapSpec:
    notional: float
    fixed_rate: float          # %
    pay_fixed: bool            # True = payer swap (pay fixed, receive float)
    start: date
    end: date
    fixed_months: int = 12
    fixed_dc: str = "30/360"
    float_months: int = 12
    float_dc: str = "Act/360"
    float_spread: float = 0.0  # bp over the projected index


def irs_legs(spec: SwapSpec, value_date: date, disc: Curve, proj: Curve):
    """(fixed rows, float rows): one dict per period with PV in leg-holder sign (+)."""
    t = lambda d: (d - value_date).days / 365  # noqa: E731
    fixed, flt = [], []
    for s, e in schedule(spec.start, spec.end, spec.fixed_months):
        a = year_frac(s, e, spec.fixed_dc)
        dfe = disc.df(t(e))
        cf = spec.notional * spec.fixed_rate / 100 * a
        fixed.append(dict(start=s, end=e, pay=e, accrual=a, rate=spec.fixed_rate, df=dfe,
                          cashflow=cf, pv=cf * dfe))
    for s, e in schedule(spec.start, spec.end, spec.float_months):
        a = year_frac(s, e, spec.float_dc)
        f = proj.fwd(t(s), t(e), a) * 100
        dfe = disc.df(t(e))
        cf = spec.notional * (f + spec.float_spread / 100) / 100 * a
        flt.append(dict(start=s, end=e, pay=e, accrual=a, rate=f + spec.float_spread / 100,
                        df=dfe, cashflow=cf, pv=cf * dfe))
    return fixed, flt


def irs_npv(spec: SwapSpec, value_date: date, disc: Curve, proj: Curve) -> dict:
    fixed, flt = irs_legs(spec, value_date, disc, proj)
    pv_fix = sum(r["pv"] for r in fixed)
    pv_flt = sum(r["pv"] for r in flt)
    annuity = sum(r["accrual"] * r["df"] for r in fixed) * spec.notional   # PV of 1 (=100%)
    sign = 1 if spec.pay_fixed else -1
    return dict(npv=sign * (pv_flt - pv_fix), pv_fixed=pv_fix, pv_float=pv_flt,
                annuity=annuity, par_rate=pv_flt / annuity * 100 if annuity else float("nan"),
                fixed=fixed, float=flt)


def irs_risk(spec: SwapSpec, value_date: date, quotes: dict[str, float],
             basis_bp: float) -> dict:
    """NPV, par rate, DV01 (parallel +1bp of the quotes) and key-rate DV01 per pillar."""
    def run(q):
        disc = bootstrap(q)
        return irs_npv(spec, value_date, disc, disc.shifted(basis_bp))
    base = run(quotes)
    up = run({k: v + 0.01 for k, v in quotes.items()})
    buckets = {k: run({**quotes, k: quotes[k] + 0.01})["npv"] - base["npv"] for k in quotes}
    base.update(dv01=up["npv"] - base["npv"], buckets=buckets,
                pv01=base["annuity"] * 1e-4)
    return base


# --------------------------------------------------------------------------
# FX forwards & swaps (money-market interest parity)
# --------------------------------------------------------------------------
def mm_df(rate_pct: float, days: int, basis: int) -> float:
    return 1 / (1 + rate_pct / 100 * days / basis)


def fx_forward(S: float, rd: float, rf: float, days: int, bd: int, bf: int) -> float:
    """Outright forward (quote per base): S · DF_f / DF_d."""
    return S * mm_df(rf, days, bf) / mm_df(rd, days, bd)


def pip_factor(quote: str) -> int:
    return 100 if quote == "JPY" else 10_000


@dataclass(frozen=True)
class FxSwapSpec:
    notional: float            # base currency amount
    buy_sell: bool             # True = buy base on the near leg, sell it on the far leg
    near: date
    far: date
    near_rate: float           # contracted near all-in rate
    far_rate: float            # contracted far all-in rate


def fx_swap_value(spec: FxSwapSpec, value_date: date, S: float, rd: float, rf: float,
                  bd: int, bf: int) -> dict:
    """MtM in quote currency. Each leg: ± N·(S·DF_f − K·DF_d) (value of receiving N base
    against paying N·K quote)."""
    dn, dfar = (spec.near - value_date).days, (spec.far - value_date).days
    sgn = 1 if spec.buy_sell else -1

    def leg(days, K):
        return spec.notional * (S * mm_df(rf, days, bf) - K * mm_df(rd, days, bd))
    v_near = sgn * leg(dn, spec.near_rate)
    v_far = -sgn * leg(dfar, spec.far_rate)
    f_near = fx_forward(S, rd, rf, dn, bd, bf)
    f_far = fx_forward(S, rd, rf, dfar, bd, bf)
    return dict(mtm=v_near + v_far, near_leg=v_near, far_leg=v_far, fwd_near=f_near,
                fwd_far=f_far, fair_points=f_far - f_near,
                df_d_near=mm_df(rd, dn, bd), df_d_far=mm_df(rd, dfar, bd),
                df_f_near=mm_df(rf, dn, bf), df_f_far=mm_df(rf, dfar, bf),
                days_near=dn, days_far=dfar)


def fx_swap_risk(spec: FxSwapSpec, value_date: date, S, rd, rf, bd, bf, pip: int) -> dict:
    base = fx_swap_value(spec, value_date, S, rd, rf, bd, bf)
    f = lambda **kw: fx_swap_value(spec, value_date, **{**dict(S=S, rd=rd, rf=rf, bd=bd,  # noqa: E731
                                                              bf=bf), **kw})["mtm"]
    hs = S * 1e-4
    base.update(
        delta=(f(S=S + hs) - f(S=S - hs)) / (2 * hs),       # quote ccy per 1 unit of S
        dv01_d=f(rd=rd + 0.01) - base["mtm"],
        dv01_f=f(rf=rf + 0.01) - base["mtm"],
        # value of +1 pip on the contracted far rate (far leg pays/receives N·K_far)
        points_dv01=(1 if spec.buy_sell else -1) * spec.notional * base["df_d_far"] / pip,
    )
    return base


# --------------------------------------------------------------------------
# Forwards (FX & Equity)
# --------------------------------------------------------------------------
def equity_forward(S: float, r: float, q: float, b: float, T: float) -> float:
    """F = S·e^((r − q − b)T), rates in %, continuous."""
    return S * math.exp((r - q - b) / 100 * T)


def forward_value(F: float, K: float, qty: float, df_pay: float, long: bool = True) -> float:
    return (1 if long else -1) * qty * (F - K) * df_pay
