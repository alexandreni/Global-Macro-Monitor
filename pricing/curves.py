"""Term structures used by the structured-product pricers: OIS discount curve and
dividend forward curve.

OIS curve
---------
`pricing.linear.Curve` (bootstrapped from money-market + par OIS quotes): continuously
compounded zero rates z(t), interpolation linear in z(t)·t (= piecewise-flat
instantaneous forwards), flat-zero extrapolation. Here we only need the integral

    R(t) = ∫_0^t r(u) du = z(t)·t,   DF_OIS(0,t) = e^{−R(t)},
    forward rate over [t1, t2] = (R(t2) − R(t1)) / (t2 − t1).

Dividend forward curve
----------------------
Piecewise-constant continuous dividend yield q_k on buckets (t_{k−1}, t_k]
(annual buckets by default, flat extrapolation after the last one):

    Q(t) = ∫_0^t q(u) du,     F(0,t) = S·e^{R_u(t) − Q(t)}

Quoted as dividend forwards (expected dividends paid in each bucket, index points or
currency per share, dividend-futures style), D_k is converted into q_k by solving

    D_k = ∫_{t_{k−1}}^{t_k} q_k·F(0,u) du = q_k·F(0,t_{k−1})·(e^{g_k Δ_k} − 1)/g_k,
    g_k = r_k − q_k,  r_k = forward rate of the underlying-currency OIS curve on the bucket.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from pricing.linear import Curve, bootstrap

__all__ = ["Curve", "bootstrap", "DividendCurve", "flat_curve", "rate_integral",
           "dividend_curve_from_points", "dividend_points_from_curve"]


def flat_curve(rate_pct: float) -> Curve:
    """Flat continuously-compounded curve at `rate_pct` %."""
    return Curve((1.0,), (rate_pct / 100,))


def rate_integral(curve: Curve, t) -> np.ndarray:
    """R(t) = z(t)·t, vectorised (same interpolation as Curve.zero)."""
    t = np.asarray(t, dtype=float)
    ts = np.asarray(curve.times, dtype=float)
    zs = np.asarray(curve.zeros, dtype=float)
    rt = np.interp(t, ts, zs * ts)                 # linear in z·t between pillars
    rt = np.where(t <= ts[0], zs[0] * t, rt)       # flat zero before the first pillar
    return np.where(t >= ts[-1], zs[-1] * t, rt)   # flat zero after the last pillar


@dataclass(frozen=True)
class DividendCurve:
    times: tuple[float, ...]     # bucket end times t_k, years (> 0, increasing)
    yields: tuple[float, ...]    # continuous forward dividend yield q_k on (t_{k−1}, t_k], decimals

    @classmethod
    def flat(cls, q_pct: float) -> "DividendCurve":
        return cls((1.0,), (q_pct / 100,))

    def integral(self, t) -> np.ndarray:
        """Q(t) = ∫_0^t q(u) du, vectorised (flat extrapolation of the last yield)."""
        t = np.asarray(t, dtype=float)
        ts = np.array((0.0, *self.times))
        qs = np.asarray(self.yields, dtype=float)
        cum = np.concatenate(([0.0], np.cumsum(qs * np.diff(ts))))
        k = np.clip(np.searchsorted(ts, t, side="left") - 1, 0, len(qs) - 1)
        return cum[k] + qs[k] * (t - ts[k])

    def average(self, t: float) -> float:
        """Average yield over [0, t], decimals."""
        return float(self.integral(t) / t) if t > 0 else float(self.yields[0])

    def shifted(self, pct: float) -> "DividendCurve":
        return DividendCurve(self.times, tuple(q + pct / 100 for q in self.yields))


def _bucket_dividend(q: float, f_start: float, r: float, dt: float) -> float:
    g = r - q
    growth = dt if abs(g * dt) < 1e-10 else math.expm1(g * dt) / g
    return q * f_start * growth


def dividend_curve_from_points(points: list[float], times: list[float], spot: float,
                               rate_curve: Curve) -> DividendCurve:
    """Dividend forwards D_k (paid on (t_{k−1}, t_k]) → piecewise-constant yields q_k.
    `rate_curve` is the OIS curve of the underlying currency."""
    if spot <= 0:
        raise ValueError("Spot must be positive")
    qs, t_prev, log_f = [], 0.0, math.log(spot)
    for d, t in zip(points, times):
        dt = t - t_prev
        if dt <= 0:
            raise ValueError("Dividend buckets must be increasing")
        r = float(rate_integral(rate_curve, t) - rate_integral(rate_curve, t_prev)) / dt
        f0 = math.exp(log_f)
        if d is None or not np.isfinite(d) or d <= 0:
            q = 0.0
        else:
            # D(q) increases with q up to very large yields; cap at 100 %/y.
            if _bucket_dividend(1.0, f0, r, dt) < d:
                raise ValueError(f"Dividend {d:,.2f} for bucket ending {t:g}Y exceeds the "
                                 f"forward ({f0:,.2f})")
            q = brentq(lambda x: _bucket_dividend(x, f0, r, dt) - d, 0.0, 1.0, xtol=1e-12)
        qs.append(q)
        log_f += (r - q) * dt
        t_prev = t
    return DividendCurve(tuple(float(t) for t in times), tuple(qs))


def dividend_points_from_curve(curve: DividendCurve, spot: float,
                               rate_curve: Curve) -> list[float]:
    """Inverse of `dividend_curve_from_points`: expected dividends paid per bucket."""
    out, t_prev, log_f = [], 0.0, math.log(spot)
    for q, t in zip(curve.yields, curve.times):
        dt = t - t_prev
        r = float(rate_integral(rate_curve, t) - rate_integral(rate_curve, t_prev)) / dt
        out.append(_bucket_dividend(q, math.exp(log_f), r, dt))
        log_f += (r - q) * dt
        t_prev = t
    return out
