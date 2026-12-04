"""Shared autocall engine – Black-Scholes, Quasi-Monte Carlo (scrambled Sobol).

Used by the Autocallable Reverse Convertible, Athena and Phoenix, which only differ
by their coupon rule:

    coupon_barrier = None          → fixed coupon C at every date until redemption
    coupon_barrier = CB, memory=F  → C paid at t_i only if S_{t_i} ≥ CB·S0
    coupon_barrier = CB, memory=T  → if S_{t_i} ≥ CB·S0, pay C × (all coupons since the
                                     last payment)  ("snowball" / memory effect)

Common mechanics (path j)
-------------------------
Observation dates t_i = i/f, i = 1..n, C = N·c/f.
τ_j = first callable t_i (month ≥ non-call period, i < n) with S_{t_i} ≥ A·S0, else T.
    called at t_k : coupon rule at t_1..t_k, plus N at t_k, nothing after.
    not called    : coupon rule at t_1..t_n, plus R_T at T,
                    R_T = N if S_T ≥ B·S0 else N·S_T/S0
                    (American barrier: loss if min daily S_t < B·S0 and S_T < S0).
Dynamics (term structures of rates and dividends):
    S_{t_{i+1}} = S_{t_i}·exp[∫_{t_i}^{t_{i+1}} (r(u) − q(u)) du − (ρσσ_FX + σ²/2)Δt + σ√Δt·Z_i]
    ∫ r du = R(t_{i+1}) − R(t_i) from the OIS curve of the product currency (R(t) = z(t)·t),
    ∫ q du = Q(t_{i+1}) − Q(t_i) from the dividend forward curve (piecewise-flat yields),
    Z_i = Φ⁻¹(U_i), U ~ Sobol[0,1]^d with d = n dates (daily grid if American barrier).
ρσσ_FX = quanto adjustment (0 if the product is paid in the underlying currency).
Price = (1/M) Σ_j Σ_i DF(0,t_i)·CF_{t_i}^{(j)},  DF(0,t) = e^{−R(t) − s_f·t},  s_f = funding spread.
"""
from __future__ import annotations

import numpy as np

from pricing.base import MarketData, ModelSettings, ProductTerms, observation_schedule
from pricing.qmc import sobol_matrix, sobol_normals

DAYS_PER_YEAR = 252


def simulate_obs(terms: ProductTerms, market: MarketData, model: ModelSettings,
                 n: int, dt: float, vol: float):
    """(S_{t_i}/S0 at each observation date [M × n], daily knock-in flag [M] or None)."""
    s_ratio = market.spot / market.s0
    M, seed = int(model.n_paths), model.seed
    if terms.barrier_type != "American":
        drift = market.log_drift(np.arange(n + 1) * dt)    # one term per observation period
        z = sobol_matrix(n, M, seed)                       # d = n observation dates
        log_s = np.cumsum(drift + vol * np.sqrt(dt) * z, axis=1)
        return s_ratio * np.exp(log_s), None
    k = max(1, round(DAYS_PER_YEAR * dt))                  # daily steps per period
    h = dt / k
    drift = market.log_drift(np.arange(n * k + 1) * h)     # one term per daily step
    log_b = np.log(terms.capital_barrier / 100 / s_ratio)
    perf, ki = [], []
    for z in sobol_normals(n * k, M, seed):
        x = np.cumsum(drift + vol * np.sqrt(h) * z, axis=1)
        perf.append(s_ratio * np.exp(x[:, k - 1::k]))
        ki.append(x.min(axis=1) < log_b)
    return np.concatenate(perf), np.concatenate(ki)


def valuate_autocall(terms: ProductTerms, market: MarketData, model: ModelSettings,
                     coupon_barrier: float | None, memory: bool) -> tuple[float, dict]:
    f = terms.obs_per_year
    sched = observation_schedule(terms)
    n = len(sched)
    dt = 1 / f
    t = np.array([row["t"] for row in sched])
    sigma = market.volatility / 100
    A = (terms.autocall_barrier if terms.autocall_barrier is not None else 100.0) / 100
    B = terms.capital_barrier / 100
    N = 1.0
    C = N * terms.coupon_pa / 100 / f

    perf, ki_path = simulate_obs(terms, market, model, n, dt, sigma)
    M = perf.shape[0]
    df = market.discount(t, terms.discount_spread)         # OIS curve + funding spread

    # ---- 1. first autocall date τ_j -----------------------------------------------
    callable_ = np.array([row["autocallable"] for row in sched])
    hit = (perf >= A) & callable_
    called = hit.any(axis=1)
    k = np.where(called, hit.argmax(axis=1), n - 1)       # index of the last cash-flow date

    # ---- 2. coupons (paid while the product is alive, i ≤ k) ------------------------
    pv_coupons = np.zeros(M)
    n_coupons = np.zeros(M)
    last_paid = np.full(M, -1)                            # index of the last coupon date
    for i in range(n):
        alive = i <= k
        if coupon_barrier is None:
            units = np.ones(M)
        else:
            cond = perf[:, i] >= coupon_barrier / 100
            units = np.where(cond, (i - last_paid) if memory else 1, 0)
            last_paid = np.where(cond & alive, i, last_paid)
        units = units * alive
        pv_coupons += df[i] * C * units
        n_coupons += units

    # ---- 3. capital ------------------------------------------------------------------
    s_T = perf[:, -1]
    knocked = (s_T < B) if ki_path is None else (ki_path & (s_T < 1.0))
    redemption = np.where(called, N, np.where(knocked, N * s_T, N))
    knocked &= ~called
    pv_capital = df[k] * redemption
    pv = pv_coupons + pv_capital

    extras = {
        "PV coupons": float(pv_coupons.mean()) * 100,
        "PV capital": float(pv_capital.mean()) * 100,
        "Autocall probability": float(called.mean()) * 100,
        "Knock-in probability": float(knocked.mean()) * 100,
        "Expected coupons paid (#)": float(n_coupons.mean()),
        "Expected life (years)": float(t[k].mean()),
        "Std error (MC equiv.)": float(pv.std(ddof=1) / np.sqrt(M)) * 100,
        "Paths": float(M),
        "call_probs": [float((called & (k == i)).mean()) * 100 for i in range(n)],
    }
    return float(pv.mean()) * 100, extras
