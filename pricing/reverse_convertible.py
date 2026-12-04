"""Reverse Convertible – Black-Scholes, Quasi-Monte Carlo (scrambled Sobol), daily steps.

Notation
--------
N        nominal                         P_issue  issue price, % of N
S0       initial fixing (Yahoo spot)     S_T      underlying at maturity
T        maturity (years)                B        barrier, % of S0;  H = B·S0
c        annual coupon (guaranteed)      f        coupons per year;  n = T·f
R(t)     ∫_0^t r(u)du, OIS curve         Q(t)     ∫_0^t q(u)du, dividend forward curve
σ        implied volatility              C = N·c / f   coupon per period

Payoff at maturity
------------------
    S_T ≥ H :  R_T = N
    S_T < H :  R_T = N · S_T / S0
    i.e.  R_T = N · [1 − 1{S_T<H} · (1 − S_T/S0)^+]     (+ coupons N·c·T paid on schedule)

With an American barrier, the indicator becomes 1{min_t S_t < H} (daily monitoring).

Dynamics (daily, Δt = 1/252, deterministic term structures of r and q):
    S_{t+Δt} = S_t · exp[ΔR − ΔQ − (ρσσ_FX + σ²/2)Δt + σ√Δt · Z],   Z = Φ⁻¹(U),  U ~ Sobol(0,1)^d
    ΔR = R(t+Δt) − R(t) from the OIS curve of the product currency, ΔQ = Q(t+Δt) − Q(t)
    from the dividend forward curve; ρσσ_FX = quanto adjustment, 0 if the product is paid
    in the underlying currency. European barrier: only S_T matters, so the log-drift
    collapses to R(T) − Q(T) − (ρσσ_FX + σ²/2)T.

Valuation
---------
    PV_coupons = Σ_k C · DF(0,t_k),          t_k = k / f
    PV_capital = DF(0,T) · (1/M) Σ_i R_i,    DF(0,t) = e^{−R(t) − s_f·t}
    FV = PV_coupons + PV_capital           → returned in % of N
(s_f is the issuer funding spread, 0 bp by default: it only affects discounting.)
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from pricing.base import MarketData, ModelSettings, Pricer, ProductTerms
from pricing.qmc import sobol_normals as _sobol_normals

DAYS_PER_YEAR = 252


@lru_cache(maxsize=8)
def _terminal_brownian(n_steps: int, n_paths: int, seed: int) -> np.ndarray:
    """Σ_j Z_j for every path: all a European barrier needs. Cached, so Greeks bumps
    reuse the exact same draws (common random numbers)."""
    return np.concatenate([z.sum(axis=1) for z in _sobol_normals(n_steps, n_paths, seed)])


def _log_paths_stats(n_steps, n_paths, seed, drift, vol_step, log_h):
    """American barrier: (log S_T/S0 per path, knock-in flag per path), daily monitoring."""
    log_st, hit = [], []
    for z in _sobol_normals(n_steps, n_paths, seed):
        x = np.cumsum(drift + vol_step * z, axis=1)      # log(S_t / S_spot)
        log_st.append(x[:, -1])
        hit.append(x.min(axis=1) < log_h)
    return np.concatenate(log_st), np.concatenate(hit)


class ReverseConvertible(Pricer):
    name = "Reverse Convertible"
    description = ("Fixed coupon paid whatever happens; capital at risk if the underlying "
                   "ends below the protection barrier.")
    implemented = True

    def valuate(self, terms: ProductTerms, market: MarketData,
                model: ModelSettings) -> tuple[float, dict[str, float]]:
        T = terms.tenor_years
        f = terms.obs_per_year
        n = max(1, round(T * f))
        c = terms.coupon_pa / 100
        B = terms.capital_barrier / 100
        sigma = market.volatility / 100
        S0, S = market.s0, market.spot
        N = 1.0                                   # work per unit of nominal → % output

        n_steps = max(1, round(T * DAYS_PER_YEAR))
        dt = T / n_steps
        M = int(model.n_paths)
        drift = market.log_drift(np.arange(n_steps + 1) * dt)   # per daily step (curves)
        vol_step = sigma * np.sqrt(dt)

        # ---- simulate S_T (and the knock-in event) -------------------------
        log_h = np.log(B * S0 / S)                # barrier in log-moneyness of current spot
        if terms.barrier_type == "American":
            log_st, knocked = _log_paths_stats(n_steps, M, model.seed, drift, vol_step, log_h)
        else:
            log_st = drift.sum() + vol_step * _terminal_brownian(n_steps, M, model.seed)
            knocked = log_st < log_h
        perf = (S / S0) * np.exp(log_st)          # S_T / S0

        # ---- payoff: R_i = N [1 − I_i (1 − S_T/S0)^+] -------------------------
        redemption = N * (1 - knocked * np.maximum(1 - perf, 0.0))

        # ---- discounting ------------------------------------------------------
        t_k = np.arange(1, n + 1) / f
        coupon = N * c / f                        # C
        pv_coupons = float(np.sum(coupon * market.discount(t_k, terms.discount_spread)))
        df_T = float(market.discount(T, terms.discount_spread))
        pv_capital = float(df_T * redemption.mean())
        fv = pv_coupons + pv_capital
        se = float(df_T * redemption.std(ddof=1) / np.sqrt(M))   # MC-equivalent std error

        extras = {
            "PV coupons": pv_coupons * 100,
            "PV capital": pv_capital * 100,
            "Expected redemption": float(redemption.mean()) * 100,
            "Knock-in probability": float(knocked.mean()) * 100,
            "Discount factor DF(0,T)": float(df_T),
            "Std error (MC equiv.)": se * 100,
            "Paths × daily steps": float(M * n_steps),
        }
        return fv * 100, extras

    def price(self, terms: ProductTerms, market: MarketData,
              model: ModelSettings) -> float:
        return self.valuate(terms, market, model)[0]
