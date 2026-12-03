"""Athena (autocallable) – Black-Scholes, Quasi-Monte Carlo (scrambled Sobol).

Coupon barrier = autocall barrier A (100% by default), with memory:
* At each observation date t_i, if S_{t_i} ≥ A·S0: pay C × (coupons since the last
  payment). On a callable date this also triggers early redemption at N, so the
  holder receives N + all accumulated coupons (classic Athena "in fine" coupon).
* Not called: at T, coupons (with memory) if S_T ≥ A·S0;
  capital N if S_T ≥ B·S0, else N·S_T/S0.

C = N·c/f. Dynamics, simulation and discounting: see pricing/autocall.py.
"""
from __future__ import annotations

from pricing.autocall import valuate_autocall
from pricing.base import MarketData, ModelSettings, Pricer, ProductTerms


class Athena(Pricer):
    name = "Athena"
    description = ("Autocallable with a conditional memory coupon at the autocall level: "
                   "all accumulated coupons are paid at the call (or at maturity if above A).")
    implemented = True

    def valuate(self, terms: ProductTerms, market: MarketData,
                model: ModelSettings) -> tuple[float, dict]:
        a = terms.autocall_barrier if terms.autocall_barrier is not None else 100.0
        return valuate_autocall(terms, market, model, coupon_barrier=a, memory=True)

    def price(self, terms: ProductTerms, market: MarketData,
              model: ModelSettings) -> float:
        return self.valuate(terms, market, model)[0]
