"""Phoenix (autocallable) – Black-Scholes, Quasi-Monte Carlo (scrambled Sobol).

Coupon barrier CB between the protection barrier B and the autocall barrier A
(B ≤ CB ≤ A):
* At each observation date t_i, if S_{t_i} ≥ CB·S0: pay C (snowball = No) or
  C × (coupons since the last payment) (snowball = Yes, memory effect).
* Early redemption at N on the first callable date with S_{t_i} ≥ A·S0.
* Not called: at T, coupon rule as above; capital N if S_T ≥ B·S0, else N·S_T/S0.

C = N·c/f. Dynamics, simulation and discounting: see pricing/autocall.py.
"""
from __future__ import annotations

from pricing.autocall import valuate_autocall
from pricing.base import MarketData, ModelSettings, Pricer, ProductTerms


class Phoenix(Pricer):
    name = "Phoenix"
    description = ("Autocallable paying a conditional coupon whenever the underlying is "
                   "above the coupon barrier; optional memory (snowball) effect.")
    implemented = True

    def valuate(self, terms: ProductTerms, market: MarketData,
                model: ModelSettings) -> tuple[float, dict]:
        cb = terms.coupon_barrier if terms.coupon_barrier is not None else 70.0
        return valuate_autocall(terms, market, model, coupon_barrier=cb,
                                memory=terms.snowball)

    def price(self, terms: ProductTerms, market: MarketData,
              model: ModelSettings) -> float:
        return self.valuate(terms, market, model)[0]
