"""Autocallable Reverse Convertible – Black-Scholes, Quasi-Monte Carlo (scrambled Sobol).

Notation
--------
S0 initial fixing · N nominal · c annual coupon · f payments per year · T maturity
A autocall barrier (% S0) · B protection barrier (% S0)
Observation dates t_i = i/f, i = 1..n, n = T·f ;  coupon C_i = N·c/f (unconditional)

Cash flows of path j
--------------------
τ_j = first t_i (outside the non-call period, i < n) with S_{t_i} ≥ A·S0, else T.
    called at t_k :  CF_{t_i} = C_i (i<k),  N + C_k (i=k),  0 (i>k)
    never called  :  CF_{t_i} = C_i (i<n),  CF_T = R_T + C_n,
                     R_T = N if S_T ≥ B·S0 else N·S_T/S0

Dynamics, simulation and discounting: see pricing/autocall.py.
"""
from __future__ import annotations

from pricing.autocall import valuate_autocall
from pricing.base import MarketData, ModelSettings, Pricer, ProductTerms


class AutocallableReverseConvertible(Pricer):
    name = "Reverse Convertible Autocallable"
    description = ("Fixed coupon at every date; redeemed early at par if the underlying is "
                   "above the autocall barrier after the non-call period.")
    implemented = True

    def valuate(self, terms: ProductTerms, market: MarketData,
                model: ModelSettings) -> tuple[float, dict]:
        return valuate_autocall(terms, market, model, coupon_barrier=None, memory=False)

    def price(self, terms: ProductTerms, market: MarketData,
              model: ModelSettings) -> float:
        return self.valuate(terms, market, model)[0]
