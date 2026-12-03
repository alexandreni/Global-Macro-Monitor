"""Common objects for the structured-product pricers.

Every product module defines a subclass of `Pricer` and only has to implement
`price(terms, market, model) -> float` (price in % of notional, e.g. 98.10).
Greeks are computed generically here by bump-and-reprice, so they work as soon
as `price` is implemented (for Monte Carlo, keep the same seed across bumps:
common random numbers make the finite differences stable).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

FREQUENCIES = {"Quarterly": 4, "Semi-annual": 2, "Annual": 1}


# --------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class ProductTerms:
    """Contract terms entered in the UI. Levels are in % of the initial fixing."""
    product: str                     # key of pricing.PRODUCTS
    tenor_years: float               # maturity, in years
    coupon_pa: float                 # coupon, % per annum
    frequency: str                   # "Quarterly" | "Semi-annual" | "Annual"
    capital_barrier: float = 60.0    # knock-in / protection barrier, % of initial
    barrier_type: str = "European"   # "European" (at maturity) | "American" (daily)
    autocall_barrier: float | None = None   # autocallables only
    non_call_months: int = 0                # autocallables only
    coupon_barrier: float | None = None     # Phoenix only
    snowball: bool = False                  # Phoenix only (memory coupon)
    notional: float = 1_000_000.0           # N, in product currency
    issue_price: float = 100.0              # P_issue, % of notional
    currency: str = "EUR"                   # product (payment) currency
    funding_spread: float = 0.0             # issuer funding spread over OIS, bp

    @property
    def discount_spread(self) -> float:
        """Funding spread in % (added to the OIS rate for discounting only)."""
        return self.funding_spread / 100

    @property
    def obs_per_year(self) -> int:
        return FREQUENCIES[self.frequency]

    @property
    def coupon_per_period(self) -> float:
        """Coupon paid at each observation date, % of notional."""
        return self.coupon_pa / self.obs_per_year


@dataclass(frozen=True)
class MarketData:
    """Market inputs. Rates / yields / vol in %, spot in underlying currency."""
    underlying: str
    ticker: str
    currency: str            # underlying currency
    spot: float
    volatility: float        # % (implied or realised proxy)
    rate: float              # OIS rate of the product currency, % continuous
    dividend_yield: float    # % continuous
    fx_vol: float = 0.0      # quanto only: vol of the FX rate (product ccy per underlying ccy), %
    fx_corr: float = 0.0     # quanto only: correlation(underlying, FX rate)
    strike: float | None = None  # initial fixing S0 (None = spot, i.e. product struck today)

    @property
    def s0(self) -> float:
        return self.strike if self.strike else self.spot

    @property
    def quanto_adjustment(self) -> float:
        """ρ·σ_S·σ_FX in % (0 when the product is paid in the underlying currency)."""
        return self.fx_corr * self.volatility * self.fx_vol / 100

    @property
    def growth_rate(self) -> float:
        """Risk-neutral drift of the underlying in the product measure, % (r − q − ρσσ_FX)."""
        return self.rate - self.dividend_yield - self.quanto_adjustment


@dataclass(frozen=True)
class ModelSettings:
    model: str = "Black-Scholes · Sobol QMC"
    n_paths: int = 2 ** 16
    seed: int = 42
    steps_per_year: int = 252


# --------------------------------------------------------------------------
# Outputs
# --------------------------------------------------------------------------
@dataclass
class PricingResult:
    price: float | None                      # % of notional
    greeks: dict[str, float | None] = field(default_factory=dict)
    extras: dict[str, float] = field(default_factory=dict)   # e.g. autocall probabilities
    status: str = "ok"                       # "ok" | "pending" | "error"
    message: str = ""


GREEKS = {
    # name: (unit shown in the UI, definition)
    "Delta": ("% / 1% spot", "Change in price (pts of notional) for a +1% move in spot"),
    "Gamma": ("Δ / 1% spot", "Change in delta for a +1% move in spot"),
    "Vega": ("% / 1 vol pt", "Change in price for +1 volatility point"),
    "Rho": ("% / +1 bp", "Change in price for a +1 bp parallel shift in rates"),
    "Duration": ("years", "Modified duration: −(1/P)·∂P/∂r"),
}


# --------------------------------------------------------------------------
# Helpers shared by the pricers
# --------------------------------------------------------------------------
def observation_schedule(terms: ProductTerms) -> list[dict]:
    """One row per observation date: time (years), month, autocallable flag."""
    n = max(1, round(terms.tenor_years * terms.obs_per_year))
    step = 12 / terms.obs_per_year
    rows = []
    for i in range(1, n + 1):
        month = round(i * step)
        rows.append({
            "n": i,
            "t": month / 12,
            "month": month,
            "autocallable": (terms.autocall_barrier is not None
                             and month >= terms.non_call_months and i < n),
            "final": i == n,
        })
    return rows


class Pricer:
    """Base class: subclasses implement `price`. Greeks come for free."""

    name: str = ""
    description: str = ""
    implemented: bool = False

    # ---- to implement in each product module ---------------------------------
    def price(self, terms: ProductTerms, market: MarketData,
              model: ModelSettings) -> float:
        raise NotImplementedError(f"{self.name}: pricer not implemented yet")

    def valuate(self, terms: ProductTerms, market: MarketData,
                model: ModelSettings) -> tuple[float, dict[str, float]]:
        """(price, extras shown in the UI). Override to expose a breakdown."""
        return self.price(terms, market, model), {}

    # ---- generic greeks by bump-and-reprice ----------------------------------
    def greeks(self, terms: ProductTerms, market: MarketData, model: ModelSettings,
               base: float) -> dict[str, float]:
        # The initial fixing S0 (strike, barrier H = B·S0) stays fixed while spot moves.
        market = replace(market, strike=market.s0)
        h = 0.01                                       # 1% spot bump
        up = self.price(terms, replace(market, spot=market.spot * (1 + h)), model)
        dn = self.price(terms, replace(market, spot=market.spot * (1 - h)), model)
        delta = (up - dn) / 2                          # pts per 1% spot
        gamma = up - 2 * base + dn                     # Δdelta per 1% spot
        v_up = self.price(terms, replace(market, volatility=market.volatility + 1), model)
        vega = v_up - base
        r_up = self.price(terms, replace(market, rate=market.rate + 0.01), model)
        rho = r_up - base                              # per +1 bp
        duration = -(rho / 1e-4) / base if base else float("nan")
        return {"Delta": delta, "Gamma": gamma, "Vega": vega, "Rho": rho,
                "Duration": duration}

    def run(self, terms: ProductTerms, market: MarketData,
            model: ModelSettings) -> PricingResult:
        try:
            p, extras = self.valuate(terms, market, model)
        except NotImplementedError as e:
            return PricingResult(None, {g: None for g in GREEKS}, status="pending",
                                 message=str(e))
        try:
            g = self.greeks(terms, market, model, p)
        except Exception as e:  # noqa: BLE001
            return PricingResult(p, {k: None for k in GREEKS}, extras, status="error",
                                 message=f"Greeks failed: {e}")
        return PricingResult(p, g, extras)
