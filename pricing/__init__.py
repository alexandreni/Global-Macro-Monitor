"""Structured-product pricers used by the Smart Pricing page (one module per product)."""
from pricing.athena import Athena
from pricing.base import (FREQUENCIES, GREEKS, MarketData, ModelSettings, PricingResult,
                          ProductTerms, observation_schedule)
from pricing.curves import (DividendCurve, bootstrap, dividend_curve_from_points,
                            dividend_points_from_curve, flat_curve)
from pricing.phoenix import Phoenix
from pricing.rc_autocallable import AutocallableReverseConvertible
from pricing.reverse_convertible import ReverseConvertible

PRODUCTS = {
    "Reverse Convertible": ReverseConvertible(),
    "Reverse Convertible Autocallable": AutocallableReverseConvertible(),
    "Athena": Athena(),
    "Phoenix": Phoenix(),
}

# Which optional inputs each product shows in the UI.
FIELDS = {
    "Reverse Convertible": set(),
    "Reverse Convertible Autocallable": {"autocall", "non_call"},
    "Athena": {"autocall", "non_call"},
    "Phoenix": {"autocall", "non_call", "coupon_barrier", "snowball"},
}

UNDERLYINGS = {
    # name: (yahoo ticker, currency)
    "Euro Stoxx 50": ("^STOXX50E", "EUR"),
    "CAC 40": ("^FCHI", "EUR"),
    "DAX": ("^GDAXI", "EUR"),
    "S&P 500": ("^GSPC", "USD"),
    "Nasdaq 100": ("^NDX", "USD"),
    "Nikkei 225": ("^N225", "JPY"),
    "LVMH": ("MC.PA", "EUR"),
    "TotalEnergies": ("TTE.PA", "EUR"),
    "BNP Paribas": ("BNP.PA", "EUR"),
    "Apple": ("AAPL", "USD"),
    "Nvidia": ("NVDA", "USD"),
}

DEFAULT_RATE = {"EUR": 2.0, "USD": 4.0, "JPY": 0.5}

__all__ = ["PRODUCTS", "FIELDS", "UNDERLYINGS", "DEFAULT_RATE", "FREQUENCIES", "GREEKS",
           "MarketData", "ModelSettings", "PricingResult", "ProductTerms",
           "observation_schedule", "DividendCurve", "bootstrap", "dividend_curve_from_points",
           "dividend_points_from_curve", "flat_curve"]
