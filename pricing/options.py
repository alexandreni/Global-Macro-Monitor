"""Vanilla & light-exotic option pricers (Equity / Index / FX).

All functions take decimals (rates, yields and vol as 0.03 for 3%) and T in years.
`q` is the continuous dividend yield (Equity / Index) or the foreign risk-free rate r_f
(FX, Garman-Kohlhagen): the same formulas cover both asset classes.

Models
------
* European vanilla        Black-Scholes-Merton / Garman-Kohlhagen closed form.
* Digital (European)      Cash-or-Nothing (pays Q) and Asset-or-Nothing (pays S_T).
* Barrier (European)      Rubinstein & Reiner (1991) closed forms, continuous monitoring,
                          factors A..F as in Haug (2007). Optional Broadie-Glasserman-Kou
                          shift of the barrier for discrete monitoring.
* American vanilla        Cox-Ross-Rubinstein binomial tree with the BSM control variate
                          (Am_tree − Eu_tree + Eu_BSM), or Barone-Adesi & Whaley (1987).

Greeks are central finite differences of the pricing function, the same way for every
product so that barriers, digitals and American options are treated homogeneously.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
from scipy.special import ndtr

KINDS = ("Vanilla", "Digital", "Barrier")
DIGITALS = ("Cash-or-Nothing", "Asset-or-Nothing")
BARRIERS = {"DI": "Down-and-In", "DO": "Down-and-Out", "UI": "Up-and-In", "UO": "Up-and-Out"}
MONITORING = {"Continuous": None, "Daily close": 1 / 252, "Weekly": 1 / 52, "Monthly": 1 / 12}
AMERICAN_METHODS = ("CRR binomial", "Barone-Adesi-Whaley")
BGK_BETA = 0.5826                     # −ζ(1/2)/√(2π), Broadie-Glasserman-Kou (1997)


def N(x):
    return ndtr(x)


def n(x):
    return math.exp(-0.5 * x * x) / math.sqrt(2 * math.pi)


# --------------------------------------------------------------------------
# Contract
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class OptionSpec:
    cp: str = "Call"                    # "Call" | "Put"
    strike: float = 100.0
    kind: str = "Vanilla"               # "Vanilla" | "Digital" | "Barrier"
    exercise: str = "European"          # "European" | "American" (vanilla only)
    digital: str = "Cash-or-Nothing"    # digital only
    payout: float = 1.0                 # Q, cash-or-nothing payout per unit
    barrier_type: str = "DO"            # "DI" | "DO" | "UI" | "UO"
    barrier: float = 80.0               # H
    rebate: float = 0.0                 # R per unit (KI: paid at expiry if never hit;
                                        #             KO: paid at the hitting time)
    monitoring: str = "Continuous"      # key of MONITORING
    american_method: str = "CRR binomial"
    steps: int = 200                    # CRR steps

    @property
    def phi(self) -> int:
        return 1 if self.cp == "Call" else -1

    @property
    def is_american(self) -> bool:
        return self.kind == "Vanilla" and self.exercise == "American"


# --------------------------------------------------------------------------
# European closed forms
# --------------------------------------------------------------------------
def d1d2(S, K, T, r, q, v):
    sq = v * math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * v * v) * T) / sq
    return d1, d1 - sq


def bsm(S, K, T, r, q, v, phi=1):
    """European vanilla (BSM / Garman-Kohlhagen). phi = +1 call, −1 put."""
    if T <= 0:
        return max(phi * (S - K), 0.0)
    d1, d2 = d1d2(S, K, T, r, q, v)
    return phi * (S * math.exp(-q * T) * N(phi * d1) - K * math.exp(-r * T) * N(phi * d2))


def digital(S, K, T, r, q, v, phi=1, style="Cash-or-Nothing", Q=1.0):
    """European binary: cash-or-nothing pays Q, asset-or-nothing pays S_T if ITM."""
    if T <= 0:
        itm = phi * (S - K) > 0
        return (Q if style == "Cash-or-Nothing" else S) * itm
    d1, d2 = d1d2(S, K, T, r, q, v)
    if style == "Cash-or-Nothing":
        return Q * math.exp(-r * T) * N(phi * d2)
    return S * math.exp(-q * T) * N(phi * d1)


def breached(S, H, btype) -> bool:
    return S <= H if btype[0] == "D" else S >= H


def bgk_barrier(H, v, btype, dt):
    """Broadie-Glasserman-Kou: continuous-equivalent barrier for discrete monitoring."""
    if dt is None:
        return H
    shift = BGK_BETA * v * math.sqrt(dt)
    return H * math.exp(-shift if btype[0] == "D" else shift)


def barrier(S, K, H, R, T, r, q, v, phi=1, btype="DO"):
    """Rubinstein-Reiner (1991) single barrier, continuous monitoring (Haug's A..F)."""
    knock_in = btype[1] == "I"
    if breached(S, H, btype):            # barrier already hit today
        return bsm(S, K, T, r, q, v, phi) if knock_in else R
    if T <= 0:                           # alive at expiry, barrier never touched
        return R if knock_in else max(phi * (S - K), 0.0)

    eta = 1 if btype[0] == "D" else -1
    sq = v * math.sqrt(T)
    mu = (r - q - 0.5 * v * v) / (v * v)
    lam = math.sqrt(mu * mu + 2 * r / (v * v)) if mu * mu + 2 * r / (v * v) > 0 else 0.0
    dq, dr = math.exp(-q * T), math.exp(-r * T)
    hs = H / S

    x1 = math.log(S / K) / sq + (1 + mu) * sq
    x2 = math.log(S / H) / sq + (1 + mu) * sq
    y1 = math.log(H * H / (S * K)) / sq + (1 + mu) * sq
    y2 = math.log(H / S) / sq + (1 + mu) * sq
    z = math.log(H / S) / sq + lam * sq

    A = phi * S * dq * N(phi * x1) - phi * K * dr * N(phi * x1 - phi * sq)
    B = phi * S * dq * N(phi * x2) - phi * K * dr * N(phi * x2 - phi * sq)
    C = (phi * S * dq * hs ** (2 * (mu + 1)) * N(eta * y1)
         - phi * K * dr * hs ** (2 * mu) * N(eta * y1 - eta * sq))
    D = (phi * S * dq * hs ** (2 * (mu + 1)) * N(eta * y2)
         - phi * K * dr * hs ** (2 * mu) * N(eta * y2 - eta * sq))
    E = R * dr * (N(eta * x2 - eta * sq) - hs ** (2 * mu) * N(eta * y2 - eta * sq))
    F = R * (hs ** (mu + lam) * N(eta * z) + hs ** (mu - lam) * N(eta * z - 2 * eta * lam * sq))

    above = K > H
    call = phi == 1
    table = {
        # (btype, call, K > H): value
        ("DI", True, True): C + E,            ("DI", True, False): A - B + D + E,
        ("UI", True, True): A + E,            ("UI", True, False): B - C + D + E,
        ("DO", True, True): A - C + F,        ("DO", True, False): B - D + F,
        ("UO", True, True): F,                ("UO", True, False): A - B + C - D + F,
        ("DI", False, True): B - C + D + E,   ("DI", False, False): A + E,
        ("UI", False, True): A - B + D + E,   ("UI", False, False): C + E,
        ("DO", False, True): A - B + C - D + F, ("DO", False, False): F,
        ("UO", False, True): B - D + F,       ("UO", False, False): A - C + F,
    }
    return table[(btype, call, above)]


# --------------------------------------------------------------------------
# American vanilla
# --------------------------------------------------------------------------
def crr(S, K, T, r, q, v, phi=1, steps=200, american=True):
    """Cox-Ross-Rubinstein tree, early exercise checked at every node."""
    if T <= 0:
        return max(phi * (S - K), 0.0)
    dt = T / steps
    u = math.exp(v * math.sqrt(dt))
    d = 1 / u
    p = (math.exp((r - q) * dt) - d) / (u - d)
    if not 0 < p < 1:
        raise ValueError("CRR: risk-neutral probability outside (0, 1); increase steps")
    disc = math.exp(-r * dt)
    j = np.arange(steps + 1)
    V = np.maximum(phi * (S * u ** (steps - 2 * j) - K), 0.0)
    for i in range(steps - 1, -1, -1):
        V = disc * (p * V[:-1] + (1 - p) * V[1:])
        if american:
            V = np.maximum(V, phi * (S * u ** (i - 2 * j[: i + 1]) - K))
    return float(V[0])


def crr_tree_greeks(S, K, T, r, q, v, phi=1, steps=200, american=True):
    """(V, Δ, Γ, Θ per year) read on the nodes of an extended CRR tree (Pelsser-Vorst):
    the root sits two steps before t = 0, so t = 0 carries the nodes S·u², S, S·d² and
    the lattice does not move with S (no strike-position noise in Delta / Gamma)."""
    dt = T / steps
    u = math.exp(v * math.sqrt(dt))
    d = 1 / u
    p = (math.exp((r - q) * dt) - d) / (u - d)
    if not 0 < p < 1:
        raise ValueError("CRR: risk-neutral probability outside (0, 1); increase steps")
    disc = math.exp(-r * dt)
    M = steps + 2
    j = np.arange(M + 1)
    V = np.maximum(phi * (S * u ** (M - 2 * j) - K), 0.0)
    V4 = None
    for i in range(M - 1, 1, -1):
        V = disc * (p * V[:-1] + (1 - p) * V[1:])
        if american:
            V = np.maximum(V, phi * (S * u ** (i - 2 * j[: i + 1]) - K))
        if i == 4:
            V4 = V
    su, sd = S * u * u, S * d * d
    delta = (V[0] - V[2]) / (su - sd)
    gamma = ((V[0] - V[1]) / (su - S) - (V[1] - V[2]) / (S - sd)) / (0.5 * (su - sd))
    theta = ((V4[2] if V4 is not None else V[1]) - V[1]) / (2 * dt)
    return float(V[1]), float(delta), float(gamma), float(theta)


def crr_cv(S, K, T, r, q, v, phi=1, steps=200):
    """American price with the BSM control variate: Am_tree − Eu_tree + Eu_BSM."""
    if T <= 0:
        return max(phi * (S - K), 0.0)
    am = crr(S, K, T, r, q, v, phi, steps, True)
    eu = crr(S, K, T, r, q, v, phi, steps, False)
    return max(am - eu + bsm(S, K, T, r, q, v, phi), max(phi * (S - K), 0.0))


def _baw_critical(K, T, r, b, v, phi):
    """Critical exercise price S* of Barone-Adesi-Whaley (Newton iteration, Haug)."""
    Nn, m = 2 * b / (v * v), 2 * r / (v * v)
    k = 1 - math.exp(-r * T)
    sq = v * math.sqrt(T)
    sign = 1 if phi == 1 else -1
    q_inf = (-(Nn - 1) + sign * math.sqrt((Nn - 1) ** 2 + 4 * m)) / 2
    qq = (-(Nn - 1) + sign * math.sqrt((Nn - 1) ** 2 + 4 * m / k)) / 2
    s_inf = K / (1 - 1 / q_inf)
    if phi == 1:
        h = -(b * T + 2 * sq) * K / (s_inf - K)
        Si = K + (s_inf - K) * (1 - math.exp(h))
    else:
        h = (b * T - 2 * sq) * K / (K - s_inf)
        Si = s_inf + (K - s_inf) * math.exp(h)
    carry = math.exp((b - r) * T)
    for _ in range(100):
        d1 = (math.log(Si / K) + (b + 0.5 * v * v) * T) / sq
        euro = bsm(Si, K, T, r, r - b, v, phi)
        if phi == 1:
            lhs = Si - K
            rhs = euro + (1 - carry * N(d1)) * Si / qq
            slope = carry * N(d1) * (1 - 1 / qq) + (1 - carry * n(d1) / sq) / qq
            if abs(lhs - rhs) / K < 1e-8:
                break
            Si = (K + rhs - slope * Si) / (1 - slope)
        else:
            lhs = K - Si
            rhs = euro - (1 - carry * N(-d1)) * Si / qq
            slope = -carry * N(-d1) * (1 - 1 / qq) - (1 + carry * n(-d1) / sq) / qq
            if abs(lhs - rhs) / K < 1e-8:
                break
            Si = (K - rhs + slope * Si) / (1 + slope)
    return Si, qq


def baw(S, K, T, r, q, v, phi=1):
    """Barone-Adesi & Whaley (1987) quadratic approximation of the American price."""
    if T <= 0:
        return max(phi * (S - K), 0.0)
    b = r - q
    euro = bsm(S, K, T, r, q, v, phi)
    # No early-exercise premium: call without carry cost, put with non-positive rates.
    if (phi == 1 and b >= r) or (phi == -1 and r <= 0):
        return euro
    Sk, qq = _baw_critical(K, T, r, b, v, phi)
    sq = v * math.sqrt(T)
    d1 = (math.log(Sk / K) + (b + 0.5 * v * v) * T) / sq
    carry = math.exp((b - r) * T)
    if phi == 1:
        if S >= Sk:
            return S - K
        A2 = Sk / qq * (1 - carry * N(d1))
        return euro + A2 * (S / Sk) ** qq
    if S <= Sk:
        return K - S
    A1 = -Sk / qq * (1 - carry * N(-d1))
    return euro + A1 * (S / Sk) ** qq


def baw_critical_price(K, T, r, q, v, phi=1) -> float | None:
    b = r - q
    if T <= 0 or (phi == 1 and b >= r) or (phi == -1 and r <= 0):
        return None
    return _baw_critical(K, T, r, b, v, phi)[0]


# --------------------------------------------------------------------------
# Dispatcher, payoff and Greeks
# --------------------------------------------------------------------------
def price(spec: OptionSpec, S, T, r, q, v) -> float:
    """Unit price (per 1 unit of underlying, in the quote / domestic currency)."""
    K, phi = spec.strike, spec.phi
    if spec.kind == "Digital":
        return digital(S, K, T, r, q, v, phi, spec.digital, spec.payout)
    if spec.kind == "Barrier":
        H = bgk_barrier(spec.barrier, v, spec.barrier_type, MONITORING[spec.monitoring])
        if breached(S, spec.barrier, spec.barrier_type):
            H = spec.barrier
        return barrier(S, K, H, spec.rebate, T, r, q, v, phi, spec.barrier_type)
    if spec.is_american:
        if spec.american_method == "Barone-Adesi-Whaley":
            return baw(S, K, T, r, q, v, phi)
        return crr_cv(S, K, T, r, q, v, phi, spec.steps)
    return bsm(S, K, T, r, q, v, phi)


def payoff(spec: OptionSpec, ST: np.ndarray) -> np.ndarray:
    """Payoff at expiry as a function of S_T. For barriers the knock status is read
    from S_T only (path assumed not to have crossed H before expiry)."""
    ST = np.asarray(ST, dtype=float)
    K, phi = spec.strike, spec.phi
    vanilla = np.maximum(phi * (ST - K), 0.0)
    if spec.kind == "Digital":
        itm = phi * (ST - K) > 0
        return np.where(itm, spec.payout if spec.digital == "Cash-or-Nothing" else ST, 0.0)
    if spec.kind == "Barrier":
        hit = ST <= spec.barrier if spec.barrier_type[0] == "D" else ST >= spec.barrier
        if spec.barrier_type[1] == "I":
            return np.where(hit, vanilla, spec.rebate)
        return np.where(hit, spec.rebate, vanilla)
    return vanilla


@dataclass(frozen=True)
class Greeks:
    price: float
    delta: float     # ∂V/∂S
    gamma: float     # ∂²V/∂S²
    vega: float      # ∂V/∂σ per +1 vol pt
    theta: float     # V(T − 1 day) − V(T), per calendar day
    rho: float       # ∂V/∂r per +1% (domestic rate r_d for FX)
    rho_f: float     # ∂V/∂q per +1% (dividend yield / foreign rate r_f)
    vanna: float     # ∂²V/∂S∂σ per +1 vol pt (change in delta)
    volga: float     # ∂²V/∂σ² per (1 vol pt)² (change in vega)


def greeks(spec: OptionSpec, S, T, r, q, v, day: float = 1 / 365) -> Greeks:
    """Central finite differences on the pricing function (all products alike)."""
    f = lambda s=S, t=T, rr=r, qq=q, vv=v: price(spec, s, t, rr, qq, vv)  # noqa: E731
    tree = spec.is_american and spec.american_method == "CRR binomial" and T > 0
    hs, hv, hr = S * 1e-3, (1e-2 if tree else 1e-3), 1e-4
    p0 = f()
    vu, vd = f(vv=v + hv), f(vv=max(v - hv, 1e-6))
    theta = f(t=T - day) - p0 if T - day > 0 else f(t=0.0) - p0
    if tree:
        # Delta / Gamma / Theta from the tree nodes, with the BSM control variate:
        # G = G_tree(American) − G_tree(European) + G_BSM. Vanna = ∂Δ/∂σ on tree deltas.
        def tree_dg(vv):
            k, ph, m = spec.strike, spec.phi, spec.steps
            am = crr_tree_greeks(S, k, T, r, q, vv, ph, m, True)
            eu = crr_tree_greeks(S, k, T, r, q, vv, ph, m, False)
            b = lambda s=S, t=T: bsm(s, k, t, r, q, vv, ph)  # noqa: E731
            bs_d = (b(s=S + hs) - b(s=S - hs)) / (2 * hs)
            bs_g = (b(s=S + hs) - 2 * b() + b(s=S - hs)) / hs ** 2
            bs_t = (b(t=T - day) - b()) / day if T - day > 0 else 0.0
            # all three thetas are ∂V/∂t in calendar time (value change as time passes)
            return am[1] - eu[1] + bs_d, am[2] - eu[2] + bs_g, am[3] - eu[3] + bs_t
        delta, gamma, th_year = tree_dg(v)
        theta = th_year * day
        vanna = (tree_dg(v + hv)[0] - tree_dg(max(v - hv, 1e-6))[0]) / (2 * hv) / 100
    else:
        up, dn = f(s=S + hs), f(s=S - hs)
        uu, ud = f(s=S + hs, vv=v + hv), f(s=S + hs, vv=v - hv)
        du, dd = f(s=S - hs, vv=v + hv), f(s=S - hs, vv=v - hv)
        delta = (up - dn) / (2 * hs)
        gamma = (up - 2 * p0 + dn) / hs ** 2
        vanna = (uu - ud - du + dd) / (4 * hs * hv) / 100
    return Greeks(
        price=p0, delta=delta, gamma=gamma,
        vega=(vu - vd) / (2 * hv) / 100,
        theta=theta,
        rho=(f(rr=r + hr) - f(rr=r - hr)) / (2 * hr) / 100,
        rho_f=(f(qq=q + hr) - f(qq=q - hr)) / (2 * hr) / 100,
        vanna=vanna,
        volga=(vu - 2 * p0 + vd) / hv ** 2 / 1e4,
    )


def price_curve(spec: OptionSpec, spots, T, r, q, v) -> np.ndarray:
    return np.array([price(spec, float(s), T, r, q, v) for s in spots])


def with_barrier_type(spec: OptionSpec, btype: str, rebate: float = 0.0) -> OptionSpec:
    return replace(spec, barrier_type=btype, rebate=rebate)
