"""Quasi-Monte Carlo helpers shared by the pricers (scrambled Sobol → standard normals)."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.special import ndtri
from scipy.stats import qmc

CHUNK = 2 ** 12          # points generated per block (memory-friendly, keeps Sobol balanced)


def sobol_normals(d: int, n_paths: int, seed: int):
    """Yield blocks (≤ CHUNK × d) of N(0,1) draws: U ~ Sobol[0,1]^d, Z = Φ⁻¹(U).
    Same (d, n_paths, seed) → identical draws (common random numbers for Greeks)."""
    eng = qmc.Sobol(d=d, scramble=True, seed=seed)
    done = 0
    while done < n_paths:
        m = min(CHUNK, n_paths - done)
        u = eng.random(m)
        np.clip(u, 1e-12, 1 - 1e-12, out=u)
        yield ndtri(u)
        done += m


@lru_cache(maxsize=8)
def sobol_matrix(d: int, n_paths: int, seed: int) -> np.ndarray:
    """All draws as one (n_paths × d) matrix – for low dimensions (observation dates)."""
    out = np.concatenate(list(sobol_normals(d, n_paths, seed)))
    out.flags.writeable = False
    return out
