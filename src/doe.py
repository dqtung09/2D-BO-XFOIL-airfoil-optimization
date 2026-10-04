import numpy as np
from scipy.stats import qmc

def lhs_unit(n_samples: int, n_dims: int, seed: int = 0) -> np.ndarray:
    sampler = qmc.LatinHypercube(d=n_dims, seed=seed)
    return sampler.random(n=n_samples)

def unit_to_physical(u: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    return lo + u * (hi - lo)