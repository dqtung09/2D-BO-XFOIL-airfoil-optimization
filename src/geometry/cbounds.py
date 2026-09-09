import pandas as pd
import numpy as np
from typing import Sequence, Tuple, Dict, Any, Optional
from src.geometry.cst import new_airfoil
from src.geometry.metrics import geo_metrics

Bounds = Sequence[Tuple[float, float]]

def coeffsbounds(bounds: Bounds, name: str) -> None:
    for i, (lower, upper) in enumerate(bounds):
        if not np.isfinite(lower):
            raise ValueError(f"{name} bound {i} lower isnt valid")
        if not np.isfinite(upper):
            raise ValueError(f"{name} bound {i} upper isnt valid")
        if upper < lower:
            raise ValueError(f"{name} bound {i} must be upper larger than lower")


def rngcoeffs(rng: np.random.Generator, cbounds: Bounds, tbounds: Bounds) -> Tuple[list, list]: #note: c will be short for camber (ex:cbounds=camber bounds, clower=camber lower), the same thing for t and thickness
    coeffsbounds(cbounds, "camber")
    coeffsbounds(tbounds, "thickness")
    clower = np.array([b[0] for b in cbounds], dtype=float)
    cupper = np.array([b[1] for b in cbounds], dtype=float)
    tlower = np.array([b[0] for b in tbounds], dtype=float)
    tupper = np.array([b[1] for b in tbounds], dtype=float)
    ccoeffs = rng.uniform(clower, cupper).tolist()
    tcoeffs = rng.uniform(tlower, tupper).tolist()

    return ccoeffs, tcoeffs

def calc1(ccoeffs: Sequence[float], tcoeffs: Sequence[float], n_points: int = 100) -> Dict[str, Any]:
    coords, x, camber, thickness = new_airfoil(camber_coeffs=ccoeffs, thickness_coeffs=tcoeffs, n_points=n_points)
    metrics = geo_metrics(camber=camber, thickness=thickness, coords=coords)

    metrics["x_min"] = float(np.min(coords[:, 0]))
    metrics["x_start"] = float(coords[0, 0])
    metrics["x_end"] = float(coords[-1, 0])
    metrics["all_finite"] = bool(np.all(np.isfinite(coords)))
    metrics["closedte"] = bool(abs(metrics["x_start"] - 1.0) < 1e-6 and abs(metrics["x_end"] - 1.0) < 1e-6)
    metrics["reachle"] = bool(metrics["x_min"] < 1e-3)
    metrics["invalidthickness"] = int(np.sum(thickness < -1e-8))

    return metrics

def defthreshold() -> Dict[str, float]:
    return {"tmax_min": 0.06, "tmax_max": 0.12, "tmin_min": -1e-6, "min_Rle": 0.005}
    #note: what im trying to interpret is max thickness should be 0.06< (max t) < 0.12, and min thickness should be at least -1e-6

def validcheck(metrics: Dict[str, Any], thresholds: Dict[str, float]) -> bool: 
    required = ["t_max", "t_min", 'R_le']
    for key in required:
        if key not in metrics:
            return False
        if not np.isfinite(metrics[key]):
            return False

    if not metrics.get("all_finite", False):
        return False
    if not metrics.get("closedte", False):
        return False
    if not metrics.get("reachle", False):
        return False
    if metrics["t_max"] < thresholds["tmax_min"]:
        return False
    if metrics["t_max"] > thresholds["tmax_max"]:
        return False
    if metrics["t_min"] < thresholds["tmin_min"]:
        return False
    if metrics["R_le"] < thresholds["min_Rle"]:
        return False
    if metrics.get("invalidthickness", 0) > 0:
        return False

    return True

def runcalibration(n_samples: int, cbounds: Bounds, tbounds: Bounds, thresholds: Optional[Dict[str, float]] = None, seed: int = 0, n_points: int = 100) -> pd.DataFrame:
    if n_samples <= 0:
        raise ValueError("n samples must be positive")
    if thresholds is None:
        thresholds = defthreshold()
    rng = np.random.default_rng(seed)
    records = []

    for i in range (n_samples):
        camber_coeffs, thickness_coeffs = rngcoeffs(rng=rng, cbounds = cbounds, tbounds=tbounds)
        row = {}
        row["id_sample"]=i

        for j, value in enumerate(camber_coeffs):
            row[f"c{j}"] = value  
        for j, value in enumerate(thickness_coeffs):
            row[f"t{j}"] = value

        metrics = calc1(ccoeffs=camber_coeffs, tcoeffs=thickness_coeffs, n_points=n_points)
        row.update(metrics)
        row["valid"] = validcheck(row, thresholds)

        records.append(row)
    df = pd.DataFrame(records)
    return df 

def summarycalibrations(df: pd.DataFrame) -> Dict[str,float]:
    if len(df) == 0:
        return {"total_n": 0, "n_valid": 0, "valid_ratio": 0.0}

    summary = {"total_n": int(len(df)), "n_valid": int(df["valid"].sum()), "valid_ratio": float(df["valid"].mean())}

    numeric_cols = ["t_max", "t_min", "R_le"]
    for col in numeric_cols:
        values = df[col].dropna()

        if len(values) == 0:
            summary[f"{col}_mean"] = np.nan
            summary[f"{col}_p05"] = np.nan
            summary[f"{col}_p50"] = np.nan
            summary[f"{col}_p95"] = np.nan
        else:
            summary[f"{col}_mean"] = float(values.mean())
            summary[f"{col}_p05"] = float(np.percentile(values, 5))
            summary[f"{col}_p50"] = float(np.percentile(values, 50))
            summary[f"{col}_p95"] = float(np.percentile(values, 95))

    return summary                        


    


