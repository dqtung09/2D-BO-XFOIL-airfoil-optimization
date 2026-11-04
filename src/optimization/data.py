import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, Optional

from src.constraints1 import N_VARS

Z_COLS = [f"z{i}" for i in range(N_VARS)]

def load_data(csv_path: Path) -> pd.DataFrame:
    csv_path = Path(csv_path)

    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    df = pd.read_csv(csv_path)

    missing = [col for col in Z_COLS if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset missing design columns: {missing}")

    return df

def prepdata(df: pd.DataFrame, obj_col: str = "obj", cm_col: str = "Cm", require_cm: bool = True) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], pd.DataFrame]:

    required = Z_COLS + ["geom_valid", "xfoil_ok", obj_col, "Cd"]

    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    usable = df.copy()

    usable = usable[usable["geom_valid"].astype(bool)]
    usable = usable[usable["xfoil_ok"].astype(bool)]

    usable = usable.dropna(subset=Z_COLS + [obj_col, "Cd"])

    usable = usable[np.isfinite(usable[obj_col])]
    usable = usable[np.isfinite(usable["Cd"])]
    usable = usable[usable["Cd"] > 0.0]

    if "Cl" in usable.columns:
        usable = usable[np.isfinite(usable["Cl"])]

    if require_cm:
        if cm_col not in usable.columns:
            raise ValueError("require_cm=True but Cm column missing")

        usable = usable.dropna(subset=[cm_col])
        usable = usable[np.isfinite(usable[cm_col])]

    X = usable[Z_COLS].to_numpy(dtype=float)
    y_obj = usable[obj_col].to_numpy(dtype=float)

    if require_cm:
        y_cm = usable[cm_col].to_numpy(dtype=float)
    else:
        y_cm = None

    if np.any(X < -1e-9) or np.any(X > 1.0 + 1e-9):
        raise ValueError("Design variables must stay in range [0, 1]")

    X = np.clip(X, 0.0, 1.0)

    return X, y_obj, y_cm, usable