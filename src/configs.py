from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed"
RAW_DATA_DIR = ROOT / "data" / "raw"
MODELS_DIR = ROOT / "models"
FIGURES_DIR = ROOT / "figures"

XFOIL_EXE = os.environ.get(
    "XFOIL_EXE",
    r"C:/Users/Lenovo/Downloads/New folder (2)/xfoil.exe",
)
RE = 200000
MACH = 0.0
AOA = 4.0
ASTART = 0.0
AEND = 4.0
ASTEP = 1.0
ITER = 300
XFOIL_TIMEOUT = 30.0
ALPHA_TOL = 1e-3

N_POINTS_DESIGN = 160
N_POINTS_CHEAP = 70
