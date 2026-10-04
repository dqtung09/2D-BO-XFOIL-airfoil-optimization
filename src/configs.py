from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
XFOIL_EXE = "C:/Users/Lenovo/Downloads/New folder (2)/xfoil.exe"
RE = 200000
ASTART = 0
AEND = 4
ASTEP = 1
ITER = 300
XFOIL_TIMEOUT = 30
DATA_DIR = ROOT / "data" / "processed"