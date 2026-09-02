from pathlib import Path
import numpy as np

def write_xfoil (coords:np.ndarray, filepath: Path, titleline: str = "CST GEN-ED AIRFOIL") -> None:
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    with open(filepath, "w") as f:
        f.write(titleline + "\n")

        for x, y in coords:
            f.write(f"{x:.8f} {y:.8f}\n")

