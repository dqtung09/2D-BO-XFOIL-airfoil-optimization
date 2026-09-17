import subprocess
import tempfile
from pathlib import Path

import numpy as np

from src.geometry.importer import write_xfoil


class xfoilrunner:
    def __init__(
        self,
        executable: str = "C:/Users/Lenovo/Downloads/New folder (2)/xfoil.exe",
        re: float = 200_000,
        mach: float = 0.0,
        astart: float = 0.0,
        aend: float = 8.0,
        astep: float = 1,
        iterations: int = 200,
        timeout: float = 30.0,
    ):
        self.executable = str(executable)
        self.re = float(re)
        self.mach = float(mach)
        self.astart = float(astart)
        self.aend = float(aend)
        self.astep = float(astep)
        self.iterations = int(iterations)
        self.timeout = float(timeout)

    def runscript(self, dat_name: str, polar_name: str) -> str:
        lines = [
            f"load {dat_name}",
            "pane",
            "oper",
            f"visc {self.re:.1f}",
            f"mach {self.mach:.4f}",
            f"iter {self.iterations}",
            "PACC",
            polar_name,
            "",
            f"ASEQ {self.astart:.3f} {self.aend:.3f} {self.astep:.3f}",
            "QUIT",
        ]

        return "\n".join(lines) + "\n"

    def paccparser(self, polar_path: Path):
        lines = polar_path.read_text(errors="ignore").splitlines()

        start = None

        for i, line in enumerate(lines):
            if "-----" in line:
                start = i + 1
                break

        if start is None:
            return None

        rows = []

        for line in lines[start:]:
            parts = line.split()

            if len(parts) < 7:
                continue

            try:
                alpha = float(parts[0])
                cl = float(parts[1])
                cd = float(parts[2])
                cdp = float(parts[3])
                cm = float(parts[4])
                top_xtr = float(parts[5])
                bot_xtr = float(parts[6])
            except ValueError:
                continue

            polvalues = [alpha, cl, cd, cdp, cm, top_xtr, bot_xtr]

            if not np.all(np.isfinite(polvalues)):
                continue

            rows.append(polvalues)

        if len(rows) == 0:
            return None

        data = np.array(rows, dtype=float)

        return {
            "alpha": data[:, 0],
            "CL": data[:, 1],
            "CD": data[:, 2],
            "CDp": data[:, 3],
            "CM": data[:, 4],
            "Top_Xtr": data[:, 5],
            "Bot_Xtr": data[:, 6],
        }

    def run_coords(self, coords: np.ndarray):
        coords = np.asarray(coords, dtype=float)

        if coords.ndim != 2 or coords.shape[1] != 2:
            return None

        if coords.shape[0] < 70:
            return None

        if not np.all(np.isfinite(coords)):
            return None

        x = coords[:, 0]
        y = coords[:, 1]

        if np.min(x) < -1e-8 or np.max(x) > 1.0 + 1e-8:
            return None

        if not np.all(np.isfinite(y)):
            return None

        try:
            with tempfile.TemporaryDirectory(prefix="xfoil_") as tmp:
                tmp_dir = Path(tmp)

                dat_path = tmp_dir / "airfoil.dat"
                polar_path = tmp_dir / "polar.txt"
                script_path = tmp_dir / "run_script.txt"

                write_xfoil(coords=coords, filepath=dat_path, titleline="CST GENERATED AIRFOIL")

                script_text = self.runscript(dat_name=dat_path.name, polar_name=polar_path.name)

                script_path.write_text(script_text)

                with script_path.open("r") as stdin:
                    subprocess.run(
                        [self.executable],
                        stdin=stdin,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=self.timeout,
                        cwd=str(tmp_dir),
                        text=True,
                    )

                if not polar_path.exists():
                    return None

                return self.paccparser(polar_path)

        except subprocess.TimeoutExpired:
            return None

        except Exception:
            return None