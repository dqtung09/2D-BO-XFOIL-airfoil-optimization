import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.constraints1 import N_VARS, des_check
from src.doe import lhs_unit
from src.aero.xfoilauto import xfoilrunner
from src import configs as cfg

N_SAMPLES = 40
SEED = 0


def main():
    runner = xfoilrunner(
        executable=cfg.XFOIL_EXE,
        re=cfg.RE,
        astart=cfg.ASTART,
        aend=cfg.AEND,
        astep=cfg.ASTEP,
        iter=cfg.ITER,
        timeout=cfg.XFOIL_TIMEOUT,
    )

    U = lhs_unit(N_SAMPLES, N_VARS, seed=SEED)

    rows = []
    for k in range(N_SAMPLES):
        res = des_check(U[k], runner)

        row = {f"z{i}": float(U[k][i]) for i in range(N_VARS)}
        row["geom_valid"] = bool(res["geom_valid"])
        row["xfoil_ok"] = bool(res["xfoil_ok"])
        row["alpha_ok"] = bool(res["alpha_ok"])
        row["alpha"] = float(res["alpha"])
        row["failure_reason"] = res["failure_reason"]
        for key in ["t_max", "t_min", "R_le", "Cl", "Cd", "Cm", "L_over_D", "obj"]:
            row[key] = res.get(key, np.nan)
        rows.append(row)

        print(f"{k+1:03d}/{N_SAMPLES}  geom={res['geom_valid']:<5} "
              f"xfoil={res['xfoil_ok']:<5} alpha={res['alpha_ok']:<5} "
              f"t_max={res.get('t_max', np.nan):.4f} "
              f"L/D={res.get('L_over_D', np.nan)}")

    df = pd.DataFrame(rows)
    out = Path(cfg.DATA_DIR) / "doe_dataset.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    print("\nsaved:", out)
    print(f"geom_valid rate : {df['geom_valid'].mean():.2%}")
    valid_mask = df["geom_valid"]
    if valid_mask.any():
        print(f"xfoil_ok rate   : {df.loc[valid_mask, 'xfoil_ok'].mean():.2%} "
              f"(among geom_valid)")


if __name__ == "__main__":
    main()