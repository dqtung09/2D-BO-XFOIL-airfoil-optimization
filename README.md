# Constraint-Aware Surrogate-Assisted Aerodynamic Shape Optimization of Low-Reynolds-Number UAV Airfoils

This repository contains the complete computational study for a constraint-aware
Bayesian optimization (BO) framework applied to two-dimensional airfoil shape
optimization at low Reynolds number. The design objective is to maximize the
lift-to-drag ratio, `L/D`, at a fixed design point while enforcing a
pitching-moment lower bound, `Cm >= cm_min`, and a set of geometric
manufacturability constraints.

The project is intentionally reproducible: every table and figure in the
repository can be regenerated from the checked-in DOE data, the XFOIL
executable, and the fixed random seeds. The repository also contains a
dedicated study that demonstrates a **genuinely binding** pitching-moment
constraint, rather than a constraint that is active only on paper.

The paper text is not included here. This repository provides the code, data,
figures, tables, notebooks, and documentation needed to support it.

---

## 1. What the project does

The workflow has five stages:

1. **Parameterize the airfoil.** A CST (class-shape transformation) model with
   three camber coefficients and five thickness coefficients defines an
   eight-dimensional design space. The design vector `z` is normalized to the
   unit hypercube `[0, 1]^8`.
2. **Enforce geometry constraints.** A candidate is rejected before XFOIL if
   its maximum thickness, minimum thickness, or leading-edge radius violates
   the manufacturing/structural limits in `src/constraints1.py`.
3. **Evaluate with XFOIL.** Valid candidates are written as XFOIL input files,
   run at `Re = 200,000`, `M = 0`, and a small angle-of-attack sweep around the
   design point `alpha = 4.0 deg`. The polar is parsed and the coefficients at
   exactly `alpha = 4.0 deg` are extracted. There is no silent fallback to a
   different angle of attack: if the requested angle is absent, the candidate
   is marked as failed.
4. **Build surrogates.** Two independent Gaussian-process (GP) models are fit
   to the 40-sample DOE: one for the objective `-L/D` and one for the pitching
   moment `Cm`. Both use an ARD Matern kernel (`nu = 2.5`), a white-noise term,
   MAP priors on the length scales and noise, and repeated 5-fold
   cross-validation for diagnostics.
5. **Optimize and compare.** Constrained expected improvement (CEI) combines
   the objective EI with the probability that a candidate satisfies the `Cm`
   constraint and with the cheap geometry-feasibility indicator. BO is compared
   with an equal-budget random search that uses the same geometry filter and
   the same candidate-avoidance radius.

The repository contains two studies:

- **Tier 1 baseline:** `Cm >= -0.10`, which is non-binding in practice. This is
  the original ten-seed study and the canonical Tier 1 result.
- **Binding-Cm ladder:** three constraint levels, `Cm >= -0.10`,
  `Cm >= -0.03`, and `Cm >= -0.025`. The middle level is the primary binding
  case; the last level is a stress case. Each level is run with ten seeds and
  five XFOIL evaluations per seed and method.

The distinction between the two studies matters. The Tier 1 baseline shows
that the surrogate-assisted optimizer works. The binding-Cm ladder shows what
happens when the pitching-moment requirement is tightened to a level that the
optimizer's preferred designs actually violate.

---

## 2. Key results at a glance

### 2.1 Tier 1 baseline (`Cm >= -0.10`, non-binding)

Ten seeds, five XFOIL evaluations per seed and method:

| Method | Mean best feasible L/D | Standard deviation | Median | Min | Max |
|---|---:|---:|---:|---:|---:|
| Bayesian optimization (CEI) | **65.9868** | 0.5412 | 65.6894 | 65.5533 | 66.7423 |
| Random search | 62.2513 | 0.0000 | 62.2513 | 62.2513 | 62.2513 |

Paired comparison, BO minus random:

| Statistic | Value |
|---|---:|
| Mean paired difference | +3.7355 |
| 95% bootstrap CI | [+3.4409, +4.0660] |
| Wilcoxon signed-rank p | 0.001953 |
| Paired t-test p | 4.192e-09 |
| Mann-Whitney p | 6.113e-05 |
| BO win rate | 10/10 seeds |

The ten-seed mean is the headline result. The best individual seed (seed 1,
`L/D = 66.7423`, `Cm = -0.0339`) is useful for visualization but is not the
headline number.

Surrogate diagnostics from repeated 5-fold cross-validation (five repeats):

| Target | ARD R² | ARD RMSE |
|---|---:|---:|
| Objective `-L/D` | 0.97604 ± 0.00279 | 0.7520 ± 0.0425 |
| Pitching moment `Cm` | 0.99755 ± 0.00035 | 0.000357 ± 0.000025 |

No GP length scale was pinned at a bound, no dimension was inactive, and no
convergence warnings were raised.

### 2.2 Binding-Cm ladder

<!-- CONSTRAINT_RESULTS_START -->

The ladder was run with ten seeds and five XFOIL evaluations per seed and
method at each level. The complete tables are in
`data/processed/constraint_studies/` and the paper-support tables are in
`docs/reports/constraint_study/`.

#### Aggregate performance

| Constraint | Method | Mean best feasible L/D | S.d. | Mean improvement vs DOE | Feasible under own limit |
|---|---|---:|---:|---:|---:|
| `Cm >= -0.10` (baseline) | BO | **65.9868** | 0.5412 | +6.0007% | 50/50 (100%) |
| `Cm >= -0.10` (baseline) | Random | 62.2513 | 0.0000 | 0.0000% | 50/50 (100%) |
| `Cm >= -0.03` (primary) | BO | **64.5980** | 0.2399 | +3.7697% | 42/50 (84%) |
| `Cm >= -0.03` (primary) | Random | 62.2513 | 0.0000 | 0.0000% | 49/50 (98%) |
| `Cm >= -0.025` (stress) | BO | **63.0441** | 0.3218 | +1.2737% | 47/50 (94%) |
| `Cm >= -0.025` (stress) | Random | 62.2513 | 0.0000 | 0.0000% | 47/50 (94%) |

The baseline row reproduces the Tier 1 result exactly, which confirms that the
constraint-study driver did not alter the canonical evaluation path.

#### Paired BO-versus-random comparison

| Constraint | Mean difference | 95% bootstrap CI | BO wins | Wilcoxon p |
|---|---:|---:|---:|---:|
| `Cm >= -0.10` | +3.7355 | [+3.4409, +4.0660] | 10/10 | 0.001953 |
| `Cm >= -0.03` | +2.3467 | [+2.1942, +2.4984] | 10/10 | 0.001953 |
| `Cm >= -0.025` | +0.7929 | [+0.6170, +0.9939] | 10/10 | 0.001953 |

#### Cost of tightening the constraint

| Change | Mean difference | 95% bootstrap CI | Wilcoxon p |
|---|---:|---:|---:|
| `-0.10` to `-0.03` | -1.3888 | [-1.8159, -1.0070] | 0.001953 |
| `-0.10` to `-0.025` | -2.9426 | [-3.2702, -2.6078] | 0.001953 |

#### The constraint is genuinely binding

The activation table compares the DOE with the baseline BO and random-search
proposals under each candidate limit:

| Threshold | DOE | Baseline BO | Baseline random |
|---|---:|---:|---:|
| `Cm >= -0.10` | 40/40 (100%) | 50/50 (100%) | 50/50 (100%) |
| `Cm >= -0.03` | 40/40 (100%) | 8/50 (16%) | 49/50 (98%) |
| `Cm >= -0.025` | 35/40 (87.5%) | 1/50 (2%) | 47/50 (94%) |

The `Cm >= -0.03` limit is binding on the optimizer, not on the DOE: all 40 DOE
samples satisfy it, but only 16% of the baseline BO proposals do. A DOE-only
feasibility check would therefore wrongly conclude that the constraint is
inactive. The baseline BO policy drifts to `Cm ≈ -0.033`, which is precisely
the region that the new limit excludes. At `Cm >= -0.025`, the feasible region
is small for both the DOE (87.5%) and the baseline BO policy (2%), making it a
genuine stress case.

The constrained BO still wins every paired seed at every level. The price of
the primary `Cm >= -0.03` limit is 1.3888 L/D units relative to the
non-binding baseline, and the price of the stress `Cm >= -0.025` limit is
2.9426 units. The BO advantage over random shrinks from 3.7355 to 2.3467 to
0.7929 as the constraint tightens, but it remains statistically significant.

#### Fixed-lift efficiency and battery-endurance implications

The optimizer evaluates the airfoil at a fixed angle of attack (`alpha = 4°`).
A fixed-wing UAV, however, trims at a lift coefficient set by its weight and
cruise speed. To answer the aircraft-level question, the DOE incumbent and the
best BO design from every seed were re-evaluated over a wider angle-of-attack
sweep, and the drag was interpolated at the incumbent's lift coefficient
(`Cl = 0.6194`). This is the fixed-lift analysis produced by
`scripts/analyze_fixed_cl.py`.

| Constraint | Airfoil L/D gain at fixed alpha | Airfoil L/D gain at fixed Cl | Fixed-Cl drag change | Fixed-Cl Cm feasible |
|---|---:|---:|---:|---:|
| `Cm >= -0.10` | +6.0007% ± 0.8693 | +3.2845% ± 1.0734 | -3.1707% ± 1.0032 | 10/10 |
| `Cm >= -0.03` | +3.7697% ± 0.3854 | +2.0140% ± 0.2988 | -1.9735% ± 0.2879 | 1/10 |
| `Cm >= -0.025` | +1.2737% ± 0.5170 | +1.2895% ± 0.5231 | -1.2707% ± 0.5076 | 9/10 |

For the baseline and primary cases, the fixed-lift gain is smaller than the
fixed-alpha gain because part of the fixed-alpha improvement comes from a
higher lift coefficient at the same angle of attack. For the stress case the
two gains are nearly identical (+1.27% at fixed alpha versus +1.29% at fixed
lift). A fixed-weight aircraft cannot fully exploit a lift increase unless it
changes speed or payload. The primary `Cm >= -0.03` design is also
marginally infeasible at the fixed-lift point: its mean `Cm` is about
`-0.0305`, just outside the limit, so only 1 of 10 seeds remains feasible when
the aircraft trims at the incumbent lift coefficient. The stress
`Cm >= -0.025` design has enough margin and remains feasible for 9 of 10 seeds.

For a battery-electric UAV in steady level flight, endurance is proportional to
the aircraft lift-to-drag ratio at fixed weight, cruise speed, battery energy,
and propulsive efficiency. Only the profile-drag share `f_p` of the total drag
is assumed to benefit from the airfoil shape change. The first-order
relationship used here is

```
epsilon_p = epsilon_airfoil / (1 + epsilon_airfoil)
epsilon_aircraft = f_p * epsilon_p / (1 - f_p * epsilon_p)
```

where `epsilon_airfoil` is the fixed-lift airfoil L/D gain. The resulting
endurance gains are:

| Constraint | `f_p = 0.40` | `f_p = 0.50` | `f_p = 0.60` |
|---|---:|---:|---:|
| `Cm >= -0.10` | +1.29% | +1.62% | +1.95% |
| `Cm >= -0.03` | +0.80% | +1.00% | +1.20% |
| `Cm >= -0.025` | +0.51% | +0.64% | +0.77% |

These are the mission-relevant estimates for a fixed-lift cruise. The
corresponding figures are `figures/constraint_study/endurance_sensitivity.png`
and `figures/constraint_study/fixed_cl_polar.png`. The full table is
`data/processed/constraint_studies/endurance_sensitivity.csv`.

Mapping the profile-drag share to representative low-altitude-economy classes
gives:

| Representative class | Assumed `f_p` | Baseline | Primary `Cm >= -0.03` | Stress `Cm >= -0.025` |
|---|---:|---:|---:|---:|
| High-aspect-ratio loitering wing | 0.40 | **+1.3%** | **+0.8%** | **+0.5%** |
| Small fixed-wing logistics UAV | 0.50 | **+1.6%** | **+1.0%** | **+0.6%** |
| Compact/hybrid VTOL cruise | 0.60 | **+1.9%** | **+1.2%** | **+0.8%** |

The percentage gain is independent of absolute MTOW, cruise speed, battery
capacity, and propulsive efficiency because those quantities are held fixed in
the comparison; only the profile-drag share `f_p` changes the answer. The
values are therefore class estimates, not size-specific predictions. If the
mission is flown at constant shaft power rather than constant speed, endurance
scales approximately as `(L/D)^(3/2)`, so the constant-speed values above are
the conservative choice.

A naive one-to-one scaling of the airfoil L/D gain would give 6.0% for the
baseline, but that is not physically justified for a complete aircraft: it
ignores induced drag, fuselage and tail drag, and the fixed-lift trim
condition. The drag-budget values above are the defensible first-order
estimates. They are also conservative in the sense that they do not credit the
airframe with a lower cruise speed or a higher payload, both of which could
exploit the higher lift coefficient at the fixed design angle.

For a fixed endurance requirement, the same analysis implies a battery-energy
saving of approximately the same percentage (slightly smaller): about
**1.6%** for the baseline at `f_p = 0.50`, **1.0%** for the primary design,
and **0.6%** for the stress design. This is the number to quote if the
question is "how much battery mass can be removed for the same endurance?"
rather than "how much longer can the same battery fly?"

**Bottom line.** The baseline framework improves airfoil L/D by **+6.00%** at
the fixed design point (**+3.28%** at fixed lift) and battery endurance by
**1.3-1.9%** for representative low-altitude-economy classes. The primary
binding `Cm >= -0.03` design retains **+3.77%** airfoil L/D at the design point
(**+2.01%** at fixed lift) and **0.8-1.2%** battery endurance, while making the
pitching-moment requirement genuinely active.

<!-- CONSTRAINT_RESULTS_END -->

---

## 3. Repository layout

```
airfoil-surrogate-optimization/
|-- data/
|   |-- raw/
|   |   |-- airfoils/                 # E387 and SD7003 coordinate files
|   |   `-- xfoil/                    # XFOIL reference polars at Re = 150k
|   `-- processed/
|       |-- doe_dataset.csv           # fixed 40-sample DOE used by all studies
|       |-- bo_history.csv            # canonical Tier 1 best-seed history
|       |-- tier1/                    # canonical Tier 1 per-seed results
|       |-- constraint_studies/       # binding-Cm study (three levels)
|       |-- geometry/                 # sample generated geometry
|       `-- validation/               # reserved for later validation data
|-- docs/
|   |-- lab_notes/                    # historical lab notes
|   `-- reports/
|       `-- constraint_study/         # paper-support tables (Markdown)
|-- figures/
|   |-- tier1_*.png                   # canonical Tier 1 figures
|   `-- constraint_study/             # binding-Cm study figures
|-- models/
|   |-- bo_study.json                 # canonical Tier 1 aggregate + diagnostics
|   `-- constraint_config.json        # canonical Tier 1 constraint metadata
|-- notebooks/
|   |-- 01_geometry_validation.ipynb
|   |-- 02_xfoilauto.ipynb
|   |-- 03_surrogate_model.ipynb
|   |-- 04_BO_and_acqui.ipynb
|   |-- 05_compare_and_finalize.ipynb
|   |-- 06_tier1_validation.ipynb
|   `-- 07_constraint_study.ipynb     # binding-Cm analysis notebook
|-- scripts/
|   |-- run_bo.py                     # one BO seed
|   |-- seed_check.py                 # multi-seed Tier 1 / constraint driver
|   |-- run_constraint_study.py       # three-level ladder + report generation
|   `-- analyze_fixed_cl.py           # fixed-lift and endurance analysis
|-- src/
|   |-- aero/                         # XFOIL runner and polar parsing
|   |-- geometry/                     # CST geometry and metrics
|   |-- optimization/                 # GP, CEI, BO, baselines, study metrics
|   |   |-- constraint_study.py       # constraint-study analysis helpers
|   |   `-- constraint_plots.py       # constraint-study figures
|   |-- configs.py                    # design condition and paths
|   `-- constraints1.py                # design variables, bounds, evaluation
|-- tests/                            # pytest suite (no XFOIL required)
|-- requirements.txt
`-- README.md
```

---

## 4. Installation

### 4.1 Python environment

The project was developed and tested with Python 3.14.5 on Windows 11. Python
3.10 or newer is recommended. Create and activate a virtual environment from
the repository root:

```bash
python -m venv venv
```

Windows (PowerShell):

```powershell
.\venv\Scripts\Activate.ps1
```

Windows (cmd):

```bat
venv\Scripts\activate.bat
```

macOS/Linux:

```bash
source venv/bin/activate
```

Install the dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The tested package versions are listed in Section 12. The requirements file is
intentionally not pinned to a single platform; if you need bit-for-bit
reproducibility, create a lock file from your working environment.

### 4.2 XFOIL

XFOIL is not bundled with this repository. Install XFOIL 6.99 (or a compatible
build) separately. The upstream distribution is available from the MIT Drela
group:

<https://web.mit.edu/drela/Public/web/xfoil/>

Place the executable anywhere on your machine and point the project at it with
the `XFOIL_EXE` environment variable. Do not commit the executable.

Windows (PowerShell, current session only):

```powershell
$env:XFOIL_EXE = "C:\path\to\xfoil.exe"
```

Windows (cmd):

```bat
set XFOIL_EXE=C:\path\to\xfoil.exe
```

macOS/Linux (bash):

```bash
export XFOIL_EXE=/path/to/xfoil
```

If `XFOIL_EXE` is not set, `src/configs.py` falls back to a developer-specific
Windows path. That fallback is convenient for the original author but should
not be relied on by other users. Set the environment variable explicitly.

Verify that the runner can see the executable:

```bash
python -c "from src.aero.xfoilauto import xfoilrunner; xfoilrunner(); print('XFOIL found')"
```

This only checks that the file exists; it does not run an analysis.

### 4.3 OpenBLAS on Windows

The GP fitting uses scikit-learn and SciPy. On some Windows machines, OpenBLAS
can fail with a message such as:

```
Memory allocation still failed after 10 retries
```

Set the thread count to one before running the scripts or notebooks:

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
```

```bash
export OPENBLAS_NUM_THREADS=1
```

The study driver also sets this variable for its child processes if it is not
already defined.

---

## 5. Design condition and data

### 5.1 Design point

| Parameter | Value |
|---|---:|
| Reynolds number | 200,000 |
| Mach number | 0.0 |
| Design angle of attack | 4.0 deg |
| XFOIL sweep | 0.0 to 4.0 deg in 1.0 deg steps |
| XFOIL iteration limit | 300 |
| Airfoil points used for design | 160 |

The design point is defined once in `src/configs.py` and re-exported through
`src/constraints1.py`. The XFOIL sweep includes exactly 4.0 deg, so the design
point can be extracted without interpolation. If a polar does not contain the
requested angle, the evaluation fails explicitly with
`failure_reason = "alpha_not_evaluated"`.

### 5.2 DOE

`data/processed/doe_dataset.csv` contains 40 feasible designs generated by the
project's design-of-experiments stage. Every row contains:

- `z0` ... `z7`: normalized design variables in `[0, 1]`;
- `geom_valid`, `xfoil_ok`: evaluation status;
- `Cl`, `Cd`, `Cm`, `L_over_D`, `obj`: aerodynamic results, with
  `obj = -L_over_D`;
- geometric metrics such as `t_max`, `t_min`, and `R_le`.

The DOE is fixed. All Tier 1 and constraint-study runs use the same 40 rows,
so differences between methods and constraint levels are not caused by
different initial data.

### 5.3 Raw E387 and SD7003 polars

`data/raw/airfoils/` contains the E387 and SD7003 coordinate files.
`data/raw/xfoil/` contains XFOIL polars for those airfoils at
`Re = 150,000`. These files are **XFOIL reference data**, not experimental
validation. The current study is conducted at `Re = 200,000`, so the raw polars
are not a like-for-like validation of the optimized designs. They are useful
for checking the XFOIL workflow and for qualitative comparisons only.

Do not describe these files as wind-tunnel or experimental validation in the
paper. A separate CFD or experimental campaign is required for that claim.

---

## 6. Usage

Run all commands from the repository root with the virtual environment
activated. On Windows, set `OPENBLAS_NUM_THREADS=1` first.

### 6.1 Run the test suite

```bash
python -m pytest -q
```

The unit tests use stub runners and do not require XFOIL. The CLI smoke tests
check that the scripts import correctly and expose the expected options.

### 6.2 Run one BO seed

```bash
python scripts/run_bo.py --seed 1 --iterations 5
```

This writes the evaluation history to `data/processed/bo_history.csv` and the
constraint metadata to `models/constraint_config.json` by default. To run a
single seed with an explicit constraint without touching the canonical Tier 1
metadata, use a separate output directory and `--no-canonical`:

```bash
python scripts/run_bo.py \
  --seed 1 \
  --iterations 5 \
  --cm-min -0.03 \
  --output data/processed/exploratory/bo_seed1_cm003.csv \
  --no-canonical
```

### 6.3 Run the canonical Tier 1 study

```bash
python scripts/seed_check.py --seeds 0 1 2 3 4 5 6 7 8 9 --iterations 5
```

This is the study that produced the Tier 1 results in Section 2.1. It writes
the canonical outputs:

- `data/processed/bo_history.csv`
- `data/processed/tier1/summary.csv`
- `data/processed/tier1/convergence.csv`
- `models/bo_study.json`
- `models/constraint_config.json`
- `figures/tier1_gp_validation.png`
- `figures/tier1_final_ld.png`
- `figures/tier1_convergence.png`

Use `--resume` to reuse per-seed CSVs after an interrupted run.

### 6.4 Run the binding-Cm study

```bash
python scripts/run_constraint_study.py \
  --seeds 0 1 2 3 4 5 6 7 8 9 \
  --iterations 5
```

This runs all three constraint levels and then generates the combined tables
and figures. Each level is written to its own directory under
`data/processed/constraint_studies/`:

```
data/processed/constraint_studies/
|-- cm_-0.10/
|-- cm_-0.03/
|-- cm_-0.025/
|-- aggregate.csv
|-- bo_vs_random.csv
|-- combined_convergence.csv
|-- combined_summary.csv
|-- constraint_comparison.csv
|-- activation.csv
`-- study_manifest.json
```

The child runs use `--no-canonical`, so they do not overwrite
`data/processed/bo_history.csv`, `models/bo_study.json`,
`models/constraint_config.json`, or the Tier 1 figures.

To regenerate the report and figures from existing per-seed histories without
running XFOIL again:

```bash
python scripts/run_constraint_study.py --skip-runs
```

To resume an interrupted ladder:

```bash
python scripts/run_constraint_study.py --resume
```

Then run the fixed-lift analysis:

```bash
python scripts/analyze_fixed_cl.py
```

This step re-runs the DOE incumbent and the best BO design from every seed and
level over a wider angle-of-attack sweep, interpolates the drag at the
incumbent lift coefficient, and writes:

- `data/processed/constraint_studies/fixed_cl_analysis.csv` — per-design
  fixed-lift results;
- `data/processed/constraint_studies/fixed_cl_aggregate.csv` — per-level
  fixed-lift means and feasibility rates;
- `data/processed/constraint_studies/endurance_sensitivity.csv` — first-order
  endurance and battery-energy changes for profile-drag shares of 0.40, 0.50,
  and 0.60;
- `docs/reports/constraint_study/fixed_cl_analysis.md` — paper-support table;
- `figures/constraint_study/fixed_cl_polar.png` and
  `figures/constraint_study/endurance_sensitivity.png`.

Use `--resume` to reuse rows already present in `fixed_cl_analysis.csv`, and
`--seeds` to restrict the re-evaluation to a subset of seeds.

### 6.5 Notebooks

Start Jupyter from the repository root or the `notebooks/` directory:

```bash
python -m jupyter lab
```

Run the notebooks in order:

1. `01_geometry_validation.ipynb` — CST geometry and constraints.
2. `02_xfoilauto.ipynb` — XFOIL runner and polar parsing.
3. `03_surrogate_model.ipynb` — GP fitting and cross-validation.
4. `04_BO_and_acqui.ipynb` — acquisition functions and BO loop.
5. `05_compare_and_finalize.ipynb` — final design comparison.
6. `06_tier1_validation.ipynb` — statistical validation of Tier 1.
7. `07_constraint_study.ipynb` — binding-Cm study analysis.

Notebook 07 reads the CSVs produced by Section 6.4. It does not rerun XFOIL.

---

## 7. Outputs and what they mean

### 7.1 Per-seed summary

Each study directory contains `summary.csv` with one row per method and seed:

| Column | Meaning |
|---|---|
| `method` | `bo` or `random` |
| `seed` | Random seed |
| `runtime_s` | Wall-clock runtime; `NaN` for resumed runs |
| `incumbent_ld` | Best feasible L/D in the 40-sample DOE |
| `best_new_ld` | Best L/D among new valid evaluations, ignoring `Cm` |
| `final_best_ld` | Best of the incumbent and `best_new_ld` |
| `best_new_feasible_ld` | Best L/D among new evaluations satisfying `Cm >= cm_min` |
| `final_best_feasible_ld` | Best of the incumbent and `best_new_feasible_ld` |
| `improvement_pct` | Percent improvement over the incumbent |
| `best_cm` | `Cm` of the best new feasible design |
| `best_iteration` | Iteration of the best new feasible design |
| `n_evaluations` | Number of attempted evaluations |
| `n_valid` | Number with valid XFOIL and alpha |
| `n_failed` | Number of failed evaluations |
| `n_feasible` | Number satisfying the `Cm` constraint |
| `cm_feasible_rate` | `n_feasible / n_evaluations` |
| `found_improvement` | Whether a new feasible design beat the incumbent |

### 7.2 Convergence

`convergence.csv` contains the best feasible L/D after each evaluation for each
method and seed. The curve starts at iteration 0 with the DOE incumbent, so a
flat curve means the method did not find a feasible improvement.

### 7.3 Constraint-study tables

- `aggregate.csv`: mean, standard deviation, median, min, max, improvement,
  and feasibility rate by constraint level and method.
- `bo_vs_random.csv`: paired BO-versus-random statistics within each
  constraint level.
- `constraint_comparison.csv`: paired change in BO performance when tightening
  the constraint relative to the baseline level. Negative values are the cost
  of the tighter limit.
- `activation.csv`: fraction of DOE samples, baseline BO proposals, and
  baseline random proposals that satisfy each candidate threshold. This is the
  table that demonstrates whether a limit is actually binding.
- `study_manifest.json`: provenance, seeds, thresholds, git commit, file paths,
  and per-study metadata.
- `fixed_cl_analysis.csv`: per-seed fixed-lift re-evaluation of the best design
  at each level.
- `fixed_cl_aggregate.csv`: per-level fixed-lift L/D gain, drag change, and
  pitching-moment feasibility.
- `endurance_sensitivity.csv`: first-order endurance and battery-energy changes
  as a function of the profile-drag share.

### 7.4 Figures

`figures/constraint_study/` contains:

- `constraint_tradeoff.png`: mean best feasible L/D versus constraint level,
  with standard-deviation error bars.
- `constraint_convergence.png`: best-so-far convergence for BO and random
  search at each level.
- `ld_vs_cm.png`: all evaluated designs in the `L/D`-`Cm` plane, with the
  infeasible region shaded and the baseline BO cloud highlighted.
- `constraint_activation.png`: (a) fraction of DOE and baseline proposals that
  satisfy each threshold, and (b) feasibility under each study's own limit.
- `fixed_cl_polar.png`: drag polars for the incumbent and the best design at
  each level, with the fixed-lift operating point marked.
- `endurance_sensitivity.png`: battery-endurance gain versus profile-drag share
  for the fixed-angle and fixed-lift cases.

### 7.5 Paper-support tables

`docs/reports/constraint_study/` contains Markdown versions of the aggregate,
BO-versus-random, constraint-comparison, activation, and fixed-lift tables.
These are intended to be copied into the paper or converted to LaTeX.

---

## 8. Reproducibility notes

- **Fixed DOE.** The same 40 samples are used for every method and constraint
  level.
- **Fixed seeds.** Seeds `0` through `9` are used for both BO and random
  search. BO uses `seed + iteration` for the GP random state, so the sequence
  is deterministic for a given seed and budget.
- **Equal budget.** Both methods spend exactly five XFOIL evaluations per seed.
  The random baseline uses the same geometry-feasibility filter and the same
  candidate-avoidance radius as BO.
- **No hidden retries.** A failed XFOIL run is recorded as a failure. It is not
  silently replaced with a different angle of attack or a different candidate.
- **Paired statistics.** BO and random are paired by seed. The confidence
  interval is a 10,000-sample bootstrap of the paired mean difference.
- **Canonical versus study outputs.** The Tier 1 study writes the canonical
  files. Constraint studies use `--no-canonical` and write only to their own
  directories. This prevents a constraint run from silently changing the Tier
  1 headline result.
- **Runtime.** On the development machine, one BO seed with five evaluations
  takes roughly 15 s; one random seed takes roughly 2.5 s. The full three-level
  ladder with ten seeds takes on the order of ten minutes, depending on XFOIL
  and machine load.

---

## 9. Testing

```bash
python -m pytest -q
```

The suite covers:

- CST geometry and geometric constraints;
- XFOIL polar parsing and exact-alpha extraction;
- GP fitting, MAP priors, cross-validation, and kernel diagnostics;
- CEI, feasible incumbent selection, and BO loop behavior;
- equal-budget random search;
- study metrics, convergence curves, and paired statistics;
- constraint selection and explicit `cm_min` validation;
- constraint-study loading, aggregation, activation, and plotting;
- CLI smoke tests for `run_bo.py` and `seed_check.py`.

The tests use stub runners for XFOIL-dependent paths, so a missing XFOIL
executable does not cause unit-test failures. The CLI tests only run `--help`
and argument-conflict checks.

---

## 10. Troubleshooting

### `FileNotFoundError: XFOIL executable not found`

Set `XFOIL_EXE` to the full path of the executable, including the `.exe`
extension on Windows. Quote paths that contain spaces.

### `Memory allocation still failed after 10 retries`

Set `OPENBLAS_NUM_THREADS=1` before running Python. This is a known OpenBLAS
issue on some Windows configurations.

### `failure_reason = "alpha_not_evaluated"`

The XFOIL polar does not contain the design angle of attack. Check that the
sweep in `src/configs.py` includes `AOA = 4.0`, that XFOIL converged, and that
the airfoil geometry is sensible. The code deliberately does not fall back to a
neighboring angle.

### `failure_reason = "invalid_geometry"`

The CST candidate violates the thickness or leading-edge-radius limits. Inspect
the `t_max`, `t_min`, and `R_le` columns in the history CSV. Tightening the
CST bounds or the geometry thresholds changes the feasible design space.

### `failure_reason = "xfoil_failed"`

XFOIL returned no polar. Common causes are a timeout, a crashed executable, or
coordinates that XFOIL cannot process. Increase `XFOIL_TIMEOUT` in
`src/configs.py`, run XFOIL manually on the generated `.dat` file, and check
the executable path.

### Notebook kernel cannot import `src`

Start Jupyter from the repository root, or select the project virtual
environment as the kernel. The notebooks add the repository root to
`sys.path`; notebook 07 locates the root automatically.

### `data/processed/doe_dataset.csv` is missing

Restore it from version control. The DOE is a required input for every study;
the scripts do not regenerate it automatically.

### A constraint study overwrote the Tier 1 result

Use `--no-canonical` for exploratory runs and for all constraint studies. The
provided `scripts/run_constraint_study.py` does this automatically. If the
canonical files were overwritten, rerun the Tier 1 study from Section 6.3.

---

## 11. Limitations and scope

This is a computational, two-dimensional study. The following limitations
should be stated explicitly in any paper or report based on this repository:

- **XFOIL only.** The aerodynamic evaluations use XFOIL, not RANS/LES CFD or
  wind-tunnel data. XFOIL's transition model and low-Reynolds-number closure
  carry uncertainty that is not quantified here.
- **Two-dimensional analysis.** No finite-span, tip, fuselage, or propeller
  interaction effects are modeled.
- **Single design point.** The objective is `L/D` at `Re = 200,000` and
  `alpha = 4.0 deg`. Off-design performance, stall margin, and roughness
  sensitivity are not optimized.
- **Restricted geometry family.** The CST parameterization and its bounds
  define the search space. Conclusions are conditional on that family.
- **Small evaluation budget.** Each seed spends five XFOIL evaluations. The
  study is designed to compare methods under a tight budget, not to find a
  global optimum.
- **Limited constraint set.** The optimization enforces thickness,
  leading-edge radius, and pitching moment. Structural strength, manufacturing
  tolerances, and icing are outside the scope.
- **No experimental validation.** The E387 and SD7003 polars in `data/raw/`
  are XFOIL reference data at `Re = 150,000`; they are not experimental
  validation of the optimized designs at `Re = 200,000`.
- **Statistical scope.** Ten seeds provide a useful paired comparison, but the
  Wilcoxon test has a minimum two-sided p-value of `0.001953` for ten pairs.
  Larger studies would be needed for finer-grained claims.

These limitations are not defects in the implementation. They define the
scope of the current paper and the work required for a journal version with
CFD or experimental validation.

---

## 12. Tested environment

The results in this repository were produced with:

| Package | Version |
|---|---:|
| Python | 3.14.5 |
| numpy | 2.5.2 |
| scipy | 1.18.1 |
| pandas | 3.0.5 |
| scikit-learn | 1.9.1 |
| matplotlib | 3.11.1 |
| pytest | 9.1.1 |
| ipykernel | 7.3.0 |
| tabulate | 0.10.0 |

XFOIL 6.99 was used for the aerodynamic evaluations. The exact XFOIL build and
the machine's math libraries can affect the last few digits of the polars; the
study's conclusions are based on paired comparisons and are not sensitive to
that level of numerical noise.

---

## 13. Next steps for a journal version

The current XFOIL-only scope is intended for an arXiv preprint or an
engineering conference paper. The CFD and experimental work below is the plan
for a journal extension; the optimization code does not need to change to
support it.

The repository is structured so that validation can be added without changing
the optimization code:

1. **CFD validation.** Re-evaluate the DOE incumbent, the best Tier 1 design,
   and the best design at each constraint level with a RANS solver at
   `Re = 200,000`, `alpha = 4.0 deg`. Compare `Cl`, `Cd`, and `Cm` with XFOIL.
2. **Grid and turbulence-model sensitivity.** Document the mesh, turbulence
   model, transition treatment, and grid-convergence study.
3. **Experimental validation.** If wind-tunnel data are available, test the
   same geometries at the design Reynolds number and report corrected
   coefficients.
4. **Off-design and robustness.** Add off-design angles, roughness, or
   manufacturing tolerances as additional constraints or objectives.
5. **Constraint sensitivity.** Extend the ladder to additional `Cm` limits or
   to a multi-objective `L/D`-`Cm` formulation.
6. **Paper text.** Use the tables in `docs/reports/constraint_study/` and the
   figures in `figures/constraint_study/` as the paper-support artifacts. The
   repository does not contain the paper manuscript.

---

## 14. Contact and provenance

This repository is a research codebase. The canonical Tier 1 result is
identified by the files in `data/processed/tier1/` and `models/bo_study.json`.
The binding-Cm study is identified by
`data/processed/constraint_studies/study_manifest.json`, which records the git
commit, seeds, thresholds, and generated files.

If you change the DOE, the design condition, the constraint levels, or the
evaluation budget, regenerate the affected studies and update the manifest
rather than editing the CSV files by hand.
