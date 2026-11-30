# Constraint-Aware Surrogate-Assisted Aerodynamic Shape Optimization of Low-Reynolds-Number UAV Airfoils

## 1. Abstract

This repository contains the complete computational study for a constraint-aware Bayesian optimization (BO) framework applied to two-dimensional airfoil shape optimization at low Reynolds number. A class-shape transformation (CST) model with three camber and five thickness coefficients defines an eight-dimensional design space. Candidates are screened against thickness and leading-edge-radius limits, evaluated with XFOIL 6.99 at `Re = 200,000`, and optimized with constrained expected improvement using two Gaussian-process surrogates. The study compares BO with an equal-budget random search over ten paired seeds and five XFOIL evaluations per seed, at three pitching-moment limits: `Cm >= -0.10` (non-binding baseline), `Cm >= -0.03` (primary binding case), and `Cm >= -0.025` (stress case).

The central methodological result is that constraint activation must be assessed on the optimizer's proposals, not on the initial design of experiments. At `Cm >= -0.03`, all 40 DOE designs are feasible, but only 8 of 50 baseline BO proposals are. The primary constraint therefore binds the optimizer while remaining invisible to a DOE-only feasibility screen. The ten-seed mean best feasible `L/D` is **65.9868 ± 0.5412** at the non-binding limit, **64.5980 ± 0.2399** at the primary limit, and **63.0441 ± 0.3218** at the stress limit, against a DOE incumbent of **62.2513**. Fixed-lift re-evaluation and a profile-drag-share translation support endurance gains of order **1%**, not 10–20%, for airfoil shape alone.

The study is computational and two-dimensional. It is scoped for an arXiv preprint and an engineering conference paper; RANS, wind-tunnel, and flight-test validation are deferred to a journal extension.

## 2. Key Features

### 2.1 Method

1. **Parameterize.** CST with three camber coefficients and five thickness coefficients; the normalized design vector `z` lies in `[0, 1]^8`.
2. **Screen.** Reject a candidate before XFOIL if `t_max`, `t_min`, or `R_le` violates the limits in `src/constraints1.py`, or if the coordinates are invalid.
3. **Evaluate.** Run XFOIL at `Re = 200,000`, `M = 0`, and an angle sweep of `0–4°` in `1°` steps. Extract the polar at exactly `alpha = 4.0°`; a missing angle is an explicit failure, not a silent fallback.
4. **Surrogate.** Fit independent ARD Matérn (`nu = 2.5`) Gaussian processes to `-L/D` and `Cm`, with MAP priors and repeated five-fold cross-validation.
5. **Optimize.** Use constrained expected improvement (CEI), which multiplies objective EI by the GP probability of satisfying `Cm >= cm_min` and by the cheap geometry-feasibility indicator. Compare with random search under the same DOE, geometry filter, avoidance radius, and evaluation budget.

### 2.2 Headline results

Ten seeds, five XFOIL evaluations per seed and method:

| Study | BO mean best feasible `L/D` | Random mean | BO improvement vs DOE | Paired BO − random | 95% CI | Wilcoxon p |
|---|---:|---:|---:|---:|---:|---:|
| `Cm >= -0.10` (baseline) | **65.9868 ± 0.5412** | 62.2513 | +6.0007% | +3.7355 | [+3.4409, +4.0660] | 0.001953 |
| `Cm >= -0.03` (primary) | **64.5980 ± 0.2399** | 62.2513 | +3.7697% | +2.3467 | [+2.1942, +2.4984] | 0.001953 |
| `Cm >= -0.025` (stress) | **63.0441 ± 0.3218** | 62.2513 | +1.2737% | +0.7929 | [+0.6170, +0.9939] | 0.001953 |

The headline Tier 1 result is the ten-seed mean `65.9868`, not the best seed `66.7423`. BO won all ten paired seeds at every level. The cost of tightening the limit from `-0.10` to `-0.03` was `-1.3888` `L/D` units (`[-1.8159, -1.0070]`); tightening to `-0.025` cost `-2.9426` (`[-3.2702, -2.6078]`).

Constraint activation is the distinguishing result:

| Candidate limit | DOE feasible | Baseline BO proposals feasible | Baseline random proposals feasible |
|---|---:|---:|---:|
| `Cm >= -0.10` | 40/40 (100%) | 50/50 (100%) | 50/50 (100%) |
| `Cm >= -0.03` | 40/40 (100%) | 8/50 (16%) | 49/50 (98%) |
| `Cm >= -0.025` | 35/40 (87.5%) | 1/50 (2%) | 47/50 (94%) |

At `Cm >= -0.03`, a DOE-only check would classify the limit as inactive; the optimizer's proposal distribution shows that it is strongly binding.

Surrogate diagnostics from repeated five-fold cross-validation (five repeats):

| Target | `R²` | RMSE |
|---|---:|---:|
| Objective `-L/D` | 0.976037 ± 0.002794 | 0.752041 ± 0.042539 |
| Pitching moment `Cm` | 0.997548 ± 0.000353 | 0.000356884 ± 0.000025457 |

No length scale sat at a bound and no dimension was inactive.

### 2.3 Fixed-lift and endurance translation

The optimizer evaluates at fixed angle of attack, but a fixed-wing aircraft trims at a lift coefficient set by weight and cruise speed. Each best design was re-evaluated over a wider angle sweep and interpolated at the DOE incumbent's `Cl = 0.6194`.

| Limit | Airfoil `L/D` gain at fixed alpha | Airfoil `L/D` gain at fixed lift | Fixed-lift `Cm` feasible | Endurance gain at `f_p = 0.5` |
|---|---:|---:|---:|---:|
| `Cm >= -0.10` | +6.0007% | +3.2845% | 10/10 | +1.62% |
| `Cm >= -0.03` | +3.7697% | +2.0140% | 1/10 | +1.00% |
| `Cm >= -0.025` | +1.2737% | +1.2895% | 9/10 | +0.64% |

The primary design is marginal at the trim point: its mean fixed-lift `Cm` is about `-0.0305`, just outside the `-0.03` limit, and only one of ten seeds remains feasible when the aircraft trims at the incumbent lift coefficient. The stress design retains enough margin to remain feasible for nine of ten seeds.

Endurance was estimated from the fixed-lift airfoil gain through a profile-drag-share assumption:

```text
epsilon_p        = epsilon_airfoil / (1 + epsilon_airfoil)
epsilon_aircraft = f_p * epsilon_p / (1 - f_p * epsilon_p)
```

At `f_p = 0.5`, the endurance gains are **+1.62%**, **+1.00%**, and **+0.64%** for the three levels. A 10% endurance gain at `f_p = 0.5` would require an 18.2% profile-drag reduction, roughly six times the largest measured fixed-lift reduction of 3.18%. Airfoil shape alone therefore does not support a 10–20% endurance claim. The percentage is independent of absolute mass, speed, battery capacity, and propulsive efficiency because those quantities are held fixed; the values are class estimates, not size-specific predictions.

### 2.4 Reproducibility and scope

- **Fixed DOE:** the same 40 Latin-hypercube designs (seed 0) are used for every method, seed, and constraint level.
- **Fixed seeds:** seeds `0–9` are used for both BO and random search; BO uses `seed + iteration` for the GP random state.
- **Equal budget:** both methods spend exactly five XFOIL evaluations per seed.
- **No hidden retries:** a failed XFOIL run is recorded as a failure and is not replaced with a different angle or candidate.
- **Canonical isolation:** constraint studies use `--no-canonical` and write only to their own directories, so they cannot overwrite the Tier 1 headline result.
- **Tests:** 83 pytest tests pass without XFOIL.

Scope boundaries:

- XFOIL only; no RANS/LES, wind-tunnel, or flight data.
- Two-dimensional; no finite-span, tip, fuselage, or propeller interaction.
- Single design point at `Re = 200,000`, `alpha = 4.0°`; off-design, stall margin, and roughness sensitivity are not optimized.
- Restricted CST family; several best designs sit on the coefficient box bounds, so the reported optima are conditional on that family and its bounds.
- Ten seeds give a Wilcoxon floor of `0.001953`; finer significance claims require more seeds.
- The raw E387 and SD7003 polars at `Re = 150,000` are XFOIL reference data, not experimental validation of the `Re = 200,000` designs.

### 2.5 Tested environment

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

XFOIL 6.99 was used for all aerodynamic evaluations.

## 3. Installation

### 3.1 Python environment

Python 3.10 or newer is recommended; the study was developed and tested with Python 3.14.5 on Windows 11. From the repository root:

```bash
python -m venv venv
```

Activate the environment:

```powershell
# Windows PowerShell
.\venv\Scripts\Activate.ps1
```

```bat
:: Windows cmd
venv\Scripts\activate.bat
```

```bash
# macOS / Linux
source venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 3.2 XFOIL

XFOIL is not bundled. Install XFOIL 6.99 or a compatible build, then point the project at the executable:

```powershell
# Windows PowerShell, current session
$env:XFOIL_EXE = "C:\path\to\xfoil.exe"
```

```bat
:: Windows cmd
set XFOIL_EXE=C:\path\to\xfoil.exe
```

```bash
# macOS / Linux
export XFOIL_EXE=/path/to/xfoil
```

If `XFOIL_EXE` is unset, `src/configs.py` falls back to a developer-specific Windows path. Do not rely on that fallback; set the variable explicitly. Verify that the runner can see the executable:

```bash
python -c "from src.aero.xfoilauto import xfoilrunner; xfoilrunner(); print('XFOIL found')"
```

This checks only that the file exists; it does not run an analysis.

### 3.3 OpenBLAS on Windows

Some Windows configurations fail during GP fitting with `Memory allocation still failed after 10 retries`. Set:

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
```

```bash
export OPENBLAS_NUM_THREADS=1
```

The study driver also sets this for child processes if it is not already defined.

### 3.4 Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `FileNotFoundError: XFOIL executable not found` | Set `XFOIL_EXE` to the full path, including `.exe` on Windows. Quote paths containing spaces. |
| `Memory allocation still failed after 10 retries` | Set `OPENBLAS_NUM_THREADS=1` before running Python. |
| `failure_reason = "alpha_not_evaluated"` | The polar does not contain `alpha = 4.0°`. Check the sweep in `src/configs.py`, XFOIL convergence, and the geometry. There is deliberately no fallback angle. |
| `failure_reason = "invalid_geometry"` | The CST candidate violates the thickness or leading-edge-radius limits. Inspect `t_max`, `t_min`, and `R_le` in the history CSV. |
| `failure_reason = "xfoil_failed"` | XFOIL returned no polar. Check the timeout, executable path, and the generated `.dat` file. |
| Notebook cannot import `src` | Start Jupyter from the repository root or select the project virtual environment as the kernel. |
| `data/processed/doe_dataset.csv` is missing | Restore it from version control; the scripts do not regenerate the DOE automatically. |
| A constraint study overwrote the Tier 1 result | Use `--no-canonical` for exploratory and constraint runs. `scripts/run_constraint_study.py` does this automatically. |

## 4. Usage

Run all commands from the repository root with the virtual environment activated. On Windows, set `OPENBLAS_NUM_THREADS=1` first.

### 4.1 Run the tests

```bash
python -m pytest -q
```

The suite uses stub runners for XFOIL-dependent paths, so XFOIL is not required. The CLI tests check argument parsing and conflict handling.

### 4.2 Run one BO seed

```bash
python scripts/run_bo.py --seed 1 --iterations 5
```

This writes `data/processed/bo_history.csv` and `models/constraint_config.json`. For an exploratory run that does not touch canonical metadata:

```bash
python scripts/run_bo.py \
  --seed 1 \
  --iterations 5 \
  --cm-min -0.03 \
  --output data/processed/exploratory/bo_seed1_cm003.csv \
  --no-canonical
```

### 4.3 Run the canonical Tier 1 study

```bash
python scripts/seed_check.py --seeds 0 1 2 3 4 5 6 7 8 9 --iterations 5
```

This writes:

- `data/processed/bo_history.csv`
- `data/processed/tier1/summary.csv`
- `data/processed/tier1/convergence.csv`
- `models/bo_study.json`
- `models/constraint_config.json`
- `figures/tier1_gp_validation.png`
- `figures/tier1_final_ld.png`
- `figures/tier1_convergence.png`

Use `--resume` to reuse per-seed CSVs after an interrupted run.

### 4.4 Run the binding-`Cm` study

```bash
python scripts/run_constraint_study.py \
  --seeds 0 1 2 3 4 5 6 7 8 9 \
  --iterations 5
```

The driver runs all three levels and writes study-local outputs under `data/processed/constraint_studies/`:

```text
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

The child runs use `--no-canonical`, so they do not overwrite the Tier 1 result. To regenerate tables and figures from existing histories without rerunning XFOIL:

```bash
python scripts/run_constraint_study.py --skip-runs
```

To resume an interrupted ladder:

```bash
python scripts/run_constraint_study.py --resume
```

### 4.5 Run the fixed-lift and endurance analysis

```bash
python scripts/analyze_fixed_cl.py
```

This re-evaluates the DOE incumbent and the best design from every seed and level over a wider angle sweep, interpolates at `Cl = 0.6194`, and writes:

- `data/processed/constraint_studies/fixed_cl_analysis.csv`
- `data/processed/constraint_studies/fixed_cl_aggregate.csv`
- `data/processed/constraint_studies/endurance_sensitivity.csv`
- `docs/reports/constraint_study/fixed_cl_analysis.md`
- `figures/constraint_study/fixed_cl_polar.png`
- `figures/constraint_study/endurance_sensitivity.png`

Use `--resume` to reuse existing rows and `--seeds` to restrict the re-evaluation.

### 4.6 Notebooks

```bash
python -m jupyter lab
```

Run in order:

1. `01_geometry_validation.ipynb` — CST geometry and constraints.
2. `02_xfoilauto.ipynb` — XFOIL runner and polar parsing.
3. `03_surrogate_model.ipynb` — GP fitting and cross-validation.
4. `04_BO_and_acqui.ipynb` — acquisition functions and the BO loop.
5. `05_compare_and_finalize.ipynb` — final design comparison.
6. `06_tier1_validation.ipynb` — statistical validation of Tier 1.
7. `07_constraint_study.ipynb` — binding-`Cm` analysis.

Notebook 07 reads the CSVs produced by the constraint study and does not rerun XFOIL.

### 4.7 Key outputs

| Path | Meaning |
|---|---|
| `data/processed/tier1/summary.csv` | One row per method and seed for the canonical Tier 1 study. |
| `data/processed/tier1/convergence.csv` | Best feasible `L/D` after each evaluation. |
| `models/bo_study.json` | Tier 1 aggregate, GP diagnostics, and paired statistics. |
| `data/processed/constraint_studies/aggregate.csv` | Mean, standard deviation, median, range, improvement, and feasibility by level and method. |
| `data/processed/constraint_studies/bo_vs_random.csv` | Paired BO-versus-random statistics within each level. |
| `data/processed/constraint_studies/constraint_comparison.csv` | Paired cost of tightening relative to `Cm >= -0.10`. |
| `data/processed/constraint_studies/activation.csv` | DOE, baseline BO, and baseline random feasibility under each candidate limit. |
| `data/processed/constraint_studies/study_manifest.json` | Provenance, seeds, thresholds, git commit, and file paths. |
| `docs/reports/constraint_study/` | Paper-support Markdown tables. |
| `figures/constraint_study/` | Six final constraint-study figures. |

## 5. Repository Structure

```text
airfoil-surrogate-optimization/
|-- data/
|   |-- raw/
|   |   |-- airfoils/                 # E387 and SD7003 coordinates
|   |   `-- xfoil/                    # XFOIL reference polars at Re = 150k
|   `-- processed/
|       |-- doe_dataset.csv           # fixed 40-sample DOE
|       |-- bo_history.csv            # canonical Tier 1 best-seed history
|       |-- tier1/                    # canonical Tier 1 per-seed results
|       |-- constraint_studies/       # three-level binding-Cm study
|       |-- geometry/                 # sample generated geometry
|       `-- validation/               # reserved for later validation data
|-- docs/
|   |-- lab_notes/                    # historical lab notes
|   `-- reports/
|       `-- constraint_study/         # paper-support tables
|-- figures/
|   |-- tier1_*.png                   # Tier 1 figures
|   `-- constraint_study/             # constraint-study figures
|-- models/
|   |-- bo_study.json                 # Tier 1 aggregate + diagnostics
|   `-- constraint_config.json        # Tier 1 constraint metadata
|-- notebooks/                        # 01-07, geometry through constraint study
|-- scripts/
|   |-- run_bo.py                     # one BO seed
|   |-- seed_check.py                 # multi-seed Tier 1 / constraint driver
|   |-- run_constraint_study.py       # ladder + report generation
|   `-- analyze_fixed_cl.py           # fixed-lift and endurance analysis
|-- src/
|   |-- aero/                         # XFOIL runner and polar parsing
|   |-- geometry/                     # CST geometry and metrics
|   |-- optimization/                 # GP, CEI, BO, baselines, study metrics
|   |-- configs.py                    # design condition and paths
|   `-- constraints1.py                # variables, bounds, evaluation
|-- tests/                            # 83 pytest tests (no XFOIL required)
|-- workspace/
|   `-- inputs/                       # PaperOrchestra inputs
|       |-- idea.md
|       |-- experimental_log.md
|       |-- template.tex
|       |-- conference_guidelines.md
|       `-- figures/                  # reusable paper figures
|-- requirements.txt
`-- README.md
```

The manuscript itself is not included. `workspace/inputs/` contains the structured inputs for the PaperOrchestra paper-writing pipeline: the idea, the experimental log, the LaTeX template, the conference guidelines, and reusable figures.

## 6. Citations

If you use this repository, cite it as:

```bibtex
@misc{airfoil_surrogate_optimization_2026,
  title        = {Constraint-Aware Surrogate-Assisted Aerodynamic Shape
                  Optimization of Low-Reynolds-Number UAV Airfoils},
  author       = {{airfoil-surrogate-optimization contributors}},
  year         = {2026},
  howpublished = {\url{https://github.com/dqtung09/airfoil-surrogate-optimization}},
  note         = {Code and reproducibility package}
}
```

The methods build on the following work:

```bibtex
@article{kulfan2008universal,
  author  = {Kulfan, Brenda M.},
  title   = {Universal Parametric Geometry Representation Method},
  journal = {Journal of Aircraft},
  year    = {2008},
  volume  = {45},
  number  = {1},
  pages   = {142--158}
}

@book{rasmussen2006gaussian,
  author    = {Rasmussen, Carl Edward and Williams, Christopher K. I.},
  title     = {Gaussian Processes for Machine Learning},
  publisher = {MIT Press},
  year      = {2006}
}

@article{jones1998efficient,
  author  = {Jones, Donald R. and Schonlau, Matthias and Welch, William J.},
  title   = {Efficient Global Optimization of Expensive Black-Box Functions},
  journal = {Journal of Global Optimization},
  year    = {1998},
  volume  = {13},
  pages   = {455--492}
}

@inproceedings{gardner2014bayesian,
  author    = {Gardner, Jacob R. and Kusner, Matt J. and Xu, Zhixiang E.
               and Weinberger, Kilian Q. and Cunningham, John P.},
  title     = {Bayesian Optimization with Inequality Constraints},
  booktitle = {Proceedings of the 31st International Conference on Machine Learning},
  year      = {2014},
  pages     = {937--945}
}

@incollection{drela1989xfoil,
  author    = {Drela, Mark},
  title     = {{XFOIL}: An Analysis and Design System for Low Reynolds Number Airfoils},
  booktitle = {Low Reynolds Number Aerodynamics},
  publisher = {Springer},
  year      = {1989},
  pages     = {1--12}
}

@book{forrester2008engineering,
  author    = {Forrester, Alexander I. J. and S{\'o}bester, Andr{\'a}s and Keane, Andy J.},
  title     = {Engineering Design via Surrogate Modelling: A Practical Guide},
  publisher = {Wiley},
  year      = {2008}
}

@article{shahriari2016taking,
  author  = {Shahriari, Bobak and Swersky, Kevin and Wang, Ziyu and
             Adams, Ryan P. and de Freitas, Nando},
  title   = {Taking the Human Out of the Loop: A Review of {Bayesian} Optimization},
  journal = {Proceedings of the IEEE},
  year    = {2016},
  volume  = {104},
  number  = {1},
  pages   = {148--175}
}
```
