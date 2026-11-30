# Experimental Log

## 1. Experimental Setup

### 1.1 Problem and design condition

The study maximized the section lift-to-drag ratio \(L/D\) of a low-Reynolds-number UAV airfoil at a fixed design angle of attack, subject to a lower bound on the pitching-moment coefficient \(C_m\). The objective passed to the optimizer was \(J=-L/D\), so minimization of \(J\) maximized \(L/D\). The design condition was:

| Parameter | Value |
|---|---:|
| Reynolds number | 200,000 |
| Mach number | 0.0 |
| Design angle of attack \(\alpha_d\) | 4.0 deg |
| XFOIL angle sweep | 0.0 to 4.0 deg in 1.0 deg steps |
| XFOIL iteration limit | 300 |
| XFOIL timeout | 30 s |
| Airfoil coordinates used for design | 160 cosine-spaced points |

The design point was extracted at exactly \(\alpha=4.0^\circ\) with a tolerance of \(10^{-3}\) deg. If the requested angle was absent from a polar, the candidate was marked as failed; no interpolation to a different angle was used.

### 1.2 Geometry representation and design space

The airfoil was represented by a class-shape transformation (CST) with three camber coefficients and five thickness coefficients. The normalized design vector \(\mathbf{z}\in[0,1]^8\) was mapped linearly to the physical coefficient bounds:

| Coefficient | Lower bound | Upper bound |
|---|---:|---:|
| \(a_0\) | 0.00 | 0.04 |
| \(a_1\) | 0.00 | 0.06 |
| \(a_2\) | 0.00 | 0.04 |
| \(b_0\) | 0.25 | 0.30 |
| \(b_1\) | 0.18 | 0.28 |
| \(b_2\) | 0.15 | 0.26 |
| \(b_3\) | 0.13 | 0.24 |
| \(b_4\) | 0.09 | 0.13 |

Before any aerodynamic evaluation, a candidate was rejected unless it satisfied \(0.06\le t_{\max}\le 0.12\), \(t_{\min}\ge -10^{-6}\), \(R_{\mathrm{LE}}\ge 0.006\), finite coordinates, a closed trailing edge, and a leading edge that reached \(x=0\).

### 1.3 Datasets

* **Design of experiments:** A 40-point Latin hypercube sample in the eight-dimensional unit hypercube, generated with seed 0. The same 40 designs were used for every method, constraint level, and seed. All 40 designs passed the geometry checks and produced valid XFOIL polars with an exact \(\alpha=4.0^\circ\) evaluation.
* **Optimization histories:** Ten paired seeds (0 through 9) for Bayesian optimization and for equal-budget random search. Each run added five new XFOIL evaluations to the common 40-point DOE, for 45 evaluations per run.
* **Constraint ladder:** Three studies that reused the same DOE and the same ten seeds but imposed \(C_m\ge-0.10\), \(C_m\ge-0.03\), or \(C_m\ge-0.025\). The first level reproduced the original unconstrained-like baseline; the second was the primary binding case; the third was a stress case near the edge of the DOE's pitching-moment distribution.
* **Fixed-lift re-evaluation:** Each optimized design was re-evaluated over a wider angle-of-attack range and interpolated at the DOE incumbent's design lift coefficient \(C_{l,0}=0.6194\).
* **No external or experimental dataset was used.** The raw E387 and SD7003 polars at \(Re=150{,}000\) were XFOIL reference data for workflow checking, not experimental validation of the \(Re=200{,}000\) designs.

### 1.4 Evaluation metrics

* **Primary metric:** Best feasible \(L/D\) after the five-evaluation optimization budget, where feasibility means \(C_m\ge c_{\min}\) at \(\alpha_d=4.0^\circ\).
* **Secondary metrics:** Percentage improvement over the DOE incumbent, constraint-feasibility rate over all evaluated proposals, number of seeds that found an improvement, and runtime.
* **Constraint-activation metric:** The fraction of valid proposals satisfying a candidate limit \(c\), computed separately for the DOE, the baseline BO policy, and the baseline random-search policy. The baseline policies were run at \(C_m\ge-0.10\), then re-screened against \(-0.03\) and \(-0.025\).
* **Fixed-lift metrics:** Angle of attack, drag coefficient, pitching moment, and \(L/D\) at \(C_{l,0}=0.6194\), plus the percentage change in \(L/D\) relative to the incumbent.
* **Endurance metrics:** First-order aircraft endurance gain and battery-energy saving under a profile-drag-share assumption.

### 1.5 Baselines compared

* **Equal-budget random search:** The same DOE, the same geometry filter, the same minimum-separation radius of 0.01, and the same five XFOIL evaluations per seed. Random search was paired with BO by seed.
* **Baseline BO policy:** The unconstrained-like policy at \(C_m\ge-0.10\), used as the reference for the cost of tightening the constraint and for the constraint-activation diagnostic.
* **Incumbent design:** The best DOE design, with \(L/D=62.2513\). Every reported improvement is relative to this design.

### 1.6 Surrogate model and acquisition

Two independent Gaussian-process models were fitted to the 40-point DOE: one for \(J=-L/D\) and one for \(C_m\). Each model used an anisotropic Matérn kernel with \(\nu=5/2\), a constant amplitude, and a white-noise term. Hyperparameters were fitted by maximum a posteriori estimation with log-normal priors, ten restarts, normalized targets, and a small nugget. The objective GP used five-fold cross-validation with five repeats.

The constrained acquisition was constrained expected improvement:

\[
\alpha_{\mathrm{CEI}}(\mathbf{z})=\mathrm{EI}(\mathbf{z})\,P_f(\mathbf{z})\,\mathbf{1}[\mathbf{z}\in\mathcal{G}],
\]

with exploration parameter \(\xi=10^{-3}\), where \(P_f\) was the Gaussian-process probability that \(C_m(\mathbf{z})\ge c_{\min}\) and \(\mathcal{G}\) was the cheap geometry-feasible set. At each iteration, 2048 uniform candidates were drawn, the top 20 were refined with bounded L-BFGS-B, and a candidate was rejected if it lay within a Euclidean distance of 0.01 of any previously evaluated design.

### 1.7 Statistical protocol

The primary statistic was the mean best feasible \(L/D\) across ten seeds; uncertainty was the sample standard deviation with one degree of freedom. BO and random search were paired by seed. The paired difference was summarized by its mean, standard deviation, median, minimum, maximum, and a 95% percentile bootstrap confidence interval with 10,000 resamples. Three tests were reported: a two-sided Wilcoxon signed-rank test, a paired t-test, and a two-sided Mann–Whitney U test. With ten pairs, the smallest attainable two-sided Wilcoxon p-value was \(0.001953\).

### 1.8 Implementation details

* **Language and environment:** Python 3.14.5, NumPy, pandas, SciPy, scikit-learn, Matplotlib. OpenBLAS was restricted to one thread for deterministic linear algebra.
* **Aerodynamic solver:** XFOIL 6.99, called as a subprocess through a wrapper that wrote coordinates and parsed polars.
* **Optimization driver:** A study driver wrote study-local artefacts so that the canonical baseline result was not overwritten.
* **Statistical software:** Paired tests and bootstrap intervals were computed in the project's analysis modules.
* **Test suite:** 83 tests collected and passed. The tests did not require XFOIL.
* **Study provenance:** The constraint ladder was generated at git commit `ca42fe00525882ba606ec32bf372c22ec173606f`. The canonical Tier 1 study was generated at commit `11a32b4`.

## 2. Raw Numeric Data

### 2.1 DOE response ranges

| Quantity | Minimum | Maximum | Mean | Standard deviation |
|---|---:|---:|---:|---:|
| \(t_{\max}\) | 0.077953 | 0.099462 | 0.088885 | 0.005591 |
| \(t_{\min}\) | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| \(R_{\mathrm{LE}}\) | 0.017851 | 0.021310 | 0.019665 | 0.000983 |
| \(C_l\) | 0.498800 | 0.619400 | 0.551173 | 0.034123 |
| \(C_d\) | 0.009770 | 0.011910 | 0.010799 | 0.000563 |
| \(C_m\) | -0.029800 | -0.003900 | -0.015313 | 0.007317 |
| \(L/D\) | 43.098237 | 62.251256 | 51.242346 | 4.927954 |

### 2.2 DOE incumbent

| Quantity | Value |
|---|---:|
| \(z_0\) | 0.968347 |
| \(z_1\) | 0.961527 |
| \(z_2\) | 0.588931 |
| \(z_3\) | 0.226725 |
| \(z_4\) | 0.248987 |
| \(z_5\) | 0.956700 |
| \(z_6\) | 0.884641 |
| \(z_7\) | 0.124291 |
| \(t_{\max}\) | 0.089285 |
| \(t_{\min}\) | 0.000000 |
| \(R_{\mathrm{LE}}\) | 0.018661 |
| \(C_l\) | 0.619400 |
| \(C_d\) | 0.009950 |
| \(C_m\) | -0.025000 |
| \(L/D\) | 62.251256 |

### 2.3 Tier 1 per-seed results

The Tier 1 study used the non-binding limit \(C_m\ge-0.10\). Random search returned the incumbent in every seed.

| Seed | BO best feasible \(L/D\) | Random best feasible \(L/D\) | Paired difference | BO improvement over incumbent (%) | BO best \(C_m\) | BO best iteration | BO runtime (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 65.5533 | 62.2513 | 3.3020 | 5.3044 | -0.0333 | 0 | 16.95 |
| 1 | 66.7423 | 62.2513 | 4.4910 | 7.2143 | -0.0339 | 1 | 17.90 |
| 2 | 66.7423 | 62.2513 | 4.4910 | 7.2143 | -0.0339 | 2 | 17.87 |
| 3 | 66.7423 | 62.2513 | 4.4910 | 7.2143 | -0.0339 | 1 | 16.14 |
| 4 | 66.0285 | 62.2513 | 3.7773 | 6.0678 | -0.0341 | 2 | 12.76 |
| 5 | 65.5635 | 62.2513 | 3.3122 | 5.3207 | -0.0333 | 0 | 12.10 |
| 6 | 65.5635 | 62.2513 | 3.3122 | 5.3207 | -0.0333 | 0 | 12.66 |
| 7 | 65.5533 | 62.2513 | 3.3020 | 5.3044 | -0.0333 | 0 | 12.07 |
| 8 | 65.7624 | 62.2513 | 3.5111 | 5.6402 | -0.0370 | 4 | 12.79 |
| 9 | 65.6164 | 62.2513 | 3.3652 | 5.4058 | -0.0372 | 3 | 12.15 |

### 2.4 Tier 1 aggregate and paired statistics

| Method | \(n\) | Mean \(L/D\) | Std. dev. | Median | Minimum | Maximum | Mean improvement (%) | Std. dev. (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BO | 10 | 65.9868 | 0.5412 | 65.6894 | 65.5533 | 66.7423 | 6.0007 | 0.8693 |
| Random | 10 | 62.2513 | 0.0000 | 62.2513 | 62.2513 | 62.2513 | 0.0000 | 0.0000 |

| Statistic | Value |
|---|---:|
| Paired mean difference (BO − random) | 3.7355 |
| Paired standard deviation | 0.5412 |
| Paired median | 3.4381 |
| Paired minimum | 3.3020 |
| Paired maximum | 4.4910 |
| 95% bootstrap CI, low | 3.4409 |
| 95% bootstrap CI, high | 4.0660 |
| Seed win rate | 10/10 |
| Wilcoxon signed-rank p | 0.001953 |
| Paired t-test p | \(4.19\times10^{-9}\) |
| Mann–Whitney U p | \(6.11\times10^{-5}\) |

Runtimes were \(14.34\pm2.54\) s for BO (minimum 12.07 s, maximum 17.90 s) and \(2.38\pm0.72\) s for random search (minimum 1.89 s, maximum 3.48 s).

### 2.5 Gaussian-process cross-validation

| Target | \(R^2\) | \(R^2\) std. dev. | RMSE | RMSE std. dev. | MAE | Standardized residual mean | Standardized residual std. dev. |
|---|---:|---:|---:|---:|---:|---:|---:|
| \(J=-L/D\) | 0.976037 | 0.002794 | 0.752041 | 0.042539 | 0.526442 | 0.073053 | 0.907765 |
| \(C_m\) | 0.997548 | 0.000353 | 0.000356884 | 0.000025457 | 0.000288515 | -0.023195 | 0.780603 |

The protocol was five-fold cross-validation with five repeats. No objective or \(C_m\) length scale sat at either bound of \([0.01,100]\), and no dimension was inactive. The fitted objective length scales were \([5.3204,1.4722,3.4977,2.5915,1.6741,1.9189,5.2348,4.5966]\); the fitted \(C_m\) length scales were \([8.3997,3.9709,3.6963,7.7342,12.6447,7.3188,6.1616,11.4512]\). The objective noise level was \(9.9744\times10^{-7}\); the \(C_m\) noise level was \(9.6673\times10^{-7}\).

### 2.6 Constraint activation

Fractions were computed from valid XFOIL evaluations. The baseline BO and random rows show how often the policies that were run at \(C_m\ge-0.10\) would have satisfied each tighter limit.

| Source | Candidate limit | Valid samples | Feasible samples | Feasible fraction |
|---|---:|---:|---:|---:|
| DOE | -0.10 | 40 | 40 | 1.000 |
| Baseline BO | -0.10 | 50 | 50 | 1.000 |
| Baseline random | -0.10 | 50 | 50 | 1.000 |
| DOE | -0.03 | 40 | 40 | 1.000 |
| Baseline BO | -0.03 | 50 | 8 | 0.160 |
| Baseline random | -0.03 | 50 | 49 | 0.980 |
| DOE | -0.025 | 40 | 35 | 0.875 |
| Baseline BO | -0.025 | 50 | 1 | 0.020 |
| Baseline random | -0.025 | 50 | 47 | 0.940 |

### 2.7 Constraint-ladder aggregate

| Limit | Method | \(n\) | Mean \(L/D\) | Std. dev. | Median | Minimum | Maximum | Mean improvement (%) | Std. dev. (%) | Proposal feasibility | Runtime (s) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| -0.10 | BO | 10 | 65.9868 | 0.5412 | 65.6894 | 65.5533 | 66.7423 | 6.0007 | 0.8693 | 1.00 | 18.25 ± 3.21 |
| -0.10 | Random | 10 | 62.2513 | 0.0000 | 62.2513 | 62.2513 | 62.2513 | 0.0000 | 0.0000 | 1.00 | 2.87 ± 1.02 |
| -0.03 | BO | 10 | 64.5980 | 0.2399 | 64.6029 | 64.0849 | 65.1025 | 3.7697 | 0.3854 | 0.84 | 22.29 ± 1.31 |
| -0.03 | Random | 10 | 62.2513 | 0.0000 | 62.2513 | 62.2513 | 62.2513 | 0.0000 | 0.0000 | 0.98 | 2.03 ± 0.70 |
| -0.025 | BO | 10 | 63.0441 | 0.3218 | 62.9969 | 62.7071 | 63.6550 | 1.2737 | 0.5170 | 0.94 | 23.62 ± 3.83 |
| -0.025 | Random | 10 | 62.2513 | 0.0000 | 62.2513 | 62.2513 | 62.2513 | 0.0000 | 0.0000 | 0.94 | 2.36 ± 0.80 |

The constraint-study BO runtimes were larger than the Tier 1 runtime because the constraint driver refitted both Gaussian processes at every iteration for every seed.

### 2.8 Constraint-ladder per-seed BO results

| Limit | Seed | Best feasible \(L/D\) | Improvement (%) | Best \(C_m\) | Best iteration | Valid evaluations | Failed evaluations | Own-limit feasibility | Runtime (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| -0.10 | 0 | 65.5533 | 5.3044 | -0.0333 | 0 | 5 | 0 | 1.0 | 17.02 |
| -0.10 | 1 | 66.7423 | 7.2143 | -0.0339 | 1 | 5 | 0 | 1.0 | 18.40 |
| -0.10 | 2 | 66.7423 | 7.2143 | -0.0339 | 2 | 5 | 0 | 1.0 | 26.07 |
| -0.10 | 3 | 66.7423 | 7.2143 | -0.0339 | 1 | 5 | 0 | 1.0 | 18.69 |
| -0.10 | 4 | 66.0285 | 6.0678 | -0.0341 | 2 | 5 | 0 | 1.0 | 20.33 |
| -0.10 | 5 | 65.5635 | 5.3207 | -0.0333 | 0 | 5 | 0 | 1.0 | 17.33 |
| -0.10 | 6 | 65.5635 | 5.3207 | -0.0333 | 0 | 5 | 0 | 1.0 | 17.70 |
| -0.10 | 7 | 65.5533 | 5.3044 | -0.0333 | 0 | 5 | 0 | 1.0 | 14.51 |
| -0.10 | 8 | 65.7624 | 5.6402 | -0.0370 | 4 | 5 | 0 | 1.0 | 15.11 |
| -0.10 | 9 | 65.6164 | 5.4058 | -0.0372 | 3 | 5 | 0 | 1.0 | 17.36 |
| -0.03 | 0 | 64.6029 | 3.7776 | -0.0300 | 1 | 5 | 0 | 0.8 | 23.35 |
| -0.03 | 1 | 64.6029 | 3.7776 | -0.0300 | 1 | 5 | 0 | 0.8 | 24.83 |
| -0.03 | 2 | 64.0849 | 2.9456 | -0.0294 | 0 | 5 | 0 | 0.6 | 22.02 |
| -0.03 | 3 | 64.5927 | 3.7612 | -0.0300 | 1 | 5 | 0 | 0.8 | 20.81 |
| -0.03 | 4 | 64.5927 | 3.7612 | -0.0300 | 1 | 5 | 0 | 0.8 | 22.55 |
| -0.03 | 5 | 64.6029 | 3.7776 | -0.0300 | 1 | 5 | 0 | 0.8 | 22.30 |
| -0.03 | 6 | 64.6029 | 3.7776 | -0.0300 | 1 | 5 | 0 | 1.0 | 23.18 |
| -0.03 | 7 | 64.6029 | 3.7776 | -0.0300 | 1 | 5 | 0 | 0.8 | 22.38 |
| -0.03 | 8 | 64.5927 | 3.7612 | -0.0300 | 1 | 5 | 0 | 1.0 | 20.82 |
| -0.03 | 9 | 65.1025 | 4.5802 | -0.0299 | 4 | 5 | 0 | 1.0 | 20.67 |
| -0.025 | 0 | 62.8065 | 0.8919 | -0.0247 | 3 | 5 | 0 | 1.0 | 22.59 |
| -0.025 | 1 | 62.9867 | 1.1815 | -0.0250 | 3 | 5 | 0 | 1.0 | 25.24 |
| -0.025 | 2 | 63.0173 | 1.2306 | -0.0250 | 3 | 5 | 0 | 0.8 | 23.49 |
| -0.025 | 3 | 63.5597 | 2.1018 | -0.0248 | 4 | 5 | 0 | 0.8 | 20.95 |
| -0.025 | 4 | 62.7071 | 0.7322 | -0.0249 | 3 | 5 | 0 | 1.0 | 17.18 |
| -0.025 | 5 | 62.7079 | 0.7336 | -0.0250 | 2 | 5 | 0 | 1.0 | 21.86 |
| -0.025 | 6 | 62.9867 | 1.1815 | -0.0250 | 3 | 5 | 0 | 0.8 | 28.50 |
| -0.025 | 7 | 63.6550 | 2.2550 | -0.0250 | 4 | 5 | 0 | 1.0 | 28.87 |
| -0.025 | 8 | 63.0071 | 1.2142 | -0.0250 | 3 | 5 | 0 | 1.0 | 20.25 |
| -0.025 | 9 | 63.0071 | 1.2142 | -0.0250 | 3 | 5 | 0 | 1.0 | 27.31 |

### 2.9 Paired BO-versus-random comparisons at each limit

| Limit | \(n\) pairs | Mean difference | Std. dev. | Median | Minimum | Maximum | 95% CI low | 95% CI high | Win rate | Wilcoxon p | t-test p | Mann–Whitney p |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| -0.10 | 10 | 3.7355 | 0.5412 | 3.4381 | 3.3020 | 4.4910 | 3.4409 | 4.0660 | 10/10 | 0.001953 | \(4.19\times10^{-9}\) | \(6.11\times10^{-5}\) |
| -0.03 | 10 | 2.3467 | 0.2399 | 2.3516 | 1.8337 | 2.8512 | 2.1942 | 2.4984 | 10/10 | 0.001953 | \(1.89\times10^{-10}\) | \(5.35\times10^{-5}\) |
| -0.025 | 10 | 0.7929 | 0.3218 | 0.7457 | 0.4558 | 1.4038 | 0.6170 | 0.9939 | 10/10 | 0.001953 | \(2.73\times10^{-5}\) | \(6.29\times10^{-5}\) |

### 2.10 Cost of tightening the pitching-moment limit

Each tighter level was paired with the \(-0.10\) baseline by seed. Negative differences are the loss in best feasible \(L/D\).

| Tighter limit | Baseline limit | \(n\) pairs | Mean difference | Std. dev. | Median | Minimum | Maximum | 95% CI low | 95% CI high | Tighter-level win rate | Wilcoxon p | t-test p | Mann–Whitney p |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| -0.03 | -0.10 | 10 | -1.3888 | 0.6927 | -1.0651 | -2.6573 | -0.5140 | -1.8159 | -1.0070 | 0/10 | 0.001953 | \(1.34\times10^{-4}\) | \(1.54\times10^{-4}\) |
| -0.025 | -0.10 | 10 | -2.9426 | 0.5667 | -2.8054 | -3.7555 | -1.8983 | -3.2702 | -2.6078 | 0/10 | 0.001953 | \(5.13\times10^{-8}\) | \(1.75\times10^{-4}\) |

### 2.11 Best feasible geometry by constraint level

| Limit | Quantity | Mean | Std. dev. | Minimum | Maximum |
|---:|---|---:|---:|---:|---:|
| -0.10 | \(t_{\max}\) | 0.086312 | 0.000892 | 0.085630 | 0.088413 |
| -0.10 | \(R_{\mathrm{LE}}\) | 0.017887 | 0.000045 | 0.017836 | 0.017947 |
| -0.10 | \(C_l\) | 0.642170 | 0.009617 | 0.622700 | 0.648400 |
| -0.10 | \(C_d\) | 0.009732 | 0.000139 | 0.009490 | 0.009850 |
| -0.10 | \(C_m\) | -0.034320 | 0.001499 | -0.037200 | -0.033300 |
| -0.10 | \(L/D\) | 65.986761 | 0.541169 | 65.553299 | 66.742268 |
| -0.03 | \(t_{\max}\) | 0.088112 | 0.001051 | 0.085608 | 0.088606 |
| -0.03 | \(R_{\mathrm{LE}}\) | 0.017943 | 0.000023 | 0.017891 | 0.017954 |
| -0.03 | \(C_l\) | 0.634410 | 0.000393 | 0.633800 | 0.635400 |
| -0.03 | \(C_d\) | 0.009821 | 0.000031 | 0.009760 | 0.009890 |
| -0.03 | \(C_m\) | -0.029930 | 0.000189 | -0.030000 | -0.029400 |
| -0.03 | \(L/D\) | 64.597965 | 0.239888 | 64.084934 | 65.102459 |
| -0.025 | \(t_{\max}\) | 0.087365 | 0.000893 | 0.085630 | 0.088450 |
| -0.025 | \(R_{\mathrm{LE}}\) | 0.017958 | 0.000055 | 0.017852 | 0.018010 |
| -0.025 | \(C_l\) | 0.618700 | 0.001093 | 0.617800 | 0.620800 |
| -0.025 | \(C_d\) | 0.009814 | 0.000055 | 0.009720 | 0.009900 |
| -0.025 | \(C_m\) | -0.024940 | 0.000107 | -0.025000 | -0.024700 |
| -0.025 | \(L/D\) | 63.044126 | 0.321827 | 62.707071 | 63.655031 |

The best designs concentrated on the CST box bounds. At \(C_m\ge-0.10\), \(z_1\), \(z_2\), and \(z_5\) were at their upper bound in 10/10 seeds, \(z_3\) and \(z_7\) were at their lower bound in 10/10 seeds, \(z_0\) was at its upper bound in 8/10 seeds, and \(z_6\) was at its upper bound in 6/10 seeds. At \(C_m\ge-0.03\), \(z_0\), \(z_5\), and \(z_7\) were at a bound in 10/10 seeds, \(z_3\) was at its lower bound in 10/10 seeds, and \(z_6\) was at its upper bound in 9/10 seeds. At \(C_m\ge-0.025\), \(z_0\) was at its upper bound in 10/10 seeds, \(z_7\) was at its lower bound in 9/10 seeds, and \(z_5\) was at its upper bound in 8/10 seeds.

### 2.12 Fixed-lift aggregate results

The fixed-lift target was \(C_{l,0}=0.6194\). The percentage gain is relative to the DOE incumbent's \(L/D=62.2513\).

| Limit | Mean trim angle (deg) | Mean \(C_m\) at fixed lift | Mean \(L/D\) at fixed lift | Std. dev. | Mean fixed-lift \(L/D\) gain (%) | Std. dev. (%) | Mean fixed-lift \(C_d\) change (%) | Fixed-lift \(C_m\) feasibility |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| -0.10 | 3.7695 | -0.0351 | 64.2959 | 0.6682 | 3.2845 | 1.0734 | -3.1707 | 10/10 |
| -0.03 | 3.8466 | -0.0305 | 63.5050 | 0.1860 | 2.0140 | 0.2988 | -1.9735 | 1/10 |
| -0.025 | 4.0076 | -0.0249 | 63.0540 | 0.3256 | 1.2895 | 0.5231 | -1.2707 | 9/10 |

### 2.13 Fixed-lift per-seed results

| Limit | Seed | Fixed-lift \(C_m\) | Fixed-lift \(L/D\) gain (%) | Fixed-lift \(C_m\) feasible |
|---:|---:|---:|---:|---|
| -0.10 | 0 | -0.034087 | 2.2688 | yes |
| -0.10 | 1 | -0.034992 | 3.8079 | yes |
| -0.10 | 2 | -0.034992 | 3.8079 | yes |
| -0.10 | 3 | -0.034992 | 3.8079 | yes |
| -0.10 | 4 | -0.035098 | 2.5499 | yes |
| -0.10 | 5 | -0.034090 | 2.2736 | yes |
| -0.10 | 6 | -0.034090 | 2.3291 | yes |
| -0.10 | 7 | -0.034087 | 2.2688 | yes |
| -0.10 | 8 | -0.037288 | 4.7923 | yes |
| -0.10 | 9 | -0.037366 | 4.9390 | yes |
| -0.03 | 0 | -0.030553 | 2.0264 | no |
| -0.03 | 1 | -0.030554 | 2.0279 | no |
| -0.03 | 2 | -0.029829 | 1.3400 | yes |
| -0.03 | 3 | -0.030548 | 2.0203 | no |
| -0.03 | 4 | -0.030548 | 2.0203 | no |
| -0.03 | 5 | -0.030553 | 2.0264 | no |
| -0.03 | 6 | -0.030554 | 2.0279 | no |
| -0.03 | 7 | -0.030553 | 2.0264 | no |
| -0.03 | 8 | -0.030548 | 2.0203 | no |
| -0.03 | 9 | -0.030526 | 2.6043 | no |
| -0.025 | 0 | -0.024719 | 0.8359 | yes |
| -0.025 | 1 | -0.024939 | 1.2562 | yes |
| -0.025 | 2 | -0.024951 | 1.2900 | yes |
| -0.025 | 3 | -0.024722 | 2.1319 | yes |
| -0.025 | 4 | -0.024955 | 0.5754 | yes |
| -0.025 | 5 | -0.024961 | 0.8071 | yes |
| -0.025 | 6 | -0.024939 | 1.2558 | yes |
| -0.025 | 7 | -0.025027 | 2.1852 | no |
| -0.025 | 8 | -0.024950 | 1.2818 | yes |
| -0.025 | 9 | -0.024947 | 1.2755 | yes |

### 2.14 Endurance sensitivity

The fixed-angle and fixed-lift section gains were converted into aircraft endurance gains through a profile-drag-share assumption. The battery saving is the energy reduction that would preserve the baseline endurance.

| Limit | Profile-drag share \(f_p\) | Fixed-angle section \(L/D\) gain (%) | Fixed-lift section \(L/D\) gain (%) | Fixed-angle endurance gain (%) | Fixed-lift endurance gain (%) | Fixed-lift battery saving (%) |
|---:|---:|---:|---:|---:|---:|---:|
| -0.10 | 0.40 | 6.0007 | 3.2845 | 2.3169 | 1.2884 | 1.2720 |
| -0.10 | 0.50 | 6.0007 | 3.2845 | 2.9129 | 1.6157 | 1.5900 |
| -0.10 | 0.60 | 6.0007 | 3.2845 | 3.5160 | 1.9452 | 1.9081 |
| -0.03 | 0.40 | 3.7697 | 2.0140 | 1.4745 | 0.7960 | 0.7897 |
| -0.03 | 0.50 | 3.7697 | 2.0140 | 1.8500 | 0.9970 | 0.9871 |
| -0.03 | 0.60 | 3.7697 | 2.0140 | 2.2282 | 1.1987 | 1.1845 |
| -0.025 | 0.40 | 1.2737 | 1.2895 | 0.5056 | 0.5118 | 0.5092 |
| -0.025 | 0.50 | 1.2737 | 1.2895 | 0.6328 | 0.6406 | 0.6365 |
| -0.025 | 0.60 | 1.2737 | 1.2895 | 0.7603 | 0.7697 | 0.7638 |

The conversion assumed fixed aircraft weight, cruise speed, battery energy, and propulsive efficiency, and assumed that only the profile-drag share \(f_p\) of total drag benefited from the section change. The percentage is independent of absolute mass, speed, battery capacity, and propulsive efficiency because those quantities were held fixed.

## 3. Qualitative Observations

* The 40-point DOE was fully evaluable: 40/40 designs passed the geometry checks, produced valid XFOIL polars, and contained an exact \(\alpha=4.0^\circ\) point. No XFOIL failure occurred in the DOE.
* Random search never improved on the incumbent in five draws: the best random result was exactly 62.2513 in every seed and at every constraint level. This makes the random arm a lower bound rather than a competitive optimizer.
* BO improved on the incumbent in 10/10 seeds at all three constraint levels. The best seed reached 66.7423 at \(C_m\ge-0.10\), but the ten-seed mean of 65.9868 is the appropriate headline result because the seed-to-seed spread is 0.5412.
* The pitching-moment limit at \(-0.03\) was invisible in the DOE and strongly active in the optimizer. Every DOE design satisfied it, yet only 8 of 50 baseline BO proposals did. At \(-0.025\), the DOE itself was only 87.5% feasible, and the baseline BO policy was 2% feasible. This is the central evidence that constraint activation must be assessed on proposals, not on the initial design alone.
* The baseline BO policy systematically drifted to more negative pitching moments: the mean best \(C_m\) was \(-0.0343\) at the non-binding limit, outside the primary \(-0.03\) limit. Random search stayed close to the incumbent and therefore appeared more constraint-compliant without being a better optimizer.
* Tightening the limit produced a monotone loss in best feasible \(L/D\): 65.9868, 64.5980, and 63.0441 for \(-0.10\), \(-0.03\), and \(-0.025\). Every one of the ten paired seed differences was negative at both tighter levels, so the cost was not driven by a single seed.
* The BO advantage over random search also shrank monotonically: +3.7355, +2.3467, and +0.7929 \(L/D\) units. The advantage remained statistically significant at the Wilcoxon floor of 0.001953, but the stress-case margin was small in absolute terms.
* At the primary limit, the optimizer frequently stopped at the first or second new evaluation: 8 of 10 seeds selected their best design at iteration 1. At the stress limit, the best design appeared at iterations 2 through 4 in every seed. The tighter constraint required more search.
* Fixed-lift re-evaluation reduced the apparent gain for the baseline and primary designs: 3.2845% versus 6.0007%, and 2.0140% versus 3.7697%. The stress design was the exception in magnitude only: its fixed-lift gain of 1.2895% was essentially equal to its fixed-angle gain of 1.2737%, a difference of 0.0158 percentage points. The general direction of the conservatism argument held for the two looser limits, not universally.
* The primary design was marginal at the trim lift coefficient. Its mean fixed-lift \(C_m\) was \(-0.0305\), just outside the \(-0.03\) limit, and only 1 of 10 seeds remained feasible. The baseline design was feasible in 10/10 seeds and the stress design in 9/10. A section that satisfies a pitching-moment limit at \(\alpha=4^\circ\) can therefore violate it at the angle the aircraft actually trims to.
* The mean trim angle increased as the limit tightened: 3.7695 deg at \(-0.10\), 3.8466 deg at \(-0.03\), and 4.0076 deg at \(-0.025\). The stress design trimmed almost exactly at the design angle; the looser designs trimmed below it.
* At a profile-drag share of 0.5, the fixed-lift endurance gains were 1.6157%, 0.9970%, and 0.6406% for the three levels. These are of order 1%, not 10% to 20%. A 10% endurance gain at \(f_p=0.5\) would require a profile-drag reduction of about 18.2%, roughly six times the largest measured fixed-lift reduction of 3.18%.
* The Gaussian-process surrogates were accurate inside the DOE: \(R^2=0.9760\) for the objective and \(R^2=0.9975\) for \(C_m\), with no length scale at a bound and no inactive dimension. Cross-validation measures interpolation within the DOE, not extrapolation to the optimizer's proposals, so it does not remove the need to refit after every evaluation.
* The optimized designs pressed against the CST box bounds. In the baseline study, all ten best designs had \(z_1\), \(z_2\), and \(z_5\) at their upper bounds and \(z_3\) and \(z_7\) at their lower bounds. The reported optima are therefore conditional on the CST family and its bounds, not global optima over all airfoil shapes.
* All 50 constraint-study proposals per level were valid XFOIL evaluations; there were no geometry or angle failures. The differences between levels were therefore caused by the constraint and the optimizer, not by evaluation failures.
* Constraint-study BO runs took a mean of 18.25 to 23.62 s per seed, versus 2.03 to 2.87 s for random search. The overhead was dominated by repeated Gaussian-process fitting, not by the five XFOIL calls.
* The implementation's `best_feasible_objective` routine falls back to the global minimum objective when no feasible sample exists. The fallback was never triggered at the tested thresholds because the DOE incumbent was always feasible, but a tighter limit or a different DOE could trigger it. The present results do not depend on the fallback, but a journal version should replace it with an explicit infeasible return or a feasibility-first rule.
* The study was two-dimensional and XFOIL-only. No RANS, wind-tunnel, or flight data were used. The results support statements about the XFOIL design space and the optimizer, not about validated aircraft performance.
