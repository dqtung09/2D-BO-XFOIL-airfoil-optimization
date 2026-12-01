## §1 · Core Claim and Narrative
_Written by: outline-agent, Step 1_

**Core claim:** Constraint activation in expensive constrained design must be diagnosed on the optimizer's proposal distribution rather than on the initial design of experiments; applied to a pitching-moment-constrained airfoil study, a limit that is 100% feasible on the DOE is shown to bind on 84% of baseline BO proposals, which quantifies both the cost of tightening the limit and the conservatism required when translating section gains into aircraft endurance.

**Narrative tension:** A pitching-moment limit can be satisfied by every DOE point and still be violated by most designs a Bayesian optimizer proposes, so DOE-only screening systematically misclassifies binding constraints and makes constrained-design studies incomparable. Separately, fixed-angle section gains are routinely reported as aircraft-level gains even though a fixed-wing aircraft trims at a lift coefficient set by weight and cruise speed.

**Key novelty framing:** The paper contributes (i) a reusable activation diagnostic that separates DOE feasibility from proposal feasibility and classifies limits as inactive, genuinely binding, or globally restrictive; (ii) a ten-seed, equal-budget constraint ladder with paired statistics; and (iii) a conservative fixed-lift and profile-drag-share translation that explicitly rejects 10%-20% endurance claims from airfoil shape alone.

**Outline decisions:**
- Plotting plan: 11 figures; 10 map to pre-existing PNGs in `inputs/figures/` and one (`fig_framework_overview`) is a generated pipeline diagram; driven by `experimental_log.md`, with `fig_ld_vs_cm` and `fig_final_comparison_overlay` using `both`.
- Related Work clusters:
  - 2.1 Gaussian-Process Surrogate-Assisted Aerodynamic Shape Optimization
  - 2.2 Constrained Bayesian Optimization and Feasibility-Aware Acquisition
  - 2.3 Low-Reynolds-Number Airfoil Design and Aircraft-Level Translation
- Section structure:
  - Abstract (problem/method; results/claim boundary)
  - 3. Problem Formulation and Methodology (3.1-3.8)
  - 4. Experimental Setup (4.1-4.4)
  - 5. Results and Discussion (5.1-5.7)
  - 6. Limitations and Threats to Validity (6.1-6.4)
  - 7. Conclusion (7.1-7.2)
  - Appendix A. Supplementary Results and Reproducibility (A.1-A.3)

**Potential weaknesses identified at outline stage:**
- The stress-limit case has a fixed-lift gain (1.2895%) essentially equal to its fixed-angle gain (1.2737%), so "fixed lift is more conservative" must be stated directionally, not universally.
- The primary design is marginal at trim (mean fixed-lift C_m = -0.0305, 1/10 seeds feasible), which weakens any claim that satisfying the constraint at alpha_d is sufficient.
- Random search never improves on the incumbent, so the +3.7355 L/D advantage is measured against a weak lower bound, not a competitive optimizer.
- Several CST coefficients sit on box bounds, so any "optimal shape" language must be qualified as conditional on the eight-dimensional family.
- The implementation's `best_feasible_objective` fallback to the global minimum objective is untriggered here but must be disclosed as a caveat.
- No external experimental validation: XFOIL-only, two-dimensional, single design point.

---

## §2 · Literature Review Summary
_Written by: literature-review-agent, Step 3_

**Pool size and verification:** 46 papers verified against Crossref and/or Semantic Scholar (title match >= 70 on the normalized title, publication year <= 2026, DOI recorded where available). All 46 have `bibtex_key` values in `workspace/refs.bib`; 44 include abstracts, 2 are metadata-only.

**Key citations and what they support:**
- `lissaman1983lowreynoldsnumber`, `mueller2003aerodynamics`, `winslow2018basic`: low-Re regime, laminar separation, transition, and the operational importance of section performance.
- `drela1989xfoil`, `mcgranahan2003surface`: XFOIL analysis and the sensitivity of low-Re separation/transition to geometry.
- `selig2001systematic`, `gopalarathnam2001effect`: systematic low-Re section design and trim effects on aircraft performance.
- `traub2011range`, `jin2014computational`: battery-electric range/endurance estimation and long-endurance UAV configuration studies.
- `forrester2009recent`, `forrester2008engineering`, `jones1998efficient`: GP surrogates, EGO, and expected improvement.
- `jeong2004efficient`, `han2018aerodynamic`, `raul2021surrogatebased`, `li2022machine`, `skinner2018stateoftheart`: surrogate-assisted aerodynamic shape optimization.
- `kulfan2008universal`, `masters2017geometric`: CST and airfoil parameterization comparisons.
- `wu2019benchmark`, `li2022lowreynoldsnumber`, `li2023efficient`: low-Re aerodynamic shape optimization and off-design constraint modeling.
- `gardner2014bayesian`, `gelbart2014bayesian`, `hernndezlobato2015general`, `eriksson2020scalable`, `letham2019constrained`, `priem2020upper`, `bartoli2019adaptive`, `bagheri2017constraint`: constrained BO, probability of feasibility, unknown constraints, and trust-region variants.
- `mckay1979comparison`, `bergstra2012random`: LHS design and equal-budget random search.
- `wilcoxon1945individual`, `mann1947test`, `efron1979bootstrap`: paired tests and bootstrap intervals.
- `harris2020array`, `virtanen2020scipy`, `pedregosa2011scikitlearn`, `hunter2007matplotlib`, `mckinney2010data`: implementation stack.
- `hansen2001completely`: CMA-ES as a stronger future baseline.

**Gaps confirmed by the literature:**
- Constrained-BO papers report feasibility globally, on the final recommendation, or on the evaluated samples; none of the verified papers computes a proposal-distribution activation rate against a tighter limit than the one used for optimization.
- Airfoil optimization papers typically report fixed-angle section L/D gains; none of the verified low-Re optimization papers re-evaluates at the incumbent trim lift coefficient and converts to aircraft endurance with an explicit profile-drag share.
- Trim/endurance papers establish the direction of the correction but do not provide a section-level ladder of the kind reported here.

**Baseline comparisons — verification status:**
| Baseline | In citation_pool? | Confidence tier |
|---|---|---|
| Equal-budget random search (`bergstra2012random`) | yes | high |
| Expected improvement / EGO (`jones1998efficient`) | yes | high |
| Constrained EI / probability of feasibility (`gardner2014bayesian`) | yes | high |
| Unknown-constraint BO (`gelbart2014bayesian`) | yes | high |
| XFOIL analysis (`drela1989xfoil`) | yes | high |
| CST parameterization (`kulfan2008universal`) | yes | high |
| CMA-ES (`hansen2001completely`) | yes | high (future baseline only) |

**Related Work cluster coverage:**
| Cluster | Papers found | Notes |
|---|---|---|
| 2.1 GP surrogate-assisted aerodynamic shape optimization | 10 | Well populated; includes low-Re and CST-specific studies. |
| 2.2 Constrained Bayesian optimization | 11 | Well populated; canonical methods and recent variants. |
| 2.3 Low-Re airfoil design and aircraft-level translation | 12 | Well populated; trim and endurance sources available. |

**Anything the section-writing agent should know:**
- The Introduction and Related Work are already drafted in `workspace/drafts/intro_relwork.tex` and must be preserved verbatim in Step 4.
- The verified pool contains no paper that reports a proposal-level activation diagnostic; do not attribute that idea to prior work.
- Gardner et al. (2014) and Gelbart et al. (2014) are metadata-only in the pool (no abstract), but both are canonical and DOI-verified; cite them for constrained EI and unknown constraints, respectively.
- Keep the citation density moderate: 33 keys are used in the Introduction and Related Work; 13 remain for the method, setup, and appendix.

---

## §3 · Figure Insights
_Written by: plotting-agent, Step 2_

**Figures produced:**
| figure_id | type | key insight the figure communicates |
|---|---|---|
| `fig_framework_overview` | diagram | End-to-end pipeline: CST -> geometry filter -> XFOIL -> two GPs -> CEI -> activation and endurance diagnostics. |
| `fig_constraint_activation` | plot | At -0.03, DOE is 40/40 feasible but baseline BO is only 8/50; at -0.025, 35/40 versus 1/50. |
| `fig_constraint_convergence` | plot | Best-so-far L/D over five evaluations: BO gains shrink and appear later as the limit tightens; random is flat. |
| `fig_constraint_tradeoff` | plot | Monotone cost of tightening: 65.99, 64.60, 63.04 for BO versus 62.25 incumbent. |
| `fig_endurance_sensitivity` | plot | Fixed-lift endurance gain is 0.5%-1.9% across f_p = 0.4-0.6, far below 10%-20%. |
| `fig_final_comparison_overlay` | plot | Best BO geometry has slightly more camber and lower drag above Cl = 0.50 than seed/DOE. |
| `fig_fixed_cl_polar` | plot | At fixed Cl = 0.6194, gains fall to 3.28%, 2.01%, 1.29% versus fixed-angle gains. |
| `fig_ld_vs_cm` | plot | Baseline BO drifts to Cm = -0.0343; random stays near the incumbent; constrained BO tracks the boundary. |
| `fig_tier1_convergence` | plot | At the non-binding limit, BO captures most of its gain in the first two evaluations. |
| `fig_tier1_final_ld` | plot | Per-seed BO 65.99 +/- 0.54 versus random 62.25 +/- 0.00; 10/10 wins. |
| `fig_tier1_gp_validation` | plot | GP parity: R^2 = 0.9760 for -L/D and 0.9975 for Cm; interpolation is accurate within the DOE. |

**Surprising patterns in the data:**
- The DOE is completely feasible at -0.03, yet the unconstrained-like BO policy is only 16% feasible there. The constraint is invisible in the initial design and strongly active in the proposal stream.
- At the stress limit, the fixed-lift gain (1.2895%) is essentially equal to the fixed-angle gain (1.2737%), so fixed-lift re-evaluation is not uniformly more conservative; the conservatism is largest at the looser limits.
- Random search never beats the incumbent in any seed, so the BO advantage is measured against a lower bound rather than a competitive optimizer.
- The stress design trims at 4.0076 deg, almost exactly the design angle, while the looser designs trim below 4 deg.

**Section writing implications:**
- `fig_constraint_activation` and `fig_ld_vs_cm` belong in Section 5.2 (activation), where the 40/40 versus 8/50 contrast is the central evidence.
- `fig_constraint_convergence` and `fig_constraint_tradeoff` belong in Section 5.3 (cost of tightening).
- `fig_fixed_cl_polar` belongs in Section 5.4 (fixed-lift re-evaluation); `fig_endurance_sensitivity` belongs in Section 5.5.
- `fig_tier1_gp_validation`, `fig_tier1_convergence`, `fig_tier1_final_ld`, and `fig_final_comparison_overlay` can go to Appendix A to keep the main text within the page budget.
- `fig_framework_overview` can open Section 3 if space permits; otherwise move it to Appendix A.
- All figures are high-resolution PNGs (>= 1500 px wide) and can be included at 0.75-0.9\linewidth without quality loss.
