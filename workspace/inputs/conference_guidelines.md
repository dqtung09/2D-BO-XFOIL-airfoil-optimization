# Conference and Submission Guidelines

## Target outlet and scope

The primary target is an arXiv preprint in `physics.flu-dyn`, with optional cross-listing in `cs.LG` or `math.OC`. The same manuscript is intended for a subsequent engineering conference (AIAA SciTech or ASME IDETC) and, after additional validation, a journal extension (*AIAA Journal*, *Journal of Aircraft*, *Aerospace Science and Technology*, or *Structural and Multidisciplinary Optimization*).

The present manuscript is a computational study. It does not claim wind-tunnel, flight-test, or RANS validation. Those are reserved for the journal extension.

## Page limit

- **Main text:** 8 pages, excluding references.
- **References:** no hard limit; approximately 1.5 to 2 pages are expected.
- **Supplementary material:** not part of the review page count. The reproducibility package (code, DOE, per-seed histories, study manifest, tests) may be referenced as external supplementary material.

## Mandatory sections

The manuscript must contain, in this order:

1. Abstract
2. Introduction
3. Related Work
4. Problem Formulation and Methodology
5. Experimental Setup
6. Results and Discussion
7. Limitations and Threats to Validity
8. Conclusion
9. References

An optional appendix may contain implementation details, additional per-seed tables, or reproducibility notes, but it must not be used to move a primary claim out of the main text.

## Formatting requirements

- **Layout:** single-column, 11 pt, A4 or US Letter, 1-inch (2.54 cm) margins.
- **Font:** Latin Modern or an equivalent serif typeface. Mathematics in the same family.
- **Line spacing:** single, with a light stretch of approximately 1.02 for readability.
- **Section headings:** numbered, bold, title case.
- **Equations:** numbered when referenced in the text; explanatory symbols defined at first use.
- **Tables:** `booktabs` style, no vertical rules, captions above the table, units in column headers.
- **Figures:** vector PDF or high-resolution PNG (at least 300 dpi at final size), captions below the figure, every figure referenced in the prose.
- **References:** author-year style (`plainnat` or equivalent). Every citation must correspond to a verified bibliography entry.
- **Cross-references:** use `Figure~\ref{...}`, `Table~\ref{...}`, and `Section~\ref{...}`; do not hard-code numbers.
- **Terminology:** use "pitching-moment limit" and "constraint activation" consistently. Do not alternate between "constraint" and "restriction" for the same object.
- **Claim discipline:** distinguish fixed-angle from fixed-lift gains, and section-level from aircraft-level gains, in every results paragraph that reports a percentage.

## Abstract requirements

- Maximum 250 words.
- State the problem, the methodological device (proposal-distribution constraint activation), the three constraint levels, the ten-seed equal-budget comparison, the headline result, and the claim boundary.
- Report the primary ten-seed mean \(65.9868 \pm 0.5412\) for the non-binding case and \(64.5980 \pm 0.2399\) for the primary binding case, not the best seed.
- State that airfoil shape alone supports endurance gains of order 1%, not 10% to 20%.
- Do not include citations, figure references, or forward references in the abstract.

## Results reporting rules

- The headline Tier 1 result is the ten-seed mean, not the best seed.
- Report uncertainty as the sample standard deviation across seeds, and report paired comparisons with a confidence interval and a test statistic.
- With ten seeds, the smallest attainable two-sided Wilcoxon p-value is 0.001953. Do not describe a result as "highly significant" below that floor.
- The random-search baseline never improved on the incumbent. Describe it as a lower bound, not as a competitive optimizer.
- Do not report a 10% to 20% endurance gain from airfoil shape alone. The fixed-lift, profile-drag-share translation supports only order-1% gains.
- Do not report multi-point \(2^\circ\) to \(5^\circ\) results. That envelope is a stated motivation and a follow-on hypothesis, not an executed experiment.
- The optimizer's best designs sit on several CST box bounds. State that the reported optima are conditional on the CST family and its bounds.

## Figures and tables

- The manuscript should include, at minimum: a constraint-activation figure, a constraint-convergence figure, an \(L/D\)-versus-\(C_m\) trade-off figure, a fixed-lift polar or gain figure, and an endurance-sensitivity figure.
- Each figure caption must state what is shown and the takeaway, in one to three sentences.
- Tables of per-seed results may be placed in an appendix; aggregate tables belong in the main text.
- Do not duplicate the same numbers in a figure and a table unless the duplication is necessary for the argument.

## References and cutoff

- **Literature cutoff:** 2026-11-30.
- Prefer peer-reviewed articles, preprint classics, and authoritative method papers. Avoid non-archival blog posts and vendor documentation as primary citations.
- Every citation must be verified against at least one bibliographic index before it enters the bibliography.
- Cite the methodological foundations (CST, Gaussian-process surrogate modeling, expected improvement, constrained Bayesian optimization) and the low-Reynolds-number airfoil literature. Do not cite the present repository or its internal reports.

## Submission deadline

- **Internal arXiv target:** 2026-12-15.
- **Literature cutoff date:** 2026-11-30.
- Conference and journal deadlines follow the selected venue's announced schedule; this document does not assert a specific external deadline.

## Anonymity and anti-leakage

- The arXiv version may be non-anonymous, but the conference submission must be anonymized.
- Remove author names, affiliations, e-mail addresses, acknowledgments, and repository URLs from the anonymized PDF.
- Do not cite the authors' own prior work in a way that reveals identity during review.

## Reproducibility statement

The manuscript should state that the code, 40-point DOE, ten-seed histories, study manifest, and 83-test suite are available as supplementary material, and that the constraint ladder can be regenerated from the archived inputs. It should also state that XFOIL is required to regenerate the aerodynamic data, while the test suite runs without XFOIL.
