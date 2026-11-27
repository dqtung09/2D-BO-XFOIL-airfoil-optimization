# Constraint activation

Fractions are computed from valid XFOIL evaluations. The baseline BO row shows how often the original policy would satisfy each proposed limit.

| source          | constraint_label   |   cm_min |   n_samples |   n_feasible |   feasible_rate |
|:----------------|:-------------------|---------:|------------:|-------------:|----------------:|
| doe             | doe                |   -0.1   |          40 |           40 |           1     |
| baseline_bo     | cm_-0.10           |   -0.1   |          50 |           50 |           1     |
| baseline_random | cm_-0.10           |   -0.1   |          50 |           50 |           1     |
| doe             | doe                |   -0.03  |          40 |           40 |           1     |
| baseline_bo     | cm_-0.10           |   -0.03  |          50 |            8 |           0.16  |
| baseline_random | cm_-0.10           |   -0.03  |          50 |           49 |           0.98  |
| doe             | doe                |   -0.025 |          40 |           35 |           0.875 |
| baseline_bo     | cm_-0.10           |   -0.025 |          50 |            1 |           0.02  |
| baseline_random | cm_-0.10           |   -0.025 |          50 |           47 |           0.94  |
