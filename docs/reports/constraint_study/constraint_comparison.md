# Effect of tightening the Cm constraint

Paired by seed. Each tighter level is compared with the cm_-0.10 baseline; negative differences are the cost of the tighter limit.

| constraint_label   | baseline_label   |   cm_min |   baseline_cm_min |   n_pairs |   mean_difference |   std_difference |   ci95_low |   ci95_high |   win_rate |   wilcoxon_p |   ttest_p |   mannwhitney_p |
|:-------------------|:-----------------|---------:|------------------:|----------:|------------------:|-----------------:|-----------:|------------:|-----------:|-------------:|----------:|----------------:|
| cm_-0.025          | cm_-0.10         |   -0.025 |              -0.1 |        10 |           -2.9426 |           0.5667 |    -3.2702 |     -2.6078 |          0 |     0.001953 | 5.132e-08 |       0.0001746 |
| cm_-0.03           | cm_-0.10         |   -0.03  |              -0.1 |        10 |           -1.3888 |           0.6927 |    -1.8159 |     -1.007  |          0 |     0.001953 | 0.0001344 |       0.0001538 |
