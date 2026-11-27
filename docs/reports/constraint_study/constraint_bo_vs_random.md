# BO versus random search at each constraint level

Paired by seed. Positive differences favour BO.

| constraint_label   |   cm_min | treatment   | control   |   n_pairs |   mean_difference |   std_difference |   ci95_low |   ci95_high |   win_rate |   wilcoxon_p |   ttest_p |   mannwhitney_p |
|:-------------------|---------:|:------------|:----------|----------:|------------------:|-----------------:|-----------:|------------:|-----------:|-------------:|----------:|----------------:|
| cm_-0.025          |   -0.025 | bo          | random    |        10 |            0.7929 |           0.3218 |     0.617  |      0.9939 |          1 |     0.001953 | 2.734e-05 |       6.294e-05 |
| cm_-0.03           |   -0.03  | bo          | random    |        10 |            2.3467 |           0.2399 |     2.1942 |      2.4984 |          1 |     0.001953 | 1.889e-10 |       5.348e-05 |
| cm_-0.10           |   -0.1   | bo          | random    |        10 |            3.7355 |           0.5412 |     3.4409 |      4.066  |          1 |     0.001953 | 4.192e-09 |       6.113e-05 |
