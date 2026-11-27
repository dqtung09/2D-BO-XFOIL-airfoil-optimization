# Fixed-lift efficiency of the constraint-study designs

The fixed-lift target is the DOE incumbent's lift coefficient at the design point. `mean_dLD_design_pct` is the airfoil L/D gain at fixed angle of attack; `mean_dLD_fixed_cl_pct` is the gain at the fixed lift coefficient. `fixed_cl_cm_feasible_rate` is the fraction of seeds whose pitching moment still satisfies the study's Cm limit at the fixed-lift point. Endurance gains assume a fixed aircraft weight, cruise speed, battery energy, and propulsive efficiency, and that only the profile-drag share of total drag benefits from the airfoil. Because those quantities are fixed, the percentage gain is independent of absolute aircraft size, speed, or battery capacity; only the profile-drag share matters. A constant-power mission scales approximately as (1 + gain)^(3/2), so the constant-speed values are conservative.

| constraint_label   |   cm_min |   n_seeds |   mean_dLD_design_pct |   std_dLD_design_pct |   mean_dLD_fixed_cl_pct |   std_dLD_fixed_cl_pct |   mean_dCd_fixed_cl_pct |   fixed_cl_cm_feasible_rate |
|:-------------------|---------:|----------:|----------------------:|---------------------:|------------------------:|-----------------------:|------------------------:|----------------------------:|
| cm_-0.025          |   -0.025 |        10 |                1.2737 |               0.517  |                  1.2895 |                 0.5231 |                 -1.2707 |                         0.9 |
| cm_-0.03           |   -0.03  |        10 |                3.7697 |               0.3854 |                  2.014  |                 0.2988 |                 -1.9735 |                         0.1 |
| cm_-0.10           |   -0.1   |        10 |                6.0007 |               0.8693 |                  3.2845 |                 1.0734 |                 -3.1707 |                         1   |

## Battery-endurance sensitivity

| constraint_label   |   cm_min |   profile_drag_fraction |   airfoil_ld_gain_fixed_alpha_pct |   airfoil_ld_gain_fixed_cl_pct |   endurance_gain_fixed_alpha_pct |   endurance_gain_fixed_cl_pct |   battery_energy_saving_fixed_cl_pct |
|:-------------------|---------:|------------------------:|----------------------------------:|-------------------------------:|---------------------------------:|------------------------------:|-------------------------------------:|
| cm_-0.025          |   -0.025 |                     0.4 |                             1.274 |                          1.289 |                            0.506 |                         0.512 |                                0.509 |
| cm_-0.025          |   -0.025 |                     0.5 |                             1.274 |                          1.289 |                            0.633 |                         0.641 |                                0.637 |
| cm_-0.025          |   -0.025 |                     0.6 |                             1.274 |                          1.289 |                            0.76  |                         0.77  |                                0.764 |
| cm_-0.03           |   -0.03  |                     0.4 |                             3.77  |                          2.014 |                            1.475 |                         0.796 |                                0.79  |
| cm_-0.03           |   -0.03  |                     0.5 |                             3.77  |                          2.014 |                            1.85  |                         0.997 |                                0.987 |
| cm_-0.03           |   -0.03  |                     0.6 |                             3.77  |                          2.014 |                            2.228 |                         1.199 |                                1.185 |
| cm_-0.10           |   -0.1   |                     0.4 |                             6.001 |                          3.285 |                            2.317 |                         1.288 |                                1.272 |
| cm_-0.10           |   -0.1   |                     0.5 |                             6.001 |                          3.285 |                            2.913 |                         1.616 |                                1.59  |
| cm_-0.10           |   -0.1   |                     0.6 |                             6.001 |                          3.285 |                            3.516 |                         1.945 |                                1.908 |

Representative class mapping: high-aspect-ratio loitering wing (`f_p = 0.40`), small fixed-wing logistics UAV (`f_p = 0.50`), and compact/hybrid VTOL cruise (`f_p = 0.60`). The percentage gain is independent of absolute MTOW, cruise speed, battery capacity, and propulsive efficiency because those quantities are held fixed.
