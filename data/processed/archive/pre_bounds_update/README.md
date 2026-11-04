# Archived datasets: pre-bounds update

These files are the DOE and BO artifacts produced before `CAMBER_BOUNDS` in
`src/constraints1.py` were widened from

    (0.00, 0.02), (0.00, 0.04), (0.00, 0.02)

to

    (0.00, 0.04), (0.00, 0.06), (0.00, 0.04)

The stored `z` vectors are unit-cube coordinates, so they are only meaningful relative to the bounds that were active when they were generated. Rebuilding the same `z` with the current bounds produces a different airfoil, which is why the archived objectives are not reproducible against the current design space.

They are kept only for provenance and comparison. Do not use them for
optimisation or reporting.

Regenerated artifacts live one directory up:

- `data/processed/doe_dataset.csv`
- `data/processed/bo_history.csv`
- `models/constraint_config.json`
