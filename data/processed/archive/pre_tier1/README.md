# Archived artifacts: pre-Tier-1

These files are the single-seed (seed 1) artifacts produced before the Tier 1
statistical-validity work:

- `bo_history_seed1.csv` - the original five-iteration BO history.
- `doe_dataset.csv` - the 40-sample DOE used as the common starting set.
- `constraint_config.json` - the Cm constraint active for that run.
- `final_comparison_overlay.png` - the single-seed final comparison figure.

Tier 1 replaced the single-seed headline with a multi-seed study and an
equal-budget random-search baseline. The canonical files now live one directory
up:

- `data/processed/bo_history.csv` - history of the best BO seed.
- `data/processed/tier1/` - per-seed histories and the study summary.
- `models/bo_study.json` - study metadata and selection rule.

The archived files are kept for provenance and are not used by the pipeline.
