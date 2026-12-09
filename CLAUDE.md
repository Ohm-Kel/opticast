# OptiCast — working rules for Claude Code

## Project
Probabilistic demand forecasting and inventory optimisation on M5 (store CA_1, FOODS, 1,437 items).
The specification is docs/SPEC.md (v2.1). Read the sections named in each task before writing code.

## Stack
Python 3.12, uv, DuckDB, pandas, statsforecast, LightGBM, MLflow (SQLite backend), FastAPI,
Pydantic, Streamlit, Plotly, Docker. PyTorch only for the DeepAR extension. Ask before adding anything else.

## Engineering rules
- One branch per task (feat/, fix/, docs/, chore/); never commit to main; Conventional Commits.
- src layout: src/opticast/...; tests mirror it under tests/.
- Type hints and docstrings on public functions; logging, never print; explicit errors.
- Paths and parameters from configs/*.yaml and env vars; no hard-coded paths; no secrets in git.
- Seeds via opticast.utils.seeds.seed_everything; LightGBM deterministic=True, force_col_wise=True,
  fixed num_threads. Same machine + uv.lock => identical metrics; across machines => rel. diff < 1e-6.
- Wrap every fit and predict in opticast.utils.profiling.profile() and log its output to MLflow.
- Cache features, models and forecasts as files keyed by hash(data, config, code version); skip a stage
  whose output hash already exists.
- Before saying a task is done: make lint typecheck test must pass.

## Scientific rules (never break these)
- Fold dates live in configs/backtest.yaml and never change.
- F4 is read only by scripts/evaluate_test.py, which requires HEAD == tag prereg-v1, a clean tree and
  matching config hashes. Everything else calls load_sales(allow_test=False), which raises on F4 dates.
- EDA code may read only up to d_1829.
- Daily model, cutoff c: target day d <= c; features use sales <= d-28.
- P-day model, cutoff c: origin s needs s + P <= c; features use sales <= s.
- Every feature AND every target builder gets a leakage test.
- Score a P-day target only when all P days are observed.
- Never sum quantiles over days or items.
- Clip every forecast and every order-up-to level at zero.
- Policy A: daily sigma * sqrt(P). Policy D: sigma_P from P-day cumulative errors, no sqrt(P).
- Croston-SBA uses fixed alpha = 0.1; it is never tuned.
- Calibration uses only periods before the fold being calibrated. PIT for counts is randomised.
- Anomalous zero-run (suspected stockout) sensitivity masks flagged item-weeks; it never deletes
  rows. Rule parameters come only from days before each run (ADR 0008).
- Policy parameters are tuned on F1-F3 and written to configs/frozen/; never tuned on F4.
- Holm is applied to bootstrap p-values across H1-H4; CIs are unadjusted and labelled approximate.
- Never report validation and test numbers in the same table or pool them.
- The API's validated recommendation exists only for evaluated regimes; custom costs get analytic only.
- Never write a number into a report by hand; reports are generated from result files.
- No acceptance test may require one model to beat another.

## Data rules
- Raw data, processed data and item-level real outputs are never committed or baked into images
  unless docs/adr/0006-data-licence.md says redistribution is allowed.
- CI and the quick-start demo use opticast.data.synthetic.

## Commands
make setup | data | eda | baselines | lgbm | quantiles | simulate | validate-report |
prereg | evaluate-test | artifacts | api | dashboard | demo | reproduce | test | lint | typecheck
