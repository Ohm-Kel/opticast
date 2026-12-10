# OptiCast — Probabilistic Demand Forecasting and Inventory Optimisation

Dec 9, 2026 · @Semanu

Specification v2.1, approved 9 December 2026. OptiCast replicates and extends published M5 inventory studies with a reproducible, decision-aware pipeline. The core recruiter-ready release lands Sunday 20 December 2026 and the polished release Wednesday 23 December.

## Amendments v2.1 (9 December 2026)

Eight targeted corrections were approved before Day 1. The sections below have been updated to match.

1. Cumulative targets: a training row at origin s counts only if s + P ≤ training cutoff. Target-leakage tests sit beside feature-leakage tests, and P-day targets that run past the end of the data are not scored.
2. Policy D: σ\_P is the standard deviation of P-day cumulative errors, so it gets no √P factor. Policy A keeps a daily σ × √P and states the independence assumption behind it.
3. Pre-registration: the whole evaluation, statistics and reporting pipeline is built and tested before `prereg-v1`, including a dry run with F3 standing in for the test. The tag records commit and config hashes, which `evaluate_test.py` checks. Reruns are deterministic and cannot change any frozen choice.
4. Inference: bootstrap CIs are approximate because the test has only four weeks. Holm is applied to bootstrap p-values across H1–H4; the CIs are unadjusted and are not used for the multiplicity decision.
5. Compute: LightGBM is benchmarked on Day 4 and P = 10 is trained first; P = 8 and 14 follow only if the timing allows. Features, models and forecasts are cached by content hash.
6. Recommendations: the API and dashboard always show an analytic recommendation, and show a validation-tuned one only for cost regimes that were actually evaluated.
7. Smaller fixes: SBA's fixed α = 0.1; quantiles are not additive across days or items; randomised PIT for count data; reproducibility defined per environment; every forecast clipped at zero; the stockout sensitivity masks days instead of deleting them.
8. Extension order: DeepAR (PyTorch) first, then the Azure scale-up, monitoring and Prefect.

## Research positioning

Using probabilistic forecasts of M5 data to set inventory levels is established work, and OptiCast says so. Its contribution is a careful, reproducible replication with four additions: demand-class analysis, measured computational cost, decision-aware evaluation with validation-tuned policies, and a production-grade delivery.

| Paper | What it found | What OptiCast takes from it |
| --- | --- | --- |
| [Spiliotis, Makridakis, Kaltsounis and Assimakopoulos (2021), *International Journal of Production Economics* 240, 108237](https://pure.unic.ac.cy/en/publications/product-sales-probabilistic-forecasting-an-empirical-evaluation-u/) | On M5, the best uncertainty method depends on the quantile and the series; simpler, faster empirical methods gave better inventory performance than heavier ones | A strong empirical quantile baseline is essential, and may win. Results are split by demand class |
| [Theodorou, Spiliotis and Assimakopoulos (2023, online 2022), *EURO Journal on Transportation and Logistics*, 100103](https://doaj.org/article/6f0ce16b542749b6902757f8b1600f73) | Tree models that approximate item-level inventory performance from demand patterns and policy parameters cut total cost and raise service level, faster than full simulation | Policy parameters are optimised by simulation on validation data; a learned cost surrogate is a named extension, not core |
| [Theodorou, Spiliotis and Assimakopoulos (2025), *European Journal of Operational Research* 322(2), 414–426](https://ideas.repec.org/a/eee/ejores/v322y2025i2p414-426.html) | Accuracy matters more for inventory when holding cost is close to or above lost-sales cost; when lost sales cost more, the most accurate method is not always best, especially for short review periods, short lead times and intermittent items | The cost grid must include regimes where holding cost is comparable to lost-sales cost; OptiCast tests whether accuracy rankings and cost rankings agree |

**What OptiCast does not claim**: novelty of probabilistic forecasting for M5 inventory control, a new forecasting method, or results that generalise beyond one Walmart store and simulated costs.

**Where it differs**

- Reproducibility: one command rebuilds every number from raw data; configs, seeds, data hashes and code versions are recorded with each result.
- Demand-class analysis: every result split by smooth, erratic, intermittent and lumpy items.
- Computational efficiency: training time, peak memory and inference latency are measured for every model and reported beside accuracy and cost.
- Decision-aware evaluation: models are compared on the inventory cost they cause, with both an analytic service level and one tuned on validation.
- Production engineering: versioned forecast artifacts, an API, a dashboard, CI/CD and a cloud deployment.

**Research question.** Can probabilistic demand forecasting reduce inventory costs compared with traditional replenishment strategies, and under which demand patterns and cost conditions?

**Hypotheses (pre-registered by a git tag before the test fold is opened)**

- H1: The LightGBM probabilistic policy has lower total cost on the test fold than the moving-average normal safety-stock policy, both tuned on validation.
- H2: The LightGBM probabilistic policy has lower total cost than the empirical quantile policy. Given the 2021 paper, this is an open question, not an expectation.
- H3: The cost reduction in H1 is larger for intermittent and lumpy items than for smooth and erratic items.
- H4: Agreement between forecast-accuracy rankings and cost rankings of the models rises as holding cost approaches lost-sales cost, as the 2025 paper reports.

## Review decisions

All but two of the review's recommendations are accepted as given. Six are refined further, and two are adopted in a different form for reasons stated below. The quantile oversight and the F4 contamination point were both real errors in the first plan.

| Recommendation | Decision | Reasoning |
| --- | --- | --- |
| Rename to OptiCast everywhere | Accepted | Repository `opticast`, package `opticast`, image `ghcr.io/ohm-kel/opticast`, resource group `rg-opticast` |
| Position against the literature, no novelty claim | Accepted | See Research positioning. The 2025 paper also changes the cost grid (see below) |
| Quantiles for 50/80/90% intervals | Accepted | Daily set now 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95. The first plan could not form lower bounds |
| Separate daily and cumulative quantiles, define interpolation | Accepted | Two products with separate grids and a written interpolation rule (Forecasting methodology) |
| Configurable protection period | Accepted, with a limit | Any review period and lead time are valid in config, but the direct cumulative model is trained per protection period. The dashboard therefore offers only the precomputed lead times 1, 3 and 7 days; margin and holding cost stay free because they only move the target quantile |
| Croston-SBA or TSB as essential | Accepted: Croston-SBA | SBA has no tuning parameters, so it cannot be overfitted to validation. TSB needs two smoothing parameters and moves to extensions |
| Strong empirical uncertainty baseline | Accepted, and made a headline comparison | The 2021 paper found simple empirical methods hard to beat for inventory, so H2 tests LightGBM against it directly |
| Is SARIMA needed? | Removed from core | ARIMA assumes continuous, roughly Gaussian errors and fits most of these mostly-zero count series poorly. It costs a day and answers no hypothesis. It returns as an extension on the store-level total only |
| DeepAR as preferred deep extension | Accepted | Not on the core path. If built, the sample count (200 / 500 / 1,000 / 2,000) is benchmarked for quantile stability at 0.95–0.99 against run time |
| Benchmark time and memory, no assumed targets | Accepted | Wall time, peak memory and latency are measured outputs. A run timeout remains as an operational guard only |
| Critical ratio is an approximation | Accepted | The newsvendor ratio is reported as the analytic starting point; the tuned level is what is evaluated |
| Tune policy parameters on validation only | Accepted, with a constraint | One service parameter per policy per demand class, not per item. The validation period has 12 review cycles; per-item tuning would overfit |
| Identical start and warm-up | Accepted, in a specific form | Every policy runs the same model-free rule during a 14-day warm-up, so all reach the window start in the same state. Letting each policy warm up with its own rule would break "identical" |
| Ending inventory and outstanding orders | Accepted | Terminal on-hand and in-transit stock charged one review period of holding cost, applied to every policy; zero and full write-off as sensitivity |
| Exact event sequence | Accepted | Specified in Inventory simulation |
| Sales vs demand vs fulfilled sales | Accepted | Three named quantities and a censoring flag (Scope) |
| F4 isolation, no pooling | Accepted | Data-access matrix; validation and test reported in separate tables; pre-registration tag before F4 |
| Temporal calibration windows; conformal limits | Accepted | Rolling split-conformal from earlier folds only; coverage claims are empirical, with no finite-sample guarantee |
| Tests per hypothesis with dependence | Accepted | Two-way bootstrap over items and weeks as primary inference; item-level Wilcoxon as descriptive only |
| No "must outperform" criteria | Accepted | Acceptance criteria check that results exist and are correct, never which model wins |
| SQLite-backed MLflow | Accepted, scoped to development | The deployed API does not call MLflow. It reads a versioned artifact bundle baked into the image, so the demo survives the end of the Azure credit and has one less service to run |
| Promotion on business objective | Accepted, with guardrails | Validation cost is primary; probabilistic loss and coverage are hard limits (Architecture) |
| Versioned forecast artifacts | Accepted | Manifest with origin, validity window, model version, data hash |
| Quick start vs full reproduction | Accepted | `make demo` with no Kaggle account vs `make reproduce` |
| CI/CD with OIDC | Accepted | Federated credential scoped to the repository and the `production` environment, role limited to `rg-opticast` |
| Cost controls, teardown, redistribution check | Accepted | Licence is a decision gate on Day 2, because the dashboard shows raw history |
| Dashboard in the first release | Accepted | Streamlit + Plotly, calling the API |
| Core 20 Dec, polish 23 Dec | Accepted, with scope cuts | Achievable only without SARIMA, DeepAR, Prefect and monitoring on the core path; all four become extensions |
| Defer Prefect | Adopted in a different form | The pipeline is a plain Python CLI with explicit stages and cached outputs. Prefect can wrap it later in about half a day without code changes |

## Scope, data and demand definitions

The first release covers store CA\_1, FOODS category: 1,437 items, daily from 2011-01-29 to 2016-05-22 (d\_1 to d\_1941). DuckDB SQL turns the three Kaggle files (`sales_train_evaluation.csv`, `calendar.csv`, `sell_prices.csv`) into one long Parquet table; rows before each item's first non-zero sale are dropped.

**Three quantities, never mixed**

| Symbol | Name | Definition | Used for |
| --- | --- | --- | --- |
| yₜ | Observed sales | Units Walmart recorded as sold on day t | Training every model; the forecasting target |
| Dₜ | Simulated demand | Set equal to yₜ: a proxy, not true demand | Driving the inventory simulator |
| Fₜ | Simulated fulfilled sales | min(on hand, Dₜ) inside the simulator | Fill rate, lost sales, cost |

**Why the proxy is biased.** Walmart's own stockouts censor yₜ: a zero can mean "no stock", not "no demand". Using yₜ as demand underestimates true demand on those days, which flatters every policy equally in level but not necessarily in ranking. Models are trained on yₜ, not on simulated Fₜ, so the simulator never feeds back into training.

**Anomalous zero-sales runs (suspected stockouts; heuristic, ADR 0008).** A zero run is flagged when it is improbable given the item's share of sale days over the 28 days before the run starts (Beta(1, 1)-smoothed), at probability 0.01 under independent days. Global zero-rate and local Poisson-rate rules are compared descriptively on pre-F1 data. Parameters use only days before each run; retrospective (whole-run) and prospective (from the k*-th zero day) flags are reported separately. No rule is validated, since M5 has no inventory data. The sensitivity run keeps every day in the series, masks flagged item-weeks out of metric and cost aggregation, and gives flagged days zero training weight. The share flagged is reported.

**Other assumptions**

- Sell prices are treated as known in advance (planned prices) and used as future covariates.
- Lead time is deterministic; orders arrive whole; no ordering cost, no capacity limit, no shelf-life model beyond the holding-cost rate.
- Costs are simulated. Default: unit cost 70% of price, lost-sale cost equal to the 30% margin, holding cost 1% of unit cost per day.

**Licence gate (Day 2).** The Kaggle rules page could not be read automatically, and a third-party Zenodo mirror lists CC BY 4.0 but is not the authoritative source. Until the M5 competition's own data terms are confirmed on Kaggle:

- No raw data, item-level history or item-level forecasts go into the repository, the Docker image or the public deployment.
- The public demo runs on synthetic data generated with the M5 schema; the README says so on the dashboard and in the docs.
- Aggregate results (tables and figures of metrics) are published, with attribution to the M5 competition.

If the terms allow redistribution of derived item-level outputs, the demo switches to real artifacts with attribution.

## Forecasting methodology

The core release has three baselines and one machine-learning family, producing two separate quantile products: daily quantiles for interval evaluation, and cumulative protection-period quantiles for ordering.

**Models**

| Model | Tier | Daily output | Protection-period output |
| --- | --- | --- | --- |
| Seasonal Naive (same weekday last week) | Core | Point + empirical residual quantiles | Not used for ordering |
| Croston-SBA (statsforecast; fixed α = 0.1 and bias factor 1 − α/2, not tuned) | Core | Point + empirical residual quantiles | SBA rate × P + empirical quantiles of past P-day residuals |
| Empirical quantile baseline | Core | Quantiles of the item's last 365 daily sales | Inverse empirical CDF of the item's overlapping P-day sums over the last 365 days |
| LightGBM point (Tweedie) | Core | Point forecast, global model, direct with lags of 28+ days | Sum of daily points, used only by the safety-stock policy |
| LightGBM quantile | Core | One model per daily quantile level | Separate direct model per quantile on the P-day cumulative target |
| DeepAR-style LSTM | Extension | Sample paths | Inverse empirical CDF of summed sample paths |
| SARIMA | Extension | Store-level total only | Not used |
| TSB, TFT | Extension | — | — |

**Quantile specification**

| Product | Levels | Horizon | Purpose |
| --- | --- | --- | --- |
| Daily | 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95 | Days 1–28 | 50% interval = \[0.25, 0.75\]; 80% = \[0.10, 0.90\]; 90% = \[0.05, 0.95\]; fan charts; scaled pinball loss |
| Protection period | 0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.925, 0.95, 0.975, 0.99 | Sum of days t+1 to t+P from each review day t | Order-up-to levels only |

The protection period is P = R + L, set in `configs/inventory.yaml`. Defaults: R = 7 and L = 3, so P = 10. The direct cumulative model is trained for each P in `protection_periods: [8, 10, 14]` (lead times 1, 3 and 7). Daily quantiles are never summed into a cumulative quantile, because the quantile of a sum is not the sum of quantiles; summing upper quantiles overstates stock.

**Leakage rules for both quantile products**

- Daily model with fold cutoff c: a training row for target day d needs d ≤ c, and its features use sales up to d − 28.
- P-day model: a training row at origin s needs s + P ≤ c, because its target is the sum over days s + 1 to s + P. Its features use sales up to s.
- Tests: each product has a target-leakage test and a feature-leakage test. Each builds a training set at a cutoff and asserts that no target day and no feature input falls after it.
- Evaluation: a P-day target is scored only when all P days are observed. Origins after the last data day minus P are left out of pinball scoring; the simulator still orders on them.
- Quantiles are not additive. Daily quantiles are never summed over days, and item quantiles are never summed over items. Multi-day or store-level quantities come from their own model or from samples.

**From a target quantile τ\* to an order-up-to level S**

1. Grid-based models (LightGBM, SBA, safety stock): sort the predicted grid values to remove quantile crossing, then interpolate linearly in τ between the two grid levels that bracket τ\*.
2. If τ\* is below 0.50 or above 0.99, clamp to the nearest grid level, log a warning, and set `clamped: true` in the API response. The grid is never extrapolated.
3. Sample-based models (empirical baseline, DeepAR): S is the smallest integer s whose empirical CDF reaches τ\*, with no interpolation.
4. Round S up to a whole unit in every case: for discrete demand, the newsvendor-style level is the smallest integer whose CDF reaches τ\*.

```latex
S = \left\lceil \hat{Q}_{\tau_j} + \frac{\tau^* - \tau_j}{\tau_{j+1} - \tau_j}\left(\hat{Q}_{\tau_{j+1}} - \hat{Q}_{\tau_j}\right) \right\rceil, \qquad \tau_j \le \tau^* \le \tau_{j+1}
```

**Calibration**

- Raw quantiles are evaluated first. A rolling split-conformal adjustment is switched on, and frozen before the test fold, when validation coverage of the 80% or 90% level misses by more than 3 points **and** the rolling conformal forecasts reduce the F1–F3 mean absolute coverage error (amended on Day 5, before pre-registration: on daily counts the excess coverage of inclusive [0, q] intervals comes from the zero mass and cannot be removed by shifting quantiles, so the first part alone switched on an adjustment that made coverage worse). Decisions are written to `configs/frozen/conformal.yaml`.
- Calibration scores for a fold come only from earlier periods: F1 uses the last 28 days of its own training window, refitting on the data before them; F2 uses F1; F3 uses F1–F2; F4 uses F1–F3.
- Conformal guarantees need exchangeable data, which daily sales are not. OptiCast reports empirical coverage only and claims no finite-sample guarantee. Adaptive conformal inference is listed as an extension.

**Count-data diagnostics and non-negativity**

- PIT histograms use the randomised PIT for discrete forecasts. The plain PIT of a count forecast is not uniform even when the forecast is perfectly calibrated.
- Intervals use inclusive bounds. Many items have both bounds at 0, which counts every zero day as covered. The report gives the share of these degenerate intervals and the coverage of the rest.
- Every forecast value is clipped at zero after interpolation and conformal adjustment, and S is never below zero.

**Compute benchmarking and caching.** Every fit and predict call runs inside a profiler that records wall time, CPU time, the process peak resident memory (getrusage) and optionally the peak Python/NumPy allocation (tracemalloc), plus machine details, logged to MLflow. Standard library only, so no extra dependency. LightGBM is benchmarked on one fold on Day 4, before the full grid. P = 10 is trained for every fold first; P = 8 and 14 follow only if the benchmark leaves room. Features, fitted models and forecasts are cached as files keyed by a hash of data, configuration and code version, so an unchanged stage is never recomputed. No model has to finish under a set time; a timeout only stops runaway jobs.

**Numerical reproducibility.** Seeds are fixed; LightGBM runs with `deterministic=True`, `force_col_wise=True` and a fixed thread count; dependencies are locked in `uv.lock`. On the same machine and lockfile, reruns must give identical metrics. Across machines, for example Apple silicon against the x86 clean-room VM, floating-point and threading differences are possible, so that check uses a relative difference below 1e-6 on every reported metric.

## Inventory simulation

Every policy is a periodic-review, order-up-to rule with lost sales; policies differ only in how they compute the order-up-to level S. Each 28-day window is simulated separately from an identical starting state, so test results never inherit validation trajectories.

**Daily event sequence for each item on day t**

1. Start of day: orders due today arrive and are added to on-hand stock.
2. Demand Dₜ = yₜ occurs. Fulfilled Fₜ = min(on hand, Dₜ); lost = Dₜ − Fₜ; on hand falls by Fₜ.
3. End of day: holding cost h × on hand; lost-sales cost p × lost.
4. If t is a review day: the policy sees observed sales up to and including day t, computes Sₜ, and orders qₜ = max(0, Sₜ − on hand − in transit), a whole number. The order arrives at the start of day t + L + 1.

With that timing, an order placed on review day t must cover demand on days t + 1 to t + R + L, which is the protection period P. Lead time L is a whole number of days in transit and is deterministic.

```latex
q_t = \max\left(0,\; \lceil S_t \rceil - I^{\text{on hand}}_t - I^{\text{in transit}}_t\right), \qquad \text{arrival} = t + L + 1
```

**Policies**

| ID | Policy | Order-up-to level S at service parameter τ |
| --- | --- | --- |
| A | Traditional | 28-day mean × P + z · σ · √P, with z = Φ⁻¹(τ) and σ the 28-day daily standard deviation; √P scales a daily σ and assumes independent days |
| B | Empirical quantile | τ-quantile of overlapping P-day sums over the last 365 days |
| C | Croston-SBA | SBA rate × P + τ-quantile of past P-day residuals |
| D | LightGBM point + safety stock | Sum of daily points over P + z · σ\_P, where σ\_P is the standard deviation of P-day cumulative errors from inner-window origins. No √P: that variance is already cumulative |
| E | LightGBM probabilistic | τ-quantile of the direct P-day cumulative model |
| F | DeepAR (extension) | τ-quantile of summed sample paths |

A versus E answers H1 and B versus E answers H2. D versus E separates a better mean from a better distribution.

**Service parameter τ: analytic and tuned**

- Analytic: τ = CR = p / (p + h·R). This is the single-period newsvendor ratio applied to one review period. It is an approximation for a multi-period lost-sales system, not a proven optimum.
- Tuned: for each policy, cost regime and demand class, choose τ from 0.50 to 0.99 in steps of 0.01 to minimise total cost summed over F1–F3. The choice is frozen before F4.
- Both are reported; hypotheses are tested on the tuned versions.

**Cost regimes.** Cost is parameterised by κ = p / (h·R), lost-sales cost per unit over holding cost per unit per review period.

| κ | CR | Meaning |
| --- | --- | --- |
| 1 | 0.50 | Holding equals lost sales, where the 2025 paper finds accuracy matters most |
| 2 | 0.67 | Holding-heavy, for example perishables |
| 4 | 0.80 | Intermediate |
| 6.1 | 0.86 | Default: 30% margin, holding 1% of unit cost per day, R = 7 |
| 20 | 0.95 | Lost-sales-heavy |

Lead time is also varied over 1, 3 and 7 days.

**Identical start and warm-up.** Each window is preceded by 14 warm-up days. On the first warm-up day every policy starts with on-hand stock of ⌈(28-day mean sales) × P⌉ and nothing in transit. During warm-up all policies follow policy A at τ = CR, which needs no model and uses only past sales. Every policy therefore enters day 1 of the window in exactly the same state. Costs are counted from day 1 to day 28 only. Costs on days 1 to L + 1 are identical across policies, because no policy's own order has arrived yet, and they cancel in comparisons.

**Ending inventory.** At the end of day 28, on-hand plus in-transit units are charged one review period of holding cost (h · R per unit), the same rule for every policy. Sensitivity runs use zero charge and a full write-off at unit cost.

**Outputs per policy, window, regime and demand class**: total cost split into holding, lost sales and terminal; fill rate ΣF / ΣD; cycle service level (review cycles with no lost sales); average on hand; stockout days; number of orders. A trade-off curve (average on hand against fill rate as τ sweeps 0.50–0.99) is drawn for each window, as a description rather than a test.

## Evaluation protocol

F4 is touched exactly once, after every design choice is frozen under a git tag. Validation (F1–F3) and test (F4) results are reported in separate tables and never pooled.

**Data-access matrix**

| Activity | Data allowed | Enforced by |
| --- | --- | --- |
| EDA that informs design | d\_1–d\_1829 (before F1) | `load_sales(until=...)` defaults to the F1 cutoff in EDA code |
| Feature engineering choices | Training windows + F1–F3 scores | Feature tests; F4 loader blocked |
| Model and hyperparameter choice | F1–F3 | `allow_test=False` default raises on F4 |
| Quantile calibration | Earlier periods only (see Forecasting methodology) | Calibration window computed from fold metadata |
| Policy tuning (τ) | F1–F3 simulations | Tuned τ written to `configs/frozen/policy_params.yaml` |
| Model promotion | F1–F3 | Promotion script never loads F4 |
| Final test | F4, once | `scripts/evaluate_test.py` refuses unless tag `prereg-v1` exists and the working tree is clean; outputs go to `reports/test/` |
| Final refit for serving | All data to d\_1941 | Used only for forward forecasts, never for reported metrics |

**Pre-registration mechanics**

1. Before tagging, the complete test path (`evaluate_test.py`, bootstrap, Holm, report generation) is built and tested on synthetic data, then dry-run on F1–F2 with F3 standing in as the test fold. The dry-run output is discarded from all decisions.
2. `docs/preregistration.md` records hypotheses, effect sizes, decision rules, the frozen parameters, the commit SHA and SHA-256 hashes of every file in `configs/` and `configs/frozen/`. The tag `prereg-v1` points at that commit.
3. `evaluate_test.py` refuses to run unless HEAD equals the tagged commit, the tree is clean and every config hash matches. It then writes results plus a hash of the results.
4. Reruns are allowed and must reproduce the same results hash on the same environment. Any code or config change after the tag needs a new tag (`prereg-v2`) and a logged deviation in the report; F4 results never feed back into a choice.

**Folds** (expanding training window; each model retrained at each cutoff; forecasts refreshed weekly inside a window from that fold's model)

| Fold | Train up to | Window | Dates | Role |
| --- | --- | --- | --- | --- |
| F1 | d\_1829 | d\_1830–d\_1857 | 2016-02-01 to 2016-02-28 | Validation |
| F2 | d\_1857 | d\_1858–d\_1885 | 2016-02-29 to 2016-03-27 | Validation |
| F3 | d\_1885 | d\_1886–d\_1913 | 2016-03-28 to 2016-04-24 | Validation |
| F4 | d\_1913 | d\_1914–d\_1941 | 2016-04-25 to 2016-05-22 | Test, once |

**Metrics** (all reported for validation and test separately, overall and by demand class)

| Family | Metrics |
| --- | --- |
| Accuracy | RMSSE per item, WRMSSE (item level, weighted by dollar sales over the last 28 training days), MAE, bias |
| Calibration | Scaled pinball loss over the daily levels; coverage and mean width of 50/80/90% intervals; PIT histogram; pinball loss of the P-day quantiles |
| Inventory | Total cost and components, fill rate, cycle service level, average on hand, stockout days |
| Compute | Training wall time and peak memory per model and fold; batch inference time for 1,437 items; API p50/p95 latency; artifact size |

**Statistical tests.** Items share the same days, store and events, so their outcomes are correlated. Treating 1,437 items as independent would make p-values too small. Primary inference therefore uses a two-way (pigeonhole) bootstrap that resamples items and calendar weeks independently, 2,000 replicates, percentile 95% intervals. Each hypothesis gets a two-sided bootstrap p-value (twice the smaller share of replicates on either side of zero), and Holm correction is applied across H1–H4. Decisions use the Holm-adjusted p-values. The 95% CIs are unadjusted and describe effect size; they are not used for the multiplicity decision.

| Hypothesis | Effect size | Primary inference | Supported when |
| --- | --- | --- | --- |
| H1: E beats A | Relative total cost reduction 1 − C\_E / C\_A on F4; median per-item reduction | Two-way bootstrap p-value and 95% CI | Holm-adjusted p < 0.05 and the effect is positive |
| H2: E beats B | 1 − C\_E / C\_B on F4 | As H1 | As H1; otherwise reported as "no detectable difference" |
| H3: larger gain for intermittent and lumpy items | H1 reduction for intermittent + lumpy minus smooth + erratic | Bootstrap of the difference | As H1 |
| H4: accuracy–cost agreement rises as κ falls | Mean per-item Kendall τ between pinball-loss ranks and cost ranks of policies B–E at κ = 1 minus at κ = 20 | Bootstrap of the difference | As H1 |

With only four weeks in F4, the week dimension of the bootstrap has four clusters, so every interval and p-value is approximate and likely too narrow rather than too wide. The report says so next to each result, and shows the validation-period consistency beside it.

**Secondary, labelled descriptive**

- Item-level Wilcoxon signed-rank with matched-pairs rank-biserial effect size. It assumes independent items, so it is shown but not used for decisions.
- Diebold–Mariano tests on the daily, item-averaged loss differential with Newey–West variance (lag 6) and the Harvey small-sample correction. Validation has 84 days; the 28-day test has low power, and the report states this.
- Consistency: the sign of each effect in F1, F2 and F3 separately, shown beside the F4 result.

## Architecture

A plain Python CLI runs every stage with cached outputs. The deployed API and dashboard read a versioned artifact bundle, never MLflow, so serving has no dependency on a tracking server or on Azure.

&#91;embedded content: OptiCast architecture · pipeline, test gate and serving\]

The test gate sits inside the pipeline: nothing downstream of the tag can change a model, a calibration or a policy parameter.

**Repository**

```text
opticast/
├── src/opticast/
│   ├── data/          # sql/*.sql, ingest.py, validate.py, synthetic.py, loader.py
│   ├── features/      # daily.py, cumulative.py
│   ├── models/        # seasonal_naive, croston_sba, empirical, lgbm_point, lgbm_quantile, lgbm_cumulative
│   ├── forecasting/   # quantiles.py (sort, interpolate, clamp, ceil, inverse CDF)
│   ├── calibration/   # conformal.py
│   ├── backtest/      # folds.py, metrics.py, runner.py
│   ├── inventory/     # costs.py, policies.py, simulator.py, tuning.py
│   ├── stats/         # bootstrap.py (two-way), tests.py (Holm, Wilcoxon, Diebold-Mariano)
│   ├── artifacts/     # writer.py, manifest.py
│   ├── api/           # main.py, schemas.py
│   ├── dashboard/     # app.py
│   ├── utils/         # profiling.py, seeds.py, logging.py
│   └── cli.py         # opticast <stage>
├── configs/           # data, backtest, models, inventory, costs; frozen/ after Day 7
├── tests/             # unit, integration, fixtures (synthetic)
├── scripts/           # download_m5.sh, make_eda.py, tune_policies.py, evaluate_test.py, deploy_azure.sh, teardown_azure.sh, clean_room.sh
├── reports/           # eda/, validation/, test/ (generated)
├── docs/              # SPEC.md, preregistration.md, data_card.md, model_card.md, reproduction.md, adr/, runbooks/
├── demo/              # demo artifact bundle for the quick start
├── data/, mlflow/     # git-ignored
├── docker/            # api.Dockerfile, dashboard.Dockerfile
├── .github/workflows/ # ci.yml, cd.yml
└── docker-compose.yml, Makefile, pyproject.toml, uv.lock, README.md, CLAUDE.md, CHANGELOG.md, LICENSE
```

**Versioned forecast artifacts.** Path: `artifacts/forecasts/model=<name>/version=<n>/origin=<YYYY-MM-DD>/`, holding `daily.parquet`, `protection.parquet` and `manifest.json`.

| Manifest field | Meaning |
| --- | --- |
| `model_name`, `model_version`, `mlflow_run_id` | Which registered model produced it |
| `git_sha`, `config_hash`, `data_hash` | Exact code, configuration and input data |
| `train_cutoff` | Last day of training data |
| `forecast_origin` | Last day of observed sales the forecast used |
| `valid_from`, `valid_to` | origin + 1 to the next scheduled origin (origin + 7); the API refuses requests outside it unless `as_of` is given |
| `protection_periods`, `daily_levels`, `protection_levels` | What the files contain |
| `calibration` | Conformal on or off, and its window |
| `data_licence_mode` | `synthetic` or `real` |
| `created_at` | UTC timestamp |

Rows in `daily.parquet`: item\_id, target\_date, horizon, level, value. Rows in `protection.parquet`: item\_id, P, period\_start, period\_end, level, value.

**MLflow.** Run locally with `mlflow server --backend-store-uri sqlite:///mlflow/mlflow.db --artifacts-destination ./mlflow/artifacts`. Registry aliases are `champion` and `challenger`.

**Promotion rule (validation only, default cost regime)**

1. Primary: the challenger's tuned policy has lower total validation cost than the champion's.
2. Guardrail: scaled pinball loss of the P-day quantiles no more than 2% worse than the champion's.
3. Guardrail: 80% and 90% daily interval coverage within 5 points of nominal.
4. Guardrail: batch inference for 1,437 items fits the measured latency budget recorded in config.
5. Ties go to the simpler model. The script writes its decision and the numbers behind it to `reports/promotion/`.

**API routes**

| Route | Returns |
| --- | --- |
| `GET /health` | Status and artifact version |
| `GET /model` | Champion name, version, validation metrics, manifest |
| `GET /forecast/{item_id}` | Daily quantiles for 28 days and P-day quantiles |
| `POST /recommend` | Inputs: on hand, in transit, margin, holding rate, lead time (1, 3 or 7). Returns two blocks. `analytic`: κ, CR, τ = CR, S, order quantity, `clamped`, always present and labelled "analytic approximation, not validated". `validated`: tuned τ, S and order quantity, present only when the inputs match an evaluated regime in `configs/frozen/`; otherwise null with the nearest evaluated regime named |
| `GET /policies/{item_id}` | S and recent simulated cost for policies A–E at the evaluated regimes |

**Dashboard (Streamlit + Plotly, calls the API)**: select a product; view history with the daily fan chart; compare policies A–E; change margin, holding rate and lead time; see the recommended order. The analytic and validation-tuned recommendations sit in two separate panels. The tuned panel appears only for evaluated regimes and otherwise says which evaluated regime is nearest; nothing claims a custom cost setting was optimised. A banner states whether the data is synthetic or real.

**ADRs**: 0001 DuckDB for SQL · 0002 direct LightGBM with lags of 28+ days · 0003 separate daily and P-day quantile products · 0004 lost-sales order-up-to with validation-tuned τ · 0005 serving from artifacts, not MLflow · 0006 data licence decision · 0007 Croston-SBA in core, SARIMA deferred.

## Deployment and reproducibility

Nothing a reviewer needs depends on Azure. The cloud adds a live link until 2 January 2027; after that, the same public image runs locally with one command.

**Two ways to run OptiCast**

| Mode | Command | Needs | Data | Produces |
| --- | --- | --- | --- | --- |
| Quick start | `docker compose up` | Docker only | Bundled demo artifacts: synthetic M5-shaped data, or real outputs if the licence gate allows | API, dashboard and MLflow UI with demo runs |
| Full reproduction | `make reproduce` | uv, Python 3.12, Kaggle token, M5 rules accepted | Real M5 download | Every model, report, figure and artifact; run time and peak memory measured and printed |

**CI/CD (GitHub Actions)**

- `ci.yml` on every push and PR: Ruff, Black check, mypy, pytest with coverage on synthetic fixtures, Docker build, and an end-to-end pipeline run on synthetic data.
- `cd.yml` on a `v*` tag: build and push `ghcr.io/ohm-kel/opticast-api` and `-dashboard` with `GITHUB_TOKEN`. A deploy job in the `production` environment then waits for your approval, signs in to Azure with `azure/login` over OIDC, and runs `az containerapp update`.
- OIDC setup: one Entra app registration with a federated credential whose subject is `repo:Ohm-Kel/opticast:environment:production`, and the Contributor role scoped to `rg-opticast` only. No client secret is stored anywhere.

**Azure resources and limits**

| Resource | Name | Limits |
| --- | --- | --- |
| Resource group | `rg-opticast` (France Central) | Tag `project=opticast`; budget alerts at €25, €50, €100 |
| Container Apps environment | `cae-opticast` | Log Analytics retention 30 days with a daily ingestion cap |
| API | `ca-opticast-api` | 0.25 vCPU, 0.5 GiB, min 0 / max 1 replica |
| Dashboard | `ca-opticast-dashboard` | 0.5 vCPU, 1 GiB, min 0 / max 1 replica |

Demo traffic should stay within the Container Apps free grant of 180,000 vCPU-seconds and 360,000 GiB-seconds per subscription per month ([Microsoft Learn](https://learn.microsoft.com/azure/container-apps/billing)). Scale-to-zero means the first request after idle waits for a cold start; the README says so.

**Spending the remaining credit on purpose**

| Use | Cap | Value |
| --- | --- | --- |
| Live API and dashboard | €10 | Recruiter link through 2 January |
| Clean-room reproduction on one fixed VM size | €30 | Proves `make reproduce` works on a fresh machine, and gives benchmark numbers on named hardware |
| Scale-up run, all 10 stores' FOODS (extension) | €40 | Measured scaling of time and memory with series count |
| Left unspent | Remainder | Check each VM's price in the pricing calculator before starting it |

**Teardown (documented in `docs/runbooks/teardown.md`, done by 2 January)**

1. `scripts/teardown_azure.sh` deletes `rg-opticast` and waits for confirmation.
2. Delete the federated credential and app registration in Entra.
3. Check Cost Management shows no running resources.
4. Move the README's live links to a "Cloud deployment (Dec 2026)" section with screenshots and a short recording; the public image and `docker compose up` remain.

## Daily milestones

The core release (v0.9.0) ships after Day 11, Sunday 20 December; the polished release (v1.0.0) ships Wednesday 23 December. Acceptance criteria check that work exists and is correct, never which model wins. If a day slips, cut extensions first, then polish items, never tests or evaluation.

| Day | Date | Focus | Deliverables | Acceptance criteria |
| --- | --- | --- | --- | --- |
| 1 | Thu 10 Dec | Repo and data | `opticast` repo to your standards; DuckDB SQL raw → long → CA\_1 FOODS; validation; synthetic M5-schema generator; CI | `make data` works from a clean clone; 1,437 items; unique item-day rows; no gaps after first sale; correct date range; data hash recorded; CI green on synthetic data |
| 2 | Fri 11 Dec | EDA and data card | EDA on d\_1–d\_1829 only; demand classes; possible-stockout flag (mask, not delete); data card; licence decision | A test proves the EDA loader rejects dates after d\_1829; figures regenerate from one command; class counts and flagged share reported; licence decision recorded in an ADR |
| 3 | Sat 12 Dec | Harness and baselines | Folds, metrics (incl. randomised PIT), profiler, file cache keyed by hash, MLflow on SQLite; Seasonal Naive, Croston-SBA (fixed α = 0.1), empirical baseline (daily and P-day) | Metrics match hand-computed values; F4 access raises by default; a cached stage is skipped on rerun; baselines logged for F1–F3 with time and memory |
| 4 | Sun 13 Dec | LightGBM daily + benchmark | One-fold LightGBM benchmark first; cached features; Tweedie point model; daily quantile models | Benchmark (time, peak memory) logged before the full grid; feature- and target-leakage tests pass; same-environment rerun gives identical metrics; every output ≥ 0 |
| 5 | Mon 14 Dec | Protection-period quantiles | P = 10 for all folds first; P = 8 and 14 only if the benchmark allows; interpolation module; calibration report; conformal decision | P-day target-leakage test (s + P ≤ cutoff); incomplete targets excluded from scoring by test; interpolation, clamping, rounding and clipping tests; coverage and degenerate-interval share for F1–F3 |
| 6 | Tue 15 Dec | Simulator | Event loop, policies A–E, warm-up, terminal accounting | Hand-worked 3-item example passes; S on day t reads nothing after t; all policies share the same state on window day 1; test that policy D uses σ\_P without √P; run time measured |
| 7 | Wed 16 Dec | Validation, full test path, freeze | τ tuning; trade-off curves; sensitivity; validation report; complete `evaluate_test.py`, statistics and report generation; F3 dry run; `docs/preregistration.md` with SHA and config hashes; you create tag `prereg-v1` | Test path passes end to end on synthetic data and the F3 dry run; hash-verification test passes; loader audit log shows no F4 reads |
| 8 | Thu 17 Dec | Test evaluation | One run of `evaluate_test.py` from the tag; rerun to confirm the results hash; test report | Results hash identical on rerun; report shows Holm-adjusted p-values and unadjusted CIs in separate columns, each marked approximate; first paragraph states every hypothesis outcome, whichever direction |
| 9 | Fri 18 Dec | Artifacts and API | Final refit; versioned artifact bundle and manifest; promotion script; FastAPI with analytic and validated recommendation blocks | Manifest validated by schema; a test proves custom costs return `validated: null` with the nearest evaluated regime; latency benchmark recorded; API refuses requests outside the validity window |
| 10 | Sat 19 Dec | Dashboard | Streamlit dashboard with separate analytic and tuned panels; compose with API, dashboard and MLflow | `docker compose up` works from a clean clone; all five dashboard functions work on demo artifacts; tuned panel hidden for non-evaluated regimes |
| 11 | Sun 20 Dec | Core release | CI/CD with OIDC; Azure deploy; core README; tag v0.9.0 | Deploy runs from CI with no stored secrets; public URLs return 200; budget alerts on |
| 12 | Mon 21 Dec | Documentation and clean room | ADRs, model card, final data card, reproduction guide, benchmark table; clean-room run on an Azure VM | Clean-room metrics within a relative 1e-6 of local ones; its time and memory recorded |
| 13 | Tue 22 Dec | DeepAR start | First extension: DeepAR-style LSTM in PyTorch, only if Days 1–12 pass | Leakage and determinism tests; trained on F1–F3; results reported as an extension |
| 14 | Wed 23 Dec | Polished release | CHANGELOG, recording, screenshots, teardown dry run, CV bullets from real results; tag v1.0.0 | Every acceptance criterion above passes; teardown reminder set for 2 January |

## Essential versus extensions

The core release answers H1 to H4 and ships the API, dashboard and deployment. Everything else is an extension, built only after Day 12's criteria pass and in the order listed.

**Essential (v0.9.0 core, polished in v1.0.0)**

- DuckDB SQL pipeline, validation, synthetic demo data generator
- Seasonal Naive, Croston-SBA, empirical quantile baseline, LightGBM point, daily and P-day quantile models
- Interpolation, rolling calibration, compute profiling
- Simulator, policies A–E, validation tuning, cost regimes, pre-registration, single F4 evaluation, bootstrap inference
- Versioned artifacts, MLflow on SQLite, promotion script, FastAPI, Streamlit dashboard, Docker Compose
- CI/CD with OIDC, Azure Container Apps, budget alerts, teardown runbook
- README, data card, model card, ADRs, reproduction guide, benchmark table

**Extensions, in priority order**

| Priority | Extension | Why | Estimate |
| --- | --- | --- | --- |
| 1 | DeepAR-style LSTM in PyTorch, negative binomial output, with a 200 / 500 / 1,000 / 2,000 sample-count benchmark | Closest fit to AI engineer and data scientist roles; tested as policy F under the same frozen protocol (its own pre-registration tag) | 1.5–2 days |
| 2 | Azure scale-up on all 10 stores' FOODS | Measured scaling of time and memory | Half a day, ≤ €40 |
| 3 | Monitoring replay with drift metrics | Production realism | Half a day |
| 4 | Prefect wrapper around the CLI stages | Orchestration | Half a day |
| 5 | TSB baseline | Second intermittent baseline | 2 hours |
| 6 | SARIMA on the store-level total | Illustrative only | Half a day |
| 7 | Adaptive conformal inference | Calibration refinement | Half a day |
| 8 | Learned cost surrogate (2023 paper) | Research project of its own | Several days |

**Left out entirely**: Kubernetes, feature stores, Airflow, streaming, hierarchical reconciliation, Azure ML managed endpoints.

## Risk register

The two risks that most threaten 20 December are LightGBM quantile training time across three protection periods and the Azure OIDC setup; both have a fallback that keeps the core intact.

| Risk | Likelihood | Impact | Early sign | Response |
| --- | --- | --- | --- | --- |
| P-day quantile models too slow (11 levels × 3 periods × 4 folds) | Medium | High | Day 5 profiler shows a fold far over a few hours | Train P = 10 for all folds first; train 8 and 14 only for the sensitivity run; reduce the grid to the levels near the tuned τ |
| Licence forbids item-level redistribution | Medium | Medium | Day 2 check | Public demo on synthetic data; real results as aggregate figures |
| Calibration poor even after conformal | Medium | Medium | Day 5 coverage tables | Report it; policies use tuned τ, which absorbs systematic bias |
| E does not beat A or B | Plausible, given the 2021 paper | None for delivery | Day 7 validation | Report as found; the cost-regime and class analysis still explain where each method wins |
| Censoring bias drives conclusions | Medium | Medium | Large flagged share on Day 2 | Sensitivity run without flagged item-weeks, reported beside the main result |
| Wide intervals from a 28-day test | High | Low | Day 8 | Stated in advance; validation consistency shown beside test |
| OIDC or role assignment blocked by tenant permissions | Low–medium | Medium | Day 11 morning | Deploy once by hand with `az` from your Mac, document it, fix OIDC on Day 12 |
| Azure cost overrun | Low | Medium | Budget alert | Scale to zero; run teardown script |
| Scope slip | Medium | High | Two days behind | Drop Day 13 extension, then the clean-room run; never drop tests, evaluation or docs |

## Claude Code handoff

Export this doc as Markdown to `docs/SPEC.md`, save the block below as `CLAUDE.md` at the repo root, and give Claude Code one phase prompt per day. The prompts point at the spec rather than repeating it, so the spec stays the single source of truth.

**Before Day 1 on the Mac**

- Accept the M5 competition rules on Kaggle and save your API token to `~/.kaggle/kaggle.json`.
- `brew install libomp uv` (LightGBM on Apple silicon needs OpenMP).
- Install Docker Desktop or OrbStack before Day 10.

**CLAUDE.md**

```markdown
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
```

**Prompt template (start each day with this, then add the phase block)**

```text
Read CLAUDE.md and docs/SPEC.md: the Day {N} row of "Daily milestones" and the sections named below.
Create branch {branch}. Propose a short plan (files, functions, tests) and wait for my OK.
Implement with tests. Run make lint typecheck test. Write a PR description (what / why / testing)
and list exactly what I should check by hand. Do not touch F4 unless today is Day 8.
```

**Phase blocks**

```text
Day 1 — feat/data-pipeline. Sections: Scope, data and demand definitions; Architecture.
Scaffold the repository tree. pyproject with uv, Python 3.12, today's deps pinned.
scripts/download_m5.sh (Kaggle CLI into data/raw/, clear errors for missing token or rules).
src/opticast/data/sql/: 01_stg_sales.sql (UNPIVOT d_ columns), 02_sales_long.sql (join calendar
and sell_prices; keep CA_1 and FOODS; drop days before first non-zero sale). ingest.py runs them
with DuckDB, writes data/processed/sales.parquet and a SHA-256 data hash. validate.py checks
uniqueness, gaps, non-negativity, item count, date range. opticast/data/synthetic.py generates
M5-schema data with intermittent items (seeded). CI: lint, mypy, pytest with coverage.
```

```text
Day 2 — feat/eda. Sections: Scope (censoring flag, licence gate); Evaluation protocol (data-access matrix).
scripts/make_eda.py reading only up to d_1829: store-total MSTL (7, 365), weekday profile,
SNAP and events, price changes, zero share, ADI/CV2 classes (cut-offs 1.32 and 0.49) saved to
data/processed/demand_class.parquet, possible-stockout flag per the spec. docs/data_card.md.
Draft docs/adr/0006-data-licence.md with a TODO for me to paste the Kaggle data terms.
```

```text
Day 3 — feat/harness-baselines. Sections: Forecasting methodology; Evaluation protocol.
configs/backtest.yaml; backtest/folds.py; backtest/metrics.py (RMSSE, WRMSSE, MAE, bias, scaled
pinball, inclusive interval coverage and width, degenerate-interval share, randomised PIT);
utils/profiling.py; utils/cache.py (hash-keyed file cache); MLflow on SQLite (make mlflow).
models/seasonal_naive.py, models/croston_sba.py (fixed alpha 0.1), models/empirical.py, each with
daily and P-day quantiles, clipped at zero. Log F1-F3 results with compute stats.
```

```text
Day 4 — feat/lgbm-daily. Sections: Forecasting methodology (leakage rules, benchmarking, reproducibility).
First: benchmark one LightGBM fit on F1 (time, peak memory) and log it before anything else.
features/daily.py (cached): lags 28-56, rolling stats shifted by 28, price, relative price, calendar,
SNAP_CA, events, IDs. models/lgbm_point.py (Tweedie; power 1.1/1.3/1.5 chosen on F1-F3),
models/lgbm_quantile.py (levels 0.05-0.95, sorted, clipped at 0). Feature- and target-leakage tests.
Determinism test: two runs on this machine give identical metrics.
```

```text
Day 5 — feat/protection-quantiles. Sections: Forecasting methodology (quantile spec, leakage rules,
interpolation, calibration, count diagnostics). features/cumulative.py with training rows only where
s + P <= cutoff; models/lgbm_cumulative.py for P = 10 on all folds first, then 8 and 14 if the Day 4
benchmark allows. forecasting/quantiles.py: sort, interpolate, clamp with flag, ceil, clip, inverse-CDF.
calibration/conformal.py with rolling windows. Tests: P-day target leakage, incomplete targets not scored.
Coverage report F1-F3 with degenerate-interval share.
```

```text
Day 6 — feat/simulator. Sections: Inventory simulation.
inventory/costs.py (kappa, CR), inventory/policies.py (A-E; A uses daily sigma * sqrt(P), D uses sigma_P
from P-day cumulative errors with no sqrt(P)), inventory/simulator.py (vectorised over items, exact
event order, warm-up, terminal charge, S >= 0). Tests: hand-worked 3-item example in the docstring,
information-set test, identical-state test, policy D variance test.
```

```text
Day 7 — feat/validation-freeze. Sections: Inventory simulation; Evaluation protocol (pre-registration).
scripts/tune_policies.py writes configs/frozen/policy_params.yaml. Trade-off curves and sensitivity
(stockout masking) on F1-F3; reports/validation/. Build the complete test path now:
scripts/evaluate_test.py, stats/bootstrap.py (two-way, p-values), stats/tests.py (Holm across H1-H4,
Wilcoxon, Diebold-Mariano), report generation. Test it on synthetic data and as a dry run with F3 as
the test fold. Write docs/preregistration.md with commit SHA and SHA-256 of every config file, plus a
hash-verification test. Then stop and ask me to create tag prereg-v1.
```

```text
Day 8 — run only, no code changes. Sections: Evaluation protocol.
Check out prereg-v1 and run make evaluate-test. Run it a second time and confirm the results hash
matches. If anything fails, stop and tell me: a fix needs prereg-v2 and a logged deviation.
```

```text
Day 9 — feat/artifacts-api. Sections: Architecture (artifacts, promotion, API routes); Deployment.
scripts/refit_final.py; artifacts/writer.py producing the bundle and manifest; scripts/promote.py
with the promotion rule; api/ with FastAPI routes as specified. /recommend returns separate
`analytic` and `validated` blocks; validated only for regimes in configs/frozen/, else null plus the
nearest evaluated regime. Pydantic schemas, validity-window check, latency benchmark.
```

```text
Day 10 — feat/dashboard. Sections: Architecture (dashboard).
dashboard/app.py in Streamlit + Plotly calling the API: product selector, history with daily fan
chart, policy comparison, cost and lead-time controls, recommended order in two panels (analytic;
validation-tuned only for evaluated regimes). Dockerfiles for api and dashboard (multi-stage,
non-root); docker-compose.yml with api, dashboard, mlflow.
```

```text
Day 11 — chore/cicd-deploy. Sections: Deployment and reproducibility.
.github/workflows/cd.yml (GHCR push, production environment, azure/login OIDC, az containerapp
update). scripts/deploy_azure.sh (idempotent, resource limits from the spec) and
scripts/teardown_azure.sh. docs/runbooks/oidc-setup.md with the exact az commands for me to run.
```

```text
Day 12 — docs/release-docs. Sections: all.
README in my standard order, ADRs 0001-0007, docs/model_card.md, final data card,
docs/reproduction.md, benchmark table generated from MLflow. scripts/clean_room.sh for a fresh VM.
Use only numbers from generated result files.
```

## Sources

- [Spiliotis, Makridakis, Kaltsounis and Assimakopoulos (2021). Product sales probabilistic forecasting: An empirical evaluation using the M5 competition data. *International Journal of Production Economics* 240, 108237](https://pure.unic.ac.cy/en/publications/product-sales-probabilistic-forecasting-an-empirical-evaluation-u/)
- [Theodorou, Spiliotis and Assimakopoulos (2023, online 2022). Optimizing inventory control through a data-driven and model-independent framework. *EURO Journal on Transportation and Logistics*, 100103](https://doaj.org/article/6f0ce16b542749b6902757f8b1600f73)
- [Theodorou, Spiliotis and Assimakopoulos (2025). Forecast accuracy and inventory performance: Insights on their relationship from the M5 competition data. *European Journal of Operational Research* 322(2), 414–426](https://ideas.repec.org/a/eee/ejores/v322y2025i2p414-426.html)
- [M5 Forecasting – Accuracy, Kaggle competition page (data terms to confirm on Day 2)](https://www.kaggle.com/competitions/m5-forecasting-accuracy/rules)
- [Third-party Zenodo mirror of the M5 data listing CC BY 4.0 (not the authoritative licence)](https://zenodo.org/records/12636070)
- [Microsoft Learn: Billing in Azure Container Apps](https://learn.microsoft.com/azure/container-apps/billing)

The three papers were read through their abstracts and publisher summaries; read the full texts before writing the README's related-work paragraph.
