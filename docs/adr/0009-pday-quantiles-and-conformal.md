# ADR 0009: Direct P-day quantile models and rolling split-conformal calibration

- Status: accepted
- Date: 2026-12-14

## Context

Order-up-to levels need quantiles of total demand over the protection period P = R + L
(10 days by default). Quantiles are not additive, so summing daily quantiles over days
overstates stock. Raw pinball-loss models on intermittent counts are often miscalibrated
(the Day 4 daily intervals over-covered: 87% at 80%, 94% at 90%). The specification asks for a
conformal adjustment when raw coverage misses by more than 3 points, using only earlier
periods, and frozen before the test fold.

## Decision

1. **Direct cumulative target.** One global LightGBM model per quantile level and per P on
   y_P(s) = sales(s+1) + ... + sales(s+P). Features at origin s use sales up to s; a training
   row at cutoff c needs s + P <= c. Calendar counts inside the target window (SNAP days,
   event days) are known in advance; future prices are not used. The model is fitted once per
   fold at the cutoff and applied at later weekly review origins with features from newer
   sales, without refitting. Early stopping holds out origins whose targets fall inside the
   last 28 days before the cutoff.
2. **Interpolation.** Sort the grid, interpolate linearly in tau inside it, clamp and flag
   outside it (never extrapolate), round up to a whole unit, clip at zero.
3. **Conformal.** One-sided split-conformal per level: offset = the ceil((n+1)tau)-th smallest
   scaled miss (y - q_tau) / scale_item, scale = mean absolute one-step naive change. Applying
   it at both interval ends is the one-sided form of conformalised quantile regression.
   Sources: F1 <- F0 (a refit at d_1801 forecasting F1's last 28 training days),
   F2 <- F1, F3 <- F1-F2, F4 <- F1-F3. The on/off decision per model and product is made
   on F1-F3 and written to `configs/frozen/conformal.yaml`: on when raw coverage misses
   80% or 90% by more than 3 points and the rolling conformal forecasts reduce the mean
   absolute coverage error. The second condition was added after the first P = 10 run: the
   LightGBM daily intervals over-covered (87% / 94%) because zeros fall inside an inclusive
   lower bound of 0, conformal shifts raised the upper quantiles instead, and coverage got
   worse (88% / 94%). A rule that switches on a harmful adjustment is the wrong rule.

## Alternatives considered

- **Summing daily quantiles**: wrong for any level other than the mean; rejected.
- **Simulating sample paths from daily models**: needs a joint (correlated) daily model;
  DeepAR covers that as an extension.
- **Global (unscaled) conformal offsets**: one offset in units would over-widen slow items and
  under-widen fast ones; scaled scores fix that at no cost.
- **Adaptive conformal inference**: better under drift, but it updates online and complicates
  the frozen test protocol; listed as an extension.

## Consequences

- No finite-sample guarantee is claimed: daily sales are not exchangeable. Reports show the
  coverage observed, raw and calibrated, per fold.
- Integer-valued quantiles (the empirical baseline) often get a zero offset because many
  scores tie at zero; conformal adjustment cannot narrow them.
- Cost: 11 levels x 4 cutoffs (F0-F3) per P; P = 10 runs first (`make quantiles-p10`).
