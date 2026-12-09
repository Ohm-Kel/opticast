# ADR 0002: Global LightGBM, direct strategy with sales lags of 28+ days

- Status: accepted
- Date: 2026-12-13

## Context

The daily product forecasts 28 days from each cutoff for 1,437 items, most of them
intermittent. Options were a recursive model (forecast day 1, feed it back for day 2, ...),
one model per horizon, or one direct model whose sales inputs are all at least 28 days old.

## Decision

One global LightGBM model across all items, direct strategy: every sales-based feature for
target day d uses sales up to d - 28 (lags 28-56, rolling means, standard deviation and sale
share over windows ending at d - 28). Calendar, SNAP, events and shelf prices are treated as
known in advance. Point forecasts use the Tweedie objective (power chosen on F1-F3 from
1.1 / 1.3 / 1.5); quantiles use one pinball-loss model per level.

Training at cutoff c early-stops on [c - 27, c] (inside the training window), then refits on
all rows up to c with the chosen number of trees.

## Consequences

- No recursion: forecast errors never feed into later inputs, and one feature definition is
  valid for all 28 horizons. Leakage is testable: a test changes every sale after d - 28 and
  checks that no feature of day d moves.
- Cost: the most recent 27 days of sales cannot inform short horizons, which a recursive or
  per-horizon model could exploit. Accepted for simplicity and leakage safety; the P-day model
  (Day 5) uses features up to its own origin instead.
- A global model shares strength across sparse items, as in the leading M5 solutions.
- Determinism: deterministic=True, force_col_wise=True, fixed threads and seeds.
