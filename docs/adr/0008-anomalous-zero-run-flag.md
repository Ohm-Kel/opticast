# ADR 0008: Anomalous zero-sales runs (suspected stockouts) for sensitivity analysis

- Status: accepted
- Date: 2026-12-11
- Supersedes: the global zero-rate rule in the first Day 2 implementation

## Context

Observed sales are censored by availability, and M5 has no inventory data. The first rule
flagged a zero run of length k when p0^k < 0.01, with p0 the item's zero rate over the whole
training window. On pre-F1 data it flagged 21% of item-days and 1,430 of 1,436 items. The
rule is computed correctly but is ill-suited to the data: one five-year zero rate ignores
changes in an item's sales over time, and zero days are not independent. It also uses days
after the run starts, so it could never run in real time.

A rule based on recent mean daily units (Poisson) was proposed next. Because 84.7% of items
are intermittent or lumpy, mean units conflate how often an item sells with how much it
sells: 14 units once a week and 2 units every day both give a mean of 2, although zero runs
are normal for the first and unusual for the second.

## Decision

1. Rename the concept to **anomalous zero-sales run (suspected stockout)**. No rule here is
   a validated stockout detector; there are no availability labels to measure accuracy.
2. Implement three rules in `opticast.eda.zero_runs` and compare them descriptively on
   pre-F1 data (d_1 to d_1829): global (reference only), local Poisson rate, and local
   sale-occurrence probability with Beta(1, 1) smoothing. Lookbacks 28, 56 and 91 days and
   thresholds 0.01 and 0.001 are compared; run lengths, flagged shares and shares by demand
   class are reported, with representative runs inspected locally.
3. Parameters for a run always come from the days before it starts. Report two flag types:
   retrospective (whole run, using its final length; for masking history) and prospective
   (from the k*-th zero day; what a real-time monitor could raise).
4. The sensitivity analysis uses **occurrence, W = 28, alpha = 0.01**, chosen on conceptual
   grounds (frequency, not volume, determines how unusual a zero run is), not because of the
   share it flags. Poisson is reported as an alternative sensitivity specification.
5. The primary analysis is unchanged. The sensitivity analysis masks flagged item-weeks in
   metric and cost aggregation and gives flagged days zero training weight; no row is ever
   deleted, so the simulator's calendar stays continuous.

## Consequences

- Any conclusion that changes between the primary and the sensitivity analysis is reported as
  sensitive to censoring, not resolved by it.
- All rules assume independent days; the thresholds are heuristic cut-offs, not calibrated
  tests.
- Item-level examples are written to `data/processed/eda_local/` (git-ignored) because they
  show item-level sales, which the licence does not allow publishing (ADR 0006).
