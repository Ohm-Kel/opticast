# ADR 0006: M5 data licence and what may be published

- Status: accepted
- Date: 2026-12-11

## Context

OptiCast uses the M5 Forecasting – Accuracy competition data (sponsor: University of Nicosia,
hosted on Kaggle). The repository, the Docker images and the public demo must respect its
terms. The authoritative terms are the competition rules accepted on Kaggle (rules page,
"Updated March 24, 2020"). A third-party Zenodo mirror labels the data CC BY 4.0; that is a
re-upload by someone else and does not override the competition rules.

The relevant clauses, summarised:

- Competition-specific terms: data access and use is limited to competition use, academic and
  non-commercial use.
- Section 7.A (Data Access and Use): the data may be used for non-commercial purposes only,
  including the competition, Kaggle forums, and academic research and education.
- Section 7.B (Data Security): participants must not transmit, duplicate, publish,
  redistribute or otherwise make the data available to anyone not participating in the
  competition, and must take reasonable measures to prevent such access.

## Decision

1. OptiCast is a non-commercial, educational portfolio project: using the data is permitted.
2. Raw files, the processed table and any item-level real values (history, forecasts,
   order quantities) are never committed, never baked into a Docker image and never shown
   in the public deployment.
3. The public API and dashboard run on synthetic data with the M5 schema
   (`opticast.data.synthetic`); every screen says so.
4. Aggregate, derived results are published: metrics, test outcomes, store-level charts and
   class counts, each crediting the M5 competition. These do not let anyone reconstruct the
   item-level data.
5. Anyone reproducing the results downloads the data themselves after accepting the rules
   (`make download`).

## Consequences

- The quick-start demo needs no Kaggle account and exposes no competition data.
- A real-data dashboard is available only locally (`OPTICAST_DATA_MODE=real`, Day 10),
  for the person who has accepted the rules.
- This is a cautious reading of the rules, not legal advice. If the sponsor grants
  broader permission, this ADR is superseded and the demo can switch to real artifacts.
