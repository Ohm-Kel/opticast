# LightGBM benchmark (F1 cutoff)

Generated 2026-12-09 15:23 UTC. Machine: macOS-27.2.1-arm64-arm-64bit (arm64),
Python 3.12.16, 8 threads. Data hash `12b81c17e3c444e48e3d026cf5ef1040c18a31a4d2aa6d10243ce2b53faf9bad`.

| Step | Wall time (s) | Trees |
| --- | --- | --- |
| Build features (train + forecast rows) | 1.0 | |
| Tweedie point fit and predict | 6.0 | 60 |
| Quantile fit, level 0.9 | 7.5 | 100 |

Training rows: 1,014,775. Process peak memory: 2,456 MB.

| Extrapolation (from the measured mean fit time) | Fits | Minutes |
| --- | --- | --- |
| Daily grid, F1-F3 | 30 | 3.4 |
| P-day grid, per P | 44 | 4.9 |

The daily grid covers every Tweedie power plus 7 quantile levels; the P-day grid
covers 11 levels at 4 cutoffs. Extrapolations assume every
fit costs the mean of the two measured fits; early stopping makes real fits vary.
