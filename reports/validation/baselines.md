# Baselines: validation folds F1-F3

Generated 2026-12-09 09:01 UTC by `opticast baselines`.
Validation only; the test fold F4 was not read. Data content hash: `12b81c17e3c444e48e3d026cf5ef1040c18a31a4d2aa6d10243ce2b53faf9bad`.
These are diagnostics for model development, not evidence for any hypothesis.

## Daily forecasts (origin = fold cutoff, horizon 28)

Coverage uses inclusive bounds; `degenerate_share_90` is the share of 90% intervals with
equal bounds (usually [0, 0]), which count every zero day as covered.

| model | fold | wrmsse | rmsse_mean | mae | bias | scaled_pinball | coverage_50 | coverage_80 | coverage_90 | coverage_nondegenerate_90 | degenerate_share_90 | forecast_wall_s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| croston_sba | F1 | 0.8399 | 0.7543 | 1.5383 | -0.0117 | 0.2632 | 0.5462 | 0.8063 | 0.8901 | 0.8915 | 0.0063 | 0.1671 |
| croston_sba | F1-F3 mean | 0.8421 | 0.7606 | 1.5583 | 0.0229 | 0.2725 | 0.5265 | 0.7926 | 0.8835 | 0.8853 | 0.0086 | 0.1677 |
| croston_sba | F2 | 0.8446 | 0.7614 | 1.5539 | 0.0234 | 0.2765 | 0.5271 | 0.7915 | 0.8846 | 0.8862 | 0.0090 | 0.1651 |
| croston_sba | F3 | 0.8419 | 0.7662 | 1.5826 | 0.0569 | 0.2778 | 0.5062 | 0.7799 | 0.8759 | 0.8782 | 0.0104 | 0.1709 |
| empirical | F1 | 0.8852 | 0.7432 | 1.5460 | 0.0090 | 0.2571 | 0.7741 | 0.9137 | 0.9552 | 0.9562 | 0.0084 | 0.0658 |
| empirical | F1-F3 mean | 0.8831 | 0.7550 | 1.5540 | -0.0466 | 0.2652 | 0.7643 | 0.9101 | 0.9537 | 0.9563 | 0.0128 | 0.0667 |
| empirical | F2 | 0.8895 | 0.7609 | 1.5719 | -0.0648 | 0.2700 | 0.7627 | 0.9075 | 0.9544 | 0.9568 | 0.0153 | 0.0679 |
| empirical | F3 | 0.8746 | 0.7609 | 1.5440 | -0.0842 | 0.2686 | 0.7561 | 0.9091 | 0.9515 | 0.9558 | 0.0146 | 0.0665 |
| seasonal_naive | F1 | 1.0368 | 0.8903 | 1.5895 | -0.1842 | 0.3205 | 0.6496 | 0.8570 | 0.9245 | 0.9283 | 0.0184 | 0.1424 |
| seasonal_naive | F1-F3 mean | 1.0400 | 0.9164 | 1.6578 | -0.0986 | 0.3329 | 0.6349 | 0.8496 | 0.9210 | 0.9247 | 0.0178 | 0.1327 |
| seasonal_naive | F2 | 1.0223 | 0.9075 | 1.6440 | -0.1584 | 0.3313 | 0.6380 | 0.8518 | 0.9232 | 0.9262 | 0.0184 | 0.1317 |
| seasonal_naive | F3 | 1.0609 | 0.9516 | 1.7398 | 0.0467 | 0.3469 | 0.6173 | 0.8399 | 0.9152 | 0.9197 | 0.0165 | 0.1239 |

## Protection-period totals (P = 10, weekly origins inside each window)

`hit_tau` is the share of realised totals at or below the tau-quantile; a calibrated
quantile has hit rate close to tau.

| model | fold | scaled_pinball | hit_0.500 | hit_0.800 | hit_0.900 | hit_0.950 | hit_0.990 | forecast_wall_s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| croston_sba | F1 | 0.1555 | 0.5086 | 0.8020 | 0.9009 | 0.9487 | 0.9793 | 0.4825 |
| croston_sba | F1-F3 mean | 0.1565 | 0.5057 | 0.8005 | 0.8998 | 0.9460 | 0.9802 | 0.4924 |
| croston_sba | F2 | 0.1582 | 0.5003 | 0.8021 | 0.9033 | 0.9441 | 0.9819 | 0.4992 |
| croston_sba | F3 | 0.1558 | 0.5082 | 0.7975 | 0.8952 | 0.9453 | 0.9794 | 0.4955 |
| empirical | F1 | 0.1616 | 0.5562 | 0.8115 | 0.9025 | 0.9457 | 0.9814 | 0.1878 |
| empirical | F1-F3 mean | 0.1606 | 0.5292 | 0.7991 | 0.8939 | 0.9397 | 0.9800 | 0.1884 |
| empirical | F2 | 0.1625 | 0.5245 | 0.7963 | 0.8912 | 0.9383 | 0.9812 | 0.1885 |
| empirical | F3 | 0.1578 | 0.5068 | 0.7894 | 0.8880 | 0.9350 | 0.9773 | 0.1891 |
