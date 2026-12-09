# LightGBM daily models: validation folds F1-F3

Generated 2026-12-09 16:01 UTC by `opticast lgbm`. Validation
only; the test fold F4 was not read. Data hash `12b81c17e3c444e48e3d026cf5ef1040c18a31a4d2aa6d10243ce2b53faf9bad`. Quantile models are shared by
all Tweedie variants, so their columns are identical across rows of the same fold.
`forecast_wall_s` counts the shared quantile fits once, under the first variant run; the
other variants show only their point fit. Compare costs with the fit-time table below.

| model | fold | wrmsse | rmsse_mean | mae | bias | scaled_pinball | coverage_50 | coverage_80 | coverage_90 | coverage_nondegenerate_90 | degenerate_share_90 | forecast_wall_s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lgbm_tweedie_1.1 | F1 | 0.8225 | 0.7105 | 1.4129 | -0.1313 | 0.2447 | 0.5595 | 0.8741 | 0.9399 | 0.9399 | 0.0000 | 80.7733 |
| lgbm_tweedie_1.1 | F2 | 0.8095 | 0.7239 | 1.4341 | -0.0674 | 0.2537 | 0.5198 | 0.8618 | 0.9281 | 0.9281 | 0.0000 | 164.3260 |
| lgbm_tweedie_1.1 | F3 | 0.7928 | 0.7194 | 1.4145 | 0.0554 | 0.2509 | 0.5392 | 0.8811 | 0.9431 | 0.9431 | 0.0000 | 261.9061 |
| lgbm_tweedie_1.1 | F1-F3 mean | 0.8083 | 0.7179 | 1.4205 | -0.0477 | 0.2497 | 0.5395 | 0.8724 | 0.9370 | 0.9370 | 0.0000 | 169.0018 |
| lgbm_tweedie_1.3 | F1 | 0.8306 | 0.7131 | 1.4209 | -0.1285 | 0.2447 | 0.5595 | 0.8741 | 0.9399 | 0.9399 | 0.0000 | 6.5202 |
| lgbm_tweedie_1.3 | F2 | 0.8177 | 0.7262 | 1.4408 | -0.1054 | 0.2537 | 0.5198 | 0.8618 | 0.9281 | 0.9281 | 0.0000 | 8.9123 |
| lgbm_tweedie_1.3 | F3 | 0.7888 | 0.7190 | 1.4011 | -0.0691 | 0.2509 | 0.5392 | 0.8811 | 0.9431 | 0.9431 | 0.0000 | 9.5667 |
| lgbm_tweedie_1.3 | F1-F3 mean | 0.8124 | 0.7194 | 1.4209 | -0.1010 | 0.2497 | 0.5395 | 0.8724 | 0.9370 | 0.9370 | 0.0000 | 8.3331 |
| lgbm_tweedie_1.5 | F1 | 0.8616 | 0.7182 | 1.4531 | -0.2133 | 0.2447 | 0.5595 | 0.8741 | 0.9399 | 0.9399 | 0.0000 | 5.6838 |
| lgbm_tweedie_1.5 | F2 | 0.8210 | 0.7271 | 1.4416 | -0.1245 | 0.2537 | 0.5198 | 0.8618 | 0.9281 | 0.9281 | 0.0000 | 8.0480 |
| lgbm_tweedie_1.5 | F3 | 0.7939 | 0.7195 | 1.4013 | -0.1178 | 0.2509 | 0.5392 | 0.8811 | 0.9431 | 0.9431 | 0.0000 | 8.3934 |
| lgbm_tweedie_1.5 | F1-F3 mean | 0.8255 | 0.7216 | 1.4320 | -0.1519 | 0.2497 | 0.5395 | 0.8724 | 0.9370 | 0.9370 | 0.0000 | 7.3751 |

**Tweedie power selected: 1.1** (lowest mean WRMSSE on F1-F3; ties to the lower power). This is a
development choice on validation data, not a test result.

## Fit times on this machine

| Fit | Count | Mean (s) | Total (s) |
| --- | --- | --- | --- |
| point | 9 | 7.9 | 71.0 |
| q0.05 | 3 | 6.1 | 18.2 |
| q0.1 | 3 | 6.8 | 20.4 |
| q0.25 | 3 | 51.0 | 153.1 |
| q0.5 | 3 | 41.4 | 124.1 |
| q0.75 | 3 | 31.7 | 95.2 |
| q0.9 | 3 | 11.5 | 34.4 |
| q0.95 | 3 | 9.4 | 28.3 |

![Feature importance](figures/lgbm_importance.png)
