# Results from the executed notebooks

Generated from the saved metric, cleaning and selection artifacts by `src/summarize_results.py`. Model selection uses external validation MAE; the test table contains only the selected AutoViML family and predeclared references.

## NYC Airbnb advertised nightly price

Error units: **USD per night**. The validation-selected AutoViML family is **xgboost**. The best validation candidate including manual baselines is **HGB_keep_anomalies**.

### External validation

| model | estimator | MAE | RMSE | R2 |
| --- | --- | --- | --- | --- |
| HGB_keep_anomalies | HistGradientBoostingRegressor | 59.6076 | 206.8963 | 0.1466 |
| HGB_remove_anomalies | HistGradientBoostingRegressor | 59.9000 | 207.3361 | 0.1430 |
| AutoViML_xgboost | XGBRegressor | 60.7357 | 209.3705 | 0.1261 |
| AutoViML_forest | RandomForestRegressor | 61.8433 | 212.8991 | 0.0964 |
| AutoViML_linear | LinearSVR | 63.7201 | 212.5107 | 0.0997 |
| Median_baseline | Median | 84.7844 | 228.6921 | -0.0427 |

### Held-out test

| model | MAE | RMSE | R2 |
| --- | --- | --- | --- |
| AutoViML_xgboost | 60.3505 | 230.3512 | 0.1029 |
| Median_baseline | 84.4497 | 247.6087 | -0.0365 |
| HGB_keep_anomalies | 59.8574 | 230.3011 | 0.1033 |

K-means selected **k=2**. Manual selection retained **24** candidate features. Isolation Forest removed **60** training rows; no validation or test anomalies were removed.

In the fixed-feature manual HGB sensitivity comparison, removal changed validation MAE by **+0.2924 USD per night** (negative is an improvement). This is not a full preprocessing re-selection ablation.

The raw dataset has 48,895 rows. EDA uses all training hosts; expensive modeling uses 6,000 sampled training rows before anomaly removal. Prices are fitted on log1p scale and evaluated in dollars. Large valid prices remain in test, so RMSE reveals substantial tail risk. This is a 2019 snapshot of existing listings, not a current-market or new-listing forecast.

## One-day-ahead household daily mean power

Error units: **kW**. The validation-selected AutoViML family is **forest**. The best validation candidate including manual baselines is **AutoViML_forest**.

### External validation

| model | estimator | MAE | RMSE | R2 |
| --- | --- | --- | --- | --- |
| AutoViML_forest | RandomForestRegressor | 0.1793 | 0.2234 | 0.6282 |
| HGB_keep_anomalies | HistGradientBoostingRegressor | 0.1828 | 0.2312 | 0.6018 |
| AutoViML_xgboost | XGBRegressor | 0.1841 | 0.2311 | 0.6023 |
| HGB_remove_anomalies | HistGradientBoostingRegressor | 0.1855 | 0.2320 | 0.5991 |
| AutoViML_linear | LinearSVR | 0.1914 | 0.2510 | 0.5308 |
| Seasonal_naive_week | Seasonal_naive_week | 0.2211 | 0.2822 | 0.4069 |
| Naive_yesterday | Naive_yesterday | 0.2416 | 0.3107 | 0.2809 |
| Median_baseline | Median | 0.3010 | 0.3707 | -0.0235 |

### Held-out test

| model | MAE | RMSE | R2 |
| --- | --- | --- | --- |
| AutoViML_forest | 0.1687 | 0.2267 | 0.4505 |
| Median_baseline | 0.2519 | 0.3241 | -0.1230 |
| HGB_keep_anomalies | 0.1812 | 0.2385 | 0.3919 |
| Naive_yesterday | 0.1998 | 0.2791 | 0.1670 |
| Seasonal_naive_week | 0.2413 | 0.3272 | -0.1450 |

K-means selected **k=2**. Manual selection retained **24** candidate features. Isolation Forest removed **9** training rows; no validation or test anomalies were removed.

In the fixed-feature manual HGB sensitivity comparison, removal changed validation MAE by **+0.0027 kW** (negative is an improvement). This is not a full preprocessing re-selection ablation.

### Calendar and label-quality audit

| partition | calendar_days | low_coverage_target_days | warmup_valid_target_days | retained_labeled_days |
| --- | --- | --- | --- | --- |
| train | 865 | 5 | 27 | 833 |
| validation | 288 | 7 | 0 | 281 |
| test | 289 | 13 | 0 | 276 |

Daily targets require at least 95% measured minutes; they are observed means, not imputed labels. The past-only feature mutation check and exact lag checks passed. Test forecasts use actual observations through the previous day as they arrive, without retraining. A multi-month forecast from a single origin was not evaluated.

## Interpretation limits

AutoViML's internal random regression holdout and repeated CV are not host-group-aware or time-aware. Preprocessing also precedes those inner folds, so internal scores are tuning diagnostics. The reported external splits are independent, but only one split was run for each dataset. No confidence intervals or nested rolling backtests were computed. The 1% anomaly setting is experimental, not a known measurement-error rate. Results do not establish causation or population-wide household performance.

The notebooks contain the supporting distribution, relationship, cluster-selection, feature-selection, validation-comparison and residual plots. The electricity notebook also plots the test forecast over time.
