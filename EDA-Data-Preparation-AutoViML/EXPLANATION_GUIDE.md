# Explaining the assignment

Use this as a study guide. Read the executed values and plots before presenting; it is not a claim that you performed work independently of AI.

## A concise walkthrough

“I chose Airbnb for mixed tabular data and household electricity for a time series. I audited the raw files first, then used training data for detailed EDA. Airbnb has missing review history, different room types, locations, listing text and highly skewed prices. Electricity has missing measurements, partial days, seasonality and serial dependence.

“For Airbnb, I separated hosts across train, validation and test so the same host could not make the score artificially easy. For electricity, I used chronological intervals and predicted one day ahead from past observations. I built date/text/count features for Airbnb and past-only lag, rolling and calendar features for electricity.

“I fitted imputation, category encoding and scaling on training only. K-means compared several cluster counts and described groups of similar observations. Isolation Forest flagged unusual predictor combinations; I removed only flagged training rows and compared removal with keeping them. Mutual information selected candidate features, and AutoViML also reduced features.

“I ran three actual AutoViML families: linear, forest and XGBoost. I chose the best AutoViML family on external validation MAE and evaluated it once on the held-out test period or hosts. I compared it with simple baselines. AutoViML’s internal random splits are not appropriate final evidence for forecasting, so I report the independent chronological test score. The executed notebooks, plots, audits, model logs and code are in GitHub.”

## Questions to be ready for

**What is EDA?** Exploring data before deciding how to transform or model it: types, missingness, ranges, distribution shapes, category representation, relationships and anomalies. Automated tables provide broad coverage; manual plots connect that coverage to decisions.

**Why did you not fill every missing value with zero?** Zero is a real value. A listing with no reviews can legitimately have a zero review rate, but an unknown last-review age is not zero days. Missing electricity measurements do not mean no consumption. Numeric medians and explicit missingness indicators preserve this distinction.

**What is leakage?** Information that would not be available when making a prediction enters training, feature construction or model selection. Examples here include sharing a host between partitions, fitting a median on all data, using day-t current to forecast day-t power, or including the current day inside its own rolling average.

**How did you check time leakage?** The feature function shifts measurements before rolling. An executable check overwrites all sensor values from a chosen day onward and verifies that every feature through that day is unchanged. A separate check verifies that lag columns equal the exact shifted historical series.

**Why can test observations appear in later lag features?** The experiment simulates daily use: by tomorrow, today’s measurement is known. The model parameters remain frozen. A forecast made once for the entire test interval would require a different method; the notebook explicitly does not claim that experiment.

**Why aggregate minutes to daily means?** The prediction question is daily average power. Aggregation reduces computational cost and high-frequency variation. A 95% observation-coverage rule prevents outages and partial days from silently producing poor labels. The result is measured in kW, not total daily kWh.

**What happened to missing time-series targets?** They were never imputed. Days below the coverage threshold were excluded as labels but retained in the calendar before shifts. Otherwise a “one-day lag” could incorrectly jump across several days. Short gaps in historical predictor summaries were forward-filled for at most three days, with remaining gaps handled by training-fitted imputation.

**What does a cluster mean?** A group of observations close in the scaled predictor space. The cluster number is only a label, so membership becomes one-hot features. The training-only silhouette comparison chooses among k=2…6; it does not prove that the chosen count is a uniquely correct segmentation.

**Are anomalies necessarily bad?** No. Isolation Forest identifies uncommon feature combinations. A valid luxury listing or unusual usage day may be flagged. Only 1% of training rows are removed under a predeclared sensitivity experiment, and unusual validation/test rows remain. The manual HGB comparison reports whether removal helped on validation while holding the selected features fixed.

**Why do feature selection?** It can remove uninformative or redundant inputs, reduce model cost and improve interpretability. Mutual information estimates dependence on the target without requiring a straight-line relationship. It can be noisy and miss interactions; selection is not causal discovery. The selected set is learned only from training labels.

**Where exactly is AutoViML used?** `src/common.py`, function `train_autoviml`, imports and calls `Auto_ViML` once per family. The notebook shows the loop. Original logs, actual estimator classes, chosen features and parameters are saved under `artifacts/airbnb/` and `artifacts/power/`. The HGB and naive models are manual baselines, explicitly labeled separately.

**How do you know test predictions were scaled correctly?** AutoViML scales its model inputs internally but returns a bare estimator. The adapter recovers the training-fitted MinMax scaler, checks retained feature values, and requires numerical agreement with native AutoViML validation predictions before using that adapter on test.

**What do the metrics mean?** MAE is average absolute error in dollars or kW. RMSE weights large mistakes more strongly. R² measures improvement in squared error over the test mean; it can be negative. Airbnb uses a log target during fitting, but reported price errors are converted back to dollars.

**Why might AutoML lose to a simple baseline?** More complexity does not guarantee better generalization. A limited dataset, noise, changing patterns, or a useful seasonal rule can favor simple methods. The notebooks report that outcome honestly when it happens.

**What are the main limits?** One external split per dataset, a 6,000-row Airbnb training cap, only one household, approximate daily labels at 95% coverage, and AutoViML’s non-grouped/non-temporal internal splits. No confidence interval, repeated outer backtest, deployment or causal inference was performed.

## Before submitting

Open both notebooks in GitHub and confirm the plots and final results render. Read `artifacts/RESULTS.md`, name the winning AutoViML family for each dataset, quote its test MAE with the correct units, and explain at least one limitation. Use the assignment directory URL in the README as the submission link.
