# Part 1 video script

## Recording setup

**Target:** 10:00. Read only the quoted narration. The ten sections are one-minute checkpoints; use the remaining seconds in each section to point at the code or chart. Aim for a clear, conversational pace, roughly 150–165 words per minute. Rehearse once with a timer; exact duration depends on your delivery.

The narration is approximately **1,440 words**: about nine minutes at 160 words per minute, leaving about one minute total for clicking, pointing, command output, and the final hold.

**Style:** Like the earlier walkthroughs: show the repository, explain the important code, demonstrate the workflow, interpret the outputs, and finish with the deliverables. Do not read every source line aloud.

Before recording, open these in order:

1. [GitHub assignment directory](https://github.com/olegm-sjsu/Data-Mining/tree/main/EDA-Data-Preparation-AutoViML).
2. `notebooks/01_airbnb_tabular.ipynb` and `notebooks/02_household_power_timeseries.ipynb` in your notebook viewer/editor, with their saved outputs visible.
3. `src/common.py` in the editor, using Find to jump to the function named in each cue.
4. The two HTML reports, if scrolling them is easier: `artifacts/01_airbnb_tabular.html` and `artifacts/02_household_power_timeseries.html`.
5. A terminal already inside `Data-Mining/EDA-Data-Preparation-AutoViML`.

**Commands to have ready:** The first demonstrates verification quickly. The other commands genuinely rerun training, so run them before recording or cut the waiting time; say when you are showing saved execution results.

```bash
.venv/bin/python src/verify_artifacts.py
.venv/bin/python src/execute_notebooks.py 01_airbnb_tabular.ipynb
.venv/bin/python src/execute_notebooks.py 02_household_power_timeseries.ipynb
```

## 0:00 to 1:00 — Introduction and repository journey

**Show the GitHub assignment README. Point at the two notebook links, `src/`, `artifacts/`, and `requirements.txt`. Open the Airbnb notebook.**

> "Hey, I'm Oleg, and this is Part One of my CMPE 255 data preparation assignment. I worked with two datasets: New York City Airbnb listings for mixed tabular data, and household electricity measurements for a time series. The goal was to understand each dataset, prepare it carefully, and compare machine learning models using AutoViML.
>
> Everything is organized in this GitHub directory. These two notebooks contain the executed code and its outputs. The source folder contains the shared processing functions, and the artifacts folder contains the charts, audits, predictions, and evaluation tables.
>
> The user journey starts here: follow the README to install the pinned Python environment, open either notebook, and work through the analysis in order. You can also use the execution commands to regenerate the results. I'm showing the saved executed notebooks during this walkthrough, then I'll demonstrate the verification command at the end."

## 1:00 to 2:00 — Airbnb question and EDA before cleaning

**Show the Airbnb notebook's raw audit, price histograms, borough/room-type plots, and geographic scatter. Briefly show `download()` and `profile()` in `src/common.py`.**

> "For Airbnb, the question is how accurately I can estimate the advertised nightly price of an existing listing. The raw file contains forty-eight thousand, eight hundred ninety-five listings. It mixes categories, coordinates, counts, text, dates, and identifiers, which makes it useful for demonstrating different preparation steps.
>
> Before cleaning, I inspect the schema, missing values, duplicates, distributions, and relationships. The automated profile gives broad coverage, while these manual plots help explain the decisions. Prices have a long right tail, so a few expensive listings can dominate squared error. Borough and room type also show clear differences, although those relationships are descriptive.
>
> The download function verifies a SHA-256 checksum, so a changed source file cannot silently enter the experiment. One important missing-data pattern is review history: a missing review date often goes together with zero recorded reviews. That needs a different interpretation from an accidentally missing numeric measurement."

## 2:00 to 3:00 — Airbnb splitting, cleaning, and features

**Show the notebook's host-group split, `clean()`, and `features()` cells. Point at `TRAIN_CAP = 6000`, `has_reviews`, `days_since_review`, and `np.log1p`.**

> "This split separates hosts, rather than randomly separating individual listings. A host can have several similar properties, so letting the same host appear in training and testing could make the result look easier than it really is.
>
> Cleaning uses explicit domain rules. I remove nonpositive prices and invalid values, with a table recording how many rows each rule removes. Large valid prices remain; I don't remove expensive test listings just to improve the score.
>
> For features, I convert the review date into a review-age value, add a has-reviews flag, and use listing-name length instead of feeding names directly into the model. A missing review age stays missing for later imputation. No-review listings get a zero review rate.
>
> I fit the target on a log-one-plus-price scale, then convert predictions back to dollars for evaluation. EDA uses the full training partition, while expensive modeling uses a reproducible six-thousand-row training sample."

## 3:00 to 4:00 — Shared imputation and encoding code

**Open `src/common.py`, find `prepare_partitions()`, and highlight this excerpt. Then point to `varying` and `RobustScaler`.**

```python
numeric = Pipeline([("impute", SimpleImputer(
    strategy="median", add_indicator=True, keep_empty_features=True))])

arrays = [preprocessor.fit_transform(train),
          preprocessor.transform(valid),
          preprocessor.transform(test)]
```

> "Both notebooks use this shared preparation function. For numeric columns, the imputer learns training medians and adds missingness indicators. Those indicators let the model distinguish an observed value from a value that needed filling.
>
> Categories use an explicit missing level and one-hot encoding. Rare categories are pooled based on their frequency in training, and unseen evaluation categories have a defined encoding.
>
> The key distinction is visible in these three calls. Training uses fit-transform; validation and test use transform only. Their values don't influence the fitted medians or category vocabulary. Training-only constant columns are removed as well.
>
> Robust scaling then uses medians and interquartile ranges for the distance-based analysis. Without scaling, large numeric ranges could dominate similarities. This entire sequence is learned from training data, and the same fitted transformations are applied to the other partitions. That boundary is central to preventing data leakage."

## 4:00 to 5:00 — Clustering, anomalies, and feature selection

**Show the K-means loop, Isolation Forest, and mutual-information code. Switch to the clustering-selection figure, cluster profiles, and anomaly audit.**

```python
for k in range(2, 7):
    km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(scaled[0])

detector = IsolationForest(n_estimators=200, contamination=0.01,
                           random_state=SEED, n_jobs=2)
detector.fit(scaled[0])
```

> "K-means compares two through six clusters, and I select the best training silhouette score. Cluster membership becomes candidate one-hot features, because cluster numbers themselves don't have a meaningful order.
>
> A high score still needs interpretation. For Airbnb, the selected split mostly isolates a small group with large host portfolios. That doesn't automatically mean I discovered balanced customer or market segments.
>
> Isolation Forest flags unusual predictor combinations using a predeclared one-percent contamination setting. It removes sixty Airbnb training rows, while all flagged validation and test rows remain in evaluation. Unusual does not necessarily mean incorrect, so I also compare a manual model with and without removal.
>
> Finally, mutual information ranks candidate features against the training target, retaining at most twenty-four. AutoViML performs additional feature reduction later. The selected-feature table makes these choices inspectable instead of hiding them inside a single training call."

## 5:00 to 6:00 — Time-series EDA and measurement quality

**Switch to the electricity notebook. Show the raw timestamp parsing, chronological boundaries, coverage chart, seasonality plots, and daily cleaning audit.**

> "The second dataset changes the problem. Here, I'm forecasting tomorrow's average household power from information available through today. The source contains minute measurements over almost four years, and the same dataset is available on Kaggle and from its original UCI archive.
>
> I explicitly parse day-month-year dates and recognize missing measurement markers. The EDA examines temporal gaps, daily coverage, monthly patterns, weekday behavior, and autocorrelation.
>
> Minute readings are aggregated into daily means. A day needs at least ninety-five percent observed active-power measurements to provide a label. Lower-coverage days remain in the calendar, but are excluded as training or evaluation targets. Missing targets are never imputed.
>
> The target's units are average kilowatts, not daily kilowatt-hours. Chronological training, validation, and test blocks replace the Airbnb host-group split. Keeping the daily calendar intact matters, because dropping gaps first would change what a one-day lag means."

## 6:00 to 7:00 — Past-only features and leakage check

**Show `make_features()` in the electricity notebook and the future-mutation test immediately below it. Point at shift-before-roll.**

```python
prior = power.shift(1)
rolling = prior.rolling(window, min_periods=max(3, window // 2))
x[f"power_mean_{window}"] = rolling.mean()

pd.testing.assert_frame_equal(
    all_features.loc[:probe_day], rebuilt.loc[:probe_day])
```

> "This is the most important time-series code. Power lags and previous-day sensor summaries provide historical information. Calendar features describe the forecast day and are already known in advance.
>
> Notice that shifting happens before rolling. The trailing average for tomorrow must stop at today's observation. Including tomorrow's measurement inside its own rolling average would leak the answer.
>
> Short gaps in historical predictor summaries can be forward-filled for at most three days. Remaining feature gaps use the training-fitted imputer. That doesn't mean missing target labels are filled.
>
> I also check the feature contract directly: replace measurements from a selected day onward with an extreme value, rebuild the features, and verify that every feature through that day stays unchanged.
>
> Evaluation simulates rolling one-day-ahead use. Actual observations become available for later lag features, but the model stays frozen. This is different from predicting the entire test period from one starting date."

## 7:00 to 8:00 — Actual AutoViML calls

**Find `train_autoviml()` in `src/common.py`. Show the flag mapping, the real call, prediction-parity assertion, and one saved model metadata file.**

```python
flags = {"linear": None, "forest": False, "xgboost": True}

result = Auto_ViML(
    train=train, target="target_value", test=valid,
    hyper_param="RS", feature_reduction=True,
    scoring_parameter="neg_mean_absolute_error",
    Boosting_Flag=flags[family], verbose=0,
)
```

> "These are actual AutoViML calls, with three model families for each dataset: linear, forest, and XGBoost. Randomized search tunes configurations, and the package also performs feature reduction. The metadata records the estimator and parameters actually returned.
>
> Here, AutoViML's argument named test receives our unlabeled validation predictors. It does not receive the final held-out test set during model selection. I choose the winning family using external validation mean absolute error.
>
> The adapter also handles scaling. AutoViML returns an estimator, but its prediction inputs were scaled internally. I recover the training-fitted scaler and require agreement with native validation predictions before using that adapter for final testing.
>
> One limitation is that AutoViML's internal splits aren't host-aware or time-aware. Its internal scores are tuning diagnostics; the separate host-group and chronological validation and test results are the meaningful external evaluations here."

## 8:00 to 9:00 — Results and honest interpretation

**Show each notebook's validation-comparison chart and final test table. Then show Airbnb residuals and the electricity forecast-over-time figure.**

> "These charts compare the AutoViML families with simple references. Mean absolute error is the average absolute mistake in the original units. Root mean squared error gives more weight to large mistakes, which is especially relevant for the expensive Airbnb tail.
>
> The selected Airbnb AutoViML family is XGBoost, with test mean absolute error of about sixty dollars and thirty-five cents per night. The manual gradient-boosting baseline performs slightly better, and the much larger root mean squared error shows that some expensive listings remain difficult.
>
> For electricity, the selected AutoViML model is a random forest, with test mean absolute error around zero point one six nine kilowatts. The forecast plot shows the overall pattern as well as missed spikes.
>
> Anomaly removal also didn't improve the fixed-feature manual comparison on validation. That's a useful result: neither automatic complexity nor deleting unusual rows guarantees better generalization. The limitations stay visible alongside the results."

## 9:00 to 10:00 — Verification journey and close

**Run `.venv/bin/python src/verify_artifacts.py`. Point to the passing checks. Return to the README reproduction commands and `artifacts/RESULTS.md`. Finish on the repository.**

> "To finish the user journey, I'll run the artifact verifier from the assignment directory. It checks that the notebooks were executed without errors, confirms the actual AutoViML model metadata and prediction-parity checks, and recomputes the selected model's test metrics from its saved predictions.
>
> It also checks the split boundaries, feature matrices, anomaly-removal counts, figures, and electricity label coverage. When the downloaded Airbnb archive is present, it independently checks that hosts don't cross partitions.
>
> The README provides the commands to rerun both complete notebooks. Those runs regenerate the outputs; the verifier checks their consistency afterward. The results report and explanation guide explain the decisions and limitations in one place.
>
> So Part One includes both tabular and time-series EDA, documented data preparation, clustering and anomaly handling, feature selection, and actual AutoViML comparisons. The executed notebooks, source code, and supporting artifacts are all linked in GitHub. Thanks for watching."

## Recording finish

Hold the repository screen through 10:00. Stop the recording after the last sentence and that brief hold. If a rehearsal runs long, shorten transitions or cursor movement; keep both datasets, the AutoViML call, leakage explanation, and final verification.
