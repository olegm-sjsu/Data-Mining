# Part 1 — EDA, data preparation, and AutoViML

**Part 2:** [Agentic exploratory data analysis with AI Data Science Team](part2_agentic_eda/README.md), including the executed notebook, recorded agent tool calls, interactive chart, and independent validation.

Two original, executed Jupyter notebooks for the tabular and time-series assignment. The notebooks combine automated descriptive audits with manual charts, measured observations, documented preprocessing decisions, clustering, anomaly removal, feature selection, and actual AutoViML training.

**Submission directory:** https://github.com/olegm-sjsu/Data-Mining/tree/main/EDA-Data-Preparation-AutoViML

**Recording scripts:** [Part 1 — ten-minute walkthrough](VIDEO_SCRIPT_PART1.md) · [Part 2 — ten-minute walkthrough](part2_agentic_eda/VIDEO_SCRIPT.md). Each includes read-aloud narration, timed screen actions, code excerpts, and demo commands. YouTube links can be added here after recording and uploading both videos.

| Analysis | Executed notebook | Human-readable export |
|---|---|---|
| NYC Airbnb 2019: advertised nightly-price regression | [01_airbnb_tabular.ipynb](notebooks/01_airbnb_tabular.ipynb) | [HTML](artifacts/01_airbnb_tabular.html) |
| Household electricity: one-day-ahead daily-average-power forecasting | [02_household_power_timeseries.ipynb](notebooks/02_household_power_timeseries.ipynb) | [HTML](artifacts/02_household_power_timeseries.html) |

GitHub renders the saved notebook outputs. Download an HTML export to view it locally. The assignment permits a standalone app, so the verified execution environment is standalone Jupyter on Python 3.12.13; a Colab execution is not claimed.

## Datasets and prediction questions

**Tabular:** [New York City Airbnb Open Data on Kaggle](https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data), `AB_NYC_2019.csv`. Predict the advertised nightly price of an existing listing from a 2019 snapshot. This supplies numeric counts, continuous values, categories, geographic coordinates, dates, text and IDs. Host-separated train/validation/test partitions assess generalization to unseen hosts. All training rows support EDA; a reproducible sample of at most 6,000 training rows supports the CPU-bounded model experiment. Validation and test are not sampled.

**Time series:** [Household Electric Power Consumption on Kaggle](https://www.kaggle.com/datasets/uciml/electric-power-consumption-data-set), downloaded from its [original UCI archive](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption). Attribution: Georges Hebrail and Alice Berard (2006), [DOI 10.24432/C58K54](https://doi.org/10.24432/C58K54), CC BY 4.0. Predict a single household's average power tomorrow using readings through today. Minute readings become daily means, with a 95% sensor-coverage rule. The complete calendar is preserved before creating lags. Approximately 60/20/20 chronological blocks provide train/validation/test intervals. This evaluates rolling one-day-ahead forecasts with observed history, not a single multi-month forecast made at the start of test.

`artifacts/sources.json` records the original URLs, archive members and verified SHA-256 hashes. The download function fails if an upstream archive changes. Raw archives download automatically without credentials and stay under the ignored `data/raw/` directory.

AutoML uses the original [AutoViML package by Ram Seshadri and collaborators](https://github.com/AutoViML/Auto_ViML). Its internal scores, automated plots, and optional ensemble diagnostics are distinct from this project's independent external evaluation. The forest run can report an optional ensemble diagnostic failure while still returning a successfully fitted forest; native prediction parity and final held-out metrics verify the returned estimator used here.

## Assignment coverage

| Requirement | Evidence in both notebooks |
|---|---|
| Detailed EDA before preprocessing | Raw shape/type/null/duplicate audits, descriptive summaries, univariate and multivariate plots, and observations computed from training data |
| Time-series-specific EDA | Calendar gaps, measurement coverage, temporal trend, month/weekday patterns and calendar-lag autocorrelation in notebook 02 |
| Cleaning and imputation | Reason-count cleaning audit; structural missingness handling; train-median numeric imputation, missingness indicators and explicit missing-category handling |
| Clustering | Robust scaling, K-means k=2…6, training-only silhouette comparison, cluster profiles and candidate cluster-membership features |
| Anomaly elimination | Isolation Forest with predeclared 1% contamination; training anomalies removed; validation/test anomalies retained; no-removal sensitivity comparison |
| Feature processing | Encoding, rare-category pooling, text/date/geo/count features; causal lags, shifted rolling statistics and cyclic calendar features |
| Feature selection | Training-only constant removal and mutual-information ranking; AutoViML feature reduction also enabled |
| Various AutoML models using AutoViML | Real `Auto_ViML` calls for linear, forest and XGBoost families, randomized search, actual estimator metadata and full console logs |
| Honest evaluation | Validation-selected family, held-out test scores, simple baselines and residual/group diagnostics |
| Clear explanation | Markdown in each notebook and [EXPLANATION_GUIDE.md](EXPLANATION_GUIDE.md) |
| Executed artifacts in GitHub | Executed `.ipynb`, HTML exports, PNG figures, CSV tables, JSON manifests, package logs and reproducible Python source |

## Reproduce locally

Allow roughly 2 GB of disk space for Python dependencies, downloads, outputs and local models. Runtime depends on CPU and AutoViML's searches. No GPU, Kaggle account, API key, or paid service is needed.

With [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/olegm-sjsu/Data-Mining.git
cd Data-Mining/EDA-Data-Preparation-AutoViML
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python src/execute_notebooks.py
.venv/bin/python src/summarize_results.py
.venv/bin/python src/verify_artifacts.py
```

Or use an existing Python 3.12 installation:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python src/execute_notebooks.py
.venv/bin/python src/summarize_results.py
.venv/bin/python src/verify_artifacts.py
```

For interactive use, start `.venv/bin/jupyter lab` from this directory and select this environment's Python kernel. To execute just one notebook:

```bash
.venv/bin/python src/execute_notebooks.py 01_airbnb_tabular.ipynb
.venv/bin/python src/execute_notebooks.py 02_household_power_timeseries.ipynb
```

`requirements.txt` pins the core compatible environment. AutoViML 0.2.2 retains legacy imports: IPython 9 removes an import it needs, SciPy ≥1.12 removes `scipy.interp`, and Python 3.12 needs setuptools for its `distutils` import. XGBoost is pinned to 1.6.2 because AutoViML specifies an explicit CPU tree updater that conflicts with XGBoost 1.7.6's QuantileDMatrix path. In 1.6.2 the explicit updater takes precedence over the tree-method setting. The tested pins address these without modifying AutoViML's installed source. `requirements-lock.txt` captures the complete tested macOS environment, including platform-specific dependencies; use the portable `requirements.txt` on other platforms. Apple Silicon may need Homebrew `libomp` for XGBoost/LightGBM; it was present on the execution machine.

Colab may use a different Python version and preloaded scientific packages. If porting there, clone the repository, install the pinned requirements in a compatible Python 3.12 runtime, restart the kernel, and run from this assignment directory. Saved standalone execution is sufficient for the stated assignment.

## Files and output policy

- `notebooks/`: both executed analyses, with embedded figures and conclusions.
- `src/common.py`: source download/checksum checks, automated EDA, train-only preparation, AutoViML calls and verified prediction scaling.
- `src/build_notebooks.py`: original notebook source; rebuilding replaces notebooks and clears their outputs. It is **not** required for rerunning the existing notebooks.
- `src/execute_notebooks.py`: fail-fast notebook execution and HTML export, using the active Python environment's kernel.
- `src/verify_artifacts.py`: saved-output, model provenance, split, row-count, and metric checks.
- `artifacts/{airbnb,power}/`: data audits, processed feature matrices, split/selection manifests, clustering/anomaly tables, validation/test metrics, predictions, figures, and original AutoViML logs.
- `artifacts/RESULTS.md`: measured results and limitations from the executed runs.
- Local binary models live under ignored `artifacts/*/models/`; AutoViML's redundant working files are ignored under `autoviml_work/`. Both regenerate on execution. Raw data are excluded for size. No model binaries are necessary to read or assess the executed notebooks.

## Evaluation and limitations

Only training data fit imputation, encoding, robust scaling, clusters, the anomaly detector, or supervised feature selection. Validation MAE selects among AutoViML families. Only the selected AutoViML model is scored on test; no test-label tuning follows. Manual baseline results are separately labeled.

AutoViML's internal regression holdout is randomized and its repeated cross-validation does not respect host groups or chronology. Preprocessing/feature selection also precedes those inner folds. Therefore its internal tuning scores are not presented as unbiased end-to-end estimates. The independent external host-group/chronological blocks are the reported evaluations. A nested group-aware or rolling-origin backtest was not run.

Anomaly flags indicate unusual predictors, not known errors. Large valid Airbnb prices remain in evaluation. Time-series target days with low measurement coverage are excluded by the predeclared label-quality rule and explicitly counted. The observed daily target mean can still contain up to 5% missing minutes. These choices, the Airbnb training cap, and the single-household scope limit the conclusions.

AI helped author code, debug dependencies, and draft explanations. The student should inspect the outputs, understand the choices, and explain them in their own words. The artifacts make the computations and their limits reviewable.
