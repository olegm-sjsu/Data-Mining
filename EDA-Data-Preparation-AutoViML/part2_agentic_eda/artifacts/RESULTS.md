# Part 2 Measured Results & Validation Summary

Generated directly from the executed official `ai-data-science-team==0.0.0.9017` runs (`EDAToolsAgent` and `DataVisualizationAgent`) and independent pandas/matplotlib checks on the full unmodified NYC Airbnb 2019 dataset (`AB_NYC_2019.csv`).

## 1. Dataset Provenance & Integrity

- **Source:** [New York City Airbnb Open Data (2019)](https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data), archive member `AB_NYC_2019.csv` (reused from Part 1's `../data/raw/airbnb.zip`).
- **Verified SHA-256:** `b81bc9808ceaad9a95c8d05501f2a62dcc7d576d412489abc651edd5fa8945ee`
- **Raw dimensions:** `48,895` rows × `16` columns (`7` `int64`, `3` `float64`, `6` `object`), `0` duplicate rows, `0` duplicate listing IDs, `37,457` unique hosts (`host_id`), `5` boroughs, `221` neighbourhoods, `3` room types.
- **Data policy:** Full raw dataset preserved intact (no imputation, no row drops, no target transformation during EDA). All display zoom caps are labeled.

## 2. Official Agent Execution Summary (`ai-data-science-team==0.0.0.9017`)

| Agent | Live Recording | Notebook Replay | Tools / Sandbox Executed | Key Saved Artifacts |
| --- | --- | --- | --- | --- |
| `EDAToolsAgent` | 4 live external-agent turns (`artifacts/agent_traces/eda_tools_agent_trace.json`) | Verified replay (`4/4` SHA-256 request fingerprints matched) | `explain_data(n_sample=10, skip_stats=False)`, `visualize_missing()` (full 48,895 rows), `describe_dataset()` | `eda_agent_describe_dataset.csv`, `eda_agent_missing_{matrix,bar,heatmap}.png`, `eda_agent_explain_data_output.txt` |
| `DataVisualizationAgent` | 1 live external-agent turn (`artifacts/agent_traces/data_visualization_agent_trace.json`) | Verified replay (`1/1` SHA-256 request fingerprint matched) | Sandboxed subprocess (`run_code_sandboxed_subprocess`) executing `data_visualization(data_raw)` -> 3 Plotly box traces, `warning=None` | `data_visualization_generated.py`, `agent_viz_price_borough_roomtype.{html,png}` |

Optional or server-opening tools (`generate_correlation_funnel`, `generate_sweetviz_report`, `generate_dtale_report`) were intentionally not invoked.

## 3. Core Grounded EDA Findings (Full 48,895 Rows)

### Price Distribution & Operational Edge Cases
- **Nightly `price` (USD):** min `0`, p25 `69`, median `106`, p75 `175`, p90 `269`, p95 `355`, p99 `799`, max `10,000`; mean `152.72`, std `240.15`, skewness `19.12`, excess kurtosis `585.67`. Diagnostic `log1p(price)` skewness drops to `0.55`.
- **Extreme & zero-price counts:** `11` listings (`0.0225%`) at `0` USD; `1,044` listings (`2.14%`) above `500` USD; `298` listings (`0.61%`) at or above `1,000` USD; `3` listings at `10,000` USD.
- **`minimum_nights`:** median `3`, IQR `1–5`, mean `7.03`, max `1,250`; `747` listings (`1.53%`) exceed `30` nights and `14` exceed `365` nights.
- **`availability_365`:** median `45`, IQR `0–227`, mean `112.78`; `17,533` listings (`35.86%`) have `availability_365 == 0` and `1,295` (`2.65%`) have `availability_365 == 365`.
- **Host portfolio concentration:** `32,303` listings (`66.07%`) belong to single-listing hosts (`calculated_host_listings_count == 1`), while `3,177` listings (`6.50%`) belong to operators with `10+` listings (led by `Sonder (NYC)` with `327` listings and `Blueground` with `232`).

### Borough & Room-Type Price Summary

| Borough | Listings | Share (%) | Median Price (USD) | Mean Price (USD) | IQR (USD) | Entire home/apt Median | Private room Median | Shared room Median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Manhattan | 21,661 | 44.30 | 150 | 196.88 | 125 | 191 (n=13,199) | 90 (n=7,982) | 69 (n=480) |
| Brooklyn | 20,104 | 41.12 | 90 | 124.38 | 90 | 145 (n=9,559) | 65 (n=10,132) | 36 (n=413) |
| Queens | 5,666 | 11.59 | 75 | 99.52 | 60 | 120 (n=2,096) | 60 (n=3,372) | 37 (n=198) |
| Staten Island | 373 | 0.76 | 75 | 114.81 | 60 | 100 (n=176) | 50 (n=188) | 30 (n=9) |
| Bronx | 1,091 | 2.23 | 65 | 87.50 | 54 | 100 (n=379) | 53.5 (n=652) | 40 (n=60) |

Manhattan and Brooklyn together hold **85.42%** of NYC listings. Sparse cells such as Staten Island `Shared room` (`n = 9`) and Bronx `Shared room` (`n = 60`) have high sampling variance.

### Structural Missingness Audit
- **100% alignment proof:** `last_review.isna()`, `reviews_per_month.isna()`, and `number_of_reviews == 0` select the exact same **10,052 rows** (`20.5583%`, `0` discrepancies across `48,895` rows).
- **Listing-ID ordering effect:** Unreviewed share rises from **13.09%** (`1,280 / 9,779`) in Q1 (lowest listing IDs) to **37.56%** (`3,673 / 9,779`) in Q5 (highest listing IDs), consistent with the dense bottom missingness band in `missingno`'s matrix plot.
- **Reviewed vs. unreviewed contrast:** Unreviewed listings have higher median/mean prices (`$120` / `$192.92` vs. `$101` / `$142.32`), much lower median availability (`6` vs. `55` days), and more zero-availability listings (`48.20%` vs. `32.66%`).
- **Text metadata nulls:** `name` (`16` missing, `0.0327%`) and `host_name` (`21` missing, `0.0429%`) have `0` overlapping rows.

### Numeric Relationships (Pearson vs. Spearman)
- `price` vs. `longitude`: Pearson `r = -0.15` vs. **Spearman `rho = -0.44`** (a stronger rank association; this comparison alone does not identify the effect of outliers or control for borough and room type).
- `number_of_reviews` vs. `reviews_per_month`: Pearson `r = 0.55` vs. **Spearman `rho = 0.71`**.
- `calculated_host_listings_count` vs. `availability_365`: Pearson `r = 0.23` vs. **Spearman `rho = 0.41`**.
- `minimum_nights` vs. `reviews_per_month`: Pearson `r = -0.12` vs. **Spearman `rho = -0.29`**.

## 4. Claim Verification & Documented Caveats

Automated verification (`artifacts/tables/val_claim_verification.csv`) audited `9` claims and framework observations with **`0` numerical mismatches**:
- `6` `VERIFIED` exact numerical matches.
- `1` `VERIFIED_ROUNDING_NOTE` (`explain_data` rounds `0.0429%` -> `0.04%` and `0.0327%` -> `0.03%`).
- `1` `CORRECTED_DURING_VALIDATION` (initial live `DataVisualizationAgent` title used `$0–$500`, triggering Plotly MathJax rendering as `0-`; caught via PNG inspection and fixed in a clean live rerun using explicit `USD` text).
- `1` `FRAMEWORK_LIMITATION_DOCUMENTED` (`ai-data-science-team==0.0.0.9017` LangGraph 1.x `internal_messages` `KeyError`, out-of-band `content_and_artifact` hiding categorical `top`/`freq` and plot pixels from LLM text context, `visualize_missing` `tight_layout()` label clipping & headless `Agg` requirement, and `PYTHONHASHSEED`-dependent `COLUMN ALIASES` set ordering).

Listing IDs are an ordering variable, not verified creation dates. Review-field nulls exactly align with zero recorded reviews in this snapshot, but this does not prove a missing-data mechanism or absence of bookings. Availability can reflect owner blocks as well as bookings. Correlations do not identify causal effects.
