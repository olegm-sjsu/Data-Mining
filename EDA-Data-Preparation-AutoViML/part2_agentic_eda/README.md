# Part 2 — Agentic Exploratory Data Analysis (`ai-data-science-team`)

An original, executed agentic exploratory data analysis (EDA) of the full **NYC Airbnb Open Data (2019)** dataset (`AB_NYC_2019.csv`, 48,895 rows × 16 columns) using the official [`business-science/ai-data-science-team`](https://github.com/business-science/ai-data-science-team) package (`v0.0.0.9017`), paired with independent pandas/matplotlib validation and automated numerical claim verification.

**Recording:** [Ten-minute video script](VIDEO_SCRIPT.md) with read-aloud narration, screen cues, and demo commands.

| Deliverable | Path | Description |
| --- | --- | --- |
| Executed notebook | [01_airbnb_agentic_eda.ipynb](notebooks/01_airbnb_agentic_eda.ipynb) | End-to-end executed analysis with original prompts, tool traces, embedded plots, independent checks, and claim audit |
| HTML export | [01_airbnb_agentic_eda.html](artifacts/01_airbnb_agentic_eda.html) | Standalone rendered notebook report |
| Interactive Plotly chart | [agent_viz_price_borough_roomtype.html](artifacts/figures/agent_viz_price_borough_roomtype.html) | Interactive figure produced by `DataVisualizationAgent` inside its sandboxed subprocess |
| Results summary | [RESULTS.md](artifacts/RESULTS.md) | Concise verified metrics, tables, and documented caveats |
| Walkthrough & Q&A | [EXPLANATION_GUIDE.md](EXPLANATION_GUIDE.md) | Study guide explaining the agentic workflow, validation findings, and limitations |

## Selected Framework & Architecture

This analysis imports and runs two official LangGraph agents from PyPI `ai-data-science-team==0.0.0.9017` without copying upstream source code:

1. **`EDAToolsAgent`** (`ai_data_science_team.ds_agents.EDAToolsAgent`): LangGraph ReAct tool-calling agent executing `explain_data`, `visualize_missing` (full 48,895 rows via `missingno`), and `describe_dataset`. Optional or local-server tools (`generate_correlation_funnel`, `generate_sweetviz_report`, `generate_dtale_report`) were intentionally not invoked.
2. **`DataVisualizationAgent`** (`ai_data_science_team.agents.DataVisualizationAgent`): LangGraph code-generation and sandboxed execution agent (`bypass_recommended_steps=True`) that writes a `data_visualization(data_raw)` Plotly function and runs it inside `ai-data-science-team`'s restricted subprocess sandbox (`run_code_sandboxed_subprocess`) with automated chart-type checks.

### External-Agent Model Bridge & Reproducible Replay

To connect the official LangChain/LangGraph agents to an external agent, [`src/external_agent_bridge.py`](src/external_agent_bridge.py) implements a lightweight LangChain `BaseChatModel` (`ExternalAgentChatModel`) supporting two explicitly labeled modes:

- **Live external-agent mode (`--mode live`, recorded as `live_external_agent`):** On each LangChain model turn, the bridge serializes incoming messages and bound tool schemas to an ignored local exchange folder (`local_exchange/`), waits for the external agent's structured `AIMessage` / tool-call response JSON, returns it into LangGraph so the official Python tools run on the real dataset, and records the model-facing request/response trace in `artifacts/agent_traces/*_trace.json`.
- **Verified deterministic replay (`--mode replay`, recorded as `recorded_replay`):** Used by default when re-executing the notebook or CLI offline. The **real official `EDAToolsAgent` and `DataVisualizationAgent` graphs, real EDA tools (`explain_data`, `visualize_missing`, `describe_dataset`), and real sandboxed Plotly subprocess execute live on the full 48,895-row dataset**, while model chat turns are replayed from the recorded live traces. Every replay turn checks a SHA-256 request fingerprint over the normalized incoming messages and tool names so any prompt or dataset change fails fast. Replay is explicitly labeled and never represented as fresh live inference.

## Dataset Provenance (Reusing Part 1 Raw Data)

- **Dataset:** [New York City Airbnb Open Data on Kaggle](https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data), member `AB_NYC_2019.csv`.
- **Archive reuse & checksum:** [`src/data_source.py`](src/data_source.py) reuses Part 1's raw archive at `../data/raw/airbnb.zip` (falling back to the public Kaggle download endpoint if absent) and verifies the exact SHA-256 digest `b81bc9808ceaad9a95c8d05501f2a62dcc7d576d412489abc651edd5fa8945ee` before reading.
- **Scope:** Full-dataset raw EDA (`48,895` rows × `16` columns) with **no imputation, no row dropping, no target transformation, and no machine learning**. Every zoomed axis range or color-scale cap is explicitly annotated on the figure and in captions. The analysis uses a separate environment from Part 1.

## Summary of Findings & Independent Checks

- **Schema & Part 1 parity:** `48,895` rows × `16` columns, `0` duplicate rows, `48,895` unique listing IDs, `37,457` unique hosts, `5` boroughs, `221` neighbourhoods, `3` room types — matching Part 1's raw snapshot audit.
- **Extreme right skew & edge cases in `price`:** Median `\$106` (IQR `\$69–\$175`) vs. mean `\$152.72` (std `\$240.15`, skewness `19.12`, excess kurtosis `585.67`); `1,044` listings (`2.14%`) exceed `\$500` up to `\$10,000`, `298` (`0.61%`) are `>= \$1,000`, and `11` (`0.0225%`) are listed at `\$0`. Diagnostic `log1p(price)` reduces skewness to `0.55`.
- **Borough × room-type price hierarchy:** Manhattan (`\$150` median; `\$191` entire home) and Brooklyn (`\$90` median; `\$145` entire home) account for **85.42%** of all listings; Queens (`\$75`), Staten Island (`\$75`, only `373` rows total and `9` shared rooms), and Bronx (`\$65`) follow.
- **Exact structural missingness:** `last_review.isna()`, `reviews_per_month.isna()`, and `number_of_reviews == 0` identify the exact same **10,052 rows** (`20.56%`, `0` discrepancies). Missing review rates climb from **13.09%** in the lowest listing-ID quintile (Q1) to **37.56%** in the highest quintile (Q5), consistent with the bottom-heavy band in `missingno`'s matrix plot. Unreviewed listings advertise higher prices (median `\$120` vs. `\$101`) and have far lower availability (median `6` vs. `55` days; `48.20%` vs. `32.66%` at zero availability).
- **Rank vs. linear relationships:** Pearson and Spearman measure different associations (`price` vs. `longitude`: `r = -0.15` vs. Spearman `rho = -0.44`; `calculated_host_listings_count` vs. `availability_365`: `r = 0.23` vs. `rho = 0.41`; `number_of_reviews` vs. `reviews_per_month`: `r = 0.55` vs. `rho = 0.71`).
- **Claim verification:** All numerical claims from `EDAToolsAgent` and `DataVisualizationAgent` passed automated verification (`artifacts/tables/val_claim_verification.csv`) with **0 mismatches**, while explicitly documenting rounding notes, a visual-audit fix for Plotly MathJax title rendering (`$0–$500` -> `0–500 USD`), and upstream `ai-data-science-team==0.0.0.9017` quirks.

## Reproduce Locally

Create an isolated Python 3.12 virtual environment inside `part2_agentic_eda/` (leaving Part 1's environment untouched). No API keys, credentials, or local LLM weights are needed to reproduce the full replay run, notebook execution, independent validation, and verification suite.

With [uv](https://docs.astral.sh/uv/):

```bash
cd EDA-Data-Preparation-AutoViML/part2_agentic_eda
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
PYTHONPATH=. .venv/bin/python -m src.agent_runner --mode replay --agent all
PYTHONPATH=. .venv/bin/python -m src.validation
PYTHONPATH=. .venv/bin/python -m src.execute_notebook
PYTHONPATH=. .venv/bin/python -m src.verify_part2
```

Use an empty exchange folder for a fresh live session; stale response files are rejected. Archive or clear previous files under `local_exchange/` before restarting.

To run a fresh live external-agent exchange session (writing turn requests to ignored `local_exchange/<agent>/req_NNN.json` and awaiting matching `resp_NNN.json` files):

```bash
PYTHONPATH=. .venv/bin/python -m src.agent_runner --mode live --agent all
```

### Environment & Dependency Notes

- [`requirements.txt`](requirements.txt) pins the portable core stack tested on Python 3.12 (`ai-data-science-team==0.0.0.9017`, `pandas==2.2.3`, `numpy==1.26.4`, `matplotlib==3.9.4`, `seaborn==0.13.2`, `missingno==0.5.2`, `plotly==5.24.1`, `kaleido==0.2.1`, `tabulate==0.9.0`, `nbclient==0.10.2`, `nbformat==5.10.4`, `ipykernel==6.29.5`, `nbconvert==7.16.6`). Heavy optional extras (`h2o`, `mlflow`, `pytimetk`, `sweetviz`) are omitted.
- `plotly==5.24.1` is pinned alongside `kaleido==0.2.1` so static PNG export works offline without requiring Chromium/Kaleido v1+.
- [`requirements-lock.txt`](requirements-lock.txt) records the complete tested macOS environment freeze.

## Repository Layout

- `notebooks/01_airbnb_agentic_eda.ipynb`: Executed Part 2 notebook with embedded figures and claim checks.
- `src/data_source.py`: SHA-256 verified loader reusing Part 1's raw archive (with public fallback download).
- `src/external_agent_bridge.py`: LangChain `BaseChatModel` bridge supporting live file-exchange turns and SHA-256 fingerprint-verified replay.
- `src/agent_runner.py`: Official `EDAToolsAgent` and `DataVisualizationAgent` runner and artifact extractor.
- `src/validation.py`: Independent pandas/matplotlib/seaborn deep-dive audits and automated claim verification.
- `src/build_notebook.py` & `src/execute_notebook.py`: Notebook builder and fail-fast `nbclient` executor + HTML exporter.
- `src/verify_part2.py`: End-to-end artifact, checksum, replay-fingerprint, notebook, and claim verifier.
- `artifacts/`: Recorded live traces, agent summaries, generated sandbox code, CSV tables, PNG/HTML figures, executed HTML report, and `RESULTS.md`.
- `.gitignore`: Excludes `.venv/`, caches, `local_exchange/`, raw data archives, logs, and model weights while tracking recorded prompts, traces, tables, figures, and executed notebooks.

Listing IDs are an ordering variable, not verified creation dates. Review-field nulls exactly align with zero recorded reviews in this snapshot, but this does not prove a missing-data mechanism or absence of bookings. Availability can reflect owner blocks as well as bookings. Correlations do not identify causal effects.
