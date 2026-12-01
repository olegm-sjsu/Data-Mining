"""Build the original Part 2 agentic EDA Jupyter notebook cleanly via nbformat."""

from __future__ import annotations

from pathlib import Path
from typing import List

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

PART2_DIR = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = PART2_DIR / "notebooks" / "01_airbnb_agentic_eda.ipynb"


def build_notebook() -> Path:
    cells: List[nbformat.NotebookNode] = []

    # Title & Overview
    cells.append(
        new_markdown_cell(
            """# Part 2 — Agentic Exploratory Data Analysis with AI Data Science Team

This notebook applies the official [`ai-data-science-team`](https://github.com/business-science/ai-data-science-team) framework (`v0.0.0.9017`) to perform full-dataset exploratory data analysis (EDA) on the unmodified **NYC Airbnb Open Data (2019)** snapshot (`AB_NYC_2019.csv`, 48,895 rows × 16 columns), followed by independent pandas/matplotlib validation and automated numerical claim verification.

## Architecture & Honest Execution Provenance

- **Framework & Official Agents:**
  1. `ai_data_science_team.ds_agents.EDAToolsAgent` (LangGraph ReAct tool-calling agent invoking `explain_data`, `visualize_missing`, and `describe_dataset`).
  2. `ai_data_science_team.agents.DataVisualizationAgent` (LangGraph coding + sandboxed execution agent generating and running a Plotly visualization in an isolated subprocess).
- **External-Agent Model Bridge (`src/external_agent_bridge.py`):**
  A minimal LangChain `BaseChatModel` implementation (`ExternalAgentChatModel`) connects the official framework agents to an external AI agent and records its decisions:
  - **Live session (`--mode live`):** Each LangChain chat turn writes the incoming messages and bound tool schemas to a local ignored exchange folder and waits for the connected external agent's `AIMessage` / tool-call decision, recording every real turn in `artifacts/agent_traces/*_trace.json`.
  - **Deterministic replay (`--mode replay`, active in this notebook):** Re-runs the **actual official `EDAToolsAgent` and `DataVisualizationAgent` LangGraph workflows, Python EDA tools, and sandboxed Plotly subprocess** on the real 48,895-row dataset while replaying the recorded external-agent decisions. At every turn, the bridge verifies a SHA-256 fingerprint over incoming messages and bound tool names so any prompt or dataset drift fails fast.
  - Replay mode is explicitly labeled (`recorded_replay`) and never presented as fresh live inference.
- **Data Integrity Policy:** Raw source archive (`../data/raw/airbnb.zip`) is verified by SHA-256 and kept unmodified. No target transformation, imputation, row removal, or machine learning is performed during raw EDA. Any zoomed axis view or color-scale cap is explicitly labeled."""
        )
    )

    # Setup & Data Provenance
    cells.append(
        new_markdown_cell(
            """## 1. Environment Setup & Verified Raw Data Provenance

We reuse the exact NYC Airbnb 2019 archive from Part 1 (`../data/raw/airbnb.zip`, member `AB_NYC_2019.csv`), enforcing its SHA-256 digest (`b81bc9808ceaad9a95c8d05501f2a62dcc7d576d412489abc651edd5fa8945ee`). We also configure Matplotlib's headless `Agg` backend so `EDAToolsAgent`'s `missingno` calls execute reliably across platforms."""
        )
    )

    cells.append(
        new_code_cell(
            """import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib
matplotlib.use("Agg")

import ai_data_science_team
import pandas as pd
from IPython.display import Image, Markdown, display

# Resolve part2_agentic_eda root whether launched from notebooks/ or part2_agentic_eda/
cwd = Path.cwd().resolve()
PART2_ROOT = cwd.parent if cwd.name == "notebooks" else cwd
if str(PART2_ROOT) not in sys.path:
    sys.path.insert(0, str(PART2_ROOT))

from src.agent_runner import (
    EDA_AGENT_PROMPT,
    VIZ_AGENT_PROMPT,
    run_data_visualization_agent,
    run_eda_tools_agent,
)
from src.data_source import load_raw_airbnb, write_source_verification
from src.validation import run_independent_validation

pd.set_option("display.max_columns", 25)
pd.set_option("display.width", 140)

df_raw, source_meta = load_raw_airbnb(allow_download=True)
write_source_verification(source_meta, PART2_ROOT / "artifacts" / "source_verification.json")

print(f"ai-data-science-team version: {getattr(ai_data_science_team, '__version__', '0.0.0.9017')}")
print(f"Dataset: {source_meta['dataset_name']} ({source_meta['archive_member']})")
print(f"Archive provenance: {source_meta['archive_provenance']} ({source_meta['archive_relative_to_assignment_root']})")
print(f"SHA-256 verified: {source_meta['sha256_match']} ({source_meta['verified_sha256']})")
print(f"Raw shape: {df_raw.shape[0]:,} rows x {df_raw.shape[1]} columns")
display(df_raw.head(5))"""
        )
    )

    # Section 2: EDAToolsAgent
    cells.append(
        new_markdown_cell(
            """## 2. Official `EDAToolsAgent` Execution (`ai-data-science-team`)

Below we display the exact user instructions sent to `EDAToolsAgent`, execute the official LangGraph ReAct workflow on the full 48,895-row DataFrame in fingerprint-verified replay mode (`recorded_replay`), and inspect:
1. Replay SHA-256 request-fingerprint verification for every model turn.
2. The complete turn-by-turn message and tool-call trace (`explain_data` → `visualize_missing` → `describe_dataset`).
3. The structured `describe_dataset` artifact table.
4. The three `visualize_missing` PNG artifacts (`matrix_plot`, `bar_plot`, `heatmap_plot`).
5. The grounded final AI summary produced by `EDAToolsAgent`.

Optional/server-based tools (`generate_correlation_funnel`, `generate_sweetviz_report`, `generate_dtale_report`) are intentionally excluded because they require optional packages (`pytimetk`, `sweetviz`) or launch a local server (`dtale`)."""
        )
    )

    cells.append(
        new_code_cell(
            """print("=== Original EDAToolsAgent User Instructions ===")
print(EDA_AGENT_PROMPT)
print()

eda_result = run_eda_tools_agent(df_raw, mode="replay", save_outputs=True)
eda_summary = eda_result["summary"]

print(f"Execution mode: {eda_summary['execution_mode']}")
print(f"Recorded live trace source: {eda_summary['trace_file']}")
print(f"Tool calls executed: {eda_summary['tool_calls']}")
print(f"Artifacts returned: {eda_summary['artifact_keys']}")
print(f"All replay SHA-256 fingerprints matched: {eda_summary['all_replay_fingerprints_matched']}")

display(pd.DataFrame(eda_summary["replay_fingerprint_checks"]))"""
        )
    )

    cells.append(
        new_code_cell(
            """# Turn-by-turn message and tool-call trace from official EDAToolsAgent
trace_rows = []
for entry in eda_summary["internal_message_trace"]:
    tool_calls_str = ""
    if entry.get("tool_calls"):
        tool_calls_str = "; ".join(
            f"{tc['name']}({json.dumps(tc.get('args', {}))})" for tc in entry["tool_calls"]
        )
    trace_rows.append(
        {
            "step": entry["step"],
            "role": entry.get("type"),
            "tool_or_agent_name": entry.get("name", ""),
            "tool_calls": tool_calls_str,
            "artifact_keys": ", ".join(entry.get("artifact_keys", []) or []),
            "content_chars": entry.get("content_length", 0),
            "preview": entry.get("content_preview", "").replace("\\n", " ")[:180],
        }
    )

display(pd.DataFrame(trace_rows))"""
        )
    )

    cells.append(
        new_code_cell(
            """# Structured artifact returned by describe_dataset
print("=== EDAToolsAgent Artifact: describe_dataset (all 16 columns) ===")
display(eda_result["describe_df"])"""
        )
    )

    cells.append(
        new_code_cell(
            """# Visual artifacts returned by visualize_missing (full 48,895 rows, no sampling)
missing_plots = [
    ("EDAToolsAgent — visualize_missing: Missingness Matrix (full 48,895 rows)", "artifacts/figures/eda_agent_missing_matrix.png"),
    ("EDAToolsAgent — visualize_missing: Non-Null Completeness Bar Chart", "artifacts/figures/eda_agent_missing_bar.png"),
    ("EDAToolsAgent — visualize_missing: Nullity Correlation Heatmap", "artifacts/figures/eda_agent_missing_heatmap.png"),
]
for title, rel_path in missing_plots:
    display(Markdown(f"#### {title}"))
    display(Image(filename=str(PART2_ROOT / rel_path), width=880))"""
        )
    )

    cells.append(
        new_code_cell(
            """# Final AI message returned by EDAToolsAgent
display(Markdown("### Final `EDAToolsAgent` Output Message"))
display(Markdown(eda_summary["ai_message"]))"""
        )
    )

    # Section 3: DataVisualizationAgent
    cells.append(
        new_markdown_cell(
            """## 3. Official `DataVisualizationAgent` Execution (`ai-data-science-team`)

Because `EDAToolsAgent`'s built-in tools focus on schema summaries, descriptive statistics, and missingness plots, we also execute the official `ai_data_science_team.agents.DataVisualizationAgent` (`bypass_recommended_steps=True`) to generate a substantive Plotly box plot comparing advertised nightly price across boroughs (`neighbourhood_group`) and `room_type` on the full 48,895-row dataset.

The generated Python function runs inside `ai-data-science-team`'s official sandboxed subprocess (`run_code_sandboxed_subprocess`) with blocked system/network imports and automated chart-type validation.

> **Visual-audit correction note:** During the live session, the initial chart draft used paired `$` signs (`$0–$500`) in the Plotly subtitle string. Although sandbox execution succeeded with zero Python warnings, inspecting the rendered PNG revealed that Plotly's MathJax parser misrendered the title as `0-`. A clean live rerun replaced `$` in the title string with explicit `USD` text, fixing the rendering bug while keeping `$` tick prefixes on the y-axis."""
        )
    )

    cells.append(
        new_code_cell(
            """print("=== Original DataVisualizationAgent User Instructions ===")
print(VIZ_AGENT_PROMPT)
print()

viz_result = run_data_visualization_agent(df_raw, mode="replay", save_outputs=True)
viz_summary = viz_result["summary"]

print(f"Execution mode: {viz_summary['execution_mode']}")
print(f"Recorded live trace source: {viz_summary['trace_file']}")
print(f"Sandbox summary: {viz_summary['data_visualization_summary']}")
print(f"Validation warning: {viz_summary['data_visualization_warning']}")
print(f"Plotly trace types: {viz_summary['plotly_trace_types']} (count={viz_summary['plotly_trace_count']})")
print(f"All replay SHA-256 fingerprints matched: {viz_summary['all_replay_fingerprints_matched']}")
print(f"Interactive HTML artifact: {viz_summary['saved_files'].get('plotly_html')}")

display(pd.DataFrame(viz_summary["replay_fingerprint_checks"]))
display(Markdown("#### Agent-Generated Python Function Executed in Sandbox"))
display(Markdown(f"```python\\n{viz_summary['generated_function_code'].strip()}\\n```"))"""
        )
    )

    cells.append(
        new_code_cell(
            """# Static high-resolution render of the sandbox-executed Plotly figure (for GitHub & HTML portability)
display(Markdown("#### `DataVisualizationAgent` Output Figure (Rendered via Kaleido; Interactive HTML in `artifacts/figures/agent_viz_price_borough_roomtype.html`)"))
display(Image(filename=str(PART2_ROOT / "artifacts/figures/agent_viz_price_borough_roomtype.png"), width=920))"""
        )
    )

    # Section 4: Independent Validation
    cells.append(
        new_markdown_cell(
            """## 4. Independent Validation & Deep-Dive Supporting EDA

Everything in Sections 2 and 3 came directly from official `ai-data-science-team` agent runs. In this section, we run **independent pandas, NumPy, Matplotlib, and Seaborn checks** directly on the raw `AB_NYC_2019.csv` dataset to:
1. Independently verify every numerical claim from `EDAToolsAgent` and `DataVisualizationAgent`.
2. Quantify distribution skewness, kurtosis, extreme quantiles (`p01`–`p99`), zero-price listings, long-stay minimum-night outliers, and multi-listing host concentration.
3. Cross-check grouped borough × room-type medians and sample sizes (catching low-count cells like Staten Island Shared rooms).
4. Mathematically prove the structural missingness mechanism in review fields and test the ID-ordering pattern spotted in `missingno`'s matrix plot.
5. Measure linear (Pearson) vs. rank-monotonic (Spearman) numeric relationships and visualize NYC's spatial price gradient."""
        )
    )

    cells.append(
        new_code_cell(
            """val = run_independent_validation(save_outputs=True)

print("=== 4.1 Independent Raw Schema & Missingness Audit (Full 48,895 Rows) ===")
print(
    f"Exact duplicate rows: {val['outlier_summary']['exact_duplicate_rows']} | "
    f"Duplicate IDs: {val['outlier_summary']['duplicate_ids']} | "
    f"Unique hosts: {val['outlier_summary']['unique_hosts']:,}"
)
display(val["schema_df"])"""
        )
    )

    cells.append(
        new_code_cell(
            """print("=== 4.2 Numeric Distribution, Skewness, Kurtosis & Extreme Tail Audit ===")
display(val["dist_df"])

print("\\nTop 5 Multi-Listing Hosts (by raw listing count):")
display(pd.DataFrame(val["outlier_summary"]["top_5_hosts"]))

display(Image(filename=str(PART2_ROOT / "artifacts/figures/val_price_skew_outliers.png"), width=920))"""
        )
    )

    cells.append(
        new_markdown_cell(
            """**Independent Findings — Skewness & Operational Edge Cases:**
- **Extreme right skew in `price`:** Skewness is **19.12** (excess kurtosis **585.67**). While the median is **\\$106** (IQR \\$69–\\$175), the mean is pulled up to **\\$152.72** by **1,044 listings (2.14%) above \\$500**, including **298 listings (0.61%) at or above \\$1,000** and **3 listings at \\$10,000**. On a diagnostic `log1p(price)` scale, skewness falls from **19.12** to **0.55** (explaining why Part 1 fitted models on `log1p(price)` while evaluating dollar errors).
- **Zero-price anomalies:** Exactly **11 listings (0.0225%)** advertise `price == 0` USD. These are kept intact during raw EDA rather than silently dropped or imputed.
- **Zero availability & long-stay outliers:** **17,533 listings (35.86%)** report `availability_365 == 0`, while **1,295 (2.65%)** report `availability_365 == 365`. Meanwhile **747 listings (1.53%)** require `minimum_nights > 30` (with **14** exceeding `365` nights, max `1,250`).
- **Host concentration:** Although **32,303 rows (66.07%)** belong to single-listing hosts (`calculated_host_listings_count == 1`), **3,177 listings (6.50%)** belong to operators with 10+ listings (up to **327** listings for `Sonder (NYC)`), confirming why Part 1 separated hosts across train/validation/test splits."""
        )
    )

    cells.append(
        new_code_cell(
            """print("=== 4.3 Borough Overall Summary (Ordered by Median Price) ===")
display(val["borough_df"])

print("\\n=== Room-Type Overall Summary ===")
display(val["room_df"])

print("\\n=== Full Borough x Room-Type Cross-Tabulation ===")
display(val["cross_df"])

display(Image(filename=str(PART2_ROOT / "artifacts/figures/val_borough_roomtype_heatmap.png"), width=920))"""
        )
    )

    cells.append(
        new_markdown_cell(
            """**Independent Findings — Borough × Room-Type Comparison:**
- **Inventory dominance:** Manhattan (**21,661**, 44.30%) and Brooklyn (**20,104**, 41.12%) together account for **85.42%** of all NYC listings; Queens represents **11.59%**, Bronx **2.23%**, and Staten Island just **0.76%** (373 listings).
- **Consistent room-type hierarchy across every borough:** `Entire home/apt` commands the highest median price (Manhattan **\\$191**, Brooklyn **\\$145**, Queens **\\$120**, Staten Island **\\$100**, Bronx **\\$100**), followed by `Private room` (\\$90 down to \\$50) and `Shared room` (\\$69 down to \\$30).
- **Small-sample caution:** Staten Island `Shared room` contains only **9 listings** (0.02% of the dataset), and Bronx `Shared room` contains **60 listings** (0.12%). Visualizing inventory counts alongside `DataVisualizationAgent`'s box plot prevents over-interpreting wide boxes in sparse cells. Notice also that Staten Island's overall mean (\\$114.81) exceeds Queens's mean (\\$99.52) despite identical medians (\\$75) due to a small number of high-priced entire-home outliers."""
        )
    )

    cells.append(
        new_code_cell(
            """print("=== 4.4 Structural Missingness Proof ===")
print(json.dumps(val["missing_proof"], indent=2))

print("\\nReviewed vs. Unreviewed Listing Comparison:")
display(val["status_df"])

print("\\nMissing Review Rate Across Listing ID Quintiles (Q1=lowest IDs -> Q5=highest IDs):")
display(val["quintile_df"])

display(Image(filename=str(PART2_ROOT / "artifacts/figures/val_structural_missingness.png"), width=920))"""
        )
    )

    cells.append(
        new_markdown_cell(
            """**Independent Findings — Structural Missingness:**
- **Exact 100% alignment:** Across all **48,895** rows, `last_review.isna()`, `reviews_per_month.isna()`, and `number_of_reviews == 0` identify the **exact same 10,052 rows** (`discrepancy_row_count = 0`). This supports interpreting these fields as absent recorded review history in this snapshot; it does not prove the underlying missing-data mechanism or absence of bookings.
- **Listing-ID pattern:** The unreviewed share rises from **13.1%** in Q1 (lowest listing IDs) to **37.6%** (3,673 listings) in Q5 (highest listing IDs), consistent with the denser missingness band toward the bottom of the matrix. IDs define an ordering, not a verified creation date; this pattern does not establish listing age or the cause of missingness.
- **Observed contrast:** Unreviewed listings carry higher advertised prices (median **\\$120** vs. **\\$101**; mean **\\$192.92** vs. **\\$142.32**) and lower availability (median **6** days vs. **55** days; **48.20%** have `availability_365 == 0` vs. **32.66%** for reviewed listings). These descriptive differences do not identify whether a listing is new, inactive, overpriced, booked, or owner-blocked.
- **Minor text nulls:** `name` (16 missing) and `host_name` (21 missing) never co-occur (`both_name_and_host_name_missing_count = 0`). Review dates span **2011-03-28** through **2019-07-08**."""
        )
    )

    cells.append(
        new_code_cell(
            """print("=== 4.5 Numeric Correlations: Pearson (linear) vs. Spearman (rank-monotonic) ===")
print("Pearson r:")
display(val["pearson_df"])
print("\\nSpearman rho:")
display(val["spearman_df"])

display(Image(filename=str(PART2_ROOT / "artifacts/figures/val_numeric_relationships_spatial.png"), width=940))"""
        )
    )

    cells.append(
        new_markdown_cell(
            """**Independent Findings — Numeric Relationships & Spatial Structure:**
- **Linear and rank associations differ:** Pearson correlation between `price` and `longitude` is **r = -0.15**, whereas Spearman correlation is **rho = -0.44**. Higher eastward longitude is associated with lower ranked advertised prices in this snapshot. Rank and linear correlation measure different relationships; the difference alone does not isolate an outlier effect or control for borough and room type.
- **Review and availability associations:** `number_of_reviews` vs. `reviews_per_month` has Pearson **r = 0.55** and Spearman **rho = 0.71**; `calculated_host_listings_count` vs. `availability_365` has **r = 0.23**, **rho = 0.41**; and `minimum_nights` vs. `reviews_per_month` has **r = -0.12**, **rho = -0.29**. These are descriptive associations, not evidence that changing stay rules or host portfolio size causes a change in reviews or availability."""
        )
    )

    # Section 5: Automated Claim Verification & Limitations
    cells.append(
        new_markdown_cell(
            """## 5. Automated Claim Verification, Part 1 Comparison & Limitations

The table below programmatically cross-checks every numerical claim made by `EDAToolsAgent` and `DataVisualizationAgent` against independent pandas computations, and explicitly records rounding notes, visual-audit corrections, and upstream framework limitations rather than silently glossing over them."""
        )
    )

    cells.append(
        new_code_cell(
            """pd.set_option("display.max_colwidth", 140)
display(val["claims_df"])

status_counts = val["claims_df"]["status"].value_counts().to_dict()
print("\\nClaim verification summary:", status_counts)
assert "MISMATCH" not in status_counts, "Found unverified numerical mismatch!"
print("All numerical claims passed independent verification with zero mismatches.")"""
        )
    )

    cells.append(
        new_markdown_cell(
            """### Comparison with Part 1 Raw Audit

- **Exact dataset parity:** Part 2 reuses the identical SHA-verified `AB_NYC_2019.csv` archive (`48,895` rows × `16` columns, `10,052` structurally missing review entries, `16` missing `name`, `21` missing `host_name`, `11` zero-price records, `37,457` unique hosts).
- **Complementary scope:** Part 1 performed host-grouped train/validation/test splitting, detailed training-only EDA, feature engineering, clustering, anomaly removal, and AutoViML modeling. Part 2 keeps all 48,895 raw rows untouched and evaluates how an agentic EDA framework (`ai-data-science-team`) performs end-to-end exploratory analysis alongside independent verification.

### Explicit Limitations of Agentic EDA Observed in This Study

1. **Tool-output blind spots in `EDAToolsAgent`:** Because `describe_dataset` and `visualize_missing` use LangChain's `content_and_artifact` response format, the LLM only receives brief confirmation text (`"Summary statistics computed..."`) rather than the categorical `top`/`freq` rows or rendered plot pixels. Downstream inspection is required to extract categorical modes and verify missingness patterns visually.
2. **Upstream package quirks in `ai-data-science-team==0.0.0.9017`:**
   - Under LangGraph 1.x, `EDAToolsAgent`'s `GraphState` omits the `internal_messages` key, causing `agent.get_internal_messages()` to raise `KeyError` (handled in `src/agent_runner.py` by reading `agent.response["messages"]`).
   - `visualize_missing` calls `plt.tight_layout()` on `missingno` axes, clipping the top of long angled column names in `matrix_plot`, and triggers macOS GUI-thread aborts unless Matplotlib's headless `Agg` backend is configured first.
   - `DataVisualizationAgent`'s `COLUMN ALIASES` helper iterates over a Python `set`, making raw prompt text ordering depend on `PYTHONHASHSEED`; our bridge canonicalizes only that comma-separated alias line when verifying replay SHA-256 fingerprints.
   - `DataVisualizationAgent.get_plotly_graph()` returns a reconstructed Plotly `Figure` even though its docstring states `dict`.
3. **Visual verification remains essential:** The initial live Plotly chart ran cleanly inside the sandbox with zero errors yet suffered a MathJax title-rendering defect caused by paired `$` characters (`$0–$500`). Human/automated visual inspection caught the bug and prompted a clean live rerun.
4. **Dataset & scope limits:** This is a single 2019 static snapshot of advertised nightly prices (not realized transaction prices or occupancy revenue). Correlations are purely descriptive and non-causal. Re-running this notebook in default mode uses deterministic replay (`recorded_replay`) of the verified live external-agent traces so results reproduce cleanly offline without credentials."""
        )
    )

    nb = new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {
                "display_name": "Python 3 (part2_agentic_eda)",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.12",
            },
        },
    )

    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, NOTEBOOK_PATH)
    print(f"Built notebook: {NOTEBOOK_PATH} ({len(cells)} cells)")
    return NOTEBOOK_PATH


if __name__ == "__main__":
    build_notebook()
