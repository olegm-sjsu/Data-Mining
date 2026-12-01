# Explaining Part 2 — Agentic Exploratory Data Analysis

Use this guide alongside [01_airbnb_agentic_eda.ipynb](notebooks/01_airbnb_agentic_eda.ipynb) and [artifacts/RESULTS.md](artifacts/RESULTS.md) when reviewing or presenting the Part 2 assignment.

## Concise Walkthrough

"For Part 2, I used the official `ai-data-science-team` framework (`v0.0.0.9017`) to perform full-dataset agentic exploratory data analysis on the same SHA-verified NYC Airbnb 2019 dataset from Part 1 (`48,895` rows × `16` columns), keeping the raw dataset unmodified with no imputation or modeling.

"I ran two official LangGraph agents from the package: `EDAToolsAgent` (a ReAct tool-calling agent invoking `explain_data`, `visualize_missing`, and `describe_dataset`) and `DataVisualizationAgent` (a code-generating visualization agent that writes a Plotly function and executes it inside a restricted subprocess sandbox). I connected the agents through a custom LangChain `BaseChatModel` external-agent bridge that exchanged real model requests and tool schemas live, recorded those real decisions into JSON traces, and supports SHA-256 fingerprint-verified deterministic replay so anyone can re-execute the official agents and tools offline.

"After inspecting the agent outputs, I ran independent pandas and matplotlib validation checks across skewness/outliers, borough × room-type pricing and sample sizes, structural missingness, and Pearson vs. Spearman correlations, and built an automated claim-verification table. Every numerical claim verified with zero mismatches, and independent inspection also caught a Plotly MathJax title bug in an early chart draft plus several upstream framework quirks."

## Questions to Be Ready For

**Why is this genuine agentic execution rather than a static EDA script?**
The official `ai_data_science_team.ds_agents.EDAToolsAgent` and `ai_data_science_team.agents.DataVisualizationAgent` LangGraph state graphs actually execute. During the live run (`--mode live`), LangGraph sent the real user prompt, tool schemas, and real Python tool observations at each turn to the external agent, which selected tool arguments (`explain_data` → `visualize_missing` → `describe_dataset`) and generated the Plotly visualization code executed inside the package's sandbox subprocess. Replay mode (`--mode replay`) re-runs those same official graphs and Python tools on the full 48,895-row dataset while verifying SHA-256 request fingerprints against the recorded live turns.

**Why did you distinguish live execution from deterministic replay?**
To be technically honest and reproducible. Fresh live inference requires an active external agent responding to each exchange file, whereas a reviewer cloning the repo wants `execute_notebook.py` to run offline from top to bottom with zero secrets. Every summary JSON and notebook cell explicitly stamps `recorded_replay` during replay and preserves the original `live_external_agent` trace files separately.

**Why did you not invoke `generate_correlation_funnel`, `generate_sweetviz_report`, or `generate_dtale_report`?**
`generate_correlation_funnel` requires optional `pytimetk`, `generate_sweetviz_report` requires optional `sweetviz` (and has NumPy compatibility workarounds), and `generate_dtale_report` spins up a local web server. Bounding the agent prompt to `explain_data`, `visualize_missing`, and `describe_dataset` kept execution self-contained, fast, and clean while pairing it with `DataVisualizationAgent` and independent validation for deeper multivariate EDA.

**What did independent validation uncover beyond `EDAToolsAgent`?**
1. **Extreme skew quantified:** `price` has skewness `19.12` and excess kurtosis `585.67`, with `11` zero-price listings and `1,044` listings (`2.14%`) above `\$500` up to `\$10,000`.
2. **Exact structural missingness proof:** All `10,052` missing `last_review` and `reviews_per_month` rows match `number_of_reviews == 0` with `0` discrepancies, and the missing rate climbs from `13.09%` (lowest IDs) to `37.56%` (highest IDs), consistent with the bottom-heavy band in `missingno`'s matrix plot.
3. **Sample-size context for borough × room-type plots:** Manhattan and Brooklyn make up `85.42%` of inventory, whereas Staten Island `Shared room` has only `9` rows—warning against over-interpreting sparse box plots.
4. **Rank vs. linear correlations:** The price–longitude association differs between Pearson (`r = -0.15`) and Spearman (`rho = -0.44`). This comparison does not isolate the effect of outliers or control for borough and room type.

**What agent/framework issues did validation catch?**
- **Visual defect caught and fixed:** The first live `DataVisualizationAgent` figure passed sandbox execution with zero errors, yet paired `$` symbols (`$0–$500`) in the title caused Plotly's MathJax parser to render `0-`. Visual inspection of the PNG caught it and a clean live rerun switched to explicit `USD` wording.
- **Upstream `ai-data-science-team==0.0.0.9017` quirks:** `EDAToolsAgent`'s `GraphState` omits `internal_messages` under LangGraph 1.x (`KeyError` handled via `agent.response["messages"]`); `visualize_missing` clips angled column headers via `plt.tight_layout()` and requires Matplotlib's headless `Agg` backend on macOS; `content_and_artifact` hides categorical `top`/`freq` and plot images from LLM text context; and `DataVisualizationAgent`'s `COLUMN ALIASES` prompt uses an unordered Python `set`.

**How does Part 2 compare to Part 1?**
Both reuse the exact same SHA-256 verified `AB_NYC_2019.csv` archive (`48,895` rows × `16` columns). Part 1 focused on host-grouped splitting, preprocessing, clustering, anomaly removal, feature selection, and AutoViML modeling. Part 2 keeps the full raw dataset unmodified to focus on agentic EDA, tool-call auditing, and independent verification of AI-generated analysis.

Listing IDs are an ordering variable, not verified creation dates. Review-field nulls exactly align with zero recorded reviews in this snapshot, but this does not prove a missing-data mechanism or absence of bookings. Availability can reflect owner blocks as well as bookings. Correlations do not identify causal effects.
