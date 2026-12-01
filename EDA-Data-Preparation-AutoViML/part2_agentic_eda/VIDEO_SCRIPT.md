# Part 2 video script

## Recording setup

**Target:** 10:00. Read only the quoted narration. Each section is a one-minute checkpoint; use remaining time for the marked screen actions. Aim for roughly 150–165 words per minute, then adjust after one timed rehearsal.

The narration is approximately **1,460 words**: just over nine minutes at 160 words per minute, leaving roughly fifty seconds for the interactive demo, terminal output, and transitions.

**Style:** Match the earlier recordings: introduction, files and code, a working demonstration, findings, and wrap-up. Explain the analysis tool and the recorded-live-versus-replay distinction accurately.

Before recording, open:

1. [Part 2 on GitHub](https://github.com/olegm-sjsu/Data-Mining/tree/main/EDA-Data-Preparation-AutoViML/part2_agentic_eda).
2. `notebooks/01_airbnb_agentic_eda.ipynb` or its saved HTML export, `artifacts/01_airbnb_agentic_eda.html`.
3. `src/agent_runner.py`, `src/external_agent_bridge.py`, and `src/validation.py` in the editor.
4. `artifacts/agent_traces/eda_tools_agent_trace.json` and `artifacts/agent_traces/data_visualization_generated.py`.
5. The downloaded/local `artifacts/figures/agent_viz_price_borough_roomtype.html` in a browser. GitHub displays HTML source, so use the local HTML file for hover and legend interaction.
6. A terminal already inside `Data-Mining/EDA-Data-Preparation-AutoViML/part2_agentic_eda`.

**Demo commands:** Start the first at 8:00. Narrate while it runs, then inspect the results. If your machine takes longer, cut the waiting time and clearly mark that edit. This is verified replay, not a new live generation.

```bash
PYTHONPATH=. .venv/bin/python -m src.agent_runner --mode replay --agent all
PYTHONPATH=. .venv/bin/python -m src.verify_part2
```

To regenerate the entire executed notebook separately before recording:

```bash
PYTHONPATH=. .venv/bin/python -m src.execute_notebook
```

## 0:00 to 1:00 — Introduction and deliverables

**Show the Part 2 GitHub README. Point at the executed notebook, agent traces, interactive chart, and results report. Open the notebook.**

> "Hey, I'm Oleg, and this is Part Two of my CMPE 255 assignment: exploratory data analysis using AI agents. I selected AI Data Science Team, which is one of the tools listed in the instructor's materials, and applied it to the New York City Airbnb dataset from Part One.
>
> This directory contains the executed notebook, the original analysis prompts, recorded agent decisions, generated visualization code, and independent validation results. The goal is to show what the agents actually did and how I checked their conclusions.
>
> I'll walk through two official agents from the package: the EDA Tools Agent and the Data Visualization Agent. Then I'll demonstrate how someone can reproduce their recorded workflow and inspect the outputs. Part Two keeps the raw data unchanged. It focuses on exploration, tool use, and verification rather than repeating Part One's preprocessing and model training."

## 1:00 to 2:00 — Data source and analysis scope

**Show the notebook's source-verification output and raw audit. Open `src/data_source.py`, highlighting archive reuse and the checksum comparison.**

> "The starting point is the full Airbnb file: forty-eight thousand, eight hundred ninety-five rows and sixteen columns. The loader reuses the same raw archive as Part One, verifies its SHA-256 checksum, and has a public download fallback for someone cloning the repository.
>
> That matters because comparing analyses only makes sense when they refer to the same data. The source verification records the archive member, dimensions, and matching hash.
>
> The file includes advertised nightly prices, borough and neighbourhood categories, room types, coordinates, review fields, availability, and host information. This is a static snapshot from twenty nineteen. Advertised price isn't realized revenue, and availability isn't a direct measure of occupancy.
>
> During this raw EDA, I keep zero-price records and expensive listings visible. I don't impute missing values or remove unusual rows. If a chart zooms into a smaller price range, its caption explains that choice while the statistics still use all rows."

## 2:00 to 3:00 — Prompts and official framework calls

**Open `src/agent_runner.py`. Show `EDA_AGENT_PROMPT`, `VIZ_AGENT_PROMPT`, the official imports, and the `EDAToolsAgent` constructor.**

```python
from ai_data_science_team.ds_agents import EDAToolsAgent
from ai_data_science_team.agents import DataVisualizationAgent

agent = EDAToolsAgent(
    model=model,
    invoke_react_agent_kwargs={"recursion_limit": 12},
)
agent.invoke_agent(user_instructions=EDA_AGENT_PROMPT, data_raw=df)
```

> "The prompts define a bounded analysis task. The EDA prompt asks for structure, types, missingness, unique values, and descriptive statistics, followed by a grounded summary. It specifies the tools to use and excludes optional tools that would require extra packages or open a server.
>
> The visualization prompt asks for a borough-by-room-type price comparison. It also requires a readable display range and an explicit note about values outside that range.
>
> These imports and calls use the official package agents. The EDA agent runs a LangGraph tool-calling workflow: a model message requests a tool, the framework executes it against the DataFrame, and an observation returns to the next turn.
>
> The external-agent bridge connects that model interface and records the decisions. It also supports replay, which I'll demonstrate later. This keeps the original run inspectable and makes the analysis reproducible."

## 3:00 to 4:00 — Follow the recorded tool journey

**Open `artifacts/agent_traces/eda_tools_agent_trace.json`. Find `turn`, `tool_calls`, and `request_messages`. Show a tool observation, then the final response.**

> "Here is the actual recorded tool journey. The first decision calls explain-data with a ten-row sample for its preview. That preview is not the dataset used for the statistics; the tool receives the full DataFrame.
>
> After that observation, the next call requests missing-value visualizations. The following call requests structured descriptive statistics. The fourth model turn produces the final synthesis. So there are three tool calls and four recorded model turns.
>
> Each trace entry preserves the incoming messages, the selected tool and arguments, and the response. I can inspect what information was available before a conclusion was written instead of accepting an unexplained paragraph.
>
> There is an important framework limitation: some tools return their tables or images as separate artifacts, while the model receives only a short confirmation. That means I still need to open the saved tables and plots directly. A successful tool call doesn't guarantee that every result was visible to the model."

## 4:00 to 5:00 — Missing-data figures and interpretation

**Show the missingness matrix, bar plot, and heatmap in the notebook. Then show the structural-missingness validation output.**

> "These three figures were generated by the EDA agent's missing-data tool. The matrix shows where fields are absent, the bars summarize completeness, and the heatmap examines relationships between missingness patterns.
>
> The most noticeable issue is review history. The last-review date and reviews-per-month fields each have ten thousand, fifty-two missing values, or about twenty point six percent of listings. Listing names and host names have much smaller numbers of missing entries.
>
> I then check the pattern independently. In this snapshot, those two review-field missingness masks match exactly, and they also match rows with zero recorded reviews. There are no discrepancies across the full file.
>
> That supports treating these fields as absent recorded review history. It doesn't prove that a property was never booked, and it doesn't establish the full missing-data mechanism. This distinction is useful because the chart shows a pattern, while the independent calculation establishes exactly which rows share it."

## 5:00 to 6:00 — Generated visualization code and interactive demo

**Show `artifacts/agent_traces/data_visualization_generated.py`, especially `px.box`, the group ordering, and the title counts. Switch to the local interactive HTML chart. Hover a box and toggle a legend item.**

```python
fig = px.box(
    df,
    x="neighbourhood_group",
    y="price",
    color="room_type",
    points=False,
    category_orders={"neighbourhood_group": borough_order,
                     "room_type": room_order},
)
```

> "The second official agent generates this Plotly function and executes it inside the framework's subprocess sandbox. The saved source lets me review the code that actually produced the figure.
>
> Here, boroughs are ordered by their overall median price, and separate colors distinguish room types. The function computes its counts from the data rather than inserting them manually into the chart.
>
> Now I'll open the interactive result. Hovering shows the box statistics, and the legend lets me focus on individual room types. The visible axis is zoomed to zero through five hundred dollars, but all raw listings remain in the calculations.
>
> The subtitle discloses the tail: one thousand, forty-four listings exceed five hundred dollars, and eleven have zero prices. This makes the display usable without silently deleting difficult observations. The static image is also embedded in the notebook for GitHub viewers."

## 6:00 to 7:00 — Independent distribution and group checks

**Open `src/validation.py`, find `build_numeric_distribution_audit()` and `build_borough_roomtype_tables()`. Show the price diagnostic and borough/room-type heatmaps.**

> "Agent output is a starting point, so I recompute the important quantities with independent pandas code. These functions calculate price quantiles, tail counts, and grouped medians and sample sizes.
>
> The median advertised price is one hundred six dollars, while the mean is about one hundred fifty-three dollars. That gap and the distribution plots show the extreme right tail. A diagnostic log scale makes the central distribution easier to inspect without changing the source file.
>
> This group table adds context that a box plot alone can miss. Manhattan and Brooklyn account for about eighty-five percent of the listings, while the Staten Island shared-room group has only nine observations.
>
> The heatmaps therefore show both prices and counts. A visible difference based on a tiny group deserves less confidence than a well-supported pattern. The purpose of validation is to connect the generated chart with the actual quantities and support behind it."

## 7:00 to 8:00 — Relationships and interpretation limits

**Show the Pearson/Spearman figure and the listing-ID-quintile chart. Point at the qualifications in the notebook. Briefly open `val_claim_verification.csv`.**

> "The independent analysis also compares linear Pearson correlation with rank-based Spearman correlation. For price and longitude, the values differ: about negative zero point one five versus negative zero point four four.
>
> That tells me the linear and rank associations have different strengths. It doesn't by itself prove that outliers caused the difference, or control for borough and room type. Similarly, an association between minimum stays and review rates doesn't prove that changing a stay rule will change reviews.
>
> This other chart groups listings by their numeric IDs. Higher-ID groups have a larger share without recorded reviews, but IDs aren't verified creation dates. I describe it as an ordering pattern rather than claiming that it establishes listing age.
>
> Finally, this audit table checks selected reported numbers and documents framework observations. It keeps exact matches, rounding notes, and corrected presentation issues visible, so the review isn't just a claim that the AI was right."

## 8:00 to 9:00 — Reproduce the workflow

**Run the replay command below. While it runs, show `ExternalAgentChatModel` and `compute_request_fingerprint()` in `src/external_agent_bridge.py`. Return to the terminal for the tool calls and matching fingerprint output.**

```bash
PYTHONPATH=. .venv/bin/python -m src.agent_runner --mode replay --agent all
```

> "Now I'll demonstrate the reproduction journey from the Part Two directory. This command runs both official agents in recorded-replay mode.
>
> The distinction matters: this is not a new live generation. The original model decisions were recorded during the analysis. During replay, the framework executes the actual EDA tools and visualization subprocess again, while the model interface supplies those recorded decisions.
>
> This fingerprint function checks the incoming messages and tool names against the recorded requests. A mismatch fails instead of quietly applying an answer to a different prompt or observation. The archive checksum separately verifies the source dataset.
>
> In the terminal, I can follow the tool calls and see the completed fingerprint checks. The outputs are written back to the artifacts directory. Someone reviewing the repository can therefore reproduce the calculations and chart without having to recreate the original live model session. The README documents both execution modes."

## 9:00 to 10:00 — Verify artifacts and close

**Run the verifier. Show its passing output, then the README links to the executed notebook, HTML report, trace files, and explanation guide. Finish on GitHub.**

```bash
PYTHONPATH=. .venv/bin/python -m src.verify_part2
```

> "The final step is verification. This command checks the raw archive, required deliverables, agent traces, tool-call sequence, replay summaries, numerical audit, and executed notebook.
>
> The notebook has fourteen executed code cells, no error outputs, and eight embedded figures. The nine-row audit contains numerical checks and documented framework or visual observations, with no numerical mismatches.
>
> One useful lesson was that successful code execution isn't enough: an early chart title rendered incorrectly even though the visualization ran. Visual inspection caught that issue. The analysis also documents where tool artifacts weren't included in the model's text context.
>
> So Part Two demonstrates a complete journey: provide an analysis task, execute official agents and tools, inspect their generated artifacts, validate the findings independently, and reproduce the recorded workflow. The prompts, generated code, notebook, reports, and supporting files are all in this GitHub directory. That completes Part Two. Thanks for watching."

## Recording finish

Hold the final repository screen through 10:00. Keep the prompt, real tool trace, generated code, interactive chart, replay distinction, and verifier in the finished recording. If a command takes longer than expected, edit its waiting time instead of rushing the explanation.
