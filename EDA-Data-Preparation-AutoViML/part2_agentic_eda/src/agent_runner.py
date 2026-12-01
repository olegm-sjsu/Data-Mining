"""Driver for live external-agent execution and verified deterministic replay of official
ai-data-science-team agents (EDAToolsAgent and DataVisualizationAgent).
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib

matplotlib.use("Agg")

import pandas as pd
from ai_data_science_team.agents import DataVisualizationAgent
from ai_data_science_team.ds_agents import EDAToolsAgent
from ai_data_science_team.utils.plotly import plotly_from_dict

from src.data_source import PART2_DIR, load_raw_airbnb, write_source_verification
from src.external_agent_bridge import ExternalAgentChatModel, serialize_message

ARTIFACTS_DIR = PART2_DIR / "artifacts"
TRACES_DIR = ARTIFACTS_DIR / "agent_traces"
FIGURES_DIR = ARTIFACTS_DIR / "figures"
TABLES_DIR = ARTIFACTS_DIR / "tables"
EXCHANGE_ROOT = PART2_DIR / "local_exchange"

EDA_AGENT_PROMPT = (
    "Perform an exploratory data analysis audit of the full NYC Airbnb 2019 raw dataset "
    "(do not modify or impute the raw data). "
    "First inspect the dataset structure, column types, missing-value percentages, unique counts, "
    "and sample rows using explain_data (with n_sample=10 and skip_stats=False). "
    "Then generate the missing-data visualizations on the full dataset using visualize_missing "
    "and compute structured descriptive statistics across all columns using describe_dataset. "
    "Do not call optional or server-based tools (generate_correlation_funnel, "
    "generate_sweetviz_report, generate_dtale_report). "
    "In your final response, report only findings directly supported by the tool outputs and "
    "explicitly note what deeper questions require follow-up visualizations or independent checks."
)

VIZ_AGENT_PROMPT = (
    "Create an informative Plotly box plot comparing advertised nightly price (USD) across "
    "neighbourhood_group (borough) split by room_type using the NYC Airbnb 2019 raw dataset. "
    "Order boroughs by overall median nightly price descending so the comparison is clear. "
    "Keep all raw rows unmodified when computing group ordering and hover/summary context, "
    "and set a readable y-axis display range of 0 to 500 USD (while explicitly annotating in "
    "the subtitle how many raw listings exceed 500 USD or equal 0 USD so extreme skew is not hidden). "
    "Use a clean white template, clear legend title, axis labels with USD units, and informative title."
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _content_to_preview(content: Any, max_chars: int = 1200) -> str:
    if isinstance(content, list):
        text = "\n".join(str(x) for x in content)
    else:
        text = str(content)
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + f"\n... [truncated; total {len(text)} chars]"


def run_eda_tools_agent(
    df: pd.DataFrame,
    mode: str = "replay",
    trace_path: Optional[Path] = None,
    exchange_dir: Optional[Path] = None,
    save_outputs: bool = True,
) -> Dict[str, Any]:
    """Execute official ai_data_science_team.ds_agents.EDAToolsAgent."""
    trace_file = trace_path or (TRACES_DIR / "eda_tools_agent_trace.json")
    exch_dir = exchange_dir or (EXCHANGE_ROOT / "eda_tools_agent")

    model = ExternalAgentChatModel(
        mode=mode,  # type: ignore[arg-type]
        run_name="eda_tools_agent",
        exchange_dir=str(exch_dir) if mode == "live" else None,
        trace_path=str(trace_file),
    )

    agent = EDAToolsAgent(
        model=model,
        create_react_agent_kwargs={},
        invoke_react_agent_kwargs={"recursion_limit": 12},
        log_tool_calls=True,
    )

    agent.invoke_agent(user_instructions=EDA_AGENT_PROMPT, data_raw=df)

    tool_calls = agent.get_tool_calls() or []
    ai_message = agent.get_ai_message(markdown=False) or ""
    try:
        internal_messages = agent.get_internal_messages(markdown=False) or []
    except KeyError:
        # In ai-data-science-team==0.0.0.9017 with LangGraph 1.x, GraphState does not
        # declare `internal_messages`, so LangGraph drops it while preserving the full
        # conversation (human, ai tool_calls, tool responses, and final ai message) in `messages`.
        internal_messages = (agent.response or {}).get("messages", []) or []
    artifacts = agent.get_artifacts(as_dataframe=False) or {}

    saved_files: Dict[str, str] = {}
    describe_df: Optional[pd.DataFrame] = None

    if save_outputs:
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        TABLES_DIR.mkdir(parents=True, exist_ok=True)
        TRACES_DIR.mkdir(parents=True, exist_ok=True)

    # Extract visualize_missing PNG artifacts
    vis_art = artifacts.get("visualize_missing") if isinstance(artifacts, dict) else None
    if vis_art is None and isinstance(artifacts, dict) and "matrix_plot" in artifacts:
        vis_art = artifacts

    if isinstance(vis_art, dict):
        plot_map = {
            "matrix_plot": FIGURES_DIR / "eda_agent_missing_matrix.png",
            "bar_plot": FIGURES_DIR / "eda_agent_missing_bar.png",
            "heatmap_plot": FIGURES_DIR / "eda_agent_missing_heatmap.png",
        }
        for key, out_path in plot_map.items():
            b64_val = vis_art.get(key)
            if isinstance(b64_val, str) and b64_val:
                if save_outputs:
                    out_path.write_bytes(base64.b64decode(b64_val))
                saved_files[key] = str(out_path.relative_to(PART2_DIR))

    # Extract describe_dataset structured table artifact
    desc_art = artifacts.get("describe_dataset") if isinstance(artifacts, dict) else None
    if desc_art is None and isinstance(artifacts, dict) and "describe_df" in artifacts:
        desc_art = artifacts

    if isinstance(desc_art, dict) and "describe_df" in desc_art:
        describe_df = pd.DataFrame(desc_art["describe_df"])
        desc_csv = TABLES_DIR / "eda_agent_describe_dataset.csv"
        if save_outputs:
            describe_df.to_csv(desc_csv, index=False)
        saved_files["describe_dataset_csv"] = str(desc_csv.relative_to(PART2_DIR))

    # Serialize internal message trace cleanly
    serialized_trace: List[Dict[str, Any]] = []
    explain_data_text: Optional[str] = None
    for idx, msg in enumerate(internal_messages, start=1):
        s = serialize_message(msg)
        if s.get("type") == "tool" and s.get("name") == "explain_data":
            raw_c = s.get("content")
            explain_data_text = "\n".join(str(x) for x in raw_c) if isinstance(raw_c, list) else str(raw_c)
        s_compact = dict(s)
        s_compact["step"] = idx
        s_compact["content_preview"] = _content_to_preview(s.get("content", ""), max_chars=900)
        s_compact["content_length"] = len(str(s.get("content", "")))
        if s.get("type") == "tool" and s.get("name") == "explain_data":
            s_compact["content"] = _content_to_preview(s.get("content", ""), max_chars=2500)
        serialized_trace.append(s_compact)

    if explain_data_text and save_outputs:
        explain_path = TRACES_DIR / "eda_agent_explain_data_output.txt"
        explain_path.write_text(explain_data_text + "\n", encoding="utf-8")
        saved_files["explain_data_output_txt"] = str(explain_path.relative_to(PART2_DIR))

    if mode == "live":
        model.save_trace(
            trace_file,
            extra_metadata={
                "agent_class": "ai_data_science_team.ds_agents.EDAToolsAgent",
                "user_instructions": EDA_AGENT_PROMPT,
                "dataset_shape": list(df.shape),
                "tool_calls_executed": tool_calls,
            },
        )

    summary = {
        "agent_name": "EDAToolsAgent",
        "agent_class": "ai_data_science_team.ds_agents.EDAToolsAgent",
        "execution_mode": model.execution_mode_label,
        "timestamp_utc": _utc_now_iso(),
        "user_instructions": EDA_AGENT_PROMPT,
        "dataset_shape": list(df.shape),
        "tool_calls": tool_calls,
        "artifact_keys": list(artifacts.keys()) if isinstance(artifacts, dict) else [],
        "saved_files": saved_files,
        "trace_file": str(trace_file.relative_to(PART2_DIR)),
        "replay_fingerprint_checks": model.fingerprint_checks,
        "all_replay_fingerprints_matched": (
            all(c["fingerprint_matched"] for c in model.fingerprint_checks)
            if model.fingerprint_checks
            else None
        ),
        "ai_message": ai_message,
        "internal_message_trace": serialized_trace,
    }

    if save_outputs:
        summary_path = TRACES_DIR / "eda_tools_agent_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        saved_files["summary_json"] = str(summary_path.relative_to(PART2_DIR))

    return {
        "agent": agent,
        "model": model,
        "summary": summary,
        "describe_df": describe_df,
        "explain_data_text": explain_data_text,
    }


def run_data_visualization_agent(
    df: pd.DataFrame,
    mode: str = "replay",
    trace_path: Optional[Path] = None,
    exchange_dir: Optional[Path] = None,
    save_outputs: bool = True,
) -> Dict[str, Any]:
    """Execute official ai_data_science_team.agents.DataVisualizationAgent."""
    trace_file = trace_path or (TRACES_DIR / "data_visualization_agent_trace.json")
    exch_dir = exchange_dir or (EXCHANGE_ROOT / "data_visualization_agent")

    model = ExternalAgentChatModel(
        mode=mode,  # type: ignore[arg-type]
        run_name="data_visualization_agent",
        exchange_dir=str(exch_dir) if mode == "live" else None,
        trace_path=str(trace_file),
    )

    agent = DataVisualizationAgent(
        model=model,
        n_samples=10,
        log=False,
        bypass_recommended_steps=True,
        bypass_explain_code=False,
    )

    agent.invoke_agent(
        user_instructions=VIZ_AGENT_PROMPT,
        data_raw=df,
        max_retries=2,
        retry_count=0,
    )

    resp = agent.get_response() or {}
    viz_code = agent.get_data_visualization_function() or ""
    fig_or_dict = agent.get_plotly_graph()
    viz_error = resp.get("data_visualization_error")
    viz_warning = resp.get("data_visualization_warning")
    viz_summary = resp.get("data_visualization_summary")

    if viz_error:
        raise RuntimeError(f"DataVisualizationAgent failed: {viz_error}")
    if fig_or_dict is None:
        raise RuntimeError("DataVisualizationAgent returned no plotly_graph.")

    fig = plotly_from_dict(fig_or_dict) if isinstance(fig_or_dict, dict) else fig_or_dict
    if fig is None:
        raise RuntimeError("Failed to reconstruct Plotly figure from DataVisualizationAgent output.")

    saved_files: Dict[str, str] = {}
    if save_outputs:
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        TRACES_DIR.mkdir(parents=True, exist_ok=True)

        code_path = TRACES_DIR / "data_visualization_generated.py"
        code_path.write_text(viz_code.strip() + "\n", encoding="utf-8")
        saved_files["generated_code_py"] = str(code_path.relative_to(PART2_DIR))

        html_path = FIGURES_DIR / "agent_viz_price_borough_roomtype.html"
        fig.write_html(str(html_path), include_plotlyjs="cdn")
        saved_files["plotly_html"] = str(html_path.relative_to(PART2_DIR))

        png_path = FIGURES_DIR / "agent_viz_price_borough_roomtype.png"
        png_bytes = fig.to_image(format="png", width=1100, height=620, scale=2)
        png_path.write_bytes(png_bytes)
        saved_files["plotly_png"] = str(png_path.relative_to(PART2_DIR))

    if mode == "live":
        model.save_trace(
            trace_file,
            extra_metadata={
                "agent_class": "ai_data_science_team.agents.DataVisualizationAgent",
                "user_instructions": VIZ_AGENT_PROMPT,
                "dataset_shape": list(df.shape),
                "bypass_recommended_steps": True,
                "bypass_explain_code": False,
                "data_visualization_summary": viz_summary,
                "data_visualization_warning": viz_warning,
            },
        )

    summary = {
        "agent_name": "DataVisualizationAgent",
        "agent_class": "ai_data_science_team.agents.DataVisualizationAgent",
        "execution_mode": model.execution_mode_label,
        "timestamp_utc": _utc_now_iso(),
        "user_instructions": VIZ_AGENT_PROMPT,
        "dataset_shape": list(df.shape),
        "bypass_recommended_steps": True,
        "bypass_explain_code": False,
        "data_visualization_summary": viz_summary,
        "data_visualization_warning": viz_warning,
        "data_visualization_error": viz_error,
        "plotly_trace_count": len(fig.data),
        "plotly_trace_types": sorted({getattr(t, "type", "unknown") for t in fig.data}),
        "saved_files": saved_files,
        "trace_file": str(trace_file.relative_to(PART2_DIR)),
        "replay_fingerprint_checks": model.fingerprint_checks,
        "all_replay_fingerprints_matched": (
            all(c["fingerprint_matched"] for c in model.fingerprint_checks)
            if model.fingerprint_checks
            else None
        ),
        "generated_function_code": viz_code,
    }

    if save_outputs:
        summary_path = TRACES_DIR / "data_visualization_agent_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        saved_files["summary_json"] = str(summary_path.relative_to(PART2_DIR))

    return {
        "agent": agent,
        "model": model,
        "figure": fig,
        "summary": summary,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run official ai-data-science-team agents in live or replay mode."
    )
    parser.add_argument("--mode", choices=["live", "replay"], default="replay")
    parser.add_argument("--agent", choices=["eda", "viz", "all"], default="all")
    args = parser.parse_args()

    df, source_meta = load_raw_airbnb(allow_download=True)
    write_source_verification(source_meta, ARTIFACTS_DIR / "source_verification.json")
    print(
        f"Loaded {source_meta['archive_member']} ({source_meta['rows']:,} rows x "
        f"{source_meta['columns']} cols), SHA-256 verified={source_meta['sha256_match']} "
        f"({source_meta['archive_provenance']}).",
        flush=True,
    )

    if args.agent in ("eda", "all"):
        res_eda = run_eda_tools_agent(df, mode=args.mode, save_outputs=True)
        print(
            f"[EDAToolsAgent] mode={res_eda['summary']['execution_mode']} "
            f"tool_calls={res_eda['summary']['tool_calls']} "
            f"artifacts={res_eda['summary']['artifact_keys']}",
            flush=True,
        )

    if args.agent in ("viz", "all"):
        res_viz = run_data_visualization_agent(df, mode=args.mode, save_outputs=True)
        print(
            f"[DataVisualizationAgent] mode={res_viz['summary']['execution_mode']} "
            f"summary={res_viz['summary']['data_visualization_summary']} "
            f"warning={res_viz['summary']['data_visualization_warning']}",
            flush=True,
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
