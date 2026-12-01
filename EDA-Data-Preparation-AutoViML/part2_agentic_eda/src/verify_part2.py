"""Automated verification suite for Part 2 agentic EDA artifacts and notebook execution."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import List

import nbformat
import pandas as pd

from src.data_source import AIRBNB_SOURCE, PART2_DIR, resolve_archive_path

ARTIFACTS_DIR = PART2_DIR / "artifacts"
TRACES_DIR = ARTIFACTS_DIR / "agent_traces"
FIGURES_DIR = ARTIFACTS_DIR / "figures"
TABLES_DIR = ARTIFACTS_DIR / "tables"
NOTEBOOK_PATH = PART2_DIR / "notebooks" / "01_airbnb_agentic_eda.ipynb"
HTML_PATH = ARTIFACTS_DIR / "01_airbnb_agentic_eda.html"

REQUIRED_FILES = [
    NOTEBOOK_PATH,
    HTML_PATH,
    ARTIFACTS_DIR / "source_verification.json",
    ARTIFACTS_DIR / "validation_summary.json",
    ARTIFACTS_DIR / "RESULTS.md",
    TRACES_DIR / "eda_tools_agent_trace.json",
    TRACES_DIR / "eda_tools_agent_summary.json",
    TRACES_DIR / "eda_agent_explain_data_output.txt",
    TRACES_DIR / "data_visualization_agent_trace.json",
    TRACES_DIR / "data_visualization_agent_summary.json",
    TRACES_DIR / "data_visualization_generated.py",
    FIGURES_DIR / "eda_agent_missing_matrix.png",
    FIGURES_DIR / "eda_agent_missing_bar.png",
    FIGURES_DIR / "eda_agent_missing_heatmap.png",
    FIGURES_DIR / "agent_viz_price_borough_roomtype.png",
    FIGURES_DIR / "agent_viz_price_borough_roomtype.html",
    FIGURES_DIR / "val_price_skew_outliers.png",
    FIGURES_DIR / "val_borough_roomtype_heatmap.png",
    FIGURES_DIR / "val_structural_missingness.png",
    FIGURES_DIR / "val_numeric_relationships_spatial.png",
    TABLES_DIR / "eda_agent_describe_dataset.csv",
    TABLES_DIR / "val_raw_schema_audit.csv",
    TABLES_DIR / "val_numeric_distribution.csv",
    TABLES_DIR / "val_borough_summary.csv",
    TABLES_DIR / "val_roomtype_summary.csv",
    TABLES_DIR / "val_borough_roomtype.csv",
    TABLES_DIR / "val_structural_missingness_status.csv",
    TABLES_DIR / "val_structural_missingness_quintiles.csv",
    TABLES_DIR / "val_correlations_pearson.csv",
    TABLES_DIR / "val_correlations_spearman.csv",
    TABLES_DIR / "val_claim_verification.csv",
    PART2_DIR / "README.md",
    PART2_DIR / "EXPLANATION_GUIDE.md",
    PART2_DIR / "requirements.txt",
    PART2_DIR / "requirements-lock.txt",
    PART2_DIR / ".gitignore",
]


def verify_all() -> List[str]:
    errors: List[str] = []

    # 1. Verify raw archive SHA-256
    try:
        archive_path, provenance = resolve_archive_path(allow_download=False)
        print(f"[OK] Raw archive verified: {archive_path.name} ({provenance}), SHA-256={AIRBNB_SOURCE['sha256'][:12]}...")
    except Exception as exc:
        errors.append(f"Raw archive verification failed: {exc}")

    # 2. Verify all required files exist and are non-empty
    missing = []
    for p in REQUIRED_FILES:
        if not p.exists() or p.stat().st_size == 0:
            missing.append(str(p.relative_to(PART2_DIR)))
    if missing:
        errors.append(f"Missing or empty required artifacts: {missing}")
    else:
        print(f"[OK] All {len(REQUIRED_FILES)} required deliverables exist and are non-empty.")

    # 3. Verify live traces and replay summaries
    for agent_key, expected_turns in [("eda_tools_agent", 4), ("data_visualization_agent", 1)]:
        trace_p = TRACES_DIR / f"{agent_key}_trace.json"
        summary_p = TRACES_DIR / f"{agent_key}_summary.json"
        if trace_p.exists():
            trace = json.loads(trace_p.read_text(encoding="utf-8"))
            if trace.get("recorded_execution_mode") != "live_external_agent":
                errors.append(f"{trace_p.name}: expected recorded_execution_mode='live_external_agent'")
            if len(trace.get("turns", [])) != expected_turns:
                errors.append(f"{trace_p.name}: expected {expected_turns} turns, got {len(trace.get('turns', []))}")
        if summary_p.exists():
            summary = json.loads(summary_p.read_text(encoding="utf-8"))
            if summary.get("all_replay_fingerprints_matched") is not True:
                errors.append(f"{summary_p.name}: replay fingerprints did not all match")
            if agent_key == "eda_tools_agent":
                expected_tools = ["explain_data", "visualize_missing", "describe_dataset"]
                if summary.get("tool_calls") != expected_tools:
                    errors.append(f"EDAToolsAgent tool_calls mismatch: {summary.get('tool_calls')}")
            if agent_key == "data_visualization_agent":
                if summary.get("data_visualization_error"):
                    errors.append(f"DataVisualizationAgent error: {summary.get('data_visualization_error')}")
                if summary.get("data_visualization_warning"):
                    errors.append(f"DataVisualizationAgent warning: {summary.get('data_visualization_warning')}")
    print("[OK] Agent traces, tool-call lists, and SHA-256 replay fingerprints verified.")

    # 4. Verify numerical claims and independent tables
    claims_path = TABLES_DIR / "val_claim_verification.csv"
    if claims_path.exists():
        claims_df = pd.read_csv(claims_path)
        mismatches = claims_df[claims_df["status"] == "MISMATCH"]
        if len(mismatches) > 0:
            errors.append(f"Claim verification found {len(mismatches)} MISMATCH row(s)")
        else:
            print(f"[OK] Claim verification passed ({len(claims_df)} audited rows, 0 mismatches).")

    val_json = ARTIFACTS_DIR / "validation_summary.json"
    if val_json.exists():
        vs = json.loads(val_json.read_text(encoding="utf-8"))
        if vs["source_verification"]["rows"] != 48895 or vs["source_verification"]["columns"] != 16:
            errors.append("Unexpected raw dataset dimensions in validation_summary.json")
        if vs["structural_missingness_proof"]["discrepancy_row_count"] != 0:
            errors.append("Structural missingness proof reported non-zero discrepancies")
        print("[OK] Independent validation summary (48,895 rows, 0 missingness discrepancies) verified.")

    # 5. Verify executed notebook integrity & embedded PNGs
    if NOTEBOOK_PATH.exists():
        nb = nbformat.read(NOTEBOOK_PATH, as_version=4)
        code_cells = [c for c in nb.cells if c.cell_type == "code"]
        error_outputs = []
        unexecuted = []
        embedded_pngs = 0
        for idx, cell in enumerate(code_cells, start=1):
            if cell.get("execution_count") is None:
                unexecuted.append(idx)
            for out in cell.get("outputs", []):
                if out.get("output_type") == "error":
                    error_outputs.append((idx, out.get("ename"), out.get("evalue")))
                if "data" in out and "image/png" in out["data"]:
                    embedded_pngs += 1
        if unexecuted:
            errors.append(f"Unexecuted code cells in notebook: {unexecuted}")
        if error_outputs:
            errors.append(f"Error outputs in notebook: {error_outputs}")
        if embedded_pngs < 8:
            errors.append(f"Expected >= 8 embedded PNG images in notebook, found {embedded_pngs}")
        else:
            print(
                f"[OK] Executed notebook verified: {len(code_cells)}/{len(code_cells)} code cells executed, "
                f"0 errors, {embedded_pngs} embedded PNG images."
            )

    return errors


if __name__ == "__main__":
    errs = verify_all()
    if errs:
        print("\nVERIFICATION FAILED:")
        for e in errs:
            print(f"  - {e}")
        sys.exit(1)
    print("\nALL PART 2 VERIFICATION CHECKS PASSED.")
    sys.exit(0)
