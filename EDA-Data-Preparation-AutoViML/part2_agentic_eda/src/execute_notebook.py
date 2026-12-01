"""Execute the Part 2 notebook fail-fast via nbclient and export HTML via nbconvert."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbconvert import HTMLExporter

PART2_DIR = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = PART2_DIR / "notebooks" / "01_airbnb_agentic_eda.ipynb"
HTML_PATH = PART2_DIR / "artifacts" / "01_airbnb_agentic_eda.html"


def execute_and_export(notebook_path: Path = NOTEBOOK_PATH, html_path: Path = HTML_PATH) -> None:
    if not notebook_path.exists():
        raise FileNotFoundError(f"Notebook not found: {notebook_path}")

    os.environ["MPLBACKEND"] = "Agg"
    nb = nbformat.read(notebook_path, as_version=4)

    # Ensure execution uses the active Python environment's ipykernel
    client = NotebookClient(
        nb,
        timeout=300,
        kernel_name="python3",
        resources={"metadata": {"path": str(notebook_path.parent)}},
        allow_errors=False,
    )
    print(f"Executing {notebook_path.name} with active kernel ({sys.executable})...", flush=True)
    client.execute()

    nbformat.write(nb, notebook_path)
    print(f"Saved executed notebook: {notebook_path}", flush=True)

    exporter = HTMLExporter()
    exporter.exclude_input_prompt = False
    exporter.exclude_output_prompt = False
    body, _ = exporter.from_notebook_node(nb)
    html_path.parent.mkdir(parents=True, exist_ok=True)
    html_path.write_text(body, encoding="utf-8")
    print(f"Exported HTML report: {html_path} ({html_path.stat().st_size:,} bytes)", flush=True)


if __name__ == "__main__":
    execute_and_export()
