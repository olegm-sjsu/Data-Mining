"""Execute both notebooks, fail on any error, and export viewable HTML copies."""
import argparse
import os
from pathlib import Path
import sys
import time

# Before importing nbclient or NumPy-dependent packages.
os.environ.update(MPLBACKEND="Agg", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                  MKL_NUM_THREADS="1", LOKY_MAX_CPU_COUNT="2")

import nbformat
from nbclient import NotebookClient
from nbconvert import HTMLExporter

ROOT = Path(__file__).resolve().parents[1]


def execute(path):
    nb = nbformat.read(path, as_version=4)
    client = NotebookClient(nb, timeout=7200, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}})
    # Use this environment's Python without a global kernelspec installation.
    from jupyter_client import KernelManager
    manager = KernelManager(kernel_name="python3")
    manager.kernel_spec.argv = [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"]
    client.km = manager
    started = time.monotonic()

    def on_cell_start(cell, cell_index, **kwargs):
        if cell.cell_type == "code":
            print(f"{path.name}: cell {cell_index + 1}/{len(nb.cells)}: {cell.source.splitlines()[0][:95]}", flush=True)

    client.on_cell_start = on_cell_start
    try:
        client.execute()
    finally:
        # Preserve executed cells even on error so the failure is inspectable.
        nbformat.write(nb, path)
        if manager.has_kernel:
            manager.shutdown_kernel(now=True)
    errors = [o for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", []) if o.output_type == "error"]
    assert not errors
    body, _ = HTMLExporter(template_name="lab").from_notebook_node(nb)
    (ROOT / "artifacts" / f"{path.stem}.html").write_text(body)
    print(f"COMPLETE {path.name}: {time.monotonic() - started:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("notebooks", nargs="*")
    args = parser.parse_args()
    paths = [ROOT / "notebooks" / name for name in args.notebooks] if args.notebooks else sorted((ROOT / "notebooks").glob("*.ipynb"))
    for path in paths:
        execute(path)
