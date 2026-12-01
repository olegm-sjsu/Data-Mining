"""Meaningful integrity checks on the submitted executed outputs, without retraining."""
import json
from pathlib import Path

import nbformat
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import build_notebooks

ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(path.read_text())


def verify():
    report = {}
    notebooks = [("airbnb", "01_airbnb_tabular", build_notebooks.airbnb),
                 ("power", "02_household_power_timeseries", build_notebooks.power)]
    for name, stem, blueprint in notebooks:
        out = ROOT / "artifacts" / name
        notebook = nbformat.read(ROOT / "notebooks" / f"{stem}.ipynb", as_version=4)
        nbformat.validate(notebook)
        assert [c.source for c in notebook.cells] == [c.source for c in blueprint], "Notebook differs from documented source."
        code_cells = [c for c in notebook.cells if c.cell_type == "code"]
        assert [c.execution_count for c in code_cells] == list(range(1, len(code_cells) + 1))
        assert not [o for c in code_cells for o in c.outputs if o.output_type == "error"]
        embedded_images = sum("image/png" in o.get("data", {}) for c in code_cells for o in c.outputs)
        assert embedded_images >= 5
        html = (ROOT / "artifacts" / f"{stem}.html").read_text()
        assert "<html" in html.lower() and "data:image/png;base64" in html

        for family, expected_class in [("linear", "LinearSVR"), ("forest", "RandomForestRegressor"), ("xgboost", "XGBRegressor")]:
            metadata = read_json(out / f"autoviml_{family}_metadata.json")
            assert metadata["family"] == family and metadata["estimator"] == expected_class
            assert metadata["prediction_parity_verified"] is True
            assert len(metadata["features"]) > 0
            log = (out / f"autoviml_{family}.txt").read_text()
            assert "C O M P L E T E D" in log
            assert "All the 300 fits failed" not in log and "All the 225 fits failed" not in log

        matrices = {p: pd.read_csv(out / f"prepared_{p}.csv", index_col=0)
                    for p in ["train", "train_before_anomalies", "validation", "test"]}
        columns = matrices["train"].columns
        for frame in matrices.values():
            assert frame.columns.equals(columns)
            assert frame.index.is_unique
            assert np.isfinite(frame.to_numpy()).all()
        anomaly = pd.read_csv(out / "anomaly_audit.csv").set_index("partition")
        assert anomaly.loc["validation", "removed"] == 0 and anomaly.loc["test", "removed"] == 0
        assert len(matrices["train"]) == len(matrices["train_before_anomalies"]) - anomaly.loc["train", "removed"]
        assert len(matrices["validation"]) == anomaly.loc["validation", "rows"]
        assert len(matrices["test"]) == anomaly.loc["test", "rows"]

        validation = pd.read_csv(out / "validation_metrics.csv", index_col=0)
        test_metrics = pd.read_csv(out / "test_metrics.csv", index_col=0)
        selection = read_json(out / "selection.json")
        auto = validation.loc[validation.index.str.startswith("AutoViML_")]
        selected_name = "AutoViML_" + selection["winning_autoviml_family"]
        assert auto.MAE.idxmin() == selected_name
        assert not selection["test_used_for_selection"]
        assert [i for i in test_metrics.index if i.startswith("AutoViML_")] == [selected_name]
        predictions = pd.read_csv(out / "test_predictions.csv", index_col=0)
        assert len(predictions) == len(matrices["test"])
        assert list(predictions.index.astype(str)) == list(matrices["test"].index.astype(str))
        recalculated = [mean_absolute_error(predictions.actual, predictions.prediction),
                        mean_squared_error(predictions.actual, predictions.prediction) ** 0.5,
                        r2_score(predictions.actual, predictions.prediction)]
        # XGBoost returns float32 predictions; CSV text round trips retain fewer
        # digits than the original binary values used for in-memory metrics.
        np.testing.assert_allclose(test_metrics.loc[selected_name, ["MAE", "RMSE", "R2"]], recalculated,
                                   rtol=1e-7, atol=1e-8)
        np.testing.assert_allclose(predictions.residual, predictions.actual - predictions.prediction,
                                   rtol=1e-6, atol=1e-4)

        for image in (out / "figures").glob("*.png"):
            with Image.open(image) as plot:
                assert plot.width >= 640 and plot.height >= 300
                plot.verify()
        report[name] = {"executed_code_cells": len(code_cells), "embedded_figures": embedded_images,
                        "actual_AutoViML_models": 3, "prediction_parity_checks": 3,
                        "test_metrics_recomputed": True, "validation_only_selection": True,
                        "validation_test_anomalies_removed": 0}

    power = ROOT / "artifacts" / "power"
    checks = read_json(power / "leakage_checks.json")
    assert checks["past_only_mutation_check"] == "passed" and not checks["target_imputed"]
    split = pd.read_csv(power / "split_manifest.csv", parse_dates=["date"])
    assert split.date.diff().dropna().eq(pd.Timedelta(days=1)).all()
    partition_ranges = split.groupby("partition").date.agg(["min", "max"])
    assert partition_ranges.loc["train", "max"] < partition_ranges.loc["validation", "min"]
    assert partition_ranges.loc["validation", "max"] < partition_ranges.loc["test", "min"]
    cov = pd.read_csv(power / "daily_coverage.csv", index_col=0, parse_dates=True)
    preds = pd.read_csv(power / "test_predictions.csv", index_col=0, parse_dates=True)
    assert cov.loc[preds.index, "Global_active_power"].ge(0.95).all()

    # Recheck host disjointness when the automatically downloaded raw data is present.
    archive = ROOT / "data" / "raw" / "airbnb.zip"
    if archive.exists():
        import zipfile
        with zipfile.ZipFile(archive) as z:
            with z.open("AB_NYC_2019.csv") as stream:
                hosts = pd.read_csv(stream, usecols=["id", "host_id"])
        manifest = pd.read_csv(ROOT / "artifacts" / "airbnb" / "split_manifest.csv")
        combined = hosts.merge(manifest, on="id", validate="one_to_one")
        assert combined.groupby("host_id").partition.nunique().eq(1).all()
        report["airbnb"]["raw_host_disjointness_rechecked"] = True

    (ROOT / "artifacts" / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    print("PASS: executed outputs, provenance, held-out selection, row counts, features, plots, and recomputed metrics.")


if __name__ == "__main__":
    verify()
