"""Generate the brief results artifact directly from the executed CSV/JSON outputs."""
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def markdown_table(frame):
    # Keep report generation independent of the optional 'tabulate' package.
    headings = [str(c) for c in frame.columns]
    lines = ["| " + " | ".join(headings) + " |", "| " + " | ".join(["---"] * len(headings)) + " |"]
    for row in frame.itertuples(index=False, name=None):
        values = [f"{x:.4f}" if isinstance(x, float) else str(x) for x in row]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def summarize():
    text = ["# Results from the executed notebooks\n",
            "Generated from the saved metric, cleaning and selection artifacts by `src/summarize_results.py`. "
            "Model selection uses external validation MAE; the test table contains only the selected AutoViML family and predeclared references.\n"]
    for name, title, unit in [("airbnb", "NYC Airbnb advertised nightly price", "USD per night"),
                               ("power", "One-day-ahead household daily mean power", "kW")]:
        out = ROOT / "artifacts" / name
        selection = json.loads((out / "selection.json").read_text())
        validation = pd.read_csv(out / "validation_metrics.csv")
        test = pd.read_csv(out / "test_metrics.csv")
        anomaly = pd.read_csv(out / "anomaly_audit.csv")
        prep = json.loads((out / "preparation.json").read_text())
        text.extend([f"## {title}\n", f"Error units: **{unit}**. The validation-selected AutoViML family is "
                     f"**{selection['winning_autoviml_family']}**. The best validation candidate including manual baselines is "
                     f"**{selection['all_candidates_best']}**.\n", "### External validation\n", markdown_table(validation),
                     "\n### Held-out test\n", markdown_table(test),
                     f"\nK-means selected **k={prep['chosen_k']}**. "
                     f"Manual selection retained **{len(prep['selected_features'])}** candidate features. "
                     f"Isolation Forest removed **{int(anomaly.iloc[0]['removed'])}** training rows; no validation or test anomalies were removed.\n"])
        hgb = validation.set_index("model").MAE
        change = hgb["HGB_remove_anomalies"] - hgb["HGB_keep_anomalies"]
        text.append(f"In the fixed-feature manual HGB sensitivity comparison, removal changed validation MAE by "
                    f"**{change:+.4f} {unit}** (negative is an improvement). This is not a full preprocessing re-selection ablation.\n")
        if name == "airbnb":
            text.append("The raw dataset has 48,895 rows. EDA uses all training hosts; expensive modeling uses 6,000 "
                        "sampled training rows before anomaly removal. Prices are fitted on log1p scale and evaluated in dollars. "
                        "Large valid prices remain in test, so RMSE reveals substantial tail risk. "
                        "This is a 2019 snapshot of existing listings, not a current-market or new-listing forecast.\n")
        else:
            cleaning = pd.read_csv(out / "cleaning_audit.csv")
            text.extend(["### Calendar and label-quality audit\n", markdown_table(cleaning),
                         "\nDaily targets require at least 95% measured minutes; they are observed means, not imputed labels. "
                         "The past-only feature mutation check and exact lag checks passed. Test forecasts use actual observations "
                         "through the previous day as they arrive, without retraining. A multi-month forecast from a single "
                         "origin was not evaluated.\n"])
    text.extend(["## Interpretation limits\n", "AutoViML's internal random regression holdout and repeated CV are not host-group-aware or time-aware. "
                 "Preprocessing also precedes those inner folds, so internal scores are tuning diagnostics. "
                 "The reported external splits are independent, but only one split was run for each dataset. "
                 "No confidence intervals or nested rolling backtests were computed. The 1% anomaly setting is experimental, "
                 "not a known measurement-error rate. Results do not establish causation or population-wide household performance.\n",
                 "The notebooks contain the supporting distribution, relationship, cluster-selection, feature-selection, "
                 "validation-comparison and residual plots. The electricity notebook also plots the test forecast over time.\n"])
    (ROOT / "artifacts" / "RESULTS.md").write_text("\n".join(text))
    print("Wrote artifacts/RESULTS.md from executed outputs.")


if __name__ == "__main__":
    summarize()
