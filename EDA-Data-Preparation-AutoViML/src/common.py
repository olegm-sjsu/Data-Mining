"""Shared, inspectable utilities; notebook cells own the analysis decisions."""
from __future__ import annotations

import contextlib
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import time
import zipfile

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest
from sklearn.feature_selection import mutual_info_regression
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, RobustScaler

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
SOURCES = {
    "airbnb": {
        "url": "https://www.kaggle.com/api/v1/datasets/download/dgomonov/new-york-city-airbnb-open-data",
        "page": "https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data",
        "sha256": "b81bc9808ceaad9a95c8d05501f2a62dcc7d576d412489abc651edd5fa8945ee",
        "member": "AB_NYC_2019.csv",
    },
    "power": {
        "url": "https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip",
        "page": "https://www.kaggle.com/datasets/uciml/electric-power-consumption-data-set",
        "original": "https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption",
        "sha256": "9f84b46ade8a2d8e1286ec4b2b6c2987a45a755c59f263be3b3b3d10dfbda3ff",
        "member": "household_power_consumption.txt",
    },
}


def json_dump(value, path):
    Path(path).write_text(json.dumps(value, indent=2, default=str) + "\n")


def download(name):
    """Download published data, pin the exact archive, read without extracting."""
    source = SOURCES[name]
    path = ROOT / "data" / "raw" / f"{name}.zip"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with requests.get(source["url"], stream=True, timeout=(30, 180)) as response:
            response.raise_for_status()
            temporary = path.with_suffix(".partial")
            with temporary.open("wb") as stream:
                for chunk in response.iter_content(1024 * 1024):
                    stream.write(chunk)
            temporary.replace(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != source["sha256"]:
        raise ValueError(f"Source archive changed: {path}. Review before updating its checksum.")
    with zipfile.ZipFile(path) as archive:
        with archive.open(source["member"]) as stream:
            if name == "airbnb":
                data = pd.read_csv(stream)
            else:
                data = pd.read_csv(stream, sep=";", na_values=["?", ""], low_memory=False)
    return data


def setup(name):
    np.random.seed(SEED)
    plt.rcParams.update({"figure.figsize": (10, 4.5), "figure.dpi": 110, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titleweight": "bold"})
    out = ROOT / "artifacts" / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(exist_ok=True)
    (out / "models").mkdir(exist_ok=True)
    json_dump(SOURCES, ROOT / "artifacts" / "sources.json")
    packages = ["autoviml", "numpy", "pandas", "scipy", "scikit-learn", "ipython", "xgboost"]
    json_dump({p: importlib.metadata.version(p) for p in packages}, out / "versions.json")
    return out


def savefig(out, name):
    plt.tight_layout()
    plt.savefig(out / "figures" / f"{name}.png", dpi=130, bbox_inches="tight")
    plt.show()
    plt.close("all")


def profile(data, out, prefix="raw"):
    """Lightweight automated EDA, complementary to the manual notebook plots."""
    report = pd.DataFrame({"dtype": data.dtypes.astype(str), "missing_n": data.isna().sum(),
                           "missing_pct": data.isna().mean().mul(100), "unique_n": data.nunique()})
    report.to_csv(out / f"{prefix}_profile.csv", index_label="column")
    data.describe(include="all").T.to_csv(out / f"{prefix}_descriptive_statistics.csv", index_label="column")
    numeric = data.select_dtypes("number")
    numeric.corr(method="spearman").to_csv(out / f"{prefix}_spearman.csv", index_label="column")
    rows = []
    for col in data.select_dtypes(exclude="number"):
        for value, n in data[col].fillna("<missing>").value_counts().head(10).items():
            rows.append({"column": col, "value": value, "count": n})
    pd.DataFrame(rows, columns=["column", "value", "count"]).to_csv(out / f"{prefix}_top_categories.csv", index=False)
    return report


def prepare_partitions(frames, y_train, out, max_features=24):
    """Fit every statistical transform on the training partition only.

    Returns processed frames before and after feature-only anomaly removal.
    Cluster selection uses a training-only silhouette score, never target values.
    """
    train, valid, test = frames
    num = train.select_dtypes(include="number").columns.tolist()
    cat = train.columns.difference(num).tolist()
    numeric = Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True))])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.01,
                                 sparse_output=False)),
    ])
    preprocessor = ColumnTransformer([("numeric", numeric, num), ("category", categorical, cat)],
                                    verbose_feature_names_out=False)
    arrays = [preprocessor.fit_transform(train), preprocessor.transform(valid), preprocessor.transform(test)]
    names = preprocessor.get_feature_names_out()
    processed = [pd.DataFrame(a, columns=names, index=f.index).astype(float) for a, f in zip(arrays, frames)]
    # Exclude constants using training only, before fitting distance-based methods.
    varying = processed[0].nunique().gt(1)
    dropped_constants = varying.index[~varying].tolist()
    processed = [f.loc[:, varying].copy() for f in processed]
    robust = RobustScaler().fit(processed[0])
    scaled = [robust.transform(f) for f in processed]
    candidates, cluster_models = [], {}
    for k in range(2, 7):
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(scaled[0])
        score = silhouette_score(scaled[0], km.labels_, sample_size=min(1000, len(train)), random_state=SEED)
        candidates.append({"k": k, "silhouette": score, "inertia": km.inertia_})
        cluster_models[k] = km
    scores = pd.DataFrame(candidates)
    scores.to_csv(out / "clustering_selection.csv", index=False)
    k = int(scores.loc[scores.silhouette.idxmax(), "k"])
    km = cluster_models[k]
    labels = [km.predict(s) for s in scaled]
    # One-hot cluster membership avoids pretending segment IDs have an order.
    for frame, lab in zip(processed, labels):
        for cluster in range(k):
            frame[f"cluster_{cluster}"] = (lab == cluster).astype(float)
    detector = IsolationForest(n_estimators=200, contamination=0.01, random_state=SEED, n_jobs=2)
    detector.fit(scaled[0])
    anomaly_flags = [detector.predict(s) == -1 for s in scaled]
    keep = ~anomaly_flags[0]
    anomaly_table = pd.DataFrame({"partition": ["train", "validation", "test"],
                                  "rows": [len(f) for f in frames],
                                  "flagged": [int(f.sum()) for f in anomaly_flags],
                                  "removed": [int(anomaly_flags[0].sum()), 0, 0]})
    anomaly_table.to_csv(out / "anomaly_audit.csv", index=False)
    mi = mutual_info_regression(processed[0].loc[keep], np.asarray(y_train)[keep], random_state=SEED)
    ranking = pd.Series(mi, index=processed[0].columns, name="mutual_information").sort_values(ascending=False)
    # Keep up to 24 informative features; a minimum of 5 makes weak-signal tasks viable.
    n = min(max_features, max(5, int((ranking > 0).sum())), len(ranking))
    selected = ranking.head(n).index.tolist()
    ranking.to_csv(out / "feature_selection.csv", index_label="feature")
    bundle = {"preprocessor": preprocessor, "varying_columns": processed[0].columns[:-k].tolist(),
              "robust_scaler": robust, "kmeans": km, "anomaly_detector": detector, "selected": selected}
    (out / "models").mkdir(exist_ok=True)
    joblib.dump(bundle, out / "models" / "preparation.joblib")
    json_dump({"encoded_features": len(names), "dropped_constants": dropped_constants,
               "selected_features": selected, "chosen_k": k, "fit_partition": "train only"},
              out / "preparation.json")
    selected_frames = [f[selected] for f in processed]
    for label, f in zip(["train_before_anomalies", "validation", "test"], selected_frames):
        f.to_csv(out / f"prepared_{label}.csv", index_label="row_id")
    selected_frames[0].loc[keep].to_csv(out / "prepared_train.csv", index_label="row_id")
    pd.DataFrame({"row_id": train.index, "cluster": labels[0], "is_anomaly": anomaly_flags[0]}).to_csv(
        out / "train_cluster_anomaly_labels.csv", index=False)
    return selected_frames, keep, labels, scores, anomaly_table, ranking


def metrics(y, pred):
    return {"MAE": mean_absolute_error(y, pred), "RMSE": mean_squared_error(y, pred) ** 0.5,
            "R2": r2_score(y, pred)}


def train_autoviml(X_train, y_train, X_valid, out, family):
    """Run the actual AutoViML package and retain its original console output.

    Recover AutoViML's training-fitted MinMaxScaler so a held-out test set need
    not be supplied until after model selection. Assert prediction parity.
    """
    from autoviml.Auto_ViML import Auto_ViML

    flags = {"linear": None, "forest": False, "xgboost": True}
    # Package internals use n_jobs=-1. Joblib context limits process/thread load.
    working = out / "autoviml_work" / family
    working.mkdir(parents=True, exist_ok=True)
    train = X_train.reset_index(drop=True).copy()
    train["target_value"] = np.asarray(y_train, dtype=float)
    valid = X_valid.reset_index(drop=True).copy()
    old_cwd = Path.cwd()
    start = time.monotonic()
    try:
        os.chdir(working)
        with (out / f"autoviml_{family}.txt").open("w") as log:
            with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                with joblib.parallel_config(backend="loky", n_jobs=2, inner_max_num_threads=1):
                    result = Auto_ViML(train=train, target="target_value", test=valid,
                                       hyper_param="RS", feature_reduction=True,
                                       scoring_parameter="neg_mean_absolute_error",
                                       Boosting_Flag=flags[family], KMeans_Featurizer=False,
                                       Add_Poly=0, Stacking_Flag=False, Binning_Flag=False,
                                       Imbalanced_Flag=False, GPU_flag=False, verbose=0)
        if not isinstance(result, tuple) or len(result) != 4:
            raise RuntimeError(f"AutoViML did not return a trained model; inspect autoviml_{family}.txt")
        model, features, train_mod, valid_mod = result
        scaler = MinMaxScaler().fit(train_mod[features])
        # No automatic polynomial, NLP, binning, or cluster transforms are enabled.
        # Ensure the package has not silently remapped numeric feature values.
        # AutoViML concatenates its internal holdouts with ignore_index=True,
        # losing original row order. Verify each feature's multiset of values.
        np.testing.assert_allclose(np.sort(train_mod[features].to_numpy(), axis=0),
                                   np.sort(train[features].to_numpy(), axis=0), rtol=1e-7, atol=1e-8)
        transformed = pd.DataFrame(scaler.transform(valid[features]), columns=features)
        recovered = np.asarray(model.predict(transformed)).ravel()
        native = valid_mod["target_value_predictions"].to_numpy()
        np.testing.assert_allclose(recovered, native, rtol=1e-5, atol=1e-6)
        bundle = {"model": model, "features": features, "scaler": scaler, "family": family,
                  "prediction_parity_verified": True}
        joblib.dump(bundle, out / "models" / f"autoviml_{family}.joblib")
        json_dump({"family": family, "estimator": type(model).__name__, "features": features,
                   "parameters": model.get_params(), "elapsed_seconds": time.monotonic() - start,
                   "prediction_parity_verified": True}, out / f"autoviml_{family}_metadata.json")
        return bundle, native
    finally:
        os.chdir(old_cwd)
        plt.close("all")


def predict_bundle(bundle, X):
    columns = bundle["features"]
    transformed = pd.DataFrame(bundle["scaler"].transform(X[columns]), columns=columns, index=X.index)
    return np.asarray(bundle["model"].predict(transformed)).ravel()
