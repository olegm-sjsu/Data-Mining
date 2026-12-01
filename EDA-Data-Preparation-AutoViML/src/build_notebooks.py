"""Generate original, readable notebooks. Execute with execute_notebooks.py."""
from pathlib import Path
import textwrap
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]


def markdown(text):
    return nbf.v4.new_markdown_cell(textwrap.dedent(text).strip())


def code(text):
    return nbf.v4.new_code_cell(textwrap.dedent(text).strip())


def write(name, cells):
    notebook = nbf.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3 (assignment)", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12.13"},
    })
    nbf.write(notebook, ROOT / "notebooks" / name)


def setup(dataset):
    return code(f'''
        import os, sys
        from pathlib import Path
        # Limit native threads before importing numeric libraries.
        for variable in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
            os.environ[variable] = "1"
        os.environ["LOKY_MAX_CPU_COUNT"] = "2"
        candidates = [Path.cwd(), *Path.cwd().parents]
        ROOT = next((p for p in candidates if (p / "src/common.py").exists()), None)
        if ROOT is None:
            raise RuntimeError("Clone the repository and launch Jupyter inside EDA-Data-Preparation-AutoViML; see README.md.")
        sys.path.insert(0, str(ROOT / "src"))
        import numpy as np
        import pandas as pd
        import matplotlib.pyplot as plt
        import seaborn as sns
        get_ipython().run_line_magic("matplotlib", "inline")
        from IPython.display import display, Markdown
        from common import (SEED, download, setup, profile, savefig, json_dump,
                            prepare_partitions, metrics, train_autoviml, predict_bundle)
        OUT = setup("{dataset}")
        print("Artifacts:", OUT.relative_to(ROOT))
        display(pd.read_json(OUT / "versions.json", typ="series").to_frame("version"))
    ''')


def preparation_cells(subject):
    return [
        markdown('''
        ## Train-only imputation, encoding, clustering, anomaly elimination, and selection

        `prepare_partitions` is fully documented in `src/common.py`. Numeric medians and missingness
        indicators are learned on training rows. Categories use a literal `Missing` level and one-hot
        encoding; rare levels are pooled using a 1% **training** frequency threshold. Unseen validation
        and test categories have a defined encoding. Training constants are discarded.

        Robust scaling (median/IQR) puts distances on comparable units. K-means tries k=2…6 and picks
        the highest training silhouette score (a fixed sample of up to 1,000 rows); cluster IDs are
        one-hot encoded as candidate features. Isolation Forest fits **predictors only**, flags a
        predeclared 1% of training rows, and removes those training rows only. This is a sensitivity
        choice, not proof of bad measurements. Unusual validation and test rows remain in evaluation.

        Mutual information then ranks features using the retained training rows and training target.
        At most 24 features are retained. AutoViML performs an additional selection step on that same
        training partition. None of these fits use validation/test labels. The inner AutoViML scores
        are tuning diagnostics: preprocessing was fitted before its internal folds, so those inner
        scores are not unbiased estimates of the complete pipeline.
        '''),
        code('''
        prepared, keep, cluster_labels, cluster_scores, anomaly_audit, mi = prepare_partitions(
            [X_train, X_valid, X_test], y_train, OUT)
        Xtr_all, Xva, Xte = prepared
        Xtr = Xtr_all.loc[keep]
        ytr = y_train.loc[Xtr.index]
        assert Xtr.notna().all().all() and np.isfinite(Xtr.to_numpy()).all()
        assert Xtr.columns.equals(Xva.columns) and Xtr.columns.equals(Xte.columns)
        display(cluster_scores.round(4), anomaly_audit)
        display(mi.head(24).to_frame())
        ''') ,
        code('''
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        axes[0].plot(cluster_scores.k, cluster_scores.silhouette, "o-")
        axes[0].set(xlabel="Number of clusters", ylabel="Silhouette (higher is better)", title="Training-only cluster selection")
        mi.head(15).sort_values().plot.barh(ax=axes[1], color="#267c8e")
        axes[1].set(title="Training mutual information", xlabel="Estimated dependence on target", ylabel="")
        savefig(OUT, "clustering_and_feature_selection")
        ''') ,
        code(f'''
        cluster_profile = X_train.select_dtypes("number").copy()
        cluster_profile["cluster"] = cluster_labels[0]
        cluster_profile["outcome_for_description_only"] = {subject}
        summary = cluster_profile.groupby("cluster").median()
        summary.insert(0, "n", cluster_profile.groupby("cluster").size())
        summary.to_csv(OUT / "cluster_profiles.csv")
        display(summary.round(3))
        best_k = int(cluster_scores.loc[cluster_scores.silhouette.idxmax(), "k"])
        display(Markdown(f"The selected **k={{best_k}}** maximizes silhouette among the tested values. "
                         "The table describes segment medians; IDs have no intrinsic order. "
                         "Outcome summaries describe the clusters after fitting and were not used to form them."))
        cluster_sizes = pd.Series(cluster_labels[0]).value_counts().sort_index()
        smallest_share = cluster_sizes.min() / cluster_sizes.sum()
        if smallest_share < 0.05:
            display(Markdown(f"**Caution:** the smallest cluster contains only **{{smallest_share:.1%}}** "
                             "of training rows. A high silhouette can isolate an extreme subgroup instead of "
                             "revealing balanced market segments. Inspect the host-listing-count medians above: "
                             "robust scaling does not bound extreme counts. Log-only distance features or "
                             "alternative scaling would be useful sensitivity checks, not completed work here."))
        ''') ,
    ]


def model_cells(is_airbnb):
    inverse = "np.maximum(0, np.expm1(p))" if is_airbnb else "np.maximum(0, p)"
    target_unit = "USD per night" if is_airbnb else "kW (daily mean power)"
    return [
        markdown('''
        ## AutoML: three model families through AutoViML

        These are real calls to `autoviml.Auto_ViML.Auto_ViML`, with randomized hyperparameter search
        and feature reduction enabled. We compare the linear (`Boosting_Flag=None`), forest (`False`),
        and XGBoost (`True`) families. The package selects the exact estimator and hyperparameters
        within each family; the metadata files record the estimator actually returned.

        Only the training frame and **unlabeled validation predictors** enter each call. The test
        predictors are withheld until the winning family is selected by external validation MAE.
        `common.train_autoviml` recovers the package's training-fitted MinMax scaler and asserts that
        its predictions match AutoViML's native validation predictions. This prevents the common
        error of applying a scaled estimator directly to unscaled future data.

        All original package output is retained in `artifacts/.../autoviml_*.txt`. Package warnings,
        tuning metrics and ensemble diagnostics in those logs are distinct from the external scores
        reported below. Failure raises an error; no substitute model is silently called AutoViML.
        '''),
        code(f'''
        def inverse_target(p):
            return {inverse}

        models, validation_rows, validation_predictions = {{}}, [], {{}}
        for family in ["linear", "forest", "xgboost"]:
            print("Running actual AutoViML:", family, flush=True)
            bundle, transformed_predictions = train_autoviml(Xtr, ytr, Xva, OUT, family)
            models[family] = bundle
            predictions = inverse_target(transformed_predictions)
            validation_predictions[family] = predictions
            result = {{"model": "AutoViML_" + family, "estimator": type(bundle["model"]).__name__,
                      **metrics(y_valid_original, predictions)}}
            validation_rows.append(result)
            print(result, flush=True)
        validation = pd.DataFrame(validation_rows).set_index("model")
        ''') ,
        markdown('''
        ### Baselines and anomaly-removal sensitivity

        A median dummy model is a minimum reference. A fixed HistGradientBoosting model is trained
        both with and without the flagged training anomalies, using identical preprocessing and
        selected features. This isolates the effect of row removal **conditional on the selected
        feature set**; it is not a full re-selection ablation. These are explicitly manual baselines,
        separate from the three AutoViML families. Negative validation/test predictions are clipped
        at zero using the predeclared physical domain rule.
        '''),
        code('''
        from sklearn.ensemble import HistGradientBoostingRegressor
        manual_models = {}
        for label, xx, yy in [("HGB_keep_anomalies", Xtr_all, y_train),
                              ("HGB_remove_anomalies", Xtr, ytr)]:
            model = HistGradientBoostingRegressor(max_iter=180, max_leaf_nodes=15,
                                                  l2_regularization=5, random_state=SEED)
            model.fit(xx, yy)
            manual_models[label] = model
            predictions = inverse_target(model.predict(Xva))
            validation_predictions[label] = predictions
            validation.loc[label] = [type(model).__name__, *metrics(y_valid_original, predictions).values()]
        dummy = np.repeat(np.median(y_train_original), len(Xva))
        validation_predictions["Median_baseline"] = dummy
        validation.loc["Median_baseline"] = ["Median", *metrics(y_valid_original, dummy).values()]
        ''') ,
        *([] if is_airbnb else [code('''
        # Rolling one-day-ahead naive forecasts use observations available by t-1.
        for name, lag in [("Naive_yesterday", 1), ("Seasonal_naive_week", 7)]:
            predictions = causal_power.shift(lag).reindex(X_valid.index).fillna(np.median(y_train_original))
            validation_predictions[name] = predictions.to_numpy()
            validation.loc[name] = [name, *metrics(y_valid_original, predictions).values()]
        ''')]),
        code(f'''
        validation = validation.sort_values("MAE")
        validation.to_csv(OUT / "validation_metrics.csv")
        display(validation.round(4))
        validation.MAE.sort_values().plot.barh(color="#267c8e")
        plt.xlabel("Validation MAE ({target_unit}); lower is better")
        plt.title("External validation: AutoViML and baselines")
        savefig(OUT, "validation_model_comparison")
        automl_rows = validation.loc[validation.index.str.startswith("AutoViML_")]
        winner_name = automl_rows.MAE.idxmin()
        winner = winner_name.removeprefix("AutoViML_")
        json_dump({{"winning_autoviml_family": winner, "selection_metric": "external_validation_MAE",
                   "all_candidates_best": validation.MAE.idxmin(), "test_used_for_selection": False}}, OUT / "selection.json")
        display(Markdown(f"**Selected AutoViML family: {{winner}}**, based only on validation MAE. "
                         f"The best candidate including baselines is **{{validation.MAE.idxmin()}}**. "
                         "AutoML is not assumed to beat a well-chosen simple model."))
        ''') ,
        markdown('''
        ## Final held-out evaluation (one selected AutoViML model)

        The selected model remains fitted on the original training rows. We do not refit or tune
        after inspecting test results. We score the selected AutoViML model and predeclared simple
        references. MAE measures a typical absolute error, RMSE gives large mistakes more weight,
        and R² compares squared error with the test mean (it can be negative).
        '''),
        code('''
        test_predictions = inverse_target(predict_bundle(models[winner], Xte))
        final_rows = [{"model": winner_name, **metrics(y_test_original, test_predictions)}]
        dummy_test = np.repeat(np.median(y_train_original), len(Xte))
        final_rows.append({"model": "Median_baseline", **metrics(y_test_original, dummy_test)})
        manual_winner = validation.loc[list(manual_models)].MAE.idxmin()
        manual_test = inverse_target(manual_models[manual_winner].predict(Xte))
        final_rows.append({"model": manual_winner, **metrics(y_test_original, manual_test)})
        ''') ,
        *([] if is_airbnb else [code('''
        for name, lag in [("Naive_yesterday", 1), ("Seasonal_naive_week", 7)]:
            predictions = causal_power.shift(lag).reindex(X_test.index).fillna(np.median(y_train_original))
            final_rows.append({"model": name, **metrics(y_test_original, predictions)})
        ''')]),
        code('''
        final_metrics = pd.DataFrame(final_rows).set_index("model")
        final_metrics.to_csv(OUT / "test_metrics.csv")
        display(final_metrics.round(4))
        predictions_table = pd.DataFrame({"actual": np.asarray(y_test_original),
                                           "prediction": test_predictions}, index=X_test.index)
        predictions_table["residual"] = predictions_table.actual - predictions_table.prediction
        predictions_table.to_csv(OUT / "test_predictions.csv", index_label="row_id")
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        axes[0].scatter(y_test_original, test_predictions, alpha=0.35, s=12)
        bounds = [min(y_test_original.min(), test_predictions.min()), max(y_test_original.max(), test_predictions.max())]
        axes[0].plot(bounds, bounds, "--", color="black")
        axes[0].set(title="Held-out actual vs predicted", xlabel="Actual", ylabel="Prediction")
        axes[1].hist(predictions_table.residual, bins=45, color="#267c8e")
        axes[1].set(title="Held-out residuals", xlabel="Actual − prediction", ylabel="Rows")
        savefig(OUT, "test_diagnostics")
        ''') ,
    ]


airbnb = [
    markdown('''
    # Part 1(i) — NYC Airbnb: mixed-data EDA, preparation, clustering, and AutoViML

    **Question:** How accurately can we estimate the advertised nightly price of an existing NYC
    Airbnb listing from its location, room type, listing text summary, availability, and review history?
    This is an analysis of the 2019 snapshot, not a claim about today's market or new listings with
    no history. Advertised price is not revenue, occupancy, or a causal effect of any feature.

    **Data:** [New York City Airbnb Open Data (Kaggle)](https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data),
    `AB_NYC_2019.csv`, downloaded directly from the public Kaggle dataset API. The archive checksum
    is verified before use. No instructor notebook was copied. Continuous, count, categorical,
    geographic, date, text, identifier, and derived Boolean features are represented.

    **Execution:** Use Python 3.12 and `requirements.txt`; `README.md` gives exact commands.
    All charts, tables, fitted-model metadata and package logs are generated by these cells.
    Full raw data and local binary models are excluded from Git to avoid bulky downloads;
    both are reproducible. All other submission artifacts are committed.

    **AI assistance:** AI assisted with code, debugging and explanations. Read the reasoning and
    limitations in every section and use `EXPLANATION_GUIDE.md` to prepare to explain the work.
    '''),
    setup("airbnb"),
    markdown('''
    ## Raw audit before cleaning

    We first inspect shape, raw types, nulls, duplicate rows/IDs and distributions. Missing values
    must be interpreted: missing review dates/rates often indicate no reviews, while a missing
    listing name is a separate text-quality issue. We never fill a missing target with a guess.
    '''),
    code('''
    raw = download("airbnb")
    assert {"id", "host_id", "price", "last_review", "room_type"}.issubset(raw.columns)
    audit = profile(raw, OUT)
    print("Raw shape:", raw.shape, "Exact duplicate rows:", raw.duplicated().sum(),
          "Repeated listing IDs:", raw.id.duplicated().sum())
    display(raw.head(), audit)
    '''),
    markdown('''
    ## Separate hosts before learning anything from the data

    We use deterministic 60/20/20 **host-group** splits. A host's listings cannot appear in more
    than one partition, preventing host-specific similarities from overstating generalization.
    Row proportions vary because hosts have different numbers of listings. Manual EDA below uses
    the training partition. Full-table descriptive audit above is for provenance and schema checks.
    '''),
    code('''
    from sklearn.model_selection import GroupShuffleSplit
    assert raw.id.is_unique, "Investigate duplicate listing IDs before splitting."
    outer = GroupShuffleSplit(n_splits=1, train_size=0.8, random_state=SEED)
    development_idx, test_idx = next(outer.split(raw, groups=raw.host_id))
    development = raw.iloc[development_idx]
    inner = GroupShuffleSplit(n_splits=1, train_size=0.75, random_state=SEED)
    train_idx, valid_idx = next(inner.split(development, groups=development.host_id))
    train_raw, valid_raw, test_raw = development.iloc[train_idx].copy(), development.iloc[valid_idx].copy(), raw.iloc[test_idx].copy()
    host_sets = [set(d.host_id) for d in [train_raw, valid_raw, test_raw]]
    assert not host_sets[0] & host_sets[1] and not host_sets[0] & host_sets[2] and not host_sets[1] & host_sets[2]
    pd.concat([d.assign(partition=p)[["id", "partition"]] for p, d in
               zip(["train", "validation", "test"], [train_raw, valid_raw, test_raw])]).to_csv(OUT / "split_manifest.csv", index=False)
    display(pd.DataFrame({"partition": ["train", "validation", "test"],
                          "rows": [len(d) for d in [train_raw, valid_raw, test_raw]],
                          "distinct_hosts": [d.host_id.nunique() for d in [train_raw, valid_raw, test_raw]]}))
    ''') ,
    markdown('''
    ## Manual EDA: missingness, skew, long stays, and market composition

    Raw and log price histograms show why squared-error regression in dollars can be dominated by
    a few expensive listings. A log transform compresses that tail without declaring it invalid.
    Stay lengths and counts have similarly skewed distributions. Category plots reveal how much
    support exists for borough and room-type comparisons.
    '''),
    code('''
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    train_raw.isna().mean().sort_values().tail(8).mul(100).plot.barh(ax=axes[0, 0], color="#267c8e")
    axes[0, 0].set(title="Training missingness", xlabel="Percent")
    axes[0, 1].hist(train_raw.price, bins=60, color="#267c8e")
    axes[0, 1].set(title="Price: original dollars", xlabel="USD per night", ylabel="Listings")
    axes[0, 2].hist(np.log1p(train_raw.price.clip(lower=0)), bins=50, color="#267c8e")
    axes[0, 2].set(title="log(1 + price)", xlabel="Log price")
    train_raw.neighbourhood_group.value_counts().plot.bar(ax=axes[1, 0], color="#267c8e")
    axes[1, 0].set(title="Borough representation", ylabel="Listings")
    train_raw.room_type.value_counts().plot.bar(ax=axes[1, 1], color="#267c8e")
    axes[1, 1].set(title="Room-type representation")
    axes[1, 2].hist(np.log1p(train_raw.minimum_nights), bins=40, color="#267c8e")
    axes[1, 2].set(title="Minimum-stay long tail", xlabel="log(1 + minimum nights)")
    savefig(OUT, "raw_univariate_eda")
    ''') ,
    code('''
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    sns.boxplot(data=train_raw.assign(log_price=np.log1p(train_raw.price)), x="neighbourhood_group",
                y="log_price", showfliers=False, ax=axes[0], color="#8bbac3")
    axes[0].set(title="Borough and price (boxes hide fliers)", xlabel="", ylabel="log(1 + price)")
    axes[0].tick_params(axis="x", labelrotation=30)
    points = axes[1].scatter(train_raw.longitude, train_raw.latitude,
                              c=np.log1p(train_raw.price), s=3, alpha=0.5, cmap="viridis")
    axes[1].set(title="Geographic price variation", xlabel="Longitude", ylabel="Latitude")
    fig.colorbar(points, ax=axes[1], label="log(1 + price)")
    cols = ["price", "minimum_nights", "number_of_reviews", "reviews_per_month", "availability_365", "calculated_host_listings_count"]
    heatmap_labels = ["Price", "Min nights", "Reviews", "Reviews/mo", "Availability", "Host listings"]
    correlation = train_raw[cols].corr(method="spearman")
    correlation.index = correlation.columns = heatmap_labels
    sns.heatmap(correlation, annot=True, fmt=".2f", cmap="vlag", center=0,
                vmin=-1, vmax=1, ax=axes[2], cbar=False)
    axes[2].tick_params(axis="x", labelrotation=45)
    axes[2].set(title="Spearman rank relationships")
    savefig(OUT, "raw_multivariate_eda")
    summary = train_raw.groupby(["neighbourhood_group", "room_type"]).price.agg(["size", "median", "mean"])
    summary.to_csv(OUT / "borough_room_price_summary.csv")
    display(summary.round(2))
    missing_review_no_history = ((train_raw.number_of_reviews == 0) & train_raw.last_review.isna()).sum()
    display(Markdown(f"**Measured observations:** training median price is **${train_raw.price.median():.0f}**, "
                     f"while its mean is **${train_raw.price.mean():.2f}**. "
                     f"**{missing_review_no_history:,}** listings have no reviews and no last-review date. "
                     "This supports treating absent review history as structural missingness. "
                     "Borough/room-type associations are descriptive and do not establish causation."))
    ''') ,
    markdown('''
    ## Deterministic cleaning and feature engineering

    Remove exact duplicate rows and rows with price ≤0, invalid NYC bounding-box coordinates,
    nonpositive minimum nights, negative reviews, or availability outside [0,365]. Record each
    reason without overlapping double counting. The geographic rectangle is a broad validity check,
    not an exact city boundary. Large valid prices/stays remain; no test-target percentile trimming.

    Parse `last_review` with coercion. For no-review listings set the review rate to 0 and add a
    `has_reviews` flag. A missing date has no invented age: its age remains null for train-median
    imputation plus a missingness indicator. Review age is measured relative to a fixed reference
    day, **2019-07-09**, chosen just after the snapshot's review window; this is an analytical
    convention, not a verified scrape date. Empty names produce a length of 0 plus a missing flag.

    IDs, host names, the raw name and the raw date are excluded from model input. Short text-length
    features retain a modest text signal without memorizing names. `neighbourhood` is retained with
    training-only rare-category pooling. Count features receive log1p versions. We model **log1p
    price**, then invert predictions to dollars. This favors relative accuracy; raw-dollar MAE/RMSE
    still expose costly mistakes in the tail.
    '''),
    code('''
    cleaning_records = []
    def clean(frame, partition):
        d = frame.copy()
        n = len(d)
        d = d.drop_duplicates()
        cleaning_records.append({"partition": partition, "rule": "exact_duplicates", "removed": n - len(d)})
        rules = {"nonpositive_price": d.price.gt(0),
                 "invalid_geography": d.latitude.between(40.4, 41.1) & d.longitude.between(-74.3, -73.6),
                 "invalid_minimum_nights": d.minimum_nights.ge(1),
                 "negative_review_count": d.number_of_reviews.ge(0),
                 "invalid_availability": d.availability_365.between(0, 365)}
        for reason, acceptable in rules.items():
            before = len(d)
            d = d.loc[acceptable.reindex(d.index)]
            cleaning_records.append({"partition": partition, "rule": reason, "removed": before - len(d)})
        return d

    train_clean, valid_clean, test_clean = [clean(d, p) for d, p in zip(
        [train_raw, valid_raw, test_raw], ["train", "validation", "test"])]
    cleaning = pd.DataFrame(cleaning_records)
    cleaning.to_csv(OUT / "cleaning_audit.csv", index=False)
    display(cleaning)
    # EDA uses all training rows. Fit expensive AutoML on a reproducible sample only.
    TRAIN_CAP = 6000
    train_model = train_clean.sample(n=min(TRAIN_CAP, len(train_clean)), random_state=SEED).sort_index()
    pd.DataFrame({"row_id": train_model.index}).to_csv(OUT / "training_sample.csv", index=False)

    def features(d):
        x = d[["neighbourhood_group", "neighbourhood", "latitude", "longitude", "room_type",
               "minimum_nights", "number_of_reviews", "reviews_per_month",
               "calculated_host_listings_count", "availability_365"]].copy()
        has_reviews = d.number_of_reviews.gt(0)
        x["has_reviews"] = has_reviews.astype(int)
        x.loc[~has_reviews, "reviews_per_month"] = 0
        parsed = pd.to_datetime(d.last_review, format="%Y-%m-%d", errors="coerce")
        x["days_since_review"] = (pd.Timestamp("2019-07-09") - parsed).dt.days.where(has_reviews)
        x["name_missing"] = d.name.isna().astype(int)
        x["name_length"] = d.name.fillna("").str.len()
        x["name_words"] = d.name.fillna("").str.split().str.len()
        for col in ["minimum_nights", "number_of_reviews", "calculated_host_listings_count"]:
            x["log_" + col] = np.log1p(x[col])
        return x

    X_train, X_valid, X_test = [features(d) for d in [train_model, valid_clean, test_clean]]
    y_train_original, y_valid_original, y_test_original = [d.price.astype(float) for d in [train_model, valid_clean, test_clean]]
    y_train = np.log1p(y_train_original)
    print("Model partition sizes:", len(X_train), len(X_valid), len(X_test))
    profile(X_train, OUT, "engineered_train")
    assert "price" not in X_train and "host_id" not in X_train
    ''') ,
    *preparation_cells("y_train_original"),
    *model_cells(True),
    code('''
    error_groups = test_clean[["neighbourhood_group", "room_type", "price"]].copy()
    error_groups["absolute_error"] = np.abs(np.asarray(y_test_original) - test_predictions)
    groups = error_groups.groupby(["neighbourhood_group", "room_type"]).agg(
        n=("absolute_error", "size"), MAE=("absolute_error", "mean"), median_price=("price", "median"))
    groups.to_csv(OUT / "test_group_errors.csv")
    display(groups.round(2))
    mae = final_metrics.loc[winner_name, "MAE"]
    removed = int(anomaly_audit.loc[0, "removed"])
    display(Markdown(f"**Result:** the selected AutoViML {winner} model has held-out MAE **${mae:.2f}**. "
                     f"Training-only anomaly removal excluded **{removed}** rows. "
                     "The group table shows where errors differ; small groups have uncertain estimates. "
                     "Compare the RMSE with MAE to see how strongly expensive listings affect error."))
    ''') ,
    markdown('''
    ## What I would explain and improve

    - The raw data include dates, text, locations, categories and skewed numeric counts. The null
      review fields often have a meaningful explanation; blindly filling every column with a mean
      would erase it. No extreme price is automatically assumed to be wrong.
    - Hosts are separated across train/validation/test. Training is capped at 6,000 rows for a
      practical CPU run; this limits accuracy and is not a claim that the full dataset was modeled.
    - Cluster labels describe similar listings. Isolation Forest flags rare feature combinations,
      not fraud. Its 1% contamination is an experimental choice checked against a no-removal model.
    - Every fitted transform uses training only. Test predictions come from the validation-selected
      family, with verified scaling. AutoViML's internal random folds do not respect host groups;
      the external host-separated evaluation is the relevant generalization estimate.
    - Review and availability fields exist for **existing** listings at the snapshot. A new-listing
      price estimator would require a different feature contract and evaluation. Unmeasured quality,
      amenities, size and advertising behavior limit interpretation. No causal claims are justified.
    - Try spatial holdouts, repeated host-group validation, a full-training-data run, richer listing
      features, and uncertainty intervals as follow-up work; they were not executed in this submission.
    '''),
]


power = [
    markdown('''
    # Part 1(ii) — Household electricity: time-series EDA and one-day-ahead AutoViML

    **Question:** At the end of day t−1, predict the average active power (kW) on day t for one
    household. We aggregate minute measurements to daily means, retain a complete daily calendar,
    and evaluate rolling **one-day-ahead** predictions. Previous validation/test observations may
    become available for a later day's lag features; the fitted model is never retrained on them.
    This is not a fixed-origin forecast of the whole test period and not household-level population
    generalization.

    **Kaggle dataset:** [Household Electric Power Consumption](https://www.kaggle.com/datasets/uciml/electric-power-consumption-data-set).
    For reliable credential-free download we use its
    [original UCI archive](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption),
    attributed to Georges Hebrail and Alice Berard (2006), DOI
    [10.24432/C58K54](https://doi.org/10.24432/C58K54), CC BY 4.0. This is the UCI source of the Kaggle
    dataset, not an independently substituted dataset. The exact archive checksum is recorded.

    UCI documents minute sampling from December 2006 to November 2010 and real missing measurements.
    We measure missingness ourselves, inspect temporal structure before preprocessing, and explain
    coverage filtering, causal imputation, clusters, anomaly elimination, feature selection, and
    three actual AutoViML model families. No tutorial notebook was copied.

    **Execution:** Python 3.12 and the pinned requirements; see `README.md`. AI assisted with code,
    debugging and explanations. The saved outputs are generated by executing these cells.
    '''),
    setup("power"),
    markdown('''
    ## Raw quality audit and timestamp parsing

    The file is semicolon-delimited; `?` and empty measurement fields are missing, not zeros.
    `Global_active_power` is minute-average kW, voltage is V, current is A, and submetering is Wh
    per minute. These units must not be added together without conversion. Date strings are
    explicitly parsed as **day/month/year**, not inferred as US month/day/year.
    '''),
    code('''
    raw = download("power")
    assert {"Date", "Time", "Global_active_power", "Voltage"}.issubset(raw.columns)
    raw_profile = profile(raw, OUT)
    display(raw.head(), raw_profile)
    stamp = pd.to_datetime(raw.Date + " " + raw.Time, format="%d/%m/%Y %H:%M:%S", errors="coerce")
    sensors = raw.drop(columns=["Date", "Time"]).apply(pd.to_numeric, errors="coerce")
    print("Minute rows:", len(raw), "Unparseable timestamps:", stamp.isna().sum(),
          "Duplicate timestamps:", stamp.duplicated().sum())
    print("Measured time span:", stamp.min(), "through", stamp.max())
    missing_minutes = int(raw.Global_active_power.isna().sum())
    print("Missing active-power measurements:", missing_minutes)
    ''') ,
    markdown('''
    ## Calendar and split policy (before detailed EDA)

    We fix chronological boundaries at 60% and 80% of the full daily calendar. The future test
    interval stays untouched during model choice. Detailed EDA uses only the first interval.
    Physical checks mark negative power/current/submetering and nonpositive voltage as missing.
    The original file should not have duplicate timestamps; an assertion requires investigation if
    that changes, rather than silently aggregating duplicate records.

    Timestamps are treated as the naive local calendar supplied by the source. A complete 1,440
    minute day is our coverage convention. The file does not supply timezone offsets; we do not
    fabricate daylight-saving corrections.
    '''),
    code('''
    assert stamp.notna().all(), "Investigate invalid dates before resampling."
    assert not stamp.duplicated().any(), "Investigate repeated minute timestamps."
    sensors.index = pd.DatetimeIndex(stamp, name="timestamp")
    sensors = sensors.sort_index()
    invalid_values = {}
    for col in sensors:
        invalid = sensors[col].le(0) if col == "Voltage" else sensors[col].lt(0)
        invalid_values[col] = int(invalid.sum())
        sensors.loc[invalid, col] = np.nan
    expected = pd.date_range(sensors.index.min(), sensors.index.max(), freq="min")
    absent_timestamps = len(expected.difference(sensors.index))
    print("Absent minute timestamps inside source span:", absent_timestamps)
    sensors = sensors.reindex(expected)
    daily_raw = sensors.resample("D").mean()
    daily_counts = sensors.resample("D").count()
    coverage = daily_counts / 1440.0
    calendar = daily_raw.index
    cut1, cut2 = calendar[int(0.6 * len(calendar))], calendar[int(0.8 * len(calendar))]
    train_days = daily_raw.loc[daily_raw.index < cut1]
    print("Validation starts:", cut1.date(), "Test starts:", cut2.date())
    json_dump({"raw_rows": len(raw), "unparseable_timestamps": int(stamp.isna().sum()),
               "duplicate_timestamps": int(stamp.duplicated().sum()), "absent_minute_timestamps": absent_timestamps,
               "missing_active_power_minutes": missing_minutes, "invalid_physical_values": invalid_values,
               "validation_start": str(cut1.date()), "test_start": str(cut2.date()),
               "aggregation": "daily arithmetic mean of observed minute-average kW"}, OUT / "raw_audit.json")
    daily_raw.to_csv(OUT / "daily_observed_means.csv", index_label="date")
    coverage.to_csv(OUT / "daily_coverage.csv", index_label="date")
    del raw  # The full minute frame is not needed after the documented aggregation.
    ''') ,
    markdown('''
    ## Time-series EDA before imputing values

    We inspect gaps, coverage, distribution, trend, weekly patterns, annual seasonality, correlations,
    and serial dependence. Partial boundary days and sensor outages can create misleading low
    coverage means. ACF is computed from consecutive *calendar* days; dropping gaps first would
    wrongly redefine a lag as "previous available observation."
    '''),
    code('''
    train_coverage = coverage.loc[train_days.index, "Global_active_power"]
    good_train = train_days.Global_active_power.where(train_coverage.ge(0.95))
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    good_train.plot(ax=axes[0, 0], alpha=0.55, linewidth=0.8, label="Observed daily mean (≥95% coverage)")
    good_train.rolling(28, min_periods=14).mean().plot(ax=axes[0, 0], linewidth=2, label="Trailing 28-day mean")
    axes[0, 0].set(title="Training series: gaps preserved", ylabel="Average kW")
    axes[0, 0].legend(fontsize=8)
    train_coverage.plot(ax=axes[0, 1], color="#b35e35")
    axes[0, 1].axhline(0.95, color="black", linestyle="--")
    axes[0, 1].set(title="Daily active-power coverage", ylabel="Observed / 1,440 minutes")
    good_train.dropna().hist(bins=35, ax=axes[1, 0], color="#267c8e")
    axes[1, 0].set(title="Daily power distribution", xlabel="Average kW", ylabel="Days")
    seasonal = pd.DataFrame({"power": good_train, "month": good_train.index.month})
    sns.boxplot(data=seasonal, x="month", y="power", ax=axes[1, 1], color="#8bbac3")
    axes[1, 1].set(title="Training month-of-year pattern", ylabel="Average kW")
    savefig(OUT, "raw_temporal_eda")
    ''') ,
    code('''
    autocorrelation = pd.Series({lag: good_train.corr(good_train.shift(lag)) for lag in range(1, 36)}, name="ACF_pairwise")
    autocorrelation.to_csv(OUT / "training_autocorrelation.csv", index_label="calendar_day_lag")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].stem(autocorrelation.index, autocorrelation.values)
    axes[0].set(title="Training autocorrelation (pairwise observed)", xlabel="Calendar-day lag", ylabel="Pearson r")
    dow = pd.DataFrame({"power": good_train, "weekday": good_train.index.dayofweek})
    sns.boxplot(data=dow, x="weekday", y="power", ax=axes[1], color="#8bbac3")
    axes[1].set(title="Weekday profile (Monday = 0)", ylabel="Average kW")
    sensor_labels = ["Active kW", "Reactive", "Voltage", "Current", "Meter 1", "Meter 2", "Meter 3"]
    sensor_corr = train_days.corr(method="spearman")
    sensor_corr.index = sensor_corr.columns = sensor_labels
    sns.heatmap(sensor_corr, cmap="vlag", center=0, annot=True, fmt=".1f", ax=axes[2], cbar=False)
    axes[2].tick_params(axis="x", labelrotation=45)
    axes[2].set(title="Daily sensor Spearman correlations")
    savefig(OUT, "seasonality_autocorrelation_relationships")
    display(good_train.describe().to_frame("power_kW"))
    profile(train_days, OUT, "daily_train_before_imputation")
    display(Markdown(f"**Measured observations:** {int(train_coverage.lt(0.95).sum())} training days "
                     "have less than 95% active-power coverage. "
                     f"The lag-1 correlation is **{autocorrelation.loc[1]:.3f}** and lag-7 is "
                     f"**{autocorrelation.loc[7]:.3f}**. "
                     "These are descriptive associations, not a stationarity test or proof of predictability. "
                     "The monthly boxes motivate annual calendar features and a weekly naive baseline."))
    ''') ,
    markdown('''
    ## Clean daily labels and build strictly past-only predictors

    - A target day needs at least **95% observed active-power minutes**. Its label is the observed
      mean (at most 5% missing), an approximation to the complete-day mean. Lower-coverage and
      partial boundary days remain in the calendar but have missing labels and are excluded from
      **scoring and training**, with counts recorded. Labels are never imputed.
    - Each sensor's daily predictor summary also needs 95% coverage. Short historical gaps are
      forward-filled for at most three days, using only earlier observations. Remaining predictor
      gaps receive training-fitted median imputation and missingness indicators later.
    - Day-t predictors include power lags 1/2/3/7/14/28, lag-1 values of other sensors, prior-day
      coverage, and shifted trailing 7/28-day means, standard deviations, minima and maxima. Shift
      happens **before** rolling; otherwise day t would leak into its own forecast.
    - Calendar sin/cos features for weekday and day of year are known in advance. No day-t voltage,
      current, reactive power, submetering, or power enters the feature matrix. In particular,
      same-day current is a tempting but leaking predictor of same-day power.
    - We reserve the first 28 days as lag warm-up. Lag missingness can still be handled by the
      imputer. We keep calendar gaps before shifting and never interpolate backward from the future.
    '''),
    code('''
    MIN_COVERAGE = 0.95
    reliable = daily_raw.where(coverage.ge(MIN_COVERAGE))
    causal = reliable.ffill(limit=3)
    causal_power = causal.Global_active_power
    target = reliable.Global_active_power.rename("target_kW")

    def make_features(history, raw_coverage):
        x = pd.DataFrame(index=history.index)
        power = history.Global_active_power
        for lag in [1, 2, 3, 7, 14, 28]:
            x[f"power_lag_{lag}"] = power.shift(lag)
        for col in history.columns.drop("Global_active_power"):
            x[f"{col}_lag_1"] = history[col].shift(1)
        prior = power.shift(1)
        for window in [7, 28]:
            rolling = prior.rolling(window, min_periods=max(3, window // 2))
            x[f"power_mean_{window}"] = rolling.mean()
            x[f"power_std_{window}"] = rolling.std()
            x[f"power_min_{window}"] = rolling.min()
            x[f"power_max_{window}"] = rolling.max()
        x["coverage_lag_1"] = raw_coverage.Global_active_power.shift(1)
        x["dow_sin"] = np.sin(2 * np.pi * x.index.dayofweek / 7)
        x["dow_cos"] = np.cos(2 * np.pi * x.index.dayofweek / 7)
        x["year_sin"] = np.sin(2 * np.pi * (x.index.dayofyear - 1) / 365.25)
        x["year_cos"] = np.cos(2 * np.pi * (x.index.dayofyear - 1) / 365.25)
        x["weekend"] = (x.index.dayofweek >= 5).astype(int)
        return x

    all_features = make_features(causal, coverage)
    eligible = target.notna() & (np.arange(len(target)) >= 28)
    split_masks = [calendar < cut1, (calendar >= cut1) & (calendar < cut2), calendar >= cut2]
    partition_frames = [all_features.loc[eligible & mask] for mask in split_masks]
    X_train, X_valid, X_test = partition_frames
    y_train_original, y_valid_original, y_test_original = [target.loc[x.index] for x in partition_frames]
    y_train = y_train_original.copy()
    assert X_train.index.max() < X_valid.index.min() < X_test.index.min()
    assert X_valid.index.max() < X_test.index.min()
    assert (X_train.index.to_series().diff().dropna() >= pd.Timedelta("1D")).all()
    cleaning = pd.DataFrame({"partition": ["train", "validation", "test"],
                              "calendar_days": [int(m.sum()) for m in split_masks],
                              "low_coverage_target_days": [int((target.isna() & m).sum()) for m in split_masks],
                              "warmup_valid_target_days": [int((target.notna() & m & (np.arange(len(target)) < 28)).sum()) for m in split_masks],
                              "retained_labeled_days": [len(x) for x in partition_frames]})
    cleaning.to_csv(OUT / "cleaning_audit.csv", index=False)
    display(cleaning)
    display(X_train.head())
    manifest = pd.DataFrame({"date": calendar, "eligible": eligible.to_numpy(),
                              "partition": np.select(split_masks, ["train", "validation", "test"], default="unknown")})
    manifest.to_csv(OUT / "split_manifest.csv", index=False)
    profile(X_train, OUT, "engineered_train")
    ''') ,
    markdown('''
    ### Check the feature contract against an adversarial future change

    As a meaningful leakage check, replace **all sensor measurements from a cutoff onward** with
    an extreme value and rebuild features. Every feature through the cutoff itself must be
    unchanged: a day-t forecast may only see measurements through t−1. Features after the cutoff
    are allowed to change. This catches unshifted rolling or same-day sensor leakage.
    '''),
    code('''
    probe_day = X_valid.index[len(X_valid) // 2]
    mutated = causal.copy()
    mutated.loc[mutated.index >= probe_day] = 99999.0
    rebuilt = make_features(mutated, coverage)
    pd.testing.assert_frame_equal(all_features.loc[:probe_day], rebuilt.loc[:probe_day])
    for lag in [1, 7, 28]:
        pd.testing.assert_series_equal(all_features[f"power_lag_{lag}"], causal_power.shift(lag), check_names=False)
    print("PASS: same-day and future sensor mutation cannot change features through", probe_day.date())
    json_dump({"past_only_mutation_check": "passed", "probe_day": str(probe_day.date()),
               "lag_identity_checks": [1, 7, 28], "target_imputed": False}, OUT / "leakage_checks.json")
    ''') ,
    *preparation_cells("y_train_original"),
    markdown('''
    ## Forecast evaluation limitation of AutoViML

    AutoViML 0.2.2 uses its own internal splits and repeated cross-validation; it does not expose
    a clean time-series-split argument in this API. Its regression holdout uses a random permutation
    and its repeated CV folds are not a faithful forecasting backtest. We do
    **not** report those scores as forecasting performance. Tuning only sees the training prefix;
    model-family choice uses the later chronological validation block and final reporting uses an
    even later test block. This external evaluation remains meaningful, but a nested rolling-origin
    backtest would be a stronger future extension. It is not claimed to have been run here.
    '''),
    *model_cells(False),
    code('''
    fig, axes = plt.subplots(2, 1, figsize=(13, 7), gridspec_kw={"height_ratios": [2, 1]})
    # Reindex to the entire test calendar so missing-label days appear as gaps.
    plot_test = predictions_table.reindex(calendar[calendar >= cut2])
    axes[0].plot(plot_test.index, plot_test.actual, label="Actual", linewidth=1.4)
    axes[0].plot(plot_test.index, plot_test.prediction, label="Selected AutoViML forecast", alpha=0.85)
    axes[0].set(title="Held-out rolling one-day-ahead forecasts", ylabel="Daily mean kW")
    axes[0].legend()
    axes[1].plot(plot_test.index, plot_test.residual, color="#b35e35", linewidth=0.9)
    axes[1].axhline(0, color="black", linewidth=0.6)
    axes[1].set(ylabel="Residual (kW)", xlabel="Forecast day")
    savefig(OUT, "test_forecast_over_time")
    month_errors = predictions_table.assign(month=predictions_table.index.month,
                                             absolute_error=predictions_table.residual.abs()).groupby("month").agg(
        n=("actual", "size"), MAE=("absolute_error", "mean"), actual_mean=("actual", "mean"))
    month_errors.to_csv(OUT / "test_month_errors.csv")
    display(month_errors.round(4))
    mae = final_metrics.loc[winner_name, "MAE"]
    seasonal_mae = final_metrics.loc["Seasonal_naive_week", "MAE"]
    skill = 100 * (1 - mae / seasonal_mae)
    display(Markdown(f"**Result:** the selected AutoViML {winner} model has held-out MAE "
                     f"**{mae:.4f} kW**. Relative MAE improvement over the weekly seasonal naive is "
                     f"**{skill:.1f}%** (a negative value means AutoViML is worse). "
                     "Seasonal coverage and the limited single-household sample constrain this estimate."))
    ''') ,
    markdown('''
    ## What I would explain and improve

    - Minutes with missing readings are not zeros. Daily means have a 95% coverage rule; low-quality
      days are excluded as labels and remain calendar gaps. A truly complete daily energy total
      would need a different missing-data treatment and kW→kWh conversion.
    - Forward fill is limited and causal. Median imputation is fitted on training predictors only.
      No future measurement is used to fill a historical gap; no missing target is imputed.
    - Lag and rolling features turn a time series into supervised rows, while chronology determines
      which rows can train a model. Shift-before-roll is essential and has an executable leakage check.
    - K-means groups historical usage regimes; Isolation Forest removes only unusual training
      predictor combinations. These regimes are descriptive and the anomalies are not proven faults.
    - Test forecasts use the actual past as it becomes available each day. Predicting the entire
      test block at once would require recursive forecasts or direct multi-horizon models instead.
    - AutoViML's internal CV is not time-aware; only the external chronological validation/test
      results support forecasting claims. A single split gives no confidence interval. An expanding
      rolling-origin comparison, coverage-threshold sensitivity, holiday features and multi-household
      validation are possible improvements, not completed work.
    '''),
]


if __name__ == "__main__":
    write("01_airbnb_tabular.ipynb", airbnb)
    write("02_household_power_timeseries.ipynb", power)
