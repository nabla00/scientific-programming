"""
Machine Learning Project: XGBoost, MLP, and K-Means Models
===========================================================================
This module trains, optimizes (via hyperparameter search), compares, and tests
three models (XGBoost, Neural Network MLP, and K-Means Clustering) on an Excel
dataset using Polars, NumPy, Scikit-learn, and XGBoost.
"""

import time
import os
from typing import Tuple
import numpy as np
import polars as pl
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.neural_network import MLPClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score, roc_curve,
    adjusted_rand_score, normalized_mutual_info_score, silhouette_score
)
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.datasets import make_classification
import xgboost as xgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# =============================================================================
# 2. Configuration & Data Loading
# =============================================================================

DATA_FILE_PATH = "default-of-credit-card-clients.xls"
TARGET_COLUMN = "default payment next month"
RANDOM_STATE = 66 # Execute Order 66

def load_and_preprocess(
    file_path: str, target_col: str
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """
    Load an Excel (.xls/.xlsx) file using Polars, preprocess the data, and split into train/test sets.
    """
    df = pl.read_excel(file_path, read_options={"header_row": 1})

    if "ID" in df.columns:
        df = df.drop("ID")

    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataset.")

    # Drop rows with missing target values
    df = df.filter(pl.col(target_col).is_not_null())

    # Separate features DataFrame and target
    X_df = df.drop(target_col)
    y = df[target_col].to_numpy()

    # Encode target as integers 0..K-1 using LabelEncoder
    le = LabelEncoder()
    y_encoded = le.fit_transform(y.astype(str))
    n_classes = int(len(le.classes_))

    # Detect numeric vs categorical columns from Polars schema before converting to NumPy
    numeric_cols = []
    categorical_cols = []
    numeric_indices = []
    categorical_indices = []

    for idx, (col, dtype) in enumerate(X_df.schema.items()):
        if dtype.is_numeric() or dtype == pl.Boolean:
            numeric_cols.append(col)
            numeric_indices.append(idx)
        else:
            categorical_cols.append(col)
            categorical_indices.append(idx)

    if not numeric_indices and not categorical_indices:
        raise ValueError("No feature columns found in dataset.")

    # Normalize column types so NumPy object conversion preserves NaN vs None cleanly
    cast_exprs = []
    for col in numeric_cols:
        cast_exprs.append(pl.col(col).cast(pl.Float64).fill_null(float("nan")))
    for col in categorical_cols:
        cast_exprs.append(pl.col(col).cast(pl.String))
    if cast_exprs:
        X_df = X_df.with_columns(cast_exprs)

    X = X_df.to_numpy()

    # Split into train/test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, stratify=y_encoded, random_state=RANDOM_STATE
    )

    # Build sequential Pipelines for numeric and categorical features
    transformers = []

    if numeric_indices:
        numeric_transformer = Pipeline(steps=[
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ])
        transformers.append(("num", numeric_transformer, numeric_indices))

    if categorical_indices:
        categorical_transformer = Pipeline(steps=[
            ("impute", SimpleImputer(missing_values=None, strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])
        transformers.append(("cat", categorical_transformer, categorical_indices))

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")

    # Fit on X_train only to avoid data leakage
    X_train_processed = preprocessor.fit_transform(X_train).astype(np.float64)
    X_test_processed = preprocessor.transform(X_test).astype(np.float64)

    return X_train_processed, X_test_processed, y_train, y_test, n_classes


# =============================================================================
# 3. Three Separate Model Functions with Hyperparameter Optimization
# =============================================================================

def compute_roc_auc(y_test: np.ndarray, proba: np.ndarray, n_classes: int) -> float:
    if n_classes == 2:
        return float(roc_auc_score(y_test, proba[:, 1]))
    return float(roc_auc_score(y_test, proba, multi_class="ovr", average="weighted"))

def run_xgboost(
    X_train: np.ndarray, X_test: np.ndarray, y_train: np.ndarray,
    y_test: np.ndarray, n_classes: int
) -> dict:
    start_fit = time.perf_counter()

    eval_metric = "mlogloss" if n_classes > 2 else "logloss"
    scoring = "roc_auc" if n_classes == 2 else "roc_auc_ovr_weighted"

    base_model = xgb.XGBClassifier(
        random_state=RANDOM_STATE,
        eval_metric=eval_metric,
        n_jobs=-1,
    )

    param_dist = {
        "n_estimators": [100, 200, 300, 400, 500],
        "max_depth": [2, 3, 4, 5, 6, 8, 10],
        "learning_rate": [0.005, 0.01, 0.03, 0.05, 0.1, 0.15, 0.2],
        "subsample": [0.6, 0.7, 0.8, 0.9, 1.0],
        "colsample_bytree": [0.5, 0.65, 0.8, 0.9, 1.0],
        "min_child_weight": [1, 3, 5, 7, 10],
        "gamma": [0.0, 0.1, 0.3, 0.5, 1.0],
        "reg_alpha": [0.0, 0.01, 0.1, 1.0, 5.0],
        "reg_lambda": [0.5, 1.0, 2.0, 5.0, 10.0],
        "scale_pos_weight": [1.0, 1.5, 2.0, 3.0, 3.5, 4.0] if n_classes == 2 else [1.0],
    }

    search = RandomizedSearchCV(
        estimator=base_model,
        param_distributions=param_dist,
        n_iter=35,
        scoring=scoring,
        cv=3,
        verbose=2,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    model = search.best_estimator_
    best_params = search.best_params_
    fit_time_sec = time.perf_counter() - start_fit

    # Print top 3 hyperparameter combinations
    order = np.argsort(search.cv_results_["mean_test_score"])[::-1][:3]
    print("\n[XGBoost] Top 3 CV Candidates:")
    for rank, idx in enumerate(order, start=1):
        score = search.cv_results_["mean_test_score"][idx]
        params = search.cv_results_["params"][idx]
        print(f"  {rank}. mean {scoring}={score:.4f} | {params}")

    start_predict = time.perf_counter()
    predictions = model.predict(X_test)
    predict_time_sec = time.perf_counter() - start_predict

    accuracy = accuracy_score(y_test, predictions)
    f1_macro = f1_score(y_test, predictions, average="macro")
    proba = model.predict_proba(X_test)
    roc_auc = compute_roc_auc(y_test, proba, n_classes)

    ari = adjusted_rand_score(y_test, predictions)
    nmi = normalized_mutual_info_score(y_test, predictions)
    silhouette = silhouette_score(X_test, predictions) if len(np.unique(predictions)) > 1 else 0.0

    return {
        "model_name": "XGBoost",
        "fit_time_sec": float(fit_time_sec),
        "predict_time_sec": float(predict_time_sec),
        "predictions": predictions,
        "accuracy": float(accuracy),
        "f1_macro": float(f1_macro),
        "roc_auc": float(roc_auc),
        "ari": float(ari),
        "nmi": float(nmi),
        "silhouette": float(silhouette),
        "y_proba": proba[:, 1] if n_classes == 2 else None,
        "best_params": best_params,
    }


def run_mlp(
    X_train: np.ndarray, X_test: np.ndarray, y_train: np.ndarray,
    y_test: np.ndarray, n_classes: int
) -> dict:
    start_fit = time.perf_counter()

    scoring = "roc_auc" if n_classes == 2 else "roc_auc_ovr_weighted"

    base_model = MLPClassifier(
        max_iter=400,
        early_stopping=True,
        n_iter_no_change=15,
        random_state=RANDOM_STATE,
    )

    param_dist = {
        "hidden_layer_sizes": [
            (64, 32),
            (128, 64),
            (256,),
            (128, 64, 32),
            (128, 64, 32, 16),
            (256, 128, 64),
            (256, 128, 64, 32, 16),
        ],
        "activation": ["relu", "tanh"],
        "solver": ["adam", "sgd"],
        "alpha": [1e-5, 1e-4, 1e-3, 1e-2, 1e-1],
        "learning_rate": ["constant", "adaptive"],
        "learning_rate_init": [1e-4, 3e-4, 1e-3, 3e-3, 1e-2],
        "batch_size": [32, 64, 128, 256],
        "beta_1": [0.85, 0.9, 0.95],
        "beta_2": [0.99, 0.999],
    }

    search = RandomizedSearchCV(
        estimator=base_model,
        param_distributions=param_dist,
        n_iter=25,
        scoring=scoring,
        cv=3,
        verbose=2,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    model = search.best_estimator_
    best_params = search.best_params_
    fit_time_sec = time.perf_counter() - start_fit

    # Print top 3 hyperparameter combinations
    order = np.argsort(search.cv_results_["mean_test_score"])[::-1][:3]
    print("\n[MLP] Top 3 CV Candidates:")
    for rank, idx in enumerate(order, start=1):
        score = search.cv_results_["mean_test_score"][idx]
        params = search.cv_results_["params"][idx]
        print(f"  {rank}. mean {scoring}={score:.4f} | {params}")

    start_predict = time.perf_counter()
    predictions = model.predict(X_test)
    predict_time_sec = time.perf_counter() - start_predict

    accuracy = accuracy_score(y_test, predictions)
    f1_macro = f1_score(y_test, predictions, average="macro")
    proba = model.predict_proba(X_test)
    roc_auc = compute_roc_auc(y_test, proba, n_classes)

    ari = adjusted_rand_score(y_test, predictions)
    nmi = normalized_mutual_info_score(y_test, predictions)
    silhouette = silhouette_score(X_test, predictions) if len(np.unique(predictions)) > 1 else 0.0

    return {
        "model_name": "MLP",
        "fit_time_sec": float(fit_time_sec),
        "predict_time_sec": float(predict_time_sec),
        "predictions": predictions,
        "accuracy": float(accuracy),
        "f1_macro": float(f1_macro),
        "roc_auc": float(roc_auc),
        "ari": float(ari),
        "nmi": float(nmi),
        "silhouette": float(silhouette),
        "y_proba": proba[:, 1] if n_classes == 2 else None,
        "best_params": best_params,
    }


def run_kmeans(
    X_train: np.ndarray, X_test: np.ndarray, y_train: np.ndarray,
    y_test: np.ndarray, n_classes: int
) -> dict:
    start_fit = time.perf_counter()

    best_model = None
    best_params = {}
    best_sil = -1.0
    candidates_log = []

    # Sample up to 5000 rows for silhouette evaluation to keep grid search fast
    sample_size = min(5000, len(X_train))

    for init in ["k-means++", "random"]:
        for algorithm in ["lloyd", "elkan"]:
            for n_init in [10, 20, 30]:
                for tol in [1e-5, 1e-4, 1e-3]:
                    for max_iter in [300, 500]:
                        params = {
                            "n_clusters": n_classes,
                            "init": init,
                            "algorithm": algorithm,
                            "n_init": n_init,
                            "tol": tol,
                            "max_iter": max_iter,
                        }
                        candidate = KMeans(random_state=RANDOM_STATE, **params)
                        labels = candidate.fit_predict(X_train)
                        if len(np.unique(labels)) > 1:
                            sil = silhouette_score(
                                X_train, labels,
                                sample_size=sample_size,
                                random_state=RANDOM_STATE,
                            )
                            candidates_log.append((sil, params))
                            if sil > best_sil:
                                best_sil = sil
                                best_model = candidate
                                best_params = params

    model = best_model
    fit_time_sec = time.perf_counter() - start_fit

    # Print top 3 unsupervised candidates
    candidates_log.sort(key=lambda item: item[0], reverse=True)
    print(f"\n[K-Means] Evaluated {len(candidates_log)} combinations. Top 3:")
    for rank, (sil, params) in enumerate(candidates_log[:3], start=1):
        print(f"  {rank}. silhouette={sil:.4f} | {params}")

    start_predict = time.perf_counter()
    predictions = model.predict(X_test)
    predict_time_sec = time.perf_counter() - start_predict

    ari = adjusted_rand_score(y_test, predictions)
    nmi = normalized_mutual_info_score(y_test, predictions)
    silhouette = silhouette_score(X_test, predictions) if len(np.unique(predictions)) > 1 else 0.0

    return {
        "model_name": "K-Means",
        "fit_time_sec": float(fit_time_sec),
        "predict_time_sec": float(predict_time_sec),
        "predictions": predictions,
        "accuracy": None,
        "f1_macro": None,
        "roc_auc": None,
        "ari": float(ari),
        "nmi": float(nmi),
        "silhouette": float(silhouette),
        "y_proba": None,
        "best_params": best_params,
    }

# =============================================================================
# 4. Comparison Function & Main Block
# =============================================================================

def compare_models(results: list[dict]) -> pl.DataFrame:
    data = []
    for result in results:
        row = {
            "model_name": result["model_name"],
            "fit_time_sec": round(result["fit_time_sec"], 4),
            "predict_time_sec": round(result["predict_time_sec"], 4),
            "accuracy": round(result["accuracy"], 4) if result["accuracy"] is not None else None,
            "f1_macro": round(result["f1_macro"], 4) if result["f1_macro"] is not None else None,
            "roc_auc": round(result["roc_auc"], 4) if result["roc_auc"] is not None else None,
            "ari": round(result["ari"], 4),
            "nmi": round(result["nmi"], 4),
            "silhouette": round(result["silhouette"], 4),
        }
        data.append(row)

    return pl.DataFrame(data, schema={
        "model_name": pl.String,
        "fit_time_sec": pl.Float64,
        "predict_time_sec": pl.Float64,
        "accuracy": pl.Float64,
        "f1_macro": pl.Float64,
        "roc_auc": pl.Float64,
        "ari": pl.Float64,
        "nmi": pl.Float64,
        "silhouette": pl.Float64,
    })


# =============================================================================
# 5. Presentation Export Functions
# =============================================================================

def export_presentation_metrics(
    df: pl.DataFrame, output_dir: str = "outputs", results: list[dict] | None = None
) -> None:
    os.makedirs(output_dir, exist_ok=True)
    df.write_csv(os.path.join(output_dir, "model_comparison.csv"))

    rows_by_name = {row["model_name"]: row for row in df.to_dicts()}

    markdown_lines = [
        "# Model Comparison Summary",
        "",
        "## Metrics Comparison Table",
        "",
        "| Model | Accuracy | F1 Macro | ROC AUC | ARI | NMI | Silhouette | Fit Time (s) | Predict Time (s) |",
        "|-------|----------|----------|---------|-----|-----|------------|--------------|------------------|",
    ]

    for row_dict in df.to_dicts():
        model_name = row_dict["model_name"]
        acc_str = f"{row_dict['accuracy']:.4f}" if row_dict["accuracy"] is not None else "N/A (Unsupervised)"
        f1_str = f"{row_dict['f1_macro']:.4f}" if row_dict["f1_macro"] is not None else "N/A (Unsupervised)"
        auc_str = f"{row_dict['roc_auc']:.4f}" if row_dict["roc_auc"] is not None else "N/A (Unsupervised)"

        markdown_lines.append(
            f"| {model_name} | {acc_str} | {f1_str} | {auc_str} | "
            f"{row_dict['ari']:.4f} | {row_dict['nmi']:.4f} | {row_dict['silhouette']:.4f} | "
            f"{row_dict['fit_time_sec']:.4f} | {row_dict['predict_time_sec']:.4f} |"
        )

    xgb_row = rows_by_name.get("XGBoost")
    mlp_row = rows_by_name.get("MLP")
    km_row = rows_by_name.get("K-Means")

    markdown_lines.extend(["", "## Key Takeaways", ""])

    if xgb_row and mlp_row:
        markdown_lines.append(
            f"- **Supervised Models (XGBoost vs. MLP)**: XGBoost achieved {xgb_row['accuracy']:.2%} accuracy "
            f"({xgb_row['roc_auc']:.4f} ROC AUC) in {xgb_row['fit_time_sec']:.4f}s, while MLP achieved "
            f"{mlp_row['accuracy']:.2%} accuracy ({mlp_row['roc_auc']:.4f} ROC AUC) in {mlp_row['fit_time_sec']:.4f}s."
        )
    if km_row:
        markdown_lines.append(
            f"- **K-Means Clustering**: Without labels, K-Means produced a silhouette score of "
            f"{km_row['silhouette']:.4f}, with ARI ({km_row['ari']:.4f}) and NMI ({km_row['nmi']:.4f}) "
            f"showing how closely geometric clusters align with true classes."
        )
    fastest_fit = min(df.to_dicts(), key=lambda r: r["fit_time_sec"])
    fastest_pred = min(df.to_dicts(), key=lambda r: r["predict_time_sec"])
    markdown_lines.append(
        f"- **Runtime Performance**: {fastest_fit['model_name']} tuned & trained fastest ({fastest_fit['fit_time_sec']:.4f}s), "
        f"and {fastest_pred['model_name']} had the fastest inference ({fastest_pred['predict_time_sec']:.4f}s)."
    )

    if results:
        markdown_lines.extend(["", "## Best Hyperparameters Found", ""])
        for res in results:
            if res.get("best_params"):
                markdown_lines.append(f"- **{res['model_name']}**: `{res['best_params']}`")

    with open(os.path.join(output_dir, "presentation_summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(markdown_lines))


def generate_presentation_plots(
    results: list[dict], y_test: np.ndarray, output_dir: str = "outputs"
) -> list[str]:
    os.makedirs(output_dir, exist_ok=True)
    plot_paths = []
    results_by_name = {r["model_name"]: r for r in results}

    # 1. Supervised metrics comparison (XGBoost vs MLP only)
    supervised_metrics = ["accuracy", "f1_macro", "roc_auc"]
    supervised_labels = ["Accuracy", "F1 Macro", "ROC AUC"]
    x = np.arange(len(supervised_metrics))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5.5))
    xgb_res = results_by_name.get("XGBoost")
    mlp_res = results_by_name.get("MLP")

    if xgb_res and mlp_res:
        xgb_vals = [xgb_res[m] for m in supervised_metrics]
        mlp_vals = [mlp_res[m] for m in supervised_metrics]

        bars_xgb = ax.bar(x - width / 2, xgb_vals, width, label="XGBoost", color="#1f77b4")
        bars_mlp = ax.bar(x + width / 2, mlp_vals, width, label="MLP", color="#ff7f0e")

        for bar in bars_xgb:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.4f}",
                    ha="center", va="bottom", fontsize=9)
        for bar in bars_mlp:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.4f}",
                    ha="center", va="bottom", fontsize=9)

    ax.set_xlabel("Metric", fontsize=11)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_title("Supervised Models (Tuned): Accuracy, F1 Macro, and ROC AUC", fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels(supervised_labels)
    ax.set_ylim(0, 1.08)
    ax.legend(loc="upper right")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    sup_path = os.path.join(output_dir, "supervised_metrics_comparison.png")
    fig.savefig(sup_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    plot_paths.append(sup_path)

    # 2. Clustering metrics comparison (all three models)
    clustering_metrics = ["ari", "nmi", "silhouette"]
    clustering_labels = ["ARI", "NMI", "Silhouette"]
    x = np.arange(len(clustering_metrics))
    width = 0.25
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    offsets = [-width, 0.0, width]

    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    all_vals = []
    for idx, res in enumerate(results):
        vals = [res[m] for m in clustering_metrics]
        all_vals.extend(vals)
        bars = ax.bar(x + offsets[idx], vals, width, label=res["model_name"], color=colors[idx % len(colors)])
        for bar in bars:
            h = bar.get_height()
            va = "bottom" if h >= 0 else "top"
            offset_y = 0.012 if h >= 0 else -0.012
            ax.text(bar.get_x() + bar.get_width() / 2, h + offset_y, f"{h:.4f}",
                    ha="center", va=va, fontsize=8.5)

    min_v = min(0.0, min(all_vals) - 0.08) if all_vals else 0.0
    max_v = max(all_vals) + 0.10 if all_vals else 1.0
    ax.set_ylim(min_v, max_v)
    ax.set_xlabel("Metric", fontsize=11)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_title("Clustering Metrics: ARI, NMI, and Silhouette (All Models)", fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels(clustering_labels)
    ax.legend(loc="upper left")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    clust_path = os.path.join(output_dir, "clustering_metrics_comparison.png")
    fig.savefig(clust_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    plot_paths.append(clust_path)

    # 3. Runtime comparison (side-by-side subplots)
    models = [r["model_name"] for r in results]
    fit_times = [r["fit_time_sec"] for r in results]
    predict_times = [r["predict_time_sec"] for r in results]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    bars1 = ax1.bar(models, fit_times, color=colors[:len(models)])
    fit_max = max(fit_times) if fit_times else 1.0
    ax1.set_ylim(0, fit_max * 1.22 if fit_max > 0 else 1.0)
    ax1.set_xlabel("Model", fontsize=11)
    ax1.set_ylabel("Time (seconds)", fontsize=11)
    ax1.set_title("Tuning & Training Time Comparison", fontsize=13)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    for bar in bars1:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + fit_max * 0.025, f"{h:.4f}s",
                 ha="center", va="bottom", fontsize=9.5)

    bars2 = ax2.bar(models, predict_times, color=colors[:len(models)])
    pred_max = max(predict_times) if predict_times else 1.0
    ax2.set_ylim(0, pred_max * 1.25 if pred_max > 0 else 1.0)
    ax2.set_xlabel("Model", fontsize=11)
    ax2.set_ylabel("Time (seconds)", fontsize=11)
    ax2.set_title("Inference Time Comparison", fontsize=13)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    for bar in bars2:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + pred_max * 0.025, f"{h:.4f}s",
                 ha="center", va="bottom", fontsize=9.5)

    plt.tight_layout()
    runtime_path = os.path.join(output_dir, "runtime_comparison.png")
    fig.savefig(runtime_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    plot_paths.append(runtime_path)

    # 4. ROC curves comparison (XGBoost vs MLP)
    fig, ax = plt.subplots(figsize=(8, 6.5))
    for res in results:
        if res.get("y_proba") is not None:
            fpr, tpr, _ = roc_curve(y_test, res["y_proba"])
            ax.plot(fpr, tpr, linewidth=2,
                    label=f"{res['model_name']} (AUC = {res['roc_auc']:.4f})")

    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random Baseline (AUC = 0.5000)")
    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate", fontsize=11)
    ax.set_title("ROC Curves (Tuned): XGBoost vs. MLP", fontsize=13)
    ax.legend(loc="lower right")
    ax.grid(alpha=0.35)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)

    roc_path = os.path.join(output_dir, "roc_curves.png")
    fig.savefig(roc_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    plot_paths.append(roc_path)

    return plot_paths

# =============================================================================
# Main Entry Point
# =============================================================================

print("=" * 70)
print("Machine Learning Project: XGBoost, MLP, and K-Means Models (Tuned)")
print("=" * 70)

print(f"\nLoading data from: {DATA_FILE_PATH}")
print(f"Target column: {TARGET_COLUMN}")
print(f"Random state: {RANDOM_STATE}")

X_train, X_test, y_train, y_test, n_classes = load_and_preprocess(
    DATA_FILE_PATH, TARGET_COLUMN
)

print("\nData loaded successfully!")
print(f"  - Training samples: {len(y_train)}")
print(f"  - Test samples: {len(y_test)}")
print(f"  - Number of classes: {n_classes}")
print(f"  - X_train shape: {X_train.shape}")
print(f"  - X_test shape: {X_test.shape}")

xgb_result = run_xgboost(X_train, X_test, y_train, y_test, n_classes)
mlp_result = run_mlp(X_train, X_test, y_train, y_test, n_classes)
kmeans_result = run_kmeans(X_train, X_test, y_train, y_test, n_classes)

results = [xgb_result, mlp_result, kmeans_result]
comparison_df = compare_models(results)

print("\nComparison DataFrame:")
pl.Config.set_tbl_cols(-1)
print(comparison_df)

# Export presentation metrics (now includes best hyperparameters)
export_presentation_metrics(comparison_df, results=results)

# Generate presentation plots
plot_paths = generate_presentation_plots(results, y_test)

# Print saved file paths
print("\n" + "=" * 70)
print("Presentation outputs saved:")
print("=" * 70)
for path in plot_paths:
    print(f"  - {path}")

csv_path = os.path.join("outputs", "model_comparison.csv")
md_path = os.path.join("outputs", "presentation_summary.md")
print(f"  - {csv_path}")
print(f"  - {md_path}")
