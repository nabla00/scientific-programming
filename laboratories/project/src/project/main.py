"""
Machine Learning Project: XGBoost, Neural Network, and K-Means Models
===========================================================================
This module trains, optimizes (via hyperparameter search), compares, and tests
three models (XGBoost, Neural Network, and K-Means Clustering) on an Excel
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
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline
from sklearn.neural_network import MLPClassifier
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score, roc_curve,
    adjusted_rand_score, normalized_mutual_info_score, silhouette_score
)
from sklearn.model_selection import (
    train_test_split, RandomizedSearchCV, StratifiedKFold, cross_val_score, learning_curve
)
from sklearn.inspection import permutation_importance
from sklearn.metrics import ConfusionMatrixDisplay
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
TEST_SIZE = 0.2
CV_FOLDS = 3
N_ITER_XGB = 35
N_ITER_MLP = 25
OUTPUT_DIR = "outputs"
BASELINE_NAME = "Dummy (most frequent)"

# One fixed fold definition shared by the dummy, both searches and the learning curves
CV = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

def make_pipeline(preprocessor: ColumnTransformer, model) -> Pipeline:
    """Preprocessing + model in ONE pipeline so every CV fold refits the preprocessing
    on its own training part only (no leakage from the validation fold)."""
    return Pipeline(steps=[("prep", clone(preprocessor)), ("model", model)])

def prefix_params(params: dict) -> dict:
    return {f"model__{k}": v for k, v in params.items()}

def strip_params(params: dict) -> dict:
    return {k.removeprefix("model__"): v for k, v in params.items()}

def load_and_preprocess(
    file_path: str, target_col: str
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, ColumnTransformer, list]:
    """
    Load an Excel (.xls/.xlsx) file using Polars and split into train/test sets.
    Returns RAW (unprocessed) splits plus an UNFITTED preprocessor, which is fitted
    inside each model's Pipeline (and therefore inside every CV fold).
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

    feature_names = list(X_df.columns)
    X = X_df.to_numpy()

    # Split into train/test sets (stratified, fixed seed). The test set is touched only once, at the end.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=TEST_SIZE, stratify=y_encoded, random_state=RANDOM_STATE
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

    return X_train, X_test, y_train, y_test, n_classes, preprocessor, feature_names


# =============================================================================
# 3. Three Separate Model Functions with Hyperparameter Optimization
# =============================================================================

def compute_roc_auc(y_test: np.ndarray, proba: np.ndarray, n_classes: int) -> float:
    if n_classes == 2:
        return float(roc_auc_score(y_test, proba[:, 1]))
    return float(roc_auc_score(y_test, proba, multi_class="ovr", average="weighted"))

def scoring_for(n_classes: int) -> str:
    return "roc_auc" if n_classes == 2 else "roc_auc_ovr_weighted"

def evaluate_supervised(
    name: str, model: Pipeline, X_test: np.ndarray, y_test: np.ndarray, n_classes: int,
    fit_time_sec: float, cv_roc_auc: float, cv_roc_auc_std: float, best_params: dict,
) -> dict:
    """Score a fitted pipeline on the held-out test set (called once per model)."""
    start_predict = time.perf_counter()
    predictions = model.predict(X_test)
    predict_time_sec = time.perf_counter() - start_predict

    accuracy = accuracy_score(y_test, predictions)
    f1_macro = f1_score(y_test, predictions, average="macro")
    proba = model.predict_proba(X_test)
    roc_auc = compute_roc_auc(y_test, proba, n_classes)

    # ARI / NMI / silhouette treat the predicted classes as a partition of the (preprocessed) test data
    X_test_processed = model.named_steps["prep"].transform(X_test)
    ari = adjusted_rand_score(y_test, predictions)
    nmi = normalized_mutual_info_score(y_test, predictions)
    silhouette = silhouette_score(X_test_processed, predictions) if len(np.unique(predictions)) > 1 else 0.0

    return {
        "model_name": name,
        "fit_time_sec": float(fit_time_sec),
        "predict_time_sec": float(predict_time_sec),
        "predictions": predictions,
        "accuracy": float(accuracy),
        "f1_macro": float(f1_macro),
        "roc_auc": float(roc_auc),
        "cv_roc_auc": None if cv_roc_auc is None else float(cv_roc_auc),
        "cv_roc_auc_std": None if cv_roc_auc_std is None else float(cv_roc_auc_std),
        "ari": float(ari),
        "nmi": float(nmi),
        "silhouette": float(silhouette),
        "y_proba": proba[:, 1] if n_classes == 2 else None,
        "best_params": best_params,
        "estimator": model,
    }

def run_search(name, pipeline, param_dist, n_iter, X_train, y_train, n_classes):
    """Randomized, cross-validated hyperparameter search over the WHOLE pipeline."""
    scoring = scoring_for(n_classes)
    start_fit = time.perf_counter()
    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=prefix_params(param_dist),
        n_iter=n_iter,
        scoring=scoring,
        cv=CV,
        verbose=2,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    fit_time_sec = time.perf_counter() - start_fit

    order = np.argsort(search.cv_results_["mean_test_score"])[::-1][:3]
    print(f"\n[{name}] Top 3 CV Candidates:")
    for rank, idx in enumerate(order, start=1):
        score = search.cv_results_["mean_test_score"][idx]
        params = strip_params(search.cv_results_["params"][idx])
        print(f"  {rank}. mean {scoring}={score:.4f} | {params}")

    return search, fit_time_sec


def run_baseline(
    preprocessor: ColumnTransformer, X_train: np.ndarray, X_test: np.ndarray,
    y_train: np.ndarray, y_test: np.ndarray, n_classes: int
) -> dict:
    """Dummy baseline: always predicts the most frequent training class."""
    pipeline = make_pipeline(preprocessor, DummyClassifier(strategy="most_frequent"))

    start_fit = time.perf_counter()
    cv_scores = cross_val_score(pipeline, X_train, y_train, scoring=scoring_for(n_classes), cv=CV)
    pipeline.fit(X_train, y_train)
    fit_time_sec = time.perf_counter() - start_fit

    return evaluate_supervised(
        BASELINE_NAME, pipeline, X_test, y_test, n_classes,
        fit_time_sec, float(np.mean(cv_scores)), float(np.std(cv_scores)), {},
    )


def run_xgboost(
    preprocessor: ColumnTransformer, X_train: np.ndarray, X_test: np.ndarray,
    y_train: np.ndarray, y_test: np.ndarray, n_classes: int
) -> dict:
    eval_metric = "mlogloss" if n_classes > 2 else "logloss"

    pipeline = make_pipeline(preprocessor, xgb.XGBClassifier(
        random_state=RANDOM_STATE,
        eval_metric=eval_metric,
        n_jobs=-1,
    ))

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

    search, fit_time_sec = run_search("XGBoost", pipeline, param_dist, N_ITER_XGB, X_train, y_train, n_classes)
    return evaluate_supervised(
        "XGBoost", search.best_estimator_, X_test, y_test, n_classes,
        fit_time_sec, search.best_score_, search.cv_results_["std_test_score"][search.best_index_],
        strip_params(search.best_params_),
    )


def run_mlp(
    preprocessor: ColumnTransformer, X_train: np.ndarray, X_test: np.ndarray,
    y_train: np.ndarray, y_test: np.ndarray, n_classes: int
) -> dict:
    pipeline = make_pipeline(preprocessor, MLPClassifier(
        max_iter=400,
        early_stopping=True,
        n_iter_no_change=15,
        random_state=RANDOM_STATE,
    ))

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

    search, fit_time_sec = run_search("Neural Network", pipeline, param_dist, N_ITER_MLP, X_train, y_train, n_classes)
    return evaluate_supervised(
        "Neural Network", search.best_estimator_, X_test, y_test, n_classes,
        fit_time_sec, search.best_score_, search.cv_results_["std_test_score"][search.best_index_],
        strip_params(search.best_params_),
    )


def run_kmeans(
    preprocessor: ColumnTransformer, X_train: np.ndarray, X_test: np.ndarray,
    y_train: np.ndarray, y_test: np.ndarray, n_classes: int
) -> dict:
    start_fit = time.perf_counter()

    # K-Means uses no labels, so the preprocessing is simply fitted on the training features once
    prep = clone(preprocessor).fit(X_train)
    X_train_p = prep.transform(X_train).astype(np.float64)
    X_test_p = prep.transform(X_test).astype(np.float64)

    best_model = None
    best_params = {}
    best_sil = -1.0
    candidates_log = []

    # Sample up to 5000 rows for silhouette evaluation to keep grid search fast
    sample_size = min(5000, len(X_train_p))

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
                        labels = candidate.fit_predict(X_train_p)
                        if len(np.unique(labels)) > 1:
                            sil = silhouette_score(
                                X_train_p, labels,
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
    predictions = model.predict(X_test_p)
    predict_time_sec = time.perf_counter() - start_predict

    ari = adjusted_rand_score(y_test, predictions)
    nmi = normalized_mutual_info_score(y_test, predictions)
    silhouette = silhouette_score(X_test_p, predictions) if len(np.unique(predictions)) > 1 else 0.0

    return {
        "model_name": "K-Means",
        "fit_time_sec": float(fit_time_sec),
        "predict_time_sec": float(predict_time_sec),
        "predictions": predictions,
        "accuracy": None,
        "f1_macro": None,
        "roc_auc": None,
        "cv_roc_auc": None,
        "cv_roc_auc_std": None,
        "ari": float(ari),
        "nmi": float(nmi),
        "silhouette": float(silhouette),
        "y_proba": None,
        "best_params": best_params,
        "X_test_processed": X_test_p,
        "cluster_centers": model.cluster_centers_,
    }

# =============================================================================
# 4. Comparison Function & Main Block
# =============================================================================

def compare_models(results: list[dict]) -> pl.DataFrame:
    def r4(v):
        return round(v, 4) if v is not None else None

    data = []
    for result in results:
        data.append({
            "model_name": result["model_name"],
            "fit_time_sec": r4(result["fit_time_sec"]),
            "predict_time_sec": r4(result["predict_time_sec"]),
            "accuracy": r4(result["accuracy"]),
            "f1_macro": r4(result["f1_macro"]),
            "roc_auc": r4(result["roc_auc"]),
            "cv_roc_auc": r4(result["cv_roc_auc"]),
            "cv_roc_auc_std": r4(result["cv_roc_auc_std"]),
            "ari": r4(result["ari"]),
            "nmi": r4(result["nmi"]),
            "silhouette": r4(result["silhouette"]),
        })

    return pl.DataFrame(data, schema={
        "model_name": pl.String,
        "fit_time_sec": pl.Float64,
        "predict_time_sec": pl.Float64,
        "accuracy": pl.Float64,
        "f1_macro": pl.Float64,
        "roc_auc": pl.Float64,
        "cv_roc_auc": pl.Float64,
        "cv_roc_auc_std": pl.Float64,
        "ari": pl.Float64,
        "nmi": pl.Float64,
        "silhouette": pl.Float64,
    })


# =============================================================================
# 5. Presentation Export Functions
# =============================================================================

def export_presentation_metrics(
    df: pl.DataFrame, output_dir: str = OUTPUT_DIR, results: list[dict] | None = None,
    setup: dict | None = None,
) -> None:
    os.makedirs(output_dir, exist_ok=True)
    df.write_csv(os.path.join(output_dir, "model_comparison.csv"))

    rows_by_name = {row["model_name"]: row for row in df.to_dicts()}

    def fmt(v, spec=".4f"):
        return f"{v:{spec}}" if v is not None else "N/A"

    markdown_lines = ["# Model Comparison Summary", ""]

    if setup:
        markdown_lines.extend([
            "## Setup", "",
            f"- **Split**: {setup['n_train']} train / {setup['n_test']} test "
            f"(test_size={setup['test_size']}, stratified on the target, random_state={setup['seed']})",
            f"- **Cross-validation**: {setup['cv_folds']}-fold stratified (shuffled, random_state={setup['seed']}), "
            f"scoring={setup['scoring']}; the same folds are used for every model",
            f"- **Random search iterations**: XGBoost {setup['n_iter_xgb']}, Neural Network {setup['n_iter_mlp']}",
            "- **Test set**: used once per model, after all tuning decisions; permutation importance, "
            "error analysis and plots are computed afterwards and drive no choices",
            "",
        ])

    markdown_lines.extend([
        "## Metrics Comparison Table", "",
        "| Model | Accuracy | F1 Macro | ROC AUC (test) | ROC AUC (CV mean ± sd) | ARI | NMI | Silhouette | Fit Time (s) | Predict Time (s) |",
        "|-------|----------|----------|----------------|--------------|-----|-----|------------|--------------|------------------|",
    ])

    for row_dict in df.to_dicts():
        unsup = "N/A (Unsupervised)"
        acc_str = fmt(row_dict["accuracy"]) if row_dict["accuracy"] is not None else unsup
        f1_str = fmt(row_dict["f1_macro"]) if row_dict["f1_macro"] is not None else unsup
        auc_str = fmt(row_dict["roc_auc"]) if row_dict["roc_auc"] is not None else unsup
        cv_str = (f"{row_dict['cv_roc_auc']:.4f} ± {row_dict['cv_roc_auc_std']:.4f}"
                  if row_dict["cv_roc_auc"] is not None else "N/A")

        markdown_lines.append(
            f"| {row_dict['model_name']} | {acc_str} | {f1_str} | {auc_str} | {cv_str} | "
            f"{row_dict['ari']:.4f} | {row_dict['nmi']:.4f} | {row_dict['silhouette']:.4f} | "
            f"{row_dict['fit_time_sec']:.4f} | {row_dict['predict_time_sec']:.4f} |"
        )

    xgb_row = rows_by_name.get("XGBoost")
    mlp_row = rows_by_name.get("Neural Network")
    km_row = rows_by_name.get("K-Means")
    base_row = rows_by_name.get(BASELINE_NAME)

    markdown_lines.extend(["", "## Key Takeaways", ""])

    if base_row and xgb_row and mlp_row:
        markdown_lines.append(
            f"- **Dummy baseline**: always predicting the majority class gives {base_row['accuracy']:.2%} accuracy, "
            f"{base_row['f1_macro']:.4f} macro F1 and {base_row['roc_auc']:.4f} ROC AUC. "
            f"XGBoost improves macro F1 by {xgb_row['f1_macro'] - base_row['f1_macro']:+.4f} and Neural Network by "
            f"{mlp_row['f1_macro'] - base_row['f1_macro']:+.4f}."
        )
    if xgb_row and mlp_row:
        markdown_lines.append(
            f"- **Supervised Models (XGBoost vs. Neural Network)**: XGBoost achieved {xgb_row['accuracy']:.2%} accuracy "
            f"({xgb_row['roc_auc']:.4f} ROC AUC) in {xgb_row['fit_time_sec']:.4f}s, while Neural Network achieved "
            f"{mlp_row['accuracy']:.2%} accuracy ({mlp_row['roc_auc']:.4f} ROC AUC) in {mlp_row['fit_time_sec']:.4f}s."
        )
    if km_row:
        markdown_lines.append(
            f"- **K-Means Clustering**: Without labels, K-Means produced a silhouette score of "
            f"{km_row['silhouette']:.4f}, with ARI ({km_row['ari']:.4f}) and NMI ({km_row['nmi']:.4f}) "
            f"showing how closely geometric clusters align with true classes."
        )
    model_rows = [r for r in df.to_dicts() if r["model_name"] != BASELINE_NAME]
    fastest_fit = min(model_rows, key=lambda r: r["fit_time_sec"])
    fastest_pred = min(model_rows, key=lambda r: r["predict_time_sec"])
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

    # 1. Supervised metrics comparison (XGBoost vs Neural Network only)
    supervised_metrics = ["accuracy", "f1_macro", "roc_auc"]
    supervised_labels = ["Accuracy", "F1 Macro", "ROC AUC"]
    x = np.arange(len(supervised_metrics))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5.5))
    xgb_res = results_by_name.get("XGBoost")
    mlp_res = results_by_name.get("Neural Network")

    if xgb_res and mlp_res:
        xgb_vals = [xgb_res[m] for m in supervised_metrics]
        mlp_vals = [mlp_res[m] for m in supervised_metrics]

        bars_xgb = ax.bar(x - width / 2, xgb_vals, width, label="XGBoost", color="#1f77b4")
        bars_mlp = ax.bar(x + width / 2, mlp_vals, width, label="Neural Network", color="#ff7f0e")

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

    # 4. ROC curves comparison (XGBoost vs Neural Network)
    fig, ax = plt.subplots(figsize=(8, 6.5))
    for res in results:
        if res.get("y_proba") is not None:
            fpr, tpr, _ = roc_curve(y_test, res["y_proba"])
            ax.plot(fpr, tpr, linewidth=2,
                    label=f"{res['model_name']} (AUC = {res['roc_auc']:.4f})")

    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random Baseline (AUC = 0.5000)")
    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate", fontsize=11)
    ax.set_title("ROC Curves (Tuned): XGBoost vs. Neural Network", fontsize=13)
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
# 6. Diagnostics: Learning Curves, Error Analysis, Permutation Importance
# =============================================================================
# These run AFTER all tuning decisions. They only describe the final models and
# do not feed back into any choice. They assume a binary target.

def generate_learning_curves(
    results: list[dict], X_train: np.ndarray, y_train: np.ndarray, n_classes: int,
    output_dir: str = OUTPUT_DIR,
) -> str:
    """Cross-validated learning curves on the TRAINING set (no test data involved)."""
    os.makedirs(output_dir, exist_ok=True)
    scoring = scoring_for(n_classes)
    supervised = [r for r in results if r.get("estimator") is not None]

    fig, axes = plt.subplots(1, len(supervised), figsize=(6 * len(supervised), 4.8), sharey=True, squeeze=False)
    for ax, res in zip(axes[0], supervised):
        sizes, train_scores, val_scores = learning_curve(
            res["estimator"], X_train, y_train,
            train_sizes=np.linspace(0.1, 1.0, 5), cv=CV, scoring=scoring, n_jobs=-1,
        )
        for scores, label, color in [(train_scores, "Training", "#1f77b4"), (val_scores, "Cross-validation", "#ff7f0e")]:
            mean, std = scores.mean(axis=1), scores.std(axis=1)
            ax.plot(sizes, mean, "o-", color=color, label=label)
            ax.fill_between(sizes, mean - std, mean + std, color=color, alpha=0.15)
        ax.set_title(f"Learning Curve: {res['model_name']}", fontsize=13)
        ax.set_xlabel("Training samples", fontsize=11)
        ax.grid(alpha=0.35)
        ax.legend(loc="lower right")
    axes[0][0].set_ylabel(f"{scoring} score", fontsize=11)

    path = os.path.join(output_dir, "learning_curves.png")
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def generate_error_analysis(
    results: list[dict], y_test: np.ndarray, n_classes: int, output_dir: str = OUTPUT_DIR
) -> str | None:
    """Confusion matrices (top) and residual y - P(class 1) histograms (bottom) on the test set."""
    if n_classes != 2:
        print("Skipping error analysis: only implemented for binary targets.")
        return None
    os.makedirs(output_dir, exist_ok=True)
    supervised = [r for r in results if r.get("y_proba") is not None]

    fig, axes = plt.subplots(2, len(supervised), figsize=(5.5 * len(supervised), 9), squeeze=False)
    for col, res in enumerate(supervised):
        ConfusionMatrixDisplay.from_predictions(
            y_test, res["predictions"], normalize="true", values_format=".2f",
            cmap="Blues", colorbar=False, ax=axes[0][col],
        )
        axes[0][col].set_title(f"{res['model_name']}: Confusion Matrix (row-normalised)", fontsize=12)

        residuals = y_test - res["y_proba"]
        axes[1][col].hist(residuals[y_test == 0], bins=40, alpha=0.65, label="True class 0", color="#1f77b4")
        axes[1][col].hist(residuals[y_test == 1], bins=40, alpha=0.65, label="True class 1", color="#ff7f0e")
        axes[1][col].axvline(0, color="k", linewidth=1)
        axes[1][col].set_title(f"{res['model_name']}: Residuals (y - predicted probability)", fontsize=12)
        axes[1][col].set_xlabel("Residual", fontsize=11)
        axes[1][col].set_ylabel("Count", fontsize=11)
        axes[1][col].legend()
        axes[1][col].grid(alpha=0.35)

    path = os.path.join(output_dir, "error_analysis.png")
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def generate_permutation_importance(
    results: list[dict], X_test: np.ndarray, y_test: np.ndarray, feature_names: list,
    n_classes: int, output_dir: str = OUTPUT_DIR, top_k: int = 10,
) -> tuple[str, str]:
    """Permutation importance of the ORIGINAL input columns (the whole pipeline is re-scored
    with one raw column shuffled at a time), measured as the drop in ROC AUC on the test set."""
    os.makedirs(output_dir, exist_ok=True)
    scoring = scoring_for(n_classes)
    supervised = [r for r in results if r.get("estimator") is not None]

    rows = []
    fig, axes = plt.subplots(1, len(supervised), figsize=(6.5 * len(supervised), 5.5), squeeze=False)
    for ax, res in zip(axes[0], supervised):
        pi = permutation_importance(
            res["estimator"], X_test, y_test, scoring=scoring,
            n_repeats=5, random_state=RANDOM_STATE, n_jobs=-1,
        )
        for name, mean, std in zip(feature_names, pi.importances_mean, pi.importances_std):
            rows.append({"model_name": res["model_name"], "feature": str(name),
                         "importance_mean": float(mean), "importance_std": float(std)})
        top = np.argsort(pi.importances_mean)[::-1][:top_k][::-1]
        ax.barh([str(feature_names[i]) for i in top], pi.importances_mean[top],
                xerr=pi.importances_std[top], color="#1f77b4" if res["model_name"] == "XGBoost" else "#ff7f0e")
        ax.set_title(f"Permutation Importance: {res['model_name']}", fontsize=13)
        ax.set_xlabel(f"Drop in {scoring} (test set, 5 repeats)", fontsize=11)
        ax.grid(axis="x", alpha=0.35)

    png_path = os.path.join(output_dir, "permutation_importance.png")
    fig.tight_layout()
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    csv_path = os.path.join(output_dir, "permutation_importance.csv")
    pl.DataFrame(rows).write_csv(csv_path)
    return png_path, csv_path

def generate_kmeans_cluster_plot(
    kmeans_result: dict, y_test: np.ndarray, feature_names: list, n_classes: int,
    output_dir: str = OUTPUT_DIR, top_k: int = 5,
) -> tuple[str, str | None]:
    """Dot plot of the test set projected to 2-D with PCA: the clusters K-Means finds (left)
    next to the true default / no-default labels (right). Also writes a cluster profile CSV
    (cluster centres in standardised units, largest differences first)."""
    os.makedirs(output_dir, exist_ok=True)
    X = kmeans_result["X_test_processed"]
    clusters = np.asarray(kmeans_result["predictions"])

    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    coords = pca.fit_transform(X)
    var = pca.explained_variance_ratio_

    names = {0: "No default", 1: "Default"} if n_classes == 2 else {k: f"Class {k}" for k in range(n_classes)}
    cluster_colors = ["#2ca02c", "#9467bd", "#8c564b", "#e377c2"]
    label_colors = {0: "#1f77b4", 1: "#d62728"}

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8), sharex=True, sharey=True)

    for k in np.unique(clusters):
        mask = clusters == k
        rate = y_test[mask].mean() if n_classes == 2 else float("nan")
        label = f"Cluster {k} (n = {mask.sum()}" + (f", {rate:.1%} default)" if n_classes == 2 else ")")
        axes[0].scatter(coords[mask, 0], coords[mask, 1], s=7, alpha=0.4,
                        color=cluster_colors[int(k) % len(cluster_colors)], label=label)
    axes[0].set_title("Clusters found by K-Means", fontsize=13)

    for c in range(n_classes):  # last class is drawn on top so the minority class stays visible
        mask = y_test == c
        axes[1].scatter(coords[mask, 0], coords[mask, 1], s=7, alpha=0.4,
                        color=label_colors.get(c, None), label=f"{names[c]} (n = {mask.sum()})")
    axes[1].set_title("True labels", fontsize=13)

    for ax in axes:
        ax.set_xlabel(f"Principal component 1 ({var[0]:.1%} of variance)", fontsize=11)
        ax.grid(alpha=0.3)
        ax.legend(loc="upper right", markerscale=3)
    axes[0].set_ylabel(f"Principal component 2 ({var[1]:.1%} of variance)", fontsize=11)

    png_path = os.path.join(output_dir, "kmeans_clusters.png")
    fig.tight_layout()
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Which (standardised) features separate the two clusters?
    csv_path = None
    centers = kmeans_result["cluster_centers"]
    if centers.shape[1] == len(feature_names) and centers.shape[0] == 2:
        diff = centers[1] - centers[0]
        order = np.argsort(np.abs(diff))[::-1]
        profile = pl.DataFrame({
            "feature": [str(feature_names[i]) for i in order],
            "cluster_0_center": [float(centers[0][i]) for i in order],
            "cluster_1_center": [float(centers[1][i]) for i in order],
            "difference": [float(diff[i]) for i in order],
        })
        csv_path = os.path.join(output_dir, "kmeans_cluster_profile.csv")
        profile.write_csv(csv_path)
        print("\n[K-Means] Features that differ most between the two cluster centres (standardised units):")
        for i in order[:top_k]:
            print(f"  {feature_names[i]}: cluster 0 = {centers[0][i]:+.2f}, cluster 1 = {centers[1][i]:+.2f}")

    return png_path, csv_path

# =============================================================================
# Main Entry Point
# =============================================================================

print("=" * 70)
print("Machine Learning Project: XGBoost, Neural Network, and K-Means Models (Tuned)")
print("=" * 70)

print(f"\nLoading data from: {DATA_FILE_PATH}")
print(f"Target column: {TARGET_COLUMN}")
print(f"Random state: {RANDOM_STATE}")

X_train, X_test, y_train, y_test, n_classes, preprocessor, feature_names = load_and_preprocess(
    DATA_FILE_PATH, TARGET_COLUMN
)

print("\nData loaded successfully!")
print(f"  - Training samples: {len(y_train)}")
print(f"  - Test samples: {len(y_test)}")
print(f"  - Number of classes: {n_classes}")
print(f"  - X_train shape (raw): {X_train.shape}")
print(f"  - X_test shape (raw): {X_test.shape}")

baseline_result = run_baseline(preprocessor, X_train, X_test, y_train, y_test, n_classes)
xgb_result = run_xgboost(preprocessor, X_train, X_test, y_train, y_test, n_classes)
mlp_result = run_mlp(preprocessor, X_train, X_test, y_train, y_test, n_classes)
kmeans_result = run_kmeans(preprocessor, X_train, X_test, y_train, y_test, n_classes)

results = [xgb_result, mlp_result, kmeans_result]
comparison_df = compare_models([baseline_result] + results)

print("\nComparison DataFrame:")
pl.Config.set_tbl_cols(-1)
print(comparison_df)

setup_info = {
    "n_train": len(y_train), "n_test": len(y_test), "test_size": TEST_SIZE, "seed": RANDOM_STATE,
    "cv_folds": CV_FOLDS, "scoring": scoring_for(n_classes),
    "n_iter_xgb": N_ITER_XGB, "n_iter_mlp": N_ITER_MLP,
}

# Export presentation metrics (includes setup, dummy baseline and best hyperparameters)
export_presentation_metrics(comparison_df, results=results, setup=setup_info)

# Generate presentation plots
plot_paths = generate_presentation_plots(results, y_test)

# Diagnostics on the final models (learning curves, error analysis, permutation importance)
supervised_results = [xgb_result, mlp_result]
plot_paths.append(generate_learning_curves(supervised_results, X_train, y_train, n_classes))
error_path = generate_error_analysis(supervised_results, y_test, n_classes)
if error_path:
    plot_paths.append(error_path)
cluster_png, cluster_csv = generate_kmeans_cluster_plot(kmeans_result, y_test, feature_names, n_classes)
plot_paths.append(cluster_png)
pi_png, pi_csv = generate_permutation_importance(
    supervised_results, X_test, y_test, feature_names, n_classes
)
plot_paths.append(pi_png)

# Print saved file paths
print("\n" + "=" * 70)
print("Presentation outputs saved:")
print("=" * 70)
for path in plot_paths:
    print(f"  - {path}")

for name in ("model_comparison.csv", "presentation_summary.md"):
    print(f"  - {os.path.join(OUTPUT_DIR, name)}")
print(f"  - {pi_csv}")
if cluster_csv:
    print(f"  - {cluster_csv}")
