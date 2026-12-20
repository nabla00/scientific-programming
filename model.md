---
layout: default
title: Data and Model
kicker: Week 10
subtitle: XGBoost and a neural network (MLP) compared with a dummy baseline on the Default of Credit Card Clients dataset, plus K-Means clustering.
---

## 1. Documented Dataset

| Item | Documentation |
|---|---|
| **Source** | Yeh, I-C. (2009). *Default of Credit Card Clients* [dataset]. UCI Machine Learning Repository. <https://doi.org/10.24432/C55S3H> |
| **Licence** | Creative Commons Attribution 4.0 (CC BY 4.0); attribution to the dataset creator is required |
| **Size and features** | 30,000 credit card clients in Taiwan, 23 input features (credit limit, demographics, six months of repayment status, bill amounts and payment amounts), binary target: default payment next month |
| **Class balance** | About 22% of clients default, so accuracy alone is a weak yardstick |

## 2. EDA and Preprocessing Decisions

- The `ID` column is dropped because it is an identifier with no predictive meaning.
- Rows with a missing target would be dropped, since they cannot be used for training or scoring.
- `SEX`, `EDUCATION`, `MARRIAGE` and the `PAY_*` columns are stored as integer codes and are kept as numeric features.
- Missing numeric values are filled with the training median, then every feature is standardised, because the MLP and K-Means depend on feature scale.
- The target is encoded as 0/1 and the roughly 22% minority class is not resampled; class imbalance is handled by stratifying the split and tuning XGBoost's `scale_pos_weight`.
- All preprocessing sits inside each model's pipeline, so it is refitted on the training part of every cross-validation fold and nothing leaks from the validation fold.

## 3. Split Rule and Random Seed

The data are split once into 24,000 training and 6,000 test rows (80/20), stratified on the target, with `random_state = 66`. The test set is used only once per model, after all tuning decisions are finished. The learning curves, permutation importance and error analysis below describe the final models and drive no further choices.

## 4. Baseline, Models and Cross-Validated Search

- **Dummy baseline:** always predicts the most frequent training class (no default).
- **XGBoost and MLP:** each is one `Pipeline` (preprocessing, then the model) tuned by `RandomizedSearchCV` with 3-fold stratified, shuffled cross-validation (seed 66), scoring ROC AUC. XGBoost tries 35 random configurations and the MLP 25. The dummy, both searches and the learning curves use the same folds.
- **K-Means:** unsupervised, with two clusters. It never sees labels, so its settings are chosen by silhouette score on the training data, and the preprocessing is fitted on the training features.

| Model | Best hyperparameters |
|---|---|
| XGBoost | **TBD** (copy from `presentation_summary.md` after rerunning) |
| MLP | **TBD** |
| K-Means | **TBD** |

## 5. Results

All rows use the same test split and the same ROC AUC cross-validation folds. Fit time covers tuning plus training.

| Model | Accuracy | F1 macro | ROC AUC (test) | ROC AUC (CV) | ARI | NMI | Silhouette | Fit time (s) | Predict time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dummy (most frequent) | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| XGBoost | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| MLP | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| K-Means | n/a | n/a | n/a | n/a | TBD | TBD | TBD | TBD | TBD |

The full table is also available as [model_comparison.csv](assets/figures/model_comparison.csv).

<figure>
  <img src="assets/figures/supervised_metrics_comparison.png" alt="Bar chart of accuracy, macro F1 and ROC AUC for tuned XGBoost and MLP">
  <figcaption>Figure 1: Accuracy, macro F1 and ROC AUC of the tuned supervised models.</figcaption>
</figure>

<figure>
  <img src="assets/figures/roc_curves.png" alt="ROC curves of tuned XGBoost and MLP">
  <figcaption>Figure 2: ROC curves of the tuned XGBoost and MLP on the test set.</figcaption>
</figure>

<figure>
  <img src="assets/figures/clustering_metrics_comparison.png" alt="Bar chart of ARI, NMI and silhouette for the three models">
  <figcaption>Figure 3: ARI, NMI and silhouette. For XGBoost and MLP these treat the predicted classes as a partition of the test data.</figcaption>
</figure>

<figure>
  <img src="assets/figures/runtime_comparison.png" alt="Tuning and training time and inference time for the three models">
  <figcaption>Figure 4: Tuning and training time (left) and inference time (right).</figcaption>
</figure>

## 6. Learning Curves

<figure>
  <img src="assets/figures/learning_curves.png" alt="Training and cross-validation ROC AUC versus training set size for XGBoost and MLP">
  <figcaption>Figure 5: Training and cross-validation ROC AUC as the training set grows (training data only, same folds as the search). The shaded band is one standard deviation across folds.</figcaption>
</figure>

**Reading:** TBD (does the cross-validation curve still rise, and how large is the gap to the training curve for each model?)

## 7. Error and Residual Analysis

<figure>
  <img src="assets/figures/error_analysis.png" alt="Confusion matrices and residual histograms for XGBoost and MLP">
  <figcaption>Figure 6: Test-set confusion matrices (top, normalised by true class) and residuals y &minus; P(default) (bottom) for each model.</figcaption>
</figure>

**Reading:** TBD (which class is missed more often, and how do the residuals of defaulters compare with those of non-defaulters?)

## 8. Permutation Importance

<figure>
  <img src="assets/figures/permutation_importance.png" alt="Top ten permutation importances for XGBoost and MLP">
  <figcaption>Figure 7: Drop in test ROC AUC when one original input column is shuffled (5 repeats, top ten features). The whole pipeline is re-scored each time. The full list is in <a href="assets/figures/permutation_importance.csv">permutation_importance.csv</a>.</figcaption>
</figure>

**Reading:** TBD (which features matter most, and do the two models agree?)

## 9. Discussion and Limitations

- **Against the baseline:** TBD (how far XGBoost and the MLP improve on the majority-class dummy in macro F1 and ROC AUC; accuracy alone barely moves because of the imbalance).
- **XGBoost versus MLP:** TBD (which wins on which metric, and the fit-time cost).
- **K-Means:** TBD (whether the clusters line up with default; compact geometry in feature space is not the same as the default label).
- **Caveats:** the models are compared on a single train/test split, so small differences between XGBoost and the MLP may not be significant. Silhouette, ARI and NMI for the supervised models are not directly comparable with K-Means' unsupervised scores.
