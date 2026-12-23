---
layout: default
title: Data and Model
kicker: Week 10
subtitle: XGBoost and a Neural Network compared with a dummy baseline on the Default of Credit Card Clients dataset, plus K-Means clustering.
---

## 1. Documented Dataset

| Item | Documentation |
|---|---|
| **Source** | I. Yeh, "Default of Credit Card Clients," UCI Machine Learning Repository, 2009 [1]. [Online]. Available: <https://doi.org/10.24432/C55S3H> |
| **License** | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Conditions met by crediting the author, linking the DOI and license (here and on the Code and Statement page), and stating the changes made: the `ID` column is dropped, missing values are imputed and features are standardized. No endorsement by the author is implied. |
| **Size and features** | 30,000 credit card clients in Taiwan, 23 input features (credit limit, demographics, six months of repayment status, bill amounts and payment amounts), binary target: whether the client defaults next month |
| **Class balance** | About 22% of clients default, so accuracy alone is misleading |

## 2. EDA and Preprocessing Decisions

- The `ID` column is dropped because it is an identifier with no predictive meaning.
- Rows with a missing target would be dropped, since they cannot be used for training or scoring.
- `SEX`, `EDUCATION`, `MARRIAGE` and the `PAY_*` columns are stored as integer codes and are kept as numeric features.
- Missing numeric values are filled with the training median, then every feature is standardized, because the Neural Network and K-Means depend on feature scale.
- The target is encoded as 0/1 and the roughly 22% minority class is not resampled; class imbalance is handled by stratifying the split and tuning XGBoost's `scale_pos_weight`.
- Each model is a pipeline of preprocessing and the model, so preprocessing is refitted inside every cross-validation fold and nothing leaks from the validation fold.

## 3. Split Rule and Random Seed

The data are split once into 80% training and 20% testing sets (24,000 training rows and 6,000 test rows), stratified on the target, using the random seed `random_state = 66`. The test set is used only once at the end, after all tuning decisions are finished. The learning curves, permutation importance and error analysis below describe the final models and drive no further choices.

## 4. Baseline, Models and Cross-Validated Search

- **Dummy baseline:** always predicts the most frequent training class (no default).
- **XGBoost (Gradient Boosting) and Neural Network:** each is one `Pipeline` (preprocessing, then the model) tuned with `RandomizedSearchCV` using three-fold stratified, shuffled cross-validation (seed 66), scored with ROC AUC. XGBoost tries 35 random configurations and the Neural Network 25. The dummy baseline, both searches and the learning curves use the same folds.
- **K-Means clustering:** unsupervised, with two clusters. It never sees labels, so its settings are chosen by silhouette score on the training data, and the preprocessing is fitted on the training features.

| Model | Best hyperparameters |
|---|---|
| XGBoost | `subsample` 0.8, `scale_pos_weight` 2.0, `reg_lambda` 0.5, `reg_alpha` 0.01, `n_estimators` 100, `min_child_weight` 5, `max_depth` 5, `learning_rate` 0.05, `gamma` 0.3, `colsample_bytree` 0.5 |
| Neural Network | `solver` adam, `learning_rate_init` 0.001, `learning_rate` constant, `hidden_layer_sizes` (128, 64, 32, 16), `beta_1` 0.9, `beta_2` 0.99, `batch_size` 32, `alpha` 0.00001, `activation` tanh |
| K-Means | `n_clusters` 2, `init` k-means++, `algorithm` lloyd, `n_init` 10, `tol` 0.001, `max_iter` 300 |

## 5. Results

All rows use the same test split and the same ROC AUC cross-validation folds. Fit time covers tuning plus training.

| Model | Accuracy | F1 macro | ROC AUC (test) | ROC AUC (CV) | ARI | NMI | Silhouette | Fit time (s) | Predict time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dummy (most frequent) | 0.7788 | 0.4378 | 0.5000 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 0.1185 | 0.0024 |
| XGBoost | 0.8117 | 0.7065 | 0.7811 | 0.7828 | 0.2993 | 0.1494 | 0.1255 | 15.6136 | 0.0100 |
| Neural Network | 0.8155 | 0.6760 | 0.7637 | 0.7732 | 0.2686 | 0.1362 | 0.1356 | 124.9273 | 0.0204 |
| K-Means | n/a | n/a | n/a | n/a | −0.0093 | 0.0003 | 0.3482 | 33.1175 | 0.0008 |

The full table is also available as [model_comparison.csv](assets/figures/model_comparison.csv).

<figure>
  <img src="assets/figures/supervised_metrics_comparison.png" alt="Bar chart of accuracy, macro F1 and ROC AUC for tuned XGBoost and Neural Network">
  <figcaption>Figure 1: Accuracy, macro F1 and ROC AUC of the tuned supervised models.</figcaption>
</figure>

<figure>
  <img src="assets/figures/roc_curves.png" alt="ROC curves of tuned XGBoost and Neural Network">
  <figcaption>Figure 2: ROC curves of the tuned XGBoost and Neural Network on the test set.</figcaption>
</figure>

<figure>
  <img src="assets/figures/clustering_metrics_comparison.png" alt="Bar chart of ARI, NMI and silhouette for the three models">
  <figcaption>Figure 3: ARI, NMI and silhouette. For XGBoost and Neural Network these treat the predicted classes as a partition of the test data.</figcaption>
</figure>

<figure>
  <img src="assets/figures/runtime_comparison.png" alt="Tuning and training time and inference time for the three models">
  <figcaption>Figure 4: Tuning and training time (left) and inference time (right).</figcaption>
</figure>

## 6. Learning Curves

<figure>
  <img src="assets/figures/learning_curves.png" alt="Training and cross-validation ROC AUC versus training set size for XGBoost and Neural Network">
  <figcaption>Figure 5: Training and cross-validation ROC AUC as the training set grows (training data only, same folds as the search). The shaded band is one standard deviation across folds.</figcaption>
</figure>

**Reading:** for XGBoost, the learning curve shows a bias-limited model: the training score falls from about 0.95 (1,600 samples) to about 0.83 (16,000), while the validation score only rises from about 0.76 to 0.78. A gap of roughly 0.05 remains and the cross-validation curve is nearly flat, showing that using more data would add little; the model is limited more by the features than by sample size. The Neural Network's training score stays near 0.80 (with a wide band at small sizes) and its cross-validation score is still rising, from about 0.75 to 0.77, with a smaller gap of about 0.025, so it may gain a little from more data. The largest training size is 16,000 because each of the three folds trains on two thirds of the 24,000 training rows.

## 7. Error and Residual Analysis

<figure>
  <img src="assets/figures/error_analysis.png" alt="Confusion matrices and residual histograms for XGBoost and Neural Network">
  <figcaption>Figure 6: Test-set confusion matrices (top, normalized by true class) and residuals y &minus; P(default) (bottom) for each model.</figcaption>
</figure>

**Reading:** XGBoost correctly recognizes 91% of non-defaults (recall 0.91), but only 48% of defaults (recall 0.48), so about half of defaults are missed. The Neural Network shows the same imbalance even more strongly (recall 0.94 on non-defaults and 0.36 on defaults). XGBoost catches more defaults at the cost of more false alarms, which is consistent with its tuned `scale_pos_weight` of 2.0. In the residual plots, non-defaults sit close to zero on the negative side, whereas defaults are spread widely, and many of them receive a low default probability (large positive residual). The Neural Network's default residuals pile up near 0.9, meaning it is often confidently wrong on them.

## 8. Permutation Importance

<figure>
  <img src="assets/figures/permutation_importance.png" alt="Top ten permutation importances for XGBoost and Neural Network">
  <figcaption>Figure 7: Drop in test ROC AUC when one original input column is shuffled (5 repeats, top ten features). The whole pipeline is re-scored each time. The full list is in <a href="assets/figures/permutation_importance.csv">permutation_importance.csv</a>.</figcaption>
</figure>

**Reading:** the two models agree closely. `PAY_0`, the most recent repayment status, dominates with a drop in ROC AUC of about 0.060 for XGBoost and 0.077 for the Neural Network. It is followed by credit limit (`LIMIT_BAL`) and the second repayment status (`PAY_2`) for both (about 0.018 and 0.012 for XGBoost, 0.021 and 0.023 for the Neural Network). Later repayment statuses and bill and payment amounts matter much less. Credit limit and recent repayment behavior therefore drive almost all of the predictive signal.

## 9. K-Means Clusters versus the Default Labels

<figure>
  <img src="assets/figures/kmeans_clusters.png" alt="Two scatter plots of the test set projected onto two principal components: colored by K-Means cluster (left) and by default or no default (right)">
  <figcaption>Figure 8: The 6,000 test clients projected onto the first two principal components. Left: the two clusters found by K-Means, with each cluster's size and share of defaults in the legend. Right: the same points colored by the true label. The projection is only for drawing; the clustering itself uses all standardized features. The features that differ most between the cluster centers are listed in <a href="assets/figures/kmeans_cluster_profile.csv">kmeans_cluster_profile.csv</a>.</figcaption>
</figure>

**Reading:** K-Means finds compact clusters with a silhouette of 0.3482, although they do not match the default labels—the right-hand panel shows defaults spread across the point cloud rather than gathered in one cluster. This matches ARI (−0.0093) and NMI (0.0003) being almost zero, showing that nice geometry is not the same as accurate prediction. The two principal components capture only part of the total variance (shown on the axes), so this 2-D view hides some structure.

## 10. Discussion and Limitations

**Claim:** XGBoost is chosen over the Neural Network because it performs better on the imbalance-sensitive metrics and tunes much faster.

**Evidence:** ROC AUC 0.7811 vs 0.7637 and macro F1 0.7065 vs 0.6760 on the test set (Section 5), with cross-validated ROC AUC 0.7828 vs 0.7732, while tuning and training takes roughly 8 times less time (15.6 s vs 124.9 s).

**Limitation:** The main limitation of this project is that the model comparison rests on a single train/test split and three cross-validation folds. Because of this, the gap between XGBoost and the Neural Network is modest and may not be statistically significant.


- **Against the baseline:** the dummy baseline that always predicts "no default" already gets 77.88% accuracy, which is why Macro F1 and ROC AUC are important metrics. Accuracy rises only to 81.17% (XGBoost) and 81.55% (Neural Network), whereas the real gain shows in macro F1 (0.4378 to 0.7065 and 0.6760) and ROC AUC (0.5000 to 0.7811 and 0.7637).
- **XGBoost versus Neural Network:** the Neural Network has a slightly higher accuracy (0.8155 vs 0.8117), but a lower macro F1 (0.6760 vs 0.7065) and a lower ROC AUC (0.7637 vs 0.7811), and it takes about 8 times longer to tune and train (124.9 s vs 15.6 s). Due to these, XGBoost is chosen. Its cross-validated and test ROC AUC agree closely (0.7828 and 0.7811), so there is no sign that tuning overfitted.
- **K-Means:** two clusters give the highest silhouette (0.3482), yet ARI (−0.0093) and NMI (0.0003) are almost zero and show that the clusters carry almost no information about default—nice geometry is not the same as accurate prediction.
- **Caveats:** the models are compared on a single train/test split, so the gap between XGBoost and the Neural Network is modest and may not be significant. Silhouette, ARI and NMI for the supervised models are not comparable with K-Means' unsupervised scores. Predict times for XGBoost, the Neural Network and the dummy include preprocessing, because it sits in their pipelines, whereas K-Means' predict time covers the model only, so its inference time looks relatively faster than it really is.
