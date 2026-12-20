---
layout: default
title: Data and Model
kicker: Week 10
subtitle: XGBoost, neural network (MLP) and K-Means clustering on the Default of Credit Card Clients dataset.
---

## 1. Documented Dataset

| Item | Documentation |
|---|---|
| **Source** | Yeh, I-C. (2009). *Default of Credit Card Clients* [dataset]. UCI Machine Learning Repository. <https://doi.org/10.24432/C55S3H> |
| **Licence** | Creative Commons Attribution 4.0 (CC BY 4.0); attribution to the dataset creator is required |
| **Size and features** | 30,000 credit card clients in Taiwan, 23 input features (credit limit, demographics, six months of repayment status, bill amounts and payment amounts), binary target: default payment next month |
| **Class balance** | About 22% of clients default, so accuracy alone is a weak yardstick (always predicting "no default" scores about 78%) |

## 2. Methods and Tuned Hyperparameters

Three methods were compared. XGBoost and the MLP are supervised classifiers; K-Means is unsupervised and was fitted without labels.

| Model | Best hyperparameters |
|---|---|
| XGBoost | `subsample` 0.8, `scale_pos_weight` 2.0, `reg_lambda` 0.5, `reg_alpha` 0.01, `n_estimators` 100, `min_child_weight` 5, `max_depth` 5, `learning_rate` 0.05, `gamma` 0.3, `colsample_bytree` 0.5 |
| MLP | `solver` adam, `learning_rate_init` 0.001, `learning_rate` adaptive, `hidden_layer_sizes` (256,), `beta_1` 0.85, `beta_2` 0.999, `batch_size` 64, `alpha` 0.0001, `activation` tanh |
| K-Means | `n_clusters` 2, `init` k-means++, `algorithm` lloyd, `n_init` 10, `tol` 0.001, `max_iter` 300 |

## 3. Results

| Model | Accuracy | F1 macro | ROC AUC | ARI | NMI | Silhouette | Fit time (s) | Predict time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| XGBoost | 0.8117 | 0.7065 | 0.7811 | 0.2993 | 0.1494 | 0.1255 | 15.6289 | 0.0017 |
| MLP | 0.8163 | 0.6678 | 0.7661 | 0.2604 | 0.1352 | 0.1493 | 119.6839 | 0.0206 |
| K-Means | n/a | n/a | n/a | −0.0093 | 0.0003 | 0.3482 | 27.8174 | 0.0008 |

Fit time covers hyperparameter tuning plus training. The full table is also available as [model_comparison.csv](assets/figures/model_comparison.csv).

<figure>
  <img src="assets/figures/supervised_metrics_comparison.png" alt="Bar chart of accuracy, macro F1 and ROC AUC for tuned XGBoost and MLP">
  <figcaption>Figure 1: Accuracy, macro F1 and ROC AUC of the tuned supervised models.</figcaption>
</figure>

<figure>
  <img src="assets/figures/roc_curves.png" alt="ROC curves of tuned XGBoost (AUC 0.7811) and MLP (AUC 0.7661)">
  <figcaption>Figure 2: ROC curves. XGBoost (AUC 0.7811) lies above the MLP (AUC 0.7661) over most of the false-positive range.</figcaption>
</figure>

<figure>
  <img src="assets/figures/clustering_metrics_comparison.png" alt="Bar chart of ARI, NMI and silhouette for all three models">
  <figcaption>Figure 3: ARI, NMI and silhouette for all models. For XGBoost and MLP these treat the predicted classes as a partition of the test data.</figcaption>
</figure>

<figure>
  <img src="assets/figures/runtime_comparison.png" alt="Tuning and training time and inference time for the three models">
  <figcaption>Figure 4: Tuning and training time (left) and inference time (right).</figcaption>
</figure>

## 4. Discussion and Limitations

- **Supervised models:** MLP has slightly higher accuracy (0.8163 vs 0.8117), but XGBoost is better on macro F1 (0.7065 vs 0.6678) and ROC AUC (0.7811 vs 0.7661), which matter more with about 22% positives. XGBoost also tunes and trains about 7.7 times faster and predicts about 12 times faster.
- **Baseline context:** both accuracies sit only a few points above the roughly 78% majority-class rate, so the gain over a trivial predictor is modest. The ROC AUC of about 0.77 to 0.78 shows real but limited separability.
- **K-Means:** two clusters give the highest silhouette (0.3482), yet ARI (−0.0093) and NMI (0.0003) show the clusters carry almost no information about default. Compact geometry in feature space is not the same as the default label.
- **Caveats:** differences between XGBoost and MLP are small and come from a single split, so they should not be over-read. Silhouette, ARI and NMI for the supervised models are not directly comparable with K-Means' unsupervised scores.
