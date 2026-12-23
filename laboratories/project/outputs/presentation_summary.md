# Model Comparison Summary

## Setup

- **Split**: 24000 train / 6000 test (test_size=0.2, stratified on the target, random_state=66)
- **Cross-validation**: 3-fold stratified (shuffled, random_state=66), scoring=roc_auc; the same folds are used for every model
- **Random search iterations**: XGBoost 35, Neural Network 25
- **Test set**: used once per model, after all tuning decisions; permutation importance, error analysis and plots are computed afterwards and drive no choices

## Metrics Comparison Table

| Model | Accuracy | F1 Macro | ROC AUC (test) | ROC AUC (CV mean ± sd) | ARI | NMI | Silhouette | Fit Time (s) | Predict Time (s) |
|-------|----------|----------|----------------|--------------|-----|-----|------------|--------------|------------------|
| Dummy (most frequent) | 0.7788 | 0.4378 | 0.5000 | 0.5000 ± 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.1044 | 0.0022 |
| XGBoost | 0.8117 | 0.7065 | 0.7811 | 0.7828 ± 0.0056 | 0.2993 | 0.1494 | 0.1255 | 15.7693 | 0.0046 |
| Neural Network | 0.8155 | 0.6760 | 0.7637 | 0.7732 ± 0.0004 | 0.2686 | 0.1362 | 0.1356 | 123.4559 | 0.0204 |
| K-Means | N/A (Unsupervised) | N/A (Unsupervised) | N/A (Unsupervised) | N/A | -0.0093 | 0.0003 | 0.3482 | 32.7678 | 0.0007 |

## Key Takeaways

- **Dummy baseline**: always predicting the majority class gives 77.88% accuracy, 0.4378 macro F1 and 0.5000 ROC AUC. XGBoost improves macro F1 by +0.2687 and Neural Network by +0.2382.
- **Supervised Models (XGBoost vs. Neural Network)**: XGBoost achieved 81.17% accuracy (0.7811 ROC AUC) in 15.7693s, while Neural Network achieved 81.55% accuracy (0.7637 ROC AUC) in 123.4559s.
- **K-Means Clustering**: Without labels, K-Means produced a silhouette score of 0.3482, with ARI (-0.0093) and NMI (0.0003) showing how closely geometric clusters align with true classes.
- **Runtime Performance**: XGBoost tuned & trained fastest (15.7693s), and K-Means had the fastest inference (0.0007s).

## Best Hyperparameters Found

- **XGBoost**: `{'subsample': 0.8, 'scale_pos_weight': 2.0, 'reg_lambda': 0.5, 'reg_alpha': 0.01, 'n_estimators': 100, 'min_child_weight': 5, 'max_depth': 5, 'learning_rate': 0.05, 'gamma': 0.3, 'colsample_bytree': 0.5}`
- **Neural Network**: `{'solver': 'adam', 'learning_rate_init': 0.001, 'learning_rate': 'constant', 'hidden_layer_sizes': (128, 64, 32, 16), 'beta_2': 0.99, 'beta_1': 0.9, 'batch_size': 32, 'alpha': 1e-05, 'activation': 'tanh'}`
- **K-Means**: `{'n_clusters': 2, 'init': 'k-means++', 'algorithm': 'lloyd', 'n_init': 10, 'tol': 0.001, 'max_iter': 300}`