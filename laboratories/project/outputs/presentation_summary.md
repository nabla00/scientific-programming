# Model Comparison Summary

## Metrics Comparison Table

| Model | Accuracy | F1 Macro | ROC AUC | ARI | NMI | Silhouette | Fit Time (s) | Predict Time (s) |
|-------|----------|----------|---------|-----|-----|------------|--------------|------------------|
| XGBoost | 0.8117 | 0.7065 | 0.7811 | 0.2993 | 0.1494 | 0.1255 | 15.6289 | 0.0017 |
| MLP | 0.8163 | 0.6678 | 0.7661 | 0.2604 | 0.1352 | 0.1493 | 119.6839 | 0.0206 |
| K-Means | N/A (Unsupervised) | N/A (Unsupervised) | N/A (Unsupervised) | -0.0093 | 0.0003 | 0.3482 | 27.8174 | 0.0008 |

## Key Takeaways

- **Supervised Models (XGBoost vs. MLP)**: XGBoost achieved 81.17% accuracy (0.7811 ROC AUC) in 15.6289s, while MLP achieved 81.63% accuracy (0.7661 ROC AUC) in 119.6839s.
- **K-Means Clustering**: Without labels, K-Means produced a silhouette score of 0.3482, with ARI (-0.0093) and NMI (0.0003) showing how closely geometric clusters align with true classes.
- **Runtime Performance**: XGBoost tuned & trained fastest (15.6289s), and K-Means had the fastest inference (0.0008s).

## Best Hyperparameters Found

- **XGBoost**: `{'subsample': 0.8, 'scale_pos_weight': 2.0, 'reg_lambda': 0.5, 'reg_alpha': 0.01, 'n_estimators': 100, 'min_child_weight': 5, 'max_depth': 5, 'learning_rate': 0.05, 'gamma': 0.3, 'colsample_bytree': 0.5}`
- **MLP**: `{'solver': 'adam', 'learning_rate_init': 0.001, 'learning_rate': 'adaptive', 'hidden_layer_sizes': (256,), 'beta_2': 0.999, 'beta_1': 0.85, 'batch_size': 64, 'alpha': 0.0001, 'activation': 'tanh'}`
- **K-Means**: `{'n_clusters': 2, 'init': 'k-means++', 'algorithm': 'lloyd', 'n_init': 10, 'tol': 0.001, 'max_iter': 300}`