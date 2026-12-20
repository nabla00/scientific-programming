import polars as pl
import numpy as np
from sklearn.model_selection import train_test_split, KFold, GridSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error as mae

def hyperparameter_search_and_results(file_name, selected_features, selected_output, cv_splits, polynomial_degrees, random_state):
    data_file = pl.read_csv(file_name)
    features, output = data_file[selected_features], data_file[selected_output]
    features_training, features_testing, output_training, output_testing = train_test_split(features, output, test_size=0.2, random_state=random_state)
    
    pipe = Pipeline([
        ("scale", StandardScaler()),
        ("polynomial", PolynomialFeatures(include_bias=False)),
        ("linear", LinearRegression())
    ])
    
    cross_validation = KFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    grid_search = GridSearchCV(pipe, {"polynomial__degree": polynomial_degrees}, cv=cross_validation, scoring="neg_mean_absolute_error")
    grid_search.fit(features_training, output_training)

    i = grid_search.best_index_
    print("Rows in training set:", len(features_training))
    print("Best degree:", grid_search.best_params_["polynomial__degree"])
    print(f"CV MAE: {-grid_search.cv_results_['mean_test_score'][i]:.3f} " f"± {grid_search.cv_results_['std_test_score'][i]:.3f} MW")
    print("Best Degree:", grid_search.best_params_["polynomial__degree"])
    print("Training MAE:", round(mae(output_training, grid_search.predict(features_training)), 3))
    print(f"Cross Validation MAE: {-grid_search.cv_results_['mean_test_score'][i]:.3f} ± {grid_search.cv_results_['std_test_score'][i]:.3f}")
    print("Test MAE:", round(mae(output_testing, grid_search.predict(features_testing)), 3))
    print("Baseline test MAE:", round(mae(output_testing, np.full(len(output_testing), output_training.mean())), 3))

hyperparameter_search_and_results("ccpp.csv", ["AT", "V", "AP", "RH"], "PE", 5, [1, 2, 3, 4, 5], 42)

