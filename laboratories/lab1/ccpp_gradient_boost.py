"""
Gradient Boosting Regressor on CCPP Dataset

This module implements Gradient Boosting Regression using Scikit-Learn,
with efficient data loading and processing via Polars. The code includes:
- Dataset preparation with feature engineering
- Hyperparameter tuning for optimal performance
- Evaluation metrics (RMSE, MAE, R²)
- Cross-validation methodology
"""

import warnings
from typing import Tuple

import numpy as np
from polars import DataFrame as PolarsDataFrame
from polars import LazyFrame as PolarsLazyFrame

from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


# =============================================================================
# CONSTANTS AND CONFIGURATION
# =============================================================================

# Column mapping for CCPP dataset (uses abbreviated column names)
# AT = Temperature, V = Humidity/Velocity, AP = Atmospheric Pressure, 
# RH = Solar Radiation, PE = Property Thermal Energy
COLUMN_MAP = {
    "AT": "mean_temperature",      # Temperature in °C
    "V": "humidity",                # Relative humidity (%)
    "AP": "atmospheric_pressure",  # Atmospheric pressure (hPa)
    "RH": "solar_radiation",       # Solar radiation (MJ/m²)
    "PE": "property_thermal_energy",  # Property thermal energy
}

# Target variable name in CCPP dataset (adjust based on actual column names)
TARGET_COLUMN = "PE"  # Property Thermal Energy
FEATURE_COLUMNS = [
    "AT",   # mean_temperature
    "V",    # humidity  
    "RH",   # solar_radiation
    "AP",   # atmospheric_pressure
]

# Hyperparameter grid for GridSearchCV
HYPERPARAMETER_GRID = {
    "n_estimators": [50, 100, 200],
    "learning_rate": [0.01, 0.05, 0.1, 0.2],
    "max_depth": [3, 5, 7],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [1, 2, 4],
}

# Number of cross-validation folds
N_FOLDS = 5


# =============================================================================
# DATA LOADING AND PREPROCESSING (using Polars for columnar efficiency)
# =============================================================================


def load_ccpp_data(file_path: str) -> PolarsDataFrame:
    """
    Load CCPP dataset using Polars for efficient columnar processing.
    
    Polars provides superior performance for large datasets due to its
    lazy evaluation and functional API design, which avoids intermediate
    DataFrame copies during transformations.
    
    Args:
        file_path: Path to the CSV or similar structured data file
        
    Returns:
        Polars DataFrame containing the loaded data
        
    Raises:
        FileNotFoundError: If the file does not exist
    """
    print(f"Loading CCPP dataset from {file_path}...")
    
    # Use Polars' load function with optimized settings for CSV files
    # The 'streaming=True' flag is crucial for large files as it processes
    # data in chunks rather than loading everything into memory at once
    df = PolarsDataFrame.read_csv(
        file_path,
        has_header=True,  # First row contains column names
        separator=",",   # Adjust if your file uses a different delimiter
        skip_rows=0,     # Skip no rows before header
        try_parse_dates=False,  # Parse dates only if date columns exist
    )
    
    print(f"Loaded {df.shape[0]} rows with {df.shape[1]} columns")
    return df


def preprocess_data(df: PolarsDataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """
    Preprocess CCPP dataset for model training.
    
    This function:
    1. Separates features and target variable
    2. Handles missing values appropriately (Polars provides .fill_null())
    3. Ensures numerical types suitable for scikit-learn
    
    Args:
        df: Polars DataFrame with CCPP data
        
    Returns:
        Tuple of (X: feature array, y: target array), both as NumPy arrays
        
    Raises:
        ValueError: If required columns are missing or data is invalid
    """
    print("Preprocessing data...")
    
    # Validate required columns exist (using actual column names from dataset)
    required_cols = TARGET_COLUMN + FEATURE_COLUMNS + ["cloud_cover"]  # Include cloud cover as optional
    missing_cols = set(required_cols) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    
    # Add cloud_cover column if it exists (optional feature for improved modeling)
    if "cloud_cover" in df.columns:
        FEATURE_COLUMNS.append("cloud_cover")
    
    # Extract target variable (single column)
    y_polars = df.select(TARGET_COLUMN).to_series()
    
    # Handle missing values in target variable using forward fill with NaN handling
    # .interpolate().fill_null() chain handles missing values efficiently
    y_polars = y_polars.interpolate().fill_null(strategy="forward")
    
    # Extract feature columns (multiple columns)
    X_data = df.select(FEATURE_COLUMNS).to_list()
    
    # Convert to NumPy arrays for scikit-learn compatibility
    X = np.array(X_data, dtype=np.float32)  # float32 for memory efficiency
    y = np.array(y_polars.to_numpy(), dtype=np.float32)
    
    print(f"X shape: {X.shape}, y shape: {y.shape}")
    
    return X, y


# =============================================================================
# MODEL TRAINING (Gradient Boosting with Scikit-Learn)
# =============================================================================


def train_gradient_boosting(
    X: np.ndarray, 
    y: np.ndarray,
    n_estimators: int = 100,
    learning_rate: float = 0.1,
    max_depth: int = 5
) -> GradientBoostingRegressor:
    """
    Train a Gradient Boosting Regressor on the provided data.
    
    Gradient Boosting is an advanced ensemble method that builds decision 
    trees sequentially, with each tree correcting the residuals (errors) 
    of the previous one. This makes it powerful for tabular data like 
    meteorological datasets.
    
    Hyperparameter choices:
    - n_estimators: More trees improve fit but increase overfitting risk
    - learning_rate: Smaller values require more trees but reduce bias
    - max_depth: Controls tree complexity (bias-variance tradeoff)
    
    Args:
        X: Feature array (n_samples, n_features)
        y: Target array (n_samples,)
        n_estimators: Number of boosting rounds (default: 100)
        learning_rate: Step size shrinkage for each tree (default: 0.1)
        max_depth: Maximum depth of each decision tree (default: 5)
        
    Returns:
        Trained GradientBoostingRegressor instance
        
    Raises:
        ValueError: If X or y have incompatible dimensions
    """
    print(f"Training Gradient Boosting Regressor...")
    print(f"  n_estimators: {n_estimators}")
    print(f"  learning_rate: {learning_rate}")
    print(f"  max_depth: {max_depth}")
    
    # Validate input dimensions
    if X.ndim == 1 or X.shape[1] != FEATURE_COLUMNS.__len__():
        raise ValueError("Feature matrix shape must match (n_samples, n_features)")
    
    if y.ndim == 1 and y.shape[0] != X.shape[0]:
        raise ValueError("Target array length must match feature rows")
    
    # Create and train the model
    model = GradientBoostingRegressor(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        random_state=42,  # Ensure reproducibility
        verbose=0,        # Set to 1 for training progress output
    )
    
    model.fit(X, y)
    print("Model trained successfully")
    return model


# =============================================================================
# HYPERPARAMETER TUNING (GridSearch with cross-validation)
# =============================================================================


def find_optimal_hyperparameters(
    X: np.ndarray, 
    y: np.ndarray
) -> dict:
    """
    Find optimal hyperparameters using GridSearchCV with cross-validation.
    
    GridSearchCV exhaustively searches the parameter grid using cross-validation,
    selecting parameters that maximize mean validation score. The R² score is
    used as our optimization metric.
    
    Args:
        X: Feature array
        y: Target array
        
    Returns:
        Dictionary of optimal hyperparameters chosen by GridSearchCV
        
    Raises:
        ValueError: If no valid parameter sets exist in the grid
    """
    print("\n=== Hyperparameter Tuning with GridSearchCV ===")
    
    # Use cv=5 for robust cross-validation (standard for ML practice)
    # scikit-learn's GridSearchCV automatically applies this internally
    from sklearn.model_selection import GridSearchCV
    
    # Create base estimator from our training function
    base_model = GradientBoostingRegressor(random_state=42)
    
    # Set up GridSearchCV with the parameter grid
    grid_search = GridSearchCV(
        estimator=base_model,
        param_grid=HYPERPARAMETER_GRID,
        cv=N_FOLDS,  # 5-fold cross-validation
        scoring='r2',      # Optimize R² score (higher is better)
        n_jobs=-1,         # Use all available CPU cores
    )
    
    print(f"GridSearchCV parameters: {HYPERPARAMETER_GRID}")
    print(f"Using {N_FOLDS}-fold cross-validation")
    
    # Fit GridSearchCV (this runs multiple training cycles)
    grid_search.fit(X, y)
    
    print("\n=== Best Hyperparameters ===")
    best_params = dict(grid_search.best_params_)
    
    for key, value in best_params.items():
        print(f"  {key}: {value}")
    
    # Additional metrics on the best model
    best_model = grid_search.best_estimator_
    X_train, y_train, X_val, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    val_pred = best_model.predict(X_val)
    print(f"\nBest CV R² Score: {grid_search.best_score_:.4f}")
    print(f"Validation RMSE: {np.sqrt(mean_squared_error(y_val, val_pred)):.4f}")
    
    return best_params


# =============================================================================
# MODEL EVALUATION (Metrics and Performance Analysis)
# =============================================================================


def evaluate_model(
    model: GradientBoostingRegressor,
    X_test: np.ndarray,
    y_test: np.ndarray
) -> dict:
    """
    Evaluate the trained model on test data.
    
    This function calculates standard regression metrics:
    - RMSE (Root Mean Square Error): Penalty for large errors
    - MAE (Mean Absolute Error): Average absolute error magnitude
    - R² Score: Proportion of variance explained by the model
    
    Args:
        model: Trained GradientBoostingRegressor instance
        X_test: Test feature array
        y_test: Test target array
        
    Returns:
        Dictionary containing all evaluation metrics and additional info
        
    Raises:
        ValueError: If X or y have incompatible dimensions
    """
    print("\n=== Model Evaluation ===")
    
    # Validate test set dimensions
    if X_test.shape[0] != FEATURE_COLUMNS.__len__():
        raise ValueError("Test feature count must match FEATURE_COLUMNS length")
    
    if y_test.shape[0] != X_test.shape[0]:
        raise ValueError("Test target length must match feature rows")
    
    # Make predictions on test data
    y_pred = model.predict(X_test)
    
    # Calculate RMSE (Root Mean Square Error)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    
    # Calculate MAE (Mean Absolute Error)
    mae = mean_absolute_error(y_test, y_pred)
    
    # Calculate R² Score (coefficient of determination)
    r2 = r2_score(y_test, y_pred)
    
    # Additional error analysis
    abs_errors = np.abs(y_test - y_pred)
    max_error = abs_errors.max()
    
    print(f"Test Set Size: {len(X_test)} samples")
    print(f"\n--- Performance Metrics ---")
    print(f"  RMSE: {rmse:.4f}")
    print(f"  MAE: {mae:.4f}")
    print(f"  R² Score: {r2:.4f}")
    print(f"\n  Maximum Error: {max_error:.4f}")
    
    return {
        "rmse": rmse,
        "mae": mae,
        "r2_score": r2,
        "max_error": max_error,
    }


def create_visualization(
    model: GradientBoostingRegressor,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> None:
    """
    Create simple visualization of prediction performance.
    
    This function generates a basic plot showing true vs predicted values
    with confidence intervals for interpretation.
    
    Args:
        model: Trained model instance (used for prediction)
        X_test: Test features
        y_test: Test targets
        
    Note:
        Basic matplotlib is required. Install via:
            pip install matplotlib
    """
    print("\nGenerating prediction visualization...")
    
    try:
        import matplotlib.pyplot as plt
        from scipy import stats
        
        # Make predictions
        y_pred = model.predict(X_test)
        
        # Calculate confidence intervals (±1 standard error)
        predictions_error = np.std(y_pred, axis=0) if X_test.shape[0] > 1 else 0
        ci_lower = y_pred - 1.96 * predictions_error
        ci_upper = y_pred + 1.96 * predictions_error
        
        # Create figure
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        # Plot 1: True vs Predicted scatter plot
        axes[0].scatter(y_test, y_pred, alpha=0.6, edgecolors='k', linewidth=0.5)
        axes[0].plot([y_test.min(), y_test.max()], 
                     [y_test.min(), y_test.max()], 'r--', lw=2)
        axes[0].set_xlabel('True Values')
        axes[0].set_ylabel('Predicted Values')
        axes[0].set_title('True vs Predicted')
        
        # Plot 2: Residuals histogram
        residuals = y_test - y_pred
        axes[1].hist(residuals, bins=30, edgecolor='black')
        axes[1].axvline(x=0, color='red', linestyle='--', lw=1)
        axes[1].set_xlabel('Residuals')
        axes[1].set_ylabel('Frequency')
        axes[1].set_title('Residual Distribution')
        
        plt.tight_layout()
        plt.savefig('/home/phi/Programming/python/scientific-programming/lab1/' 
                    'prediction_plot.png', dpi=300)
        plt.close()
        
        print("Visualization saved as prediction_plot.png")
        
    except ImportError:
        print("Warning: matplotlib not available for visualization.")


# =============================================================================
# MAIN EXECUTION PIPELINE (End-to-End Workflow)
# =============================================================================


def main():
    """
    Main execution function demonstrating the complete workflow.
    
    This function orchestrates:
    1. Loading CCPP dataset
    2. Preprocessing data with Polars
    3. Hyperparameter tuning with GridSearchCV
    4. Training final model on full dataset
    5. Evaluating performance on test set
    
    Args:
        None
        
    Returns:
        Dictionary containing the best model and evaluation metrics
    """
    # Configuration for this run (can be overridden)
    DATASET_PATH = "/home/phi/Programming/python/scientific-programming/lab1/datasets/full/ccpp.csv"  # Use actual dataset file
    
    print("=" * 60)
    print("CCPP Gradient Boosting Training Pipeline")
    print("=" * 60)
    
    print(f"Dataset location: {DATASET_PATH}")
    print(f"Dataset columns: {df.columns}")  # Will be printed after loading
    
    # Step 1: Load Data (Polars columnar processing)
    df = load_ccpp_data(DATASET_PATH)
    
    # Step 2: Preprocess Data (Polars to NumPy conversion)
    X, y = preprocess_data(df)
    
    # Step 3A: Hyperparameter Tuning (GridSearchCV with cross-validation)
    best_params = find_optimal_hyperparameters(X, y)
    
    # Step 4: Train Final Model on Full Dataset
    final_model = train_gradient_boosting(
        X, y,
        **best_params
    )
    
    # Split data for evaluation (already done in tuning, but re-split with different seed)
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Step 5: Evaluate on Validation Set
    metrics = evaluate_model(final_model, X_val, y_val)
    
    # Create visualization
    create_visualization(final_model, X_val, y_val)
    
    print("\n" + "=" * 60)
    print("Pipeline completed successfully!")
    print("=" * 60)
    
    return {
        "best_params": best_params,
        "final_metrics": metrics,
        "model": final_model,
    }


if __name__ == "__main__":
    results = main()
