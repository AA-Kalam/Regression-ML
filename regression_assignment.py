"""
Master's-level regression assignment: multicollinearity, non-linearity, and outliers.

Colab setup (if needed):
    %pip install numpy pandas scikit-learn matplotlib seaborn

Run this file directly with Python, or copy its sections into a Colab notebook.
The custom gradient-descent estimator uses NumPy only for scaling, fitting,
gradient computation, and prediction. Scikit-learn is used for the comparison
estimators, data splitting, and evaluation metrics.
"""

# %% Imports and reproducibility
from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Callable, TextIO

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

RANDOM_STATE = 42
N_SAMPLES = 200
N_FEATURES = 4
N_OUTLIERS = 5
TEST_SIZE = 0.25
PROJECT_ROOT = Path(__file__).resolve().parent


# ==============================================================================
# Dataset Generation: 200 samples, 4 features (Collinearity, Non-linearity, 5 Outliers)
# ==============================================================================
@dataclass(frozen=True)
class Dataset:
    """Container for generated features, target, and known injected outliers."""

    X: np.ndarray
    y: np.ndarray
    feature_names: tuple[str, ...]
    outlier_indices: np.ndarray


def generate_dataset(
    n_samples: int = N_SAMPLES,
    n_outliers: int = N_OUTLIERS,
    random_state: int = RANDOM_STATE,
) -> Dataset:
    """Generate four features, correlated X1/X2, a quadratic X3 effect, and outliers."""
    if n_samples <= 0 or not 0 <= n_outliers <= n_samples:
        raise ValueError("n_samples must be positive and n_outliers must be in [0, n_samples].")

    rng = np.random.default_rng(random_state)

    # X2 is almost a copy of X1: its correlation is intentionally very close to 1.
    x1 = rng.normal(loc=0.0, scale=1.0, size=n_samples)
    x2 = x1 + rng.normal(loc=0.0, scale=0.01, size=n_samples)
    x3 = rng.normal(loc=0.0, scale=1.0, size=n_samples)
    x4 = rng.normal(loc=0.0, scale=1.0, size=n_samples)

    # X3 enters quadratically, while X4 is a modest linear signal.
    noise = rng.normal(loc=0.0, scale=2.5, size=n_samples)
    y = 2.0 * x1 + 3.0 * (x3**2) + 0.8 * x4 + noise

    # Add exactly five large positive shifts to distinct target observations.
    outlier_indices = rng.choice(n_samples, size=n_outliers, replace=False)
    y[outlier_indices] += 50.0

    X = np.column_stack((x1, x2, x3, x4))
    return Dataset(
        X=X,
        y=y,
        feature_names=("X1", "X2", "X3", "X4"),
        outlier_indices=np.sort(outlier_indices),
    )


# ==============================================================================
# Dataset Export: Write generated samples and injected-outlier labels to CSV
# ==============================================================================
def save_dataset_csv(data: Dataset, output_path: Path) -> Path:
    """Save the generated samples, features, targets, and outlier labels."""
    outlier_mask = np.zeros(data.y.shape[0], dtype=bool)
    outlier_mask[data.outlier_indices] = True
    dataset_frame = pd.DataFrame(
        {
            "sample_index": np.arange(data.y.shape[0], dtype=int),
            **{
                feature_name: data.X[:, column]
                for column, feature_name in enumerate(data.feature_names)
            },
            "y": data.y,
            "is_injected_outlier": outlier_mask,
        }
    )
    dataset_frame.to_csv(output_path, index=False)
    return output_path


class Tee:
    """Write text to both the terminal and a log file."""

    def __init__(self, *streams: TextIO) -> None:
        self.streams = streams

    def write(self, text: str) -> int:
        for stream in self.streams:
            stream.write(text)
            stream.flush()
        return len(text)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()


def plot_dataset_overview(data: Dataset) -> None:
    """Display the generated collinearity, nonlinear signal, outliers, and X4."""
    outlier_mask = np.zeros(data.y.shape[0], dtype=bool)
    outlier_mask[data.outlier_indices] = True
    inlier_mask = ~outlier_mask
    correlation = float(np.corrcoef(data.X[:, 0], data.X[:, 1])[0, 1])

    fig, axes = plt.subplots(2, 2, figsize=(13, 10), constrained_layout=True)
    fig.suptitle(
        "Figure 1. Synthetic dataset overview (N=200, 4 features)",
        fontsize=17,
        fontweight="bold",
    )

    axes[0, 0].scatter(
        data.X[:, 0], data.X[:, 1], color="#2878B5", alpha=0.75, s=38, edgecolor="white", linewidth=0.4
    )
    axes[0, 0].set_title("Strong multicollinearity: X1 vs. X2", fontweight="bold")
    axes[0, 0].set_xlabel("X1")
    axes[0, 0].set_ylabel("X2")
    axes[0, 0].text(
        0.04,
        0.95,
        f"Pearson r = {correlation:.4f}",
        transform=axes[0, 0].transAxes,
        va="top",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.9},
    )

    axes[0, 1].scatter(
        data.X[inlier_mask, 2],
        data.y[inlier_mask],
        color="#2878B5",
        alpha=0.68,
        s=38,
        label="Inliers",
        edgecolor="white",
        linewidth=0.4,
    )
    axes[0, 1].scatter(
        data.X[outlier_mask, 2],
        data.y[outlier_mask],
        color="#D9534F",
        alpha=0.95,
        s=65,
        marker="X",
        label="Injected target outliers",
        zorder=3,
    )
    quadratic_coefficients = np.polyfit(data.X[inlier_mask, 2], data.y[inlier_mask], deg=2)
    x3_curve = np.linspace(data.X[:, 2].min(), data.X[:, 2].max(), 250)
    axes[0, 1].plot(
        x3_curve,
        np.polyval(quadratic_coefficients, x3_curve),
        color="#E39C37",
        linewidth=2.5,
        label="Quadratic fit (inliers)",
    )
    axes[0, 1].set_title("Nonlinear target relationship: X3 vs. y", fontweight="bold")
    axes[0, 1].set_xlabel("X3")
    axes[0, 1].set_ylabel("Target y")
    axes[0, 1].legend(frameon=True, fontsize=9)

    sample_indices = np.arange(data.y.shape[0])
    axes[1, 0].scatter(
        sample_indices[inlier_mask],
        data.y[inlier_mask],
        color="#2878B5",
        alpha=0.72,
        s=38,
        label="Inliers",
    )
    axes[1, 0].scatter(
        sample_indices[outlier_mask],
        data.y[outlier_mask],
        color="#D9534F",
        alpha=0.98,
        s=75,
        marker="X",
        label=f"Injected outliers (n={int(outlier_mask.sum())})",
        zorder=3,
    )
    axes[1, 0].set_title("Exactly five injected target outliers", fontweight="bold")
    axes[1, 0].set_xlabel("Sample index")
    axes[1, 0].set_ylabel("Target y")
    axes[1, 0].legend(frameon=True, fontsize=9)

    axes[1, 1].scatter(
        data.X[inlier_mask, 3],
        data.y[inlier_mask],
        color="#2878B5",
        alpha=0.68,
        s=38,
        label="Inliers",
        edgecolor="white",
        linewidth=0.4,
    )
    axes[1, 1].scatter(
        data.X[outlier_mask, 3],
        data.y[outlier_mask],
        color="#D9534F",
        alpha=0.95,
        s=65,
        marker="X",
        label="Injected target outliers",
        zorder=3,
    )
    axes[1, 1].set_title("Additional feature view: X4 vs. y", fontweight="bold")
    axes[1, 1].set_xlabel("X4")
    axes[1, 1].set_ylabel("Target y")
    axes[1, 1].legend(frameon=True, fontsize=9)

    sns.despine(fig=fig)
    plt.show()


# ==============================================================================
# No.1: Implement Linear Regression from scratch using Gradient Descent (NumPy only)
# ==============================================================================
class LinearRegressionGD:
    """Linear regression optimized with batch gradient descent and Z-score scaling."""

    def __init__(
        self,
        learning_rate: float = 0.03,
        n_iterations: int = 5000,
        tolerance: float = 1e-10,
    ) -> None:
        if learning_rate <= 0 or n_iterations <= 0 or tolerance < 0:
            raise ValueError("learning_rate and n_iterations must be positive; tolerance cannot be negative.")
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.tolerance = tolerance
        self.loss_history: list[float] = []
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.coef_: np.ndarray | None = None
        self.intercept_: float | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LinearRegressionGD":
        """Fit model parameters using NumPy operations only."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)
        if X.ndim != 2 or X.shape[0] != y.shape[0]:
            raise ValueError("X must be 2D and have the same number of rows as y.")
        if X.shape[0] == 0:
            raise ValueError("Cannot fit the model on an empty dataset.")
        if not np.all(np.isfinite(X)) or not np.all(np.isfinite(y)):
            raise ValueError("X and y must contain only finite values.")

        # Standardize each feature using training-set statistics only.
        self.mean_ = np.mean(X, axis=0)
        self.scale_ = np.std(X, axis=0)
        self.scale_[self.scale_ == 0.0] = 1.0
        X_scaled = (X - self.mean_) / self.scale_

        # Add an intercept column; it is not penalized or standardized.
        X_design = np.column_stack((np.ones(X_scaled.shape[0]), X_scaled))
        parameters = np.zeros(X_design.shape[1], dtype=float)
        self.loss_history = []

        for _ in range(self.n_iterations):
            errors = X_design @ parameters - y
            loss = float(np.mean(errors**2) / 2.0)
            self.loss_history.append(loss)

            gradient = (X_design.T @ errors) / X_design.shape[0]
            updated_parameters = parameters - self.learning_rate * gradient
            if np.linalg.norm(updated_parameters - parameters) <= self.tolerance:
                parameters = updated_parameters
                break
            parameters = updated_parameters

        self.intercept_ = float(parameters[0])
        self.coef_ = parameters[1:].copy()
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict targets after applying the training-set feature standardization."""
        if self.mean_ is None or self.scale_ is None or self.coef_ is None or self.intercept_ is None:
            raise RuntimeError("Call fit(X, y) before predict(X).")
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.mean_.shape[0]:
            raise ValueError(f"X must have shape (n_samples, {self.mean_.shape[0]}).")
        if not np.all(np.isfinite(X)):
            raise ValueError("X must contain only finite values.")

        X_scaled = (X - self.mean_) / self.scale_
        return self.intercept_ + X_scaled @ self.coef_
#272
#273
ModelFactory = Callable[[], object]


# ==============================================================================
# No.2: Run and Compare Linear, Polynomial, and Ridge Regression Models
# ==============================================================================
def make_model_factories() -> dict[str, ModelFactory]:
    """Create fresh estimators for each fit, with scaling learned from training data."""
    return {
        "Custom GD (linear)": lambda: LinearRegressionGD(
            learning_rate=0.03,
            n_iterations=5000,
        ),
        "OLS (linear)": lambda: make_pipeline(
            StandardScaler(),
            LinearRegression(),
        ),
        "Polynomial (degree 2)": lambda: make_pipeline(
            PolynomialFeatures(degree=2, include_bias=False),
            StandardScaler(),
            LinearRegression(),
        ),
        "Ridge (degree 2)": lambda: make_pipeline(
            PolynomialFeatures(degree=2, include_bias=False),
            StandardScaler(),
            Ridge(alpha=1.0),
        ),
    }


# ==============================================================================
# No.3: Evaluate Model Performance using RMSE, MAE, and R2
# ==============================================================================
def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Calculate commonly reported regression metrics."""
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def fit_and_evaluate(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    factories: dict[str, ModelFactory],
    scenario: str,
) -> tuple[pd.DataFrame, dict[str, object], dict[str, np.ndarray]]:
    """Fit all candidate models and return metrics, fitted estimators, and predictions."""
    rows: list[dict[str, object]] = []
    fitted_models: dict[str, object] = {}
    predictions: dict[str, np.ndarray] = {}

    for model_name, factory in factories.items():
        model = factory()
        model.fit(X_train, y_train)
        y_pred = np.asarray(model.predict(X_test), dtype=float).reshape(-1)
        metrics = calculate_metrics(y_test, y_pred)
        rows.append({"Training data": scenario, "Model": model_name, **metrics})
        fitted_models[model_name] = model
        predictions[model_name] = y_pred

    return pd.DataFrame(rows), fitted_models, predictions


# ==============================================================================
# No.4: Analyze the Effect of Removing Outliers on Model Performance
# ==============================================================================
def iqr_inlier_mask(values: np.ndarray, multiplier: float = 1.5) -> np.ndarray:
    """Return a boolean mask of values within Tukey's IQR fences."""
    values = np.asarray(values, dtype=float).reshape(-1)
    if values.size == 0:
        raise ValueError("Cannot detect outliers in an empty array.")
    if multiplier <= 0:
        raise ValueError("multiplier must be positive.")
    q1, q3 = np.percentile(values, [25, 75])
    iqr = q3 - q1
    lower_fence = q1 - multiplier * iqr
    upper_fence = q3 + multiplier * iqr
    return (values >= lower_fence) & (values <= upper_fence)


# %% Experiment
def run_experiment() -> None:
    """Run the full assignment workflow and display tables, answers, and plots."""
    sns.set_theme(style="whitegrid", context="notebook", palette="deep")
    data = generate_dataset()
    dataset_path = save_dataset_csv(data, PROJECT_ROOT / "dataset.csv")
    print(f"Generated dataset saved to: {dataset_path.name}")
    plot_dataset_overview(data)

    # Keep one known injected outlier in the held-out set and the other four in
    # training. Stratification uses only the known injection labels, not target values.
    is_injected_outlier = np.zeros(N_SAMPLES, dtype=int)
    is_injected_outlier[data.outlier_indices] = 1
    all_indices = np.arange(N_SAMPLES)
    train_indices, test_indices = train_test_split(
        all_indices,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=is_injected_outlier,
    )
    fit_indices, validation_indices = train_test_split(
        train_indices,
        test_size=0.20,
        random_state=RANDOM_STATE + 1,
        stratify=is_injected_outlier[train_indices],
    )
    X_train, X_test = data.X[train_indices], data.X[test_indices]
    y_train, y_test = data.y[train_indices], data.y[test_indices]
    test_is_inlier = is_injected_outlier[test_indices] == 0
    X_fit, X_validation = data.X[fit_indices], data.X[validation_indices]
    y_fit, y_validation = data.y[fit_indices], data.y[validation_indices]
    validation_is_inlier = is_injected_outlier[validation_indices] == 0

    # ==============================================================================
    # No.4: Analyze the Effect of Removing Outliers on Model Performance
    # ==============================================================================
    # IQR filtering is computed strictly on the training target; the test set
    # remains unchanged in both comparisons to avoid data leakage.
    train_inlier_mask = iqr_inlier_mask(y_train)
    X_train_clean = X_train[train_inlier_mask]
    y_train_clean = y_train[train_inlier_mask]
    factories = make_model_factories()

    # Reserve a validation subset for model choice; the final test set is used
    # only for the reported comparison, not for selecting the winner.
    fit_inlier_mask = iqr_inlier_mask(y_fit)
    _, _, validation_predictions = fit_and_evaluate(
        X_fit[fit_inlier_mask],
        y_fit[fit_inlier_mask],
        X_validation,
        y_validation,
        factories,
        "IQR-filtered validation training",
    )
    validation_inlier_metrics = {
        model_name: calculate_metrics(
            y_validation[validation_is_inlier],
            y_pred[validation_is_inlier],
        )
        for model_name, y_pred in validation_predictions.items()
    }

    metrics_before, models_before, predictions_before = fit_and_evaluate(
        X_train, y_train, X_test, y_test, factories, "All training rows"
    )
    metrics_after, _, _ = fit_and_evaluate(
        X_train_clean, y_train_clean, X_test, y_test, factories, "IQR-filtered training"
    )
    results = pd.concat((metrics_before, metrics_after), ignore_index=True)

    # Also report scores on known inlier test rows, separating fit quality from
    # the effect of the deliberately contaminated held-out observation.
    inlier_test_metrics: dict[str, dict[str, float]] = {}
    for model_name, y_pred in predictions_before.items():
        inlier_test_metrics[model_name] = calculate_metrics(
            y_test[test_is_inlier], y_pred[test_is_inlier]
        )

    # %% Clear numeric summary
    print("=" * 78)
    print("SYNTHETIC REGRESSION ASSIGNMENT")
    print("=" * 78)
    print(f"Dataset: {N_SAMPLES} rows, {N_FEATURES} features; seed={RANDOM_STATE}")
    print(f"Known injected target outliers: {data.outlier_indices.tolist()} (exactly {N_OUTLIERS})")
    print(
        "X1/X2 Pearson correlation: "
        f"{np.corrcoef(data.X[:, 0], data.X[:, 1])[0, 1]:.6f}"
    )
    print(
        f"Train/test rows: {len(train_indices)}/{len(test_indices)}; "
        f"training rows removed by IQR: {int(np.sum(~train_inlier_mask))}"
    )
    known_training_outliers = is_injected_outlier[train_indices] == 1
    removed_injected = int(np.sum(known_training_outliers & ~train_inlier_mask))
    removed_other = int(np.sum(~known_training_outliers & ~train_inlier_mask))
    print(
        f"IQR removals: {removed_injected} injected outlier(s), "
        f"{removed_other} other high/low target row(s)"
    )
    print(
        f"Known injected outliers in train/test: "
        f"{int(np.sum(is_injected_outlier[train_indices]))}/"
        f"{int(np.sum(is_injected_outlier[test_indices]))}"
    )
    print("\nHeld-out metrics (same test observations in both training scenarios):")
    print(
        results.to_string(
            index=False,
            formatters={
                "RMSE": "{:.3f}".format,
                "MAE": "{:.3f}".format,
                "R2": "{:.3f}".format,
            },
        )
    )
    print(
        "\nValidation metrics used for model selection "
        "(IQR-filtered fit subset; known validation inliers only):"
    )
    validation_inlier_rows = [
        {"Model": name, **score} for name, score in validation_inlier_metrics.items()
    ]
    print(
        pd.DataFrame(validation_inlier_rows).to_string(
            index=False,
            formatters={
                "RMSE": "{:.3f}".format,
                "MAE": "{:.3f}".format,
                "R2": "{:.3f}".format,
            },
        )
    )
    print("\nMetrics on known inlier observations from the held-out set")
    print("(models trained on all training rows; one injected outlier is excluded):")
    inlier_rows = [
        {"Model": name, **score} for name, score in inlier_test_metrics.items()
    ]
    print(
        pd.DataFrame(inlier_rows).to_string(
            index=False,
            formatters={
                "RMSE": "{:.3f}".format,
                "MAE": "{:.3f}".format,
                "R2": "{:.3f}".format,
            },
        )
    )

    # ==============================================================================
    # Assignment Q1-Q4 Analysis & Visualization (Actual vs. Predicted & Residual Plots)
    # ==============================================================================
    # %% Assignment answers based on computed results
    linear_model = models_before["OLS (linear)"]
    standardized_X = (X_train - np.mean(X_train, axis=0)) / np.std(X_train, axis=0)
    standardized_condition_number = float(np.linalg.cond(standardized_X))
    linear_coefficients = np.asarray(linear_model[-1].coef_).reshape(-1)

    # Select by clean held-out RMSE among models trained on the full training set.
    best_model_name = min(
        validation_inlier_metrics,
        key=lambda name: validation_inlier_metrics[name]["RMSE"],
    )
    best_validation_metrics = validation_inlier_metrics[best_model_name]
    best_full_metrics = next(
        row for row in metrics_before.to_dict("records") if row["Model"] == best_model_name
    )
    best_after_row = next(
        row for row in metrics_after.to_dict("records") if row["Model"] == best_model_name
    )
    print("\n" + "=" * 78)
    print("CONCEPTUAL ANALYSIS")
    print("=" * 78)
    print(
        "Q1: Why can R2 be high while coefficients are unstable?\n"
        f"    X1 and X2 correlate at {np.corrcoef(data.X[:, 0], data.X[:, 1])[0, 1]:.4f}; "
        f"the standardized training design has condition number "
        f"{standardized_condition_number:.1f}. When predictors carry nearly the same "
        "signal, many coefficient combinations produce similar predictions. Small "
        "data changes can therefore shift their individual OLS coefficients "
        f"(here: X1={linear_coefficients[0]:.2f}, X2={linear_coefficients[1]:.2f}) "
        "substantially without a comparable change in R2."
    )
    print(
        "\nQ2: Is Polynomial Regression always better than Linear Regression?\n"
        "    No. A polynomial model can reduce underfitting when the true pattern is "
        "nonlinear, as it is here for X3^2, but extra terms increase variance and "
        "can overfit small/noisy datasets. On this run, Ridge (degree 2) validation "
        f"RMSE was {validation_inlier_metrics['Ridge (degree 2)']['RMSE']:.3f}, "
        f"versus {validation_inlier_metrics['OLS (linear)']['RMSE']:.3f} for linear "
        "OLS; that supports the quadratic signal here, but does not make polynomial "
        "regression universally superior."
    )
    removal_direction = (
        "improved" if best_after_row["RMSE"] < best_full_metrics["RMSE"] else "worsened"
    )
    print(
        "\nQ3: When can removing outliers degrade model performance?\n"
        "    Removal can discard valid rare cases, truncate the target range, or "
        "remove observations that represent the real deployment population. It can "
        "also hurt when the test set still contains such cases. In this run, IQR "
        f"filtering {removal_direction} the {best_model_name} full-test RMSE "
        f"({best_full_metrics['RMSE']:.3f} -> {best_after_row['RMSE']:.3f}); "
        "the test set was intentionally left untouched."
    )
    print(
        "\nQ4: Which model do you choose for this dataset, and why?\n"
        f"    Choose {best_model_name}: it had the lowest known-inlier validation "
        f"RMSE ({best_validation_metrics['RMSE']:.3f}), with "
        f"MAE={best_validation_metrics['MAE']:.3f} and "
        f"R2={best_validation_metrics['R2']:.3f}. After IQR-filtered retraining, its "
        f"untouched complete-test RMSE={best_after_row['RMSE']:.3f}, "
        f"MAE={best_after_row['MAE']:.3f}, and R2={best_after_row['R2']:.3f} "
        "(including the injected test outlier). Model selection used validation "
        "data; the test set remains the final comparison."
    )

    # ==============================================================================
    # Assignment Q1-Q4 Analysis & Visualization (Actual vs. Predicted & Residual Plots)
    # ==============================================================================
    # %% Publication-style diagnostics for the models trained on all training rows
    model_names = list(predictions_before)
    fig, axes = plt.subplots(
        nrows=2,
        ncols=len(model_names),
        figsize=(5.0 * len(model_names), 9.0),
        constrained_layout=True,
    )
    fig.suptitle(
        "Regression model diagnostics — held-out test set",
        fontsize=18,
        fontweight="bold",
    )

    for column, model_name in enumerate(model_names):
        y_pred = predictions_before[model_name]
        residuals = y_test - y_pred

        # Mark the one injected test outlier so its influence is visible.
        sns.scatterplot(
            x=y_test,
            y=y_pred,
            hue=~test_is_inlier,
            palette={False: "#2878B5", True: "#D9534F"},
            legend=False,
            s=55,
            alpha=0.8,
            ax=axes[0, column],
        )
        low = min(float(np.min(y_test)), float(np.min(y_pred)))
        high = max(float(np.max(y_test)), float(np.max(y_pred)))
        axes[0, column].plot([low, high], [low, high], "--", color="#333333", linewidth=1.2)
        axes[0, column].set_title(model_name, fontsize=12, fontweight="bold")
        axes[0, column].set_xlabel("Actual target")
        axes[0, column].set_ylabel("Predicted target")
        axes[0, column].text(
            0.04,
            0.96,
            f"RMSE {np.sqrt(mean_squared_error(y_test, y_pred)):.2f}\n"
            f"MAE {mean_absolute_error(y_test, y_pred):.2f}\n"
            f"R2 {r2_score(y_test, y_pred):.2f}",
            transform=axes[0, column].transAxes,
            va="top",
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.9},
            fontsize=9,
        )

        sns.scatterplot(
            x=y_pred,
            y=residuals,
            hue=~test_is_inlier,
            palette={False: "#2878B5", True: "#D9534F"},
            legend=False,
            s=55,
            alpha=0.8,
            ax=axes[1, column],
        )
        axes[1, column].axhline(0, color="#333333", linestyle="--", linewidth=1.2)
        axes[1, column].set_xlabel("Fitted target")
        axes[1, column].set_ylabel("Residual (actual - predicted)")
        axes[1, column].set_title("Residuals vs. fitted", fontsize=11)

    sns.despine(fig=fig)
    plt.show()

    # The custom GD loss history is useful for diagnosing convergence.
    gd_model = models_before["Custom GD (linear)"]
    if isinstance(gd_model, LinearRegressionGD):
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(gd_model.loss_history, color="#2878B5", linewidth=1.5)
        ax.set_title("Custom gradient-descent training loss")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Mean squared error / 2")
        ax.set_yscale("log")
        sns.despine(ax=ax)
        fig.tight_layout()
        plt.show()


def main() -> None:
    """Run the assignment and capture all terminal text in output.txt."""
    output_path = PROJECT_ROOT / "output.txt"
    with output_path.open("w", encoding="utf-8", newline="\n") as output_file:
        terminal_and_log = Tee(sys.stdout, output_file)
        with redirect_stdout(terminal_and_log), redirect_stderr(terminal_and_log):
            run_experiment()
            print(f"Complete execution output saved to: {output_path.name}")


if __name__ == "__main__":
    main()
