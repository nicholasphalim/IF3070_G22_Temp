import argparse
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import Lasso, LinearRegression as SklearnLinearRegression, Ridge
from sklearn.model_selection import train_test_split

from linear_regression import (
    LinearRegression,
    StandardScaler,
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DATA_DIR = os.path.join(ROOT, "data bola")
DEFAULT_OUTPUT_DIR = os.path.join(ROOT, "output")
SEED = 42


class FootballPreprocessor:
    def __init__(self, log_cols=None):
        self.log_cols = log_cols or ["nilai_pasar", "gaji", "klausul_pelepasan"]
        self.num_cols_ = []
        self.cat_cols_ = []
        self.num_medians_ = {}
        self.cat_modes_ = {}
        self.cat_categories_ = {}
        self.scaler_ = StandardScaler()
        self.feature_names_ = []

    def fit(self, df):
        feature_df = df.drop(columns=[c for c in ["id", "target"] if c in df.columns])
        self.cat_cols_ = [
            col for col in feature_df.columns
            if feature_df[col].dtype == "object" or str(feature_df[col].dtype) == "category"
        ]
        self.num_cols_ = [col for col in feature_df.columns if col not in self.cat_cols_]

        num_data = feature_df[self.num_cols_].apply(pd.to_numeric, errors="coerce")
        for col in self.num_cols_:
            median_val = float(num_data[col].median())
            self.num_medians_[col] = 0.0 if np.isnan(median_val) else median_val
            num_data[col] = num_data[col].fillna(self.num_medians_[col])
            if col in self.log_cols:
                num_data[col] = np.log1p(np.maximum(num_data[col].to_numpy(dtype=np.float64), 0.0))

        self.scaler_.fit(num_data.to_numpy(dtype=np.float64))

        self.feature_names_ = list(self.num_cols_)
        for col in self.cat_cols_:
            series = feature_df[col].astype("object")
            mode_series = series.dropna().mode()
            mode_val = str(mode_series.iloc[0]) if len(mode_series) > 0 else "Unknown"
            self.cat_modes_[col] = mode_val
            filled = series.fillna(mode_val).astype(str)
            categories = sorted(filled.unique().tolist())
            self.cat_categories_[col] = categories[1:] if len(categories) > 1 else []
            for cat in self.cat_categories_[col]:
                self.feature_names_.append(f"{col}_{cat}")
        return self

    def transform(self, df):
        num_data = df[self.num_cols_].apply(pd.to_numeric, errors="coerce").copy()
        for col in self.num_cols_:
            num_data[col] = num_data[col].fillna(self.num_medians_[col])
            if col in self.log_cols:
                num_data[col] = np.log1p(np.maximum(num_data[col].to_numpy(dtype=np.float64), 0.0))

        X_num = self.scaler_.transform(num_data.to_numpy(dtype=np.float64))
        parts = [X_num]

        for col in self.cat_cols_:
            filled = df[col].astype("object").fillna(self.cat_modes_[col]).astype(str).to_numpy()
            cats = self.cat_categories_[col]
            if cats:
                encoded = np.column_stack([(filled == cat).astype(np.float64) for cat in cats])
                parts.append(encoded)

        return np.hstack(parts)

    def fit_transform(self, df):
        return self.fit(df).transform(df)


def evaluate_predictions(y_true, y_pred):
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": root_mean_squared_error(y_true, y_pred),
        "R2": r2_score(y_true, y_pred),
    }


def save_diagnostic_plots(y_true, y_pred_scratch, y_pred_sklearn, model_label, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    min_val = min(float(np.min(y_true)), float(np.min(y_pred_scratch)), float(np.min(y_pred_sklearn)))
    max_val = max(float(np.max(y_true)), float(np.max(y_pred_scratch)), float(np.max(y_pred_sklearn)))

    axes[0].scatter(y_true, y_pred_scratch, alpha=0.4, s=14, label="Scratch")
    axes[0].scatter(y_true, y_pred_sklearn, alpha=0.3, s=14, label="Scikit-Learn")
    axes[0].plot([min_val, max_val], [min_val, max_val], "r--", linewidth=1.5)
    axes[0].set_xlabel("Actual Target")
    axes[0].set_ylabel("Predicted Target")
    axes[0].set_title(f"Predicted vs Actual ({model_label})")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    residuals_scratch = y_true - y_pred_scratch
    residuals_sklearn = y_true - y_pred_sklearn
    axes[1].scatter(y_pred_scratch, residuals_scratch, alpha=0.4, s=14, label="Scratch")
    axes[1].scatter(y_pred_sklearn, residuals_sklearn, alpha=0.3, s=14, label="Scikit-Learn")
    axes[1].axhline(0.0, color="r", linestyle="--", linewidth=1.5)
    axes[1].set_xlabel("Predicted Target")
    axes[1].set_ylabel("Residual (Actual - Predicted)")
    axes[1].set_title(f"Residual Plot ({model_label})")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    plot_path = os.path.join(output_dir, "linear_regression_diagnostics.png")
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    return plot_path


def run_pipeline(data_dir, output_dir, l2_alpha=1.0, l1_alpha=0.05):
    np.random.seed(SEED)
    os.makedirs(output_dir, exist_ok=True)

    train_path = os.path.join(data_dir, "train.csv")
    test_path = os.path.join(data_dir, "test.csv")

    train_df = pd.read_csv(train_path, dtype={"id": str})
    test_df = pd.read_csv(test_path, dtype={"id": str})

    train_df = train_df.drop_duplicates().dropna(subset=["target"]).reset_index(drop=True)

    train_split, val_split = train_test_split(train_df, test_size=0.2, random_state=SEED)

    preprocessor = FootballPreprocessor()
    X_train = preprocessor.fit_transform(train_split)
    y_train = train_split["target"].to_numpy(dtype=np.float64)
    X_val = preprocessor.transform(val_split)
    y_val = val_split["target"].to_numpy(dtype=np.float64)

    scratch_models = {
        "Scratch OLS (Batch GD)": LinearRegression(
            learning_rate=0.05,
            n_iters=3000,
            method="batch",
            regularization=None,
            random_state=SEED,
        ),
        "Scratch OLS (Mini-Batch GD)": LinearRegression(
            learning_rate=0.01,
            n_iters=300,
            method="mini_batch",
            batch_size=64,
            regularization=None,
            random_state=SEED,
        ),
        "Scratch OLS (Normal Equation)": LinearRegression(
            method="normal_equation",
            regularization=None,
            random_state=SEED,
        ),
        f"Scratch Ridge L2 (alpha={l2_alpha})": LinearRegression(
            learning_rate=0.05,
            n_iters=3000,
            method="batch",
            regularization="l2",
            alpha=l2_alpha,
            random_state=SEED,
        ),
        f"Scratch Lasso L1 (alpha={l1_alpha})": LinearRegression(
            learning_rate=0.05,
            n_iters=3000,
            method="batch",
            regularization="l1",
            alpha=l1_alpha,
            random_state=SEED,
        ),
    }

    sklearn_models = {
        "Sklearn LinearRegression": SklearnLinearRegression(),
        f"Sklearn Ridge (alpha={l2_alpha})": Ridge(alpha=l2_alpha, random_state=SEED),
        f"Sklearn Lasso (alpha={l1_alpha})": Lasso(alpha=l1_alpha, max_iter=5000, random_state=SEED),
    }

    results = []
    fitted_scratch = {}
    val_preds_scratch = {}
    val_preds_sklearn = {}

    for name, model in scratch_models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_val)
        metrics = evaluate_predictions(y_val, preds)
        results.append({"Model": name, **metrics})
        fitted_scratch[name] = model
        val_preds_scratch[name] = preds

    for name, model in sklearn_models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_val)
        metrics = evaluate_predictions(y_val, preds)
        results.append({"Model": name, **metrics})
        val_preds_sklearn[name] = preds

    results_df = pd.DataFrame(results)
    print(results_df.to_string(index=False))
    results_df.to_csv(os.path.join(output_dir, "linear_regression_comparison.csv"), index=False)

    best_scratch_name = min(
        fitted_scratch.keys(),
        key=lambda k: root_mean_squared_error(y_val, val_preds_scratch[k]),
    )
    best_model = fitted_scratch[best_scratch_name]

    model_path = os.path.join(output_dir, "linear_regression.json")
    best_model.save(model_path)
    loaded_model = LinearRegression.load(model_path)
    loaded_preds = loaded_model.predict(X_val)
    if not np.allclose(val_preds_scratch[best_scratch_name], loaded_preds):
        raise RuntimeError("Saved and loaded model predictions do not match")

    save_diagnostic_plots(
        y_val,
        val_preds_scratch[best_scratch_name],
        val_preds_sklearn["Sklearn LinearRegression"],
        best_scratch_name,
        output_dir,
    )

    full_preprocessor = FootballPreprocessor()
    X_full = full_preprocessor.fit_transform(train_df)
    y_full = train_df["target"].to_numpy(dtype=np.float64)
    X_test = full_preprocessor.transform(test_df)

    final_model = LinearRegression(
        learning_rate=best_model.learning_rate,
        n_iters=best_model.n_iters,
        method=best_model.method,
        batch_size=best_model.batch_size,
        regularization=best_model.regularization,
        alpha=best_model.alpha,
        tol=best_model.tol,
        random_state=SEED,
    )
    final_model.fit(X_full, y_full)
    final_model.save(model_path)

    test_preds = final_model.predict(X_test)
    submission = pd.DataFrame({"id": test_df["id"], "target": test_preds})
    submission_path = os.path.join(output_dir, "submission_linear_regression.csv")
    submission.to_csv(submission_path, index=False)
    print(f"Best scratch model: {best_scratch_name}")
    print(f"Saved model to: {model_path}")
    print(f"Saved submission to: {submission_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--l2-alpha", type=float, default=1.0)
    parser.add_argument("--l1-alpha", type=float, default=0.05)
    args = parser.parse_args()
    run_pipeline(args.data_dir, args.output_dir, l2_alpha=args.l2_alpha, l1_alpha=args.l1_alpha)
