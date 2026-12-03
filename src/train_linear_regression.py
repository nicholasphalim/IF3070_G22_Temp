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
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from preprocessing import Preprocessing

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DATA_DIR = os.path.join(ROOT, "data bola")
DEFAULT_OUTPUT_DIR = os.path.join(ROOT, "output")
SEED = 42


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

    axes[0].scatter(y_true, y_pred_scratch, alpha=0.4, s=14, label="From Scratch")
    axes[0].scatter(y_true, y_pred_sklearn, alpha=0.3, s=14, label="Scikit-Learn")
    axes[0].plot([min_val, max_val], [min_val, max_val], "r--", linewidth=1.5)
    axes[0].set_xlabel("Nilai Aktual")
    axes[0].set_ylabel("Nilai Prediksi")
    axes[0].set_title(f"Prediksi vs Aktual ({model_label})")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    residuals_scratch = y_true - y_pred_scratch
    residuals_sklearn = y_true - y_pred_sklearn
    axes[1].scatter(y_pred_scratch, residuals_scratch, alpha=0.4, s=14, label="From Scratch")
    axes[1].scatter(y_pred_sklearn, residuals_sklearn, alpha=0.3, s=14, label="Scikit-Learn")
    axes[1].axhline(0.0, color="r", linestyle="--", linewidth=1.5)
    axes[1].set_xlabel("Nilai Prediksi")
    axes[1].set_ylabel("Residual (Aktual - Prediksi)")
    axes[1].set_title(f"Plot Residual ({model_label})")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    plot_path = os.path.join(output_dir, "linear_regression_diagnostics.png")
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    return plot_path


def run_pipeline(data_dir, output_dir, l2_alpha=10.0, l1_alpha=0.1):
    np.random.seed(SEED)
    os.makedirs(output_dir, exist_ok=True)

    train_path = os.path.join(data_dir, "train.csv")
    test_path = os.path.join(data_dir, "test.csv")

    train_df = pd.read_csv(train_path, dtype={"id": str})
    test_df = pd.read_csv(test_path, dtype={"id": str})

    train_df = Preprocessing.hapus_duplikat(train_df).dropna(subset=["target"]).reset_index(drop=True)

    train_split, val_split = train_test_split(train_df, test_size=0.2, random_state=SEED)

    prep = Preprocessing("bola").fit(train_split)
    train_clean = prep.transform(train_split)
    val_clean = prep.transform(val_split)

    fitur_cols = [c for c in train_clean.columns if c not in ("id", "target")]
    X_train = train_clean[fitur_cols].to_numpy(dtype=np.float64)
    y_train = train_clean["target"].to_numpy(dtype=np.float64)
    X_val = val_clean[fitur_cols].to_numpy(dtype=np.float64)
    y_val = val_clean["target"].to_numpy(dtype=np.float64)

    scratch_models = {
        "Scratch OLS (Batch GD)": LinearRegression(
            learning_rate=0.02,
            n_iters=2000,
            method="batch",
            regularization=None,
            tol=1e-7,
            random_state=SEED,
        ),
        "Scratch OLS (Mini-Batch GD)": LinearRegression(
            learning_rate=0.005,
            n_iters=150,
            method="mini_batch",
            batch_size=256,
            regularization=None,
            tol=1e-7,
            random_state=SEED,
        ),
        "Scratch OLS (Adam)": LinearRegression(
            learning_rate=0.02,
            n_iters=1500,
            method="adam",
            regularization=None,
            tol=1e-8,
            random_state=SEED,
        ),
        "Scratch OLS (Normal Equation)": LinearRegression(
            method="normal_equation",
            regularization=None,
            random_state=SEED,
        ),
        f"Scratch Ridge L2 (alpha={l2_alpha})": LinearRegression(
            learning_rate=0.02,
            n_iters=2000,
            method="batch",
            regularization="l2",
            alpha=l2_alpha,
            tol=1e-7,
            random_state=SEED,
        ),
        f"Scratch Ridge L2 Adam (alpha={l2_alpha})": LinearRegression(
            learning_rate=0.02,
            n_iters=1500,
            method="adam",
            regularization="l2",
            alpha=l2_alpha,
            tol=1e-8,
            random_state=SEED,
        ),
        f"Scratch Lasso L1 (alpha={l1_alpha})": LinearRegression(
            learning_rate=0.02,
            n_iters=2000,
            method="batch",
            regularization="l1",
            alpha=l1_alpha,
            tol=1e-7,
            random_state=SEED,
        ),
    }

    sklearn_models = {
        "Sklearn LinearRegression": SklearnLinearRegression(),
        f"Sklearn Ridge (alpha={l2_alpha})": Ridge(alpha=l2_alpha, random_state=SEED),
        f"Sklearn Lasso (alpha={l1_alpha})": Lasso(alpha=l1_alpha, max_iter=1000, tol=1e-3, random_state=SEED),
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
    print("\nHasil evaluasi pada data validasi:")
    print(results_df.to_string(index=False))
    results_df.to_csv(os.path.join(output_dir, "linear_regression_comparison.csv"), index=False)

    best_scratch_name = min(
        fitted_scratch.keys(),
        key=lambda k: root_mean_squared_error(y_val, val_preds_scratch[k]),
    )
    best_model = fitted_scratch[best_scratch_name]

    save_diagnostic_plots(
        y_val,
        val_preds_scratch[best_scratch_name],
        val_preds_sklearn["Sklearn LinearRegression"],
        best_scratch_name,
        output_dir,
    )

    full_prep = Preprocessing("bola").fit(train_df)
    full_train_clean = full_prep.transform(train_df)
    test_clean = full_prep.transform(test_df)

    full_fitur_cols = [c for c in full_train_clean.columns if c not in ("id", "target")]
    X_full = full_train_clean[full_fitur_cols].to_numpy(dtype=np.float64)
    y_full = full_train_clean["target"].to_numpy(dtype=np.float64)
    X_test = test_clean[full_fitur_cols].to_numpy(dtype=np.float64)

    final_model = LinearRegression(
        learning_rate=best_model.learning_rate,
        n_iters=best_model.n_iters,
        method=best_model.method,
        batch_size=best_model.batch_size,
        regularization=best_model.regularization,
        alpha=best_model.alpha,
        tol=best_model.tol,
        random_state=SEED,
        beta1=best_model.beta1,
        beta2=best_model.beta2,
        epsilon=best_model.epsilon,
    )
    final_model.fit(X_full, y_full)

    model_path = os.path.join(output_dir, "linear_regression.json")
    prep_path = os.path.join(output_dir, "preprocessing_bola.json")
    final_model.save(model_path)
    full_prep.save(prep_path)

    test_preds = final_model.predict(X_test)
    submission = pd.DataFrame({"id": test_df["id"], "target": test_preds})
    submission_path = os.path.join(output_dir, "submission_linear_regression.csv")
    submission.to_csv(submission_path, index=False)
    print(f"\nModel from scratch terbaik : {best_scratch_name}")
    print(f"Model disimpan ke          : {model_path}")
    print(f"Preprocessing disimpan ke  : {prep_path}")
    print(f"Submission disimpan ke     : {submission_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--l2-alpha", type=float, default=10.0)
    parser.add_argument("--l1-alpha", type=float, default=0.1)
    args = parser.parse_args()
    run_pipeline(args.data_dir, args.output_dir, l2_alpha=args.l2_alpha, l1_alpha=args.l1_alpha)
