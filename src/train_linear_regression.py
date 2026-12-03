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


class BolaPreprocessing:
    def __init__(self, log_cols=None):
        self.log_cols = log_cols or ["nilai_pasar", "gaji", "klausul_pelepasan"]
        self.gk_cols = [
            "kiper_menyelam",
            "kiper_menangkap",
            "kiper_menendang",
            "kiper_posisi",
            "kiper_refleks",
        ]
        self.num_cols_ = []
        self.cat_cols_ = []
        self.nan_cols_ = []
        self.num_medians_ = {}
        self.cat_modes_ = {}
        self.cat_categories_ = {}
        self.scaler_ = StandardScaler()
        self.final_scaler_ = StandardScaler()
        self.feature_names_ = []

    def _prepare_features(self, df, fit=False):
        feature_df = df.drop(columns=[c for c in ["id", "target"] if c in df.columns]).copy()
        if fit:
            self.cat_cols_ = [
                col for col in feature_df.columns
                if not pd.api.types.is_numeric_dtype(feature_df[col])
            ]
            self.num_cols_ = [col for col in feature_df.columns if col not in self.cat_cols_]
            self.nan_cols_ = [col for col in feature_df.columns if feature_df[col].isna().any()]
            self.num_medians_ = {}
            self.cat_modes_ = {}
            self.cat_categories_ = {}

        missing_parts = [
            feature_df[col].isna().to_numpy(dtype=np.float64).reshape(-1, 1)
            for col in self.nan_cols_
        ]

        num_df = feature_df[self.num_cols_].apply(pd.to_numeric, errors="coerce")
        for col in self.num_cols_:
            if fit:
                median_val = float(num_df[col].median())
                self.num_medians_[col] = 0.0 if np.isnan(median_val) else median_val
            num_df[col] = num_df[col].fillna(self.num_medians_[col])

        present_gk_cols = [c for c in self.gk_cols if c in num_df.columns]
        gk_mean = (
            num_df[present_gk_cols].mean(axis=1).to_numpy(dtype=np.float64)
            if present_gk_cols
            else np.zeros(len(num_df), dtype=np.float64)
        )
        is_gk = (gk_mean > 35.0).astype(np.float64)

        if "posisi_utama" in feature_df.columns and present_gk_cols:
            pos_series = feature_df["posisi_utama"].astype("object").copy()
            pos_series = pos_series.where(~(pos_series.isna() & (is_gk == 1.0)), "Kiper")
            feature_df["posisi_utama"] = pos_series

        num_work = num_df.copy()
        for col in self.log_cols:
            if col in num_work.columns:
                num_work[col] = np.log1p(np.maximum(num_work[col].to_numpy(dtype=np.float64), 0.0))

        extra_num = []
        extra_names = []
        if present_gk_cols:
            extra_num.append(gk_mean.reshape(-1, 1))
            extra_names.append("gk_mean")
        if "potensi" in num_work.columns and "usia" in num_work.columns:
            extra_num.append((num_work["potensi"] - num_work["usia"]).to_numpy(dtype=np.float64).reshape(-1, 1))
            extra_names.append("potensi_minus_usia")
        if "potensi" in num_work.columns and "reaksi" in num_work.columns:
            extra_num.append((num_work["potensi"] * num_work["reaksi"]).to_numpy(dtype=np.float64).reshape(-1, 1))
            extra_names.append("potensi_x_reaksi")
        for sq_col in ["usia", "nilai_pasar", "gaji", "klausul_pelepasan"]:
            if sq_col in num_work.columns:
                extra_num.append((num_work[sq_col] ** 2).to_numpy(dtype=np.float64).reshape(-1, 1))
                extra_names.append(f"{sq_col}_sq")

        X_num_raw = num_work.to_numpy(dtype=np.float64)
        if extra_num:
            X_num_raw = np.hstack([X_num_raw] + extra_num)

        if fit:
            self.scaler_.fit(X_num_raw)
        X_num = self.scaler_.transform(X_num_raw)

        cat_parts = []
        cat_names = []
        pos_oh = None
        pos_labels = []
        for col in self.cat_cols_:
            series = feature_df[col].astype("object")
            if fit:
                mode_series = series.dropna().mode()
                mode_val = str(mode_series.iloc[0]) if len(mode_series) > 0 else "Unknown"
                self.cat_modes_[col] = mode_val
                filled = series.fillna(mode_val).astype(str)
                categories = sorted(filled.unique().tolist())
                self.cat_categories_[col] = categories[1:] if len(categories) > 1 else []
            filled = series.fillna(self.cat_modes_[col]).astype(str).to_numpy()
            cats = self.cat_categories_[col]
            if cats:
                encoded = np.column_stack([(filled == cat).astype(np.float64) for cat in cats])
                cat_parts.append(encoded)
                for cat in cats:
                    cat_names.append(f"{col}_{cat}")
                if col == "posisi_utama":
                    pos_oh = encoded
                    pos_labels = ["base"] + list(cats)

        parts = [X_num] + cat_parts + missing_parts
        inter_names = []
        if pos_oh is not None:
            pos_all = np.hstack([(1.0 - pos_oh.sum(axis=1, keepdims=True)), pos_oh])
            base_num_std = X_num[:, : len(self.num_cols_)]
            for j, pos_label in enumerate(pos_labels):
                parts.append(base_num_std * pos_all[:, j : j + 1])
                for col in self.num_cols_:
                    inter_names.append(f"{col}_x_pos_{pos_label}")

        if fit:
            self.feature_names_ = (
                list(self.num_cols_)
                + extra_names
                + cat_names
                + [f"{col}_isnan" for col in self.nan_cols_]
                + inter_names
            )

        X_all = np.hstack(parts)
        if fit:
            self.final_scaler_.fit(X_all)
        return self.final_scaler_.transform(X_all)

    def fit(self, df):
        self._prepare_features(df, fit=True)
        return self

    def transform(self, df):
        return self._prepare_features(df, fit=False)

    def fit_transform(self, df):
        return self._prepare_features(df, fit=True)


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


def run_pipeline(data_dir, output_dir, l2_alpha=10.0, l1_alpha=0.1):
    np.random.seed(SEED)
    os.makedirs(output_dir, exist_ok=True)

    train_path = os.path.join(data_dir, "train.csv")
    test_path = os.path.join(data_dir, "test.csv")

    train_df = pd.read_csv(train_path, dtype={"id": str})
    test_df = pd.read_csv(test_path, dtype={"id": str})

    train_df = train_df.drop_duplicates().dropna(subset=["target"]).reset_index(drop=True)

    train_split, val_split = train_test_split(train_df, test_size=0.2, random_state=SEED)

    preprocessing = BolaPreprocessing()
    X_train = preprocessing.fit_transform(train_split)
    y_train = train_split["target"].to_numpy(dtype=np.float64)
    X_val = preprocessing.transform(val_split)
    y_val = val_split["target"].to_numpy(dtype=np.float64)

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

    full_preprocessing = BolaPreprocessing()
    X_full = full_preprocessing.fit_transform(train_df)
    y_full = train_df["target"].to_numpy(dtype=np.float64)
    X_test = full_preprocessing.transform(test_df)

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
    parser.add_argument("--l2-alpha", type=float, default=10.0)
    parser.add_argument("--l1-alpha", type=float, default=0.1)
    args = parser.parse_args()
    run_pipeline(args.data_dir, args.output_dir, l2_alpha=args.l2_alpha, l1_alpha=args.l1_alpha)
