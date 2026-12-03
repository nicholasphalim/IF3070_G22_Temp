import argparse
import json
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
GK_MEAN_THRESHOLD = 35.0


class BolaPreprocessing:
    def __init__(self):
        self.log_cols = ["nilai_pasar", "gaji", "klausul_pelepasan"]
        self.sq_cols = ["usia", "nilai_pasar", "gaji", "klausul_pelepasan"]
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
        self.pos_categories_ = []
        self.scaler_ = StandardScaler()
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

        # Pemain dengan rata-rata atribut kiper di atas ambang dikelompokkan sebagai Kiper jika posisinya kosong
        gk_mean = num_df[self.gk_cols].mean(axis=1).to_numpy(dtype=np.float64)
        is_missing_gk = feature_df["posisi_utama"].isna() & (gk_mean > GK_MEAN_THRESHOLD)
        feature_df["posisi_utama"] = feature_df["posisi_utama"].astype("object").mask(is_missing_gk, "Kiper")

        num_work = num_df.copy()
        for col in self.log_cols:
            num_work[col] = np.log1p(np.maximum(num_work[col].to_numpy(dtype=np.float64), 0.0))

        extra_num = [
            gk_mean.reshape(-1, 1),
            (num_work["potensi"] - num_work["usia"]).to_numpy(dtype=np.float64).reshape(-1, 1),
            (num_work["potensi"] * num_work["reaksi"]).to_numpy(dtype=np.float64).reshape(-1, 1),
        ]
        extra_names = ["gk_mean", "potensi_minus_usia", "potensi_x_reaksi"]
        for col in self.sq_cols:
            extra_num.append((num_work[col] ** 2).to_numpy(dtype=np.float64).reshape(-1, 1))
            extra_names.append(f"{col}_sq")

        X_num_base = num_work.to_numpy(dtype=np.float64)

        cat_parts = []
        cat_names = []
        pos_oh = None
        for col in self.cat_cols_:
            series = feature_df[col].astype("object")
            if fit:
                mode_series = series.dropna().mode()
                self.cat_modes_[col] = str(mode_series.iloc[0]) if len(mode_series) > 0 else "Unknown"
                filled = series.fillna(self.cat_modes_[col]).astype(str)
                categories = sorted(filled.unique().tolist())
                if col == "posisi_utama":
                    self.pos_categories_ = categories
                    self.cat_categories_[col] = categories
                else:
                    self.cat_categories_[col] = categories[1:] if len(categories) > 1 else []

            filled = series.fillna(self.cat_modes_[col]).astype(str).to_numpy()
            cats = self.cat_categories_[col]
            if cats:
                encoded = np.column_stack([(filled == cat).astype(np.float64) for cat in cats])
                cat_parts.append(encoded)
                cat_names.extend([f"{col}_{cat}" for cat in cats])
                if col == "posisi_utama":
                    pos_oh = encoded

        inter_parts = []
        inter_names = []
        for j, pos_label in enumerate(self.pos_categories_):
            inter_parts.append(X_num_base * pos_oh[:, j : j + 1])
            inter_names.extend([f"{col}_x_pos_{pos_label}" for col in self.num_cols_])

        # Satu StandardScaler hanya untuk fitur numerik kontinu (kolom biner one-hot dan *_isnan tidak di-scale)
        X_cont_raw = np.hstack([X_num_base] + extra_num + inter_parts)
        if fit:
            self.scaler_.fit(X_cont_raw)
        X_cont = self.scaler_.transform(X_cont_raw)

        if fit:
            self.feature_names_ = (
                list(self.num_cols_)
                + extra_names
                + inter_names
                + cat_names
                + [f"{col}_isnan" for col in self.nan_cols_]
            )

        return np.hstack([X_cont] + cat_parts + missing_parts)

    def fit(self, df):
        self._prepare_features(df, fit=True)
        return self

    def transform(self, df):
        return self._prepare_features(df, fit=False)

    def fit_transform(self, df):
        return self._prepare_features(df, fit=True)

    def save(self, path):
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        payload = {
            "num_cols": self.num_cols_,
            "cat_cols": self.cat_cols_,
            "nan_cols": self.nan_cols_,
            "num_medians": self.num_medians_,
            "cat_modes": self.cat_modes_,
            "cat_categories": self.cat_categories_,
            "pos_categories": self.pos_categories_,
            "scaler_mean": self.scaler_.mean_.tolist(),
            "scaler_scale": self.scaler_.scale_.tolist(),
            "feature_names": self.feature_names_,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        obj = cls()
        obj.num_cols_ = payload["num_cols"]
        obj.cat_cols_ = payload["cat_cols"]
        obj.nan_cols_ = payload["nan_cols"]
        obj.num_medians_ = payload["num_medians"]
        obj.cat_modes_ = payload["cat_modes"]
        obj.cat_categories_ = payload["cat_categories"]
        obj.pos_categories_ = payload["pos_categories"]
        obj.scaler_.mean_ = np.asarray(payload["scaler_mean"], dtype=np.float64)
        obj.scaler_.scale_ = np.asarray(payload["scaler_scale"], dtype=np.float64)
        obj.feature_names_ = payload["feature_names"]
        return obj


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

    model_path = os.path.join(output_dir, "linear_regression.json")
    prep_path = os.path.join(output_dir, "bola_preprocessing.json")
    final_model.save(model_path)
    full_preprocessing.save(prep_path)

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
