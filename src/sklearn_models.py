"""Implementasi algoritma poin 1-3 spesifikasi menggunakan scikit-learn (poin 4).

Mendukung dua jenis tugas:

Klasifikasi (mis. "data phising", target biner 0/1):
- DTL  : ID3  -> DecisionTreeClassifier(criterion="entropy")
         C4.5 -> DecisionTreeClassifier(criterion="entropy", ccp_alpha=...)
         CART -> DecisionTreeClassifier(criterion="gini")
- Logistic Regression (L1, L2, Elastic Net) dan KNN
- Naive Bayes (GaussianNB)

Regresi (mis. "data bola", target numerik kontinu/rating):
- DTL  : CART       -> DecisionTreeRegressor(criterion="squared_error")
         CART + CCP -> DecisionTreeRegressor dengan cost-complexity pruning (padanan C4.5)
         (ID3 dan Naive Bayes hanya terdefinisi untuk klasifikasi sehingga tidak dipakai)
- LinearRegression (OLS), Ridge (L2), dan Lasso (L1) sesuai poin 5d, serta KNN Regressor

Setiap model dibungkus dalam Pipeline (preprocessing + model) sehingga semua statistik
preprocessing (median, modus, mean/std, kategori) hanya dipelajari dari data train lalu
diterapkan ke data validasi/test. Train dan test tidak digabung.

Modul ini bisa di-import langsung di notebook:
    from sklearn_models import detect_task, make_specs, tune, evaluate, save_model, load_model

Referensi:
- scikit-learn User Guide, "Decision Trees" dan "Minimal Cost-Complexity Pruning",
  https://scikit-learn.org/stable/modules/tree.html
- scikit-learn, "Post pruning decision trees with cost complexity pruning",
  https://scikit-learn.org/stable/auto_examples/tree/plot_cost_complexity_pruning.html
"""
import inspect
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, mean_absolute_error,
                             mean_squared_error, precision_score, r2_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (FunctionTransformer, OneHotEncoder, OrdinalEncoder,
                                   StandardScaler)
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

CLASSIFICATION, REGRESSION = "classification", "regression"

# Metrik utama untuk tuning dan pemilihan model per tugas
DEFAULT_SCORING = {CLASSIFICATION: "f1", REGRESSION: "neg_root_mean_squared_error"}
METRICS = {CLASSIFICATION: ["accuracy", "precision", "recall", "f1", "roc_auc"],
           REGRESSION: ["rmse", "mae", "r2"]}


# ------------------------------------------------------------------ tugas
def detect_task(y):
    """Klasifikasi bila target hanya berisi nilai {0, 1}, selain itu regresi."""
    values = set(pd.Series(y).dropna().unique().tolist())
    return CLASSIFICATION if values <= {0, 1} else REGRESSION


# ------------------------------------------------------------------ kolom
def split_columns(df):
    """Pisahkan nama kolom fitur menjadi numerik dan kategorikal berdasarkan dtype."""
    num = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    cat = [c for c in df.columns if c not in num]
    return num, cat


# ---------------------------------------------------------- preprocessing
def _to_object(X):
    """Kolom kategorikal -> object dengan NaN biasa (aman untuk dtype `str` pandas >= 3)."""
    X = pd.DataFrame(X).astype(object)
    return X.where(pd.notna(X), np.nan)


def build_preprocessor(num_cols, cat_cols, kind):
    """Bangun ColumnTransformer sesuai kebutuhan model.

    kind="tree"  : pohon keputusan tidak butuh scaling. Kategorikal di-encode ordinal
                   (kategori baru di test -> -1).
    kind="scaled": model linear, KNN, dan Naive Bayes sensitif terhadap skala. Numerik
                   di-standarisasi, kategorikal di-one-hot (kategori baru di test -> semua 0).
    Nilai hilang: numerik diisi median, kategorikal diisi modus (dihitung dari train saja).
    """
    to_obj = ("to_object", FunctionTransformer(_to_object, feature_names_out="one-to-one"))
    if kind == "tree":
        num_pipe = Pipeline([("impute", SimpleImputer(strategy="median"))])
        cat_pipe = Pipeline([
            to_obj,
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
        ])
    elif kind == "scaled":
        num_pipe = Pipeline([("impute", SimpleImputer(strategy="median")),
                             ("scale", StandardScaler())])
        cat_pipe = Pipeline([
            to_obj,
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])
    else:
        raise ValueError(f"kind tidak dikenal: {kind}")
    transformers = []
    if num_cols:
        transformers.append(("num", num_pipe, list(num_cols)))
    if cat_cols:
        transformers.append(("cat", cat_pipe, list(cat_cols)))
    return ColumnTransformer(transformers, remainder="drop")


# ------------------------------------------------------- model linear
def _logreg_uses_l1_ratio():
    """sklearn >= 1.8 menandai `penalty` deprecated dan memakai l1_ratio saja."""
    default = inspect.signature(LogisticRegression.__init__).parameters["penalty"].default
    return default == "deprecated"


def _logreg_grid(C_values):
    """Grid regularisasi L1, L2, dan Elastic Net yang kompatibel lintas versi sklearn."""
    if _logreg_uses_l1_ratio():
        # l1_ratio=0 -> L2, l1_ratio=1 -> L1, 0<l1_ratio<1 -> Elastic Net
        return {"clf__C": C_values, "clf__l1_ratio": [0.0, 0.5, 1.0]}
    return [
        {"clf__C": C_values, "clf__penalty": ["l1", "l2"]},
        {"clf__C": C_values, "clf__penalty": ["elasticnet"], "clf__l1_ratio": [0.5]},
    ]


def _linreg_grid(alphas, random_state):
    """Ridge (L2), Lasso (L1), dan Elastic Net sebagai satu grid (estimator ikut di-tuning)."""
    return [
        {"clf": [Ridge(random_state=random_state)], "clf__alpha": alphas},
        {"clf": [Lasso(max_iter=20000, random_state=random_state)], "clf__alpha": alphas},
        {"clf": [ElasticNet(l1_ratio=0.5, max_iter=20000, random_state=random_state)],
         "clf__alpha": alphas},
    ]


def describe_linear(est):
    """Nama regularisasi yang dipakai model linear (untuk laporan)."""
    if isinstance(est, Ridge):
        return "Ridge (L2)"
    if isinstance(est, Lasso):
        return "Lasso (L1)"
    if isinstance(est, ElasticNet):
        return f"Elastic Net (l1_ratio={est.l1_ratio})"
    if isinstance(est, LinearRegression):
        return "OLS (tanpa regularisasi)"
    params = est.get_params()
    if _logreg_uses_l1_ratio():
        r = params["l1_ratio"]
    else:
        pen = params["penalty"]
        r = {"l2": 0.0, "l1": 1.0}.get(pen, params.get("l1_ratio") or 0.5)
    return "L2" if r == 0 else ("L1" if r == 1 else f"Elastic Net (l1_ratio={r})")


describe_logreg = describe_linear  # nama lama, tetap disediakan


# ------------------------------------------------------------ spesifikasi model
def make_specs(task=CLASSIFICATION, random_state=42, class_weight=None):
    """Daftar model sklearn beserta jenis preprocessing dan grid hyperparameter.

    Grid DTL (max_depth x min_samples_leaf) disamakan dengan grid versi from scratch agar
    perbandingan adil. Grid ccp_alpha (C4.5 / CART + CCP) diisi otomatis oleh
    `ccp_alpha_candidates` dengan flag "ccp": True.
    """
    depth_grid = {"clf__max_depth": [4, 6, 8, 10, None], "clf__min_samples_leaf": [1, 5, 10, 20]}
    knn_grid = {"clf__n_neighbors": [3, 5, 7, 11, 15, 21],
                "clf__weights": ["uniform", "distance"],
                "clf__metric": ["euclidean", "manhattan"]}

    if task == CLASSIFICATION:
        return {
            "ID3": {
                "kind": "tree",
                "estimator": DecisionTreeClassifier(criterion="entropy", random_state=random_state,
                                                    class_weight=class_weight),
                "grid": depth_grid,
            },
            "C4.5": {
                "kind": "tree",
                "estimator": DecisionTreeClassifier(criterion="entropy", random_state=random_state,
                                                    class_weight=class_weight),
                "grid": None,
                "ccp": True,
            },
            "CART": {
                "kind": "tree",
                "estimator": DecisionTreeClassifier(criterion="gini", random_state=random_state,
                                                    class_weight=class_weight),
                "grid": depth_grid,
            },
            "Logistic Regression": {
                "kind": "scaled",
                # saga mendukung L1, L2, dan Elastic Net sekaligus
                "estimator": LogisticRegression(solver="saga", max_iter=5000,
                                                random_state=random_state,
                                                class_weight=class_weight),
                "grid": _logreg_grid([0.01, 0.1, 1.0, 10.0]),
            },
            "KNN": {"kind": "scaled", "estimator": KNeighborsClassifier(), "grid": knn_grid},
            "Naive Bayes": {
                "kind": "scaled",
                "estimator": GaussianNB(),
                "grid": {"clf__var_smoothing": [1e-9, 1e-7, 1e-5, 1e-3]},
            },
        }

    if task == REGRESSION:
        return {
            "CART": {
                "kind": "tree",
                "estimator": DecisionTreeRegressor(criterion="squared_error",
                                                   random_state=random_state),
                "grid": depth_grid,
            },
            "CART + CCP": {
                "kind": "tree",
                "estimator": DecisionTreeRegressor(criterion="squared_error",
                                                   random_state=random_state),
                "grid": {"clf__min_samples_leaf": [1, 5, 10]},
                "ccp": True,
            },
            # Poin 5d spesifikasi: bandingkan dengan LinearRegression, Ridge, dan Lasso
            # (masing-masing satu baris agar bisa dipasangkan dengan varian from scratch).
            "Linear Regression": {
                "kind": "scaled",
                "estimator": LinearRegression(),
                "grid": {},  # OLS tanpa regularisasi, tidak ada hyperparameter
            },
            "Ridge (L2)": {
                "kind": "scaled",
                "estimator": Ridge(random_state=random_state),
                "grid": {"clf__alpha": [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]},
            },
            "Lasso (L1)": {
                "kind": "scaled",
                "estimator": Lasso(max_iter=20000, random_state=random_state),
                "grid": {"clf__alpha": [0.0001, 0.001, 0.01, 0.1, 1.0]},
            },
            "KNN": {"kind": "scaled", "estimator": KNeighborsRegressor(), "grid": knn_grid},
        }

    raise ValueError(f"task tidak dikenal: {task}")


def make_pipeline(spec, num_cols, cat_cols):
    return Pipeline([("prep", build_preprocessor(num_cols, cat_cols, spec["kind"])),
                     ("clf", clone(spec["estimator"]))])


def ccp_alpha_candidates(pipe, X, y, n=15):
    """Kandidat ccp_alpha dari cost-complexity pruning path pohon penuh.

    Pohon yang dipakai = estimator di pipeline (kriteria sama: entropy untuk klasifikasi,
    squared_error untuk regresi). Path dihitung pada data train. Diambil n nilai (kuantil)
    agar grid tidak terlalu besar; alpha terbesar dibuang karena menghasilkan pohon akar saja.
    """
    prep = clone(pipe.named_steps["prep"]).fit(X, y)
    tree = clone(pipe.named_steps["clf"]).set_params(ccp_alpha=0.0, max_depth=None,
                                                     min_samples_leaf=1)
    alphas = tree.cost_complexity_pruning_path(prep.transform(X), y).ccp_alphas[:-1]
    alphas = np.unique(alphas[alphas > 0])
    if alphas.size == 0:
        return [0.0]
    picked = np.quantile(alphas, np.linspace(0, 1, min(n, alphas.size)))
    return [0.0] + sorted({float(a) for a in picked})


# --------------------------------------------------------------- tuning
def tune(name, spec, X, y, num_cols, cat_cols, cv=5, scoring=None, task=CLASSIFICATION,
         random_state=42):
    """Grid search dengan (Stratified) K-Fold pada data train. Mengembalikan GridSearchCV."""
    pipe = make_pipeline(spec, num_cols, cat_cols)
    grid = dict(spec["grid"] or {}) if not isinstance(spec["grid"], list) else spec["grid"]
    if spec.get("ccp"):
        grid["clf__ccp_alpha"] = ccp_alpha_candidates(pipe, X, y)
    splitter = (StratifiedKFold if task == CLASSIFICATION else KFold)(
        n_splits=cv, shuffle=True, random_state=random_state)
    search = GridSearchCV(pipe, grid, scoring=scoring or DEFAULT_SCORING[task], n_jobs=-1,
                          refit=True, cv=splitter)
    search.fit(X, y)
    return search


# ------------------------------------------------------------ evaluasi
def evaluate(model, X, y, task=CLASSIFICATION, positive=1):
    """Hitung metrik + waktu prediksi. `model` cukup punya predict (dan predict_proba)."""
    t0 = time.perf_counter()
    pred = np.asarray(model.predict(X))
    pred_time = time.perf_counter() - t0

    if task == REGRESSION:
        pred = pred.astype(float)
        return {
            "rmse": float(np.sqrt(mean_squared_error(y, pred))),
            "mae": mean_absolute_error(y, pred),
            "r2": r2_score(y, pred),
            "predict_time_s": pred_time,
            "y_pred": pred,
        }

    out = {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, pos_label=positive, zero_division=0),
        "recall": recall_score(y, pred, pos_label=positive, zero_division=0),
        "f1": f1_score(y, pred, pos_label=positive, zero_division=0),
        "roc_auc": np.nan,
        "predict_time_s": pred_time,
        "confusion_matrix": confusion_matrix(y, pred, labels=[0, positive]),
    }
    if hasattr(model, "predict_proba"):
        try:
            proba = np.asarray(model.predict_proba(X))
            classes = list(getattr(model, "classes_", [0, 1]))
            out["roc_auc"] = roc_auc_score(y, proba[:, classes.index(positive)])
        except Exception:  # model from scratch tanpa predict_proba yang valid
            pass
    return out


def predict_test(model, X, task=CLASSIFICATION, positive=1):
    """Prediksi untuk submisi: probabilitas kelas positif (klasifikasi) atau nilai (regresi)."""
    if task == CLASSIFICATION and hasattr(model, "predict_proba"):
        classes = list(model.classes_)
        return model.predict_proba(X)[:, classes.index(positive)]
    return np.asarray(model.predict(X), dtype=float)


def timed_fit(model, X, y):
    t0 = time.perf_counter()
    model.fit(X, y)
    return model, time.perf_counter() - t0


# ------------------------------------------------------------ save / load
def save_model(model, path):
    joblib.dump(model, path)


def load_model(path):
    return joblib.load(path)
