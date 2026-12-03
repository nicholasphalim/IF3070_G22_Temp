import inspect
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, mean_absolute_error,
                             mean_squared_error, precision_score, r2_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold
from sklearn.naive_bayes import CategoricalNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (FunctionTransformer, OneHotEncoder, OrdinalEncoder,
                                   StandardScaler)
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

CLASSIFICATION, REGRESSION = "classification", "regression"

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
    X = pd.DataFrame(X).astype(object)
    return X.where(pd.notna(X), np.nan)


def build_preprocessor(num_cols, cat_cols, kind):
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


# ------------------------------------------------- diskretisasi Naive Bayes
class EqualFrequencyBinner(BaseEstimator, TransformerMixin):

    def __init__(self, jumlah_bin=10):
        self.jumlah_bin = jumlah_bin

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.batas_, self.nilai_, self.n_categories_ = [], [], []
        kuantil = np.linspace(0, 1, self.jumlah_bin + 1)[1:-1]
        for j in range(X.shape[1]):
            unik = np.unique(X[:, j])
            if len(unik) <= self.jumlah_bin:
                self.batas_.append(None)
                self.nilai_.append(unik)
                self.n_categories_.append(len(unik) + 1)  
            else:
                batas = np.unique(np.quantile(X[:, j], kuantil))
                self.batas_.append(batas)
                self.nilai_.append(None)
                self.n_categories_.append(len(batas) + 1)
        self.n_categories_ = np.array(self.n_categories_)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        out = np.empty(X.shape, dtype=int)
        for j, (batas, nilai) in enumerate(zip(self.batas_, self.nilai_)):
            if batas is not None:
                out[:, j] = np.searchsorted(batas, X[:, j], side="right")
            else:
                idx = np.searchsorted(nilai, X[:, j])
                idx_aman = np.minimum(idx, len(nilai) - 1)
                dikenal = nilai[idx_aman] == X[:, j]
                out[:, j] = np.where(dikenal, idx_aman, len(nilai))
        return out


class BinnedCategoricalNB(BaseEstimator, ClassifierMixin):

    def __init__(self, jumlah_bin=10, alpha=1.0):
        self.jumlah_bin = jumlah_bin
        self.alpha = alpha

    def fit(self, X, y):
        self.binner_ = EqualFrequencyBinner(self.jumlah_bin).fit(X)
        self.nb_ = CategoricalNB(alpha=self.alpha, min_categories=self.binner_.n_categories_)
        self.nb_.fit(self.binner_.transform(X), y)
        self.classes_ = self.nb_.classes_
        return self

    def predict(self, X):
        return self.nb_.predict(self.binner_.transform(X))

    def predict_proba(self, X):
        return self.nb_.predict_proba(self.binner_.transform(X))


# ------------------------------------------------------- model linear
def _logreg_uses_l1_ratio():
    """sklearn >= 1.8 menandai `penalty` deprecated dan memakai l1_ratio saja."""
    default = inspect.signature(LogisticRegression.__init__).parameters["penalty"].default
    return default == "deprecated"


def _logreg_grid(C_values):
    if _logreg_uses_l1_ratio():
        return {"clf__C": C_values, "clf__l1_ratio": [0.0, 0.5, 1.0]}
    return [
        {"clf__C": C_values, "clf__penalty": ["l1", "l2"]},
        {"clf__C": C_values, "clf__penalty": ["elasticnet"], "clf__l1_ratio": [0.5]},
    ]


def _linreg_grid(alphas, random_state):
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


describe_logreg = describe_linear 


# ------------------------------------------------------------ spesifikasi model
def make_specs(task=CLASSIFICATION, random_state=42, class_weight=None):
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
                "kind": "tree",  
                "select": True,
                "estimator": BinnedCategoricalNB(alpha=1.0),
                "grid": {"select__k": [5, 10, 15, 20, 30, 40, 60, "all"],
                         "clf__jumlah_bin": [5, 10, 20, 30, 50]},
                "scratch_input": "select",  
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
    steps = [("prep", build_preprocessor(num_cols, cat_cols, spec["kind"]))]
    if spec.get("select"):
        steps.append(("select", SelectKBest(f_classif, k="all")))
    steps.append(("clf", clone(spec["estimator"])))
    return Pipeline(steps)


def scratch_features(spec, fitted_pipe, X):
    names = [n for n, _ in fitted_pipe.steps]
    stop = names.index(spec.get("scratch_input", "prep")) + 1
    return fitted_pipe[:stop].transform(X)


def ccp_alpha_candidates(pipe, X, y, n=15):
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
    if "select__k" in grid:  # buang nilai k yang melebihi jumlah fitur
        n_feat = len(num_cols) + len(cat_cols)
        grid["select__k"] = [k for k in grid["select__k"] if k == "all" or k < n_feat]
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
        except Exception: 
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
