import inspect
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, mean_absolute_error,
                             mean_squared_error, precision_score, r2_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold
from sklearn.naive_bayes import CategoricalNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from preprocessing import PCA, Preprocessing

CLASSIFICATION, REGRESSION = "classification", "regression"
DEFAULT_SCORING = {CLASSIFICATION: "roc_auc", REGRESSION: "neg_root_mean_squared_error"}
METRICS = {CLASSIFICATION: ["accuracy", "precision", "recall", "f1", "roc_auc"],
           REGRESSION: ["rmse", "mae", "r2"]}


def detect_task(y):
    """Klasifikasi bila target hanya berisi {0, 1}, selain itu regresi."""
    return CLASSIFICATION if set(pd.Series(y).dropna().unique().tolist()) <= {0, 1} else REGRESSION


# ------------------------------------------------------------ preprocessing utama
class MainPreprocessing(TransformerMixin, BaseEstimator):

    def __init__(self, dataset="phishing", pca=None):
        self.dataset = dataset
        self.pca = pca

    @staticmethod
    def _frame(X, y=None):
        df = pd.DataFrame(X).reset_index(drop=True).copy()
        df.insert(0, "id", np.arange(len(df)).astype(str))
        if y is not None:
            df["target"] = np.asarray(y)
        return df

    def _matrix(self, X):
        out = self.prep_.transform(self._frame(X))
        return out.drop(columns=[c for c in ("id", "target") if c in out.columns]).to_numpy(dtype=float)

    def fit(self, X, y):
        self.prep_ = Preprocessing(self.dataset).fit(self._frame(X, y))
        self.pca_ = PCA(self.pca).fit(self._matrix(X)) if self.pca else None
        return self

    def transform(self, X):
        Z = self._matrix(X)
        return self.pca_.transform(Z) if self.pca_ is not None else Z


# ------------------------------------------------------- Naive Bayes (diskretisasi)
class EqualFrequencyBinner(TransformerMixin, BaseEstimator):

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
                idx = np.minimum(np.searchsorted(nilai, X[:, j]), len(nilai) - 1)
                out[:, j] = np.where(nilai[idx] == X[:, j], idx, len(nilai))
        return out


class BinnedCategoricalNB(ClassifierMixin, BaseEstimator):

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


# ------------------------------------------------------------------ model linear
def _logreg_uses_l1_ratio():
    return inspect.signature(LogisticRegression.__init__).parameters["penalty"].default == "deprecated"


def _logreg_grid(C_values):
    if _logreg_uses_l1_ratio():
        return {"clf__C": C_values, "clf__l1_ratio": [0.0, 0.5, 1.0]}
    return [{"clf__C": C_values, "clf__penalty": ["l1", "l2"]},
            {"clf__C": C_values, "clf__penalty": ["elasticnet"], "clf__l1_ratio": [0.5]}]


def describe_linear(est):
    if isinstance(est, Ridge):
        return "Ridge (L2)"
    if isinstance(est, Lasso):
        return "Lasso (L1)"
    if isinstance(est, LinearRegression):
        return "OLS (tanpa regularisasi)"
    p = est.get_params()
    r = p["l1_ratio"] if _logreg_uses_l1_ratio() else {"l2": 0.0, "l1": 1.0}.get(p["penalty"], 0.5)
    return "L2" if r == 0 else ("L1" if r == 1 else f"Elastic Net (l1_ratio={r})")


# --------------------------------------------------------------- spesifikasi model
def make_specs(task=CLASSIFICATION, random_state=42):
    depth_grid = {"clf__max_depth": [4, 6, 8, 10, None], "clf__min_samples_leaf": [1, 5, 10, 20]}
    # sama dengan train_knn.py: k genap juga dicoba (materi: "Myth: K value should be an odd-number")
    knn_grid = {"clf__n_neighbors": [5, 10, 11, 20, 21, 31], "clf__weights": ["uniform", "distance"],
                "clf__metric": ["euclidean", "manhattan"]}
    rs = random_state
    if task == CLASSIFICATION:
        return {
            "ID3": {"estimator": DecisionTreeClassifier(criterion="entropy", random_state=rs), "grid": depth_grid},
            "C4.5": {"estimator": DecisionTreeClassifier(criterion="entropy", random_state=rs), "grid": {},
                     "ccp": True},
            "CART": {"estimator": DecisionTreeClassifier(criterion="gini", random_state=rs), "grid": depth_grid},
            "Logistic Regression": {"estimator": LogisticRegression(solver="saga", max_iter=5000, random_state=rs),
                                    "grid": _logreg_grid([0.01, 0.1, 1.0, 10.0])},
            "KNN": {"estimator": KNeighborsClassifier(), "grid": knn_grid},
            "Naive Bayes": {"estimator": BinnedCategoricalNB(alpha=1.0), "select": True, "scratch_input": "select",
                            "grid": {"select__k": [5, 10, 15, 20, 30, 40, 60, 77, "all"],  # = train_naive_bayes.py
                                     "clf__jumlah_bin": [5, 10, 20, 30, 50]}},
        }
    return {
        "CART": {"estimator": DecisionTreeRegressor(random_state=rs), "grid": depth_grid},
        "CART + CCP": {"estimator": DecisionTreeRegressor(random_state=rs),
                       "grid": {"clf__min_samples_leaf": [1, 5, 10]}, "ccp": True},
        "Linear Regression": {"estimator": LinearRegression(), "grid": {}},
        "Ridge (L2)": {"estimator": Ridge(random_state=rs), "grid": {"clf__alpha": [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]}},
        "Lasso (L1)": {"estimator": Lasso(max_iter=20000, random_state=rs),
                       "grid": {"clf__alpha": [0.0001, 0.001, 0.01, 0.1, 1.0]}},
        "KNN": {"estimator": KNeighborsRegressor(), "grid": knn_grid},
    }


def make_pipeline(spec, dataset, pca=None):
    steps = [("prep", MainPreprocessing(dataset, pca=pca))]
    if spec.get("select"):
        steps.append(("select", SelectKBest(f_classif, k="all")))
    steps.append(("clf", clone(spec["estimator"])))
    return Pipeline(steps)


def scratch_features(spec, fitted_pipe, X):
    names = [n for n, _ in fitted_pipe.steps]
    return fitted_pipe[:names.index(spec.get("scratch_input", "prep")) + 1].transform(X)


def ccp_alpha_candidates(pipe, X, y, n=15):
    Z = clone(pipe.named_steps["prep"]).fit(X, y).transform(X)
    tree = clone(pipe.named_steps["clf"]).set_params(ccp_alpha=0.0, max_depth=None, min_samples_leaf=1)
    alphas = np.unique(tree.cost_complexity_pruning_path(Z, y).ccp_alphas[:-1])
    alphas = alphas[alphas > 0]
    if alphas.size == 0:
        return [0.0]
    return [0.0] + sorted({float(a) for a in np.quantile(alphas, np.linspace(0, 1, min(n, alphas.size)))})


def tune(spec, X, y, task, dataset, cv=5, scoring=None, pca=None, random_state=42):
    pipe = make_pipeline(spec, dataset, pca)
    grid = dict(spec["grid"])
    if spec.get("ccp"):
        grid["clf__ccp_alpha"] = ccp_alpha_candidates(pipe, X, y)
    if "select__k" in grid:  # buang k yang melebihi jumlah fitur hasil preprocessing
        n_feat = clone(pipe.named_steps["prep"]).fit(X, y).transform(X.iloc[:1]).shape[1]
        grid["select__k"] = [k for k in grid["select__k"] if k == "all" or k < n_feat]
    splitter = (StratifiedKFold if task == CLASSIFICATION else KFold)(
        n_splits=cv, shuffle=True, random_state=random_state)
    search = GridSearchCV(pipe, grid, scoring=scoring or DEFAULT_SCORING[task], n_jobs=-1, cv=splitter)
    return search.fit(X, y)


# ------------------------------------------------------------------- evaluasi
def evaluate(model, X, y, task=CLASSIFICATION, positive=1):
    t0 = time.perf_counter()
    pred = np.asarray(model.predict(X))
    pred_time = time.perf_counter() - t0
    if task == REGRESSION:
        pred = pred.astype(float)
        return {"rmse": float(np.sqrt(mean_squared_error(y, pred))), "mae": mean_absolute_error(y, pred),
                "r2": r2_score(y, pred), "predict_time_s": pred_time, "y_pred": pred}
    out = {"accuracy": accuracy_score(y, pred),
           "precision": precision_score(y, pred, pos_label=positive, zero_division=0),
           "recall": recall_score(y, pred, pos_label=positive, zero_division=0),
           "f1": f1_score(y, pred, pos_label=positive, zero_division=0), "roc_auc": np.nan,
           "predict_time_s": pred_time, "confusion_matrix": confusion_matrix(y, pred, labels=[0, positive])}
    if hasattr(model, "predict_proba"):
        proba = np.asarray(model.predict_proba(X))
        out["roc_auc"] = roc_auc_score(y, proba[:, list(model.classes_).index(positive)])
    return out


def predict_test(model, X, task=CLASSIFICATION, positive=1):
    if task == CLASSIFICATION:
        return model.predict_proba(X)[:, list(model.classes_).index(positive)]
    return np.asarray(model.predict(X), dtype=float)


def timed_fit(model, X, y):
    t0 = time.perf_counter()
    model.fit(X, y)
    return model, time.perf_counter() - t0


def save_model(model, path):
    joblib.dump(model, path)


def load_model(path):
    return joblib.load(path)
