import argparse
import importlib
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt 
import numpy as np 
import pandas as pd 
from sklearn.model_selection import train_test_split  

from preprocessing import Preprocessing  
from sklearn_models import (CLASSIFICATION, DEFAULT_SCORING, METRICS, describe_linear,
                            detect_task, evaluate, load_model, make_specs, predict_test, save_model,
                            scratch_features, timed_fit, tune)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(ROOT, "output", "sklearn")  
DATASETS = {"data phising": "phishing", "data bola": "bola"} 
CLASS_LABELS = ["aman", "phishing"]

_KNN = {"k": "sklearn:n_neighbors", "metric": "sklearn:metric", "weights": "sklearn:weights"}
_GD = {"learning_rate": 0.02, "n_iters": 20000, "method": "batch", "tol": 1e-10}
SCRATCH = {
    CLASSIFICATION: [
        ("KNN", "knn", "KNN", dict(_KNN, task="classification")),
        ("Naive Bayes", None, "NaiveBayesScratch", {"jumlah_bin": "sklearn:jumlah_bin", "alpha": 1}),
    ],
    "regression": [  # alpha LinearRegression (Fredo) setara dengan alpha Ridge/Lasso sklearn
        ("Linear Regression", "linear_regression", "LinearRegression", dict(_GD)),
        ("Ridge (L2)", "linear_regression", "LinearRegression", dict(_GD, regularization="l2", alpha="sklearn:alpha")),
        ("Lasso (L1)", "linear_regression", "LinearRegression", dict(_GD, regularization="l1", alpha="sklearn:alpha")),
        ("KNN", "knn", "KNN", dict(_KNN, task="regression")),
    ],
}

COLORS = {"from scratch": "#257de0", "scikit-learn": "#f47230"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"
METRIC_LABELS = {"roc_auc": "ROC-AUC", "f1": "F1-score", "accuracy": "Accuracy", "rmse": "RMSE", "mae": "MAE", "r2": "R²"}


class NaiveBayesScratch:
    """Adapter Diskretisasi + NaiveBayes (Sacha) berantarmuka NumPy."""

    def __init__(self, jumlah_bin=10, alpha=1):
        from diskretisasi import Diskretisasi
        from naive_bayes import NaiveBayes
        self.jumlah_bin, self.alpha = jumlah_bin, alpha
        self.diskretisasi_, self.model_ = Diskretisasi(jumlah_bin), NaiveBayes(alpha=alpha)

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        self.diskretisasi_.fit(X)
        self.model_.fit(self.diskretisasi_.transform(X).tolist(), np.asarray(y).tolist())
        self.classes_ = np.array(self.model_.kelas_)
        return self

    def predict_proba(self, X):
        return np.array(self.model_.predict_proba(self.diskretisasi_.transform(np.asarray(X, float)).tolist()))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


def scratch_models(task, best_params):
    """Model from scratch dengan hyperparameter dari tuning sklearn (CART + SCRATCH)."""
    from decision_tree import DecisionTree, DecisionTreeRegressor
    p = best_params["CART"]
    models = {"CART": (DecisionTree if task == CLASSIFICATION else DecisionTreeRegressor)(
        max_depth=p.get("clf__max_depth"), min_samples_leaf=p.get("clf__min_samples_leaf", 1))}
    for name, module, cls, kwargs in SCRATCH[task]:
        kw = {}
        for key, val in kwargs.items():
            if isinstance(val, str) and val.startswith("sklearn:"):
                val = next((v for k, v in best_params[name].items() if k.endswith("__" + val[8:])), None)
                if val is None:
                    continue
            kw[key] = val
        factory = globals()[cls] if module is None else getattr(importlib.import_module(module), cls)
        models[name] = factory(**kw)
    return models


# ------------------------------------------------------------------------ plot
def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _grid_axes(n, w, h):
    cols, rows = min(4, n), int(np.ceil(n / 4))
    fig, axes = plt.subplots(rows, cols, figsize=(w * cols, h * rows), squeeze=False)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    return fig, axes.ravel()


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_comparison(df, metric, title, path):
    algos = list(dict.fromkeys(df["algorithm"]))
    x, width = np.arange(len(algos)), 0.38
    vals_all = df[metric].to_numpy(dtype=float)
    top = 1.08 if metric in ("roc_auc", "f1", "accuracy", "r2") else np.nanmax(vals_all) * 1.15
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for k, impl in enumerate(["from scratch", "scikit-learn"]):
        vals = [df.loc[(df.algorithm == a) & (df.implementation == impl), metric] for a in algos]
        vals = [float(v.iloc[0]) if len(v) else np.nan for v in vals]
        bars = ax.bar(x + (k - 0.5) * (width + 0.02), np.nan_to_num(vals), width, color=COLORS[impl], label=impl)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, (0 if np.isnan(v) else max(v, 0)) + top * 0.01,
                    "n/a" if np.isnan(v) else f"{v:.3f}", ha="center", va="bottom", fontsize=8, color=TEXT)
    label = METRIC_LABELS.get(metric, metric)
    ax.set_xticks(x, algos)
    ax.set_ylim(min(0, np.nanmin(vals_all)), top)
    ax.set_ylabel(label, color=TEXT2)
    ax.set_title(f"{label} pada data validasi ({title}): from scratch vs scikit-learn", color=TEXT,
                 fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9, loc="upper right", ncol=2, bbox_to_anchor=(1, 1.12))
    _style(ax)
    _save(fig, path)


def plot_confusions(results, path):
    fig, axes = _grid_axes(len(results), 3.1, 2.9)
    for ax, r in zip(axes, results):
        cm = r["confusion_matrix"]
        ax.imshow(cm, cmap="Blues", vmin=0)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=11,
                        color="white" if cm[i, j] > cm.max() / 2 else TEXT)
        ax.set_xticks([0, 1], CLASS_LABELS, fontsize=8)
        ax.set_yticks([0, 1], CLASS_LABELS, fontsize=8)
        ax.set_xlabel("prediksi", fontsize=8, color=TEXT2)
        ax.set_ylabel("aktual", fontsize=8, color=TEXT2)
        ax.set_title(f"{r['algorithm']}\n({r['implementation']})", fontsize=9, color=TEXT)
    _save(fig, path)


def plot_regression(results, y_true, path, residual=False):
    fig, axes = _grid_axes(len(results), 3.2, 3.1)
    y_true = np.asarray(y_true, dtype=float)
    lo, hi = y_true.min(), y_true.max()
    lim = max(np.abs(y_true - r["y_pred"]).max() for r in results) * 1.05
    for ax, r in zip(axes, results):
        yv = y_true - r["y_pred"] if residual else r["y_pred"]
        xv = r["y_pred"] if residual else y_true
        ax.scatter(xv, yv, s=5, alpha=0.35, color=COLORS[r["implementation"]], linewidths=0)
        if residual:
            ax.axhline(0, color=TEXT2, linewidth=1)
            ax.set_ylim(-lim, lim)
        else:
            ax.plot([lo, hi], [lo, hi], color=TEXT2, linewidth=1)
            ax.set_xlim(lo - 1, hi + 1)
            ax.set_ylim(lo - 1, hi + 1)
        ax.set_xlabel("prediksi" if residual else "aktual", fontsize=8, color=TEXT2)
        ax.set_ylabel("residual" if residual else "prediksi", fontsize=8, color=TEXT2)
        metric = f"MAE={r['mae']:.3f}" if residual else f"RMSE={r['rmse']:.3f}"
        ax.set_title(f"{r['algorithm']} ({r['implementation']})\n{metric}", fontsize=9, color=TEXT)
        _style(ax)
    _save(fig, path)


# ------------------------------------------------------------------------- run
def run_dataset(folder, cv=5, no_scratch=False, scoring=None, pca=None):
    dataset = DATASETS[folder]
    out_dir = os.path.join(OUTPUT_DIR, dataset + (f"_pca{int(pca * 100)}" if pca else ""))
    for sub in ("models", "plots"):
        os.makedirs(os.path.join(out_dir, sub), exist_ok=True)

    print(f"\n################ {folder} ################")
    train = Preprocessing.hapus_duplikat(pd.read_csv(os.path.join(ROOT, folder, "train.csv"), dtype={"id": str}))
    test = pd.read_csv(os.path.join(ROOT, folder, "test.csv"), dtype={"id": str})
    feat_cols = [c for c in train.columns if c not in ("id", "target")]
    X, y = train[feat_cols], train["target"].to_numpy()
    task = detect_task(y)
    y = y.astype(int) if task == CLASSIFICATION else y.astype(float)
    scoring = scoring or DEFAULT_SCORING[task]
    main_metric = "roc_auc" if task == CLASSIFICATION else "rmse"
    print(f"Tugas: {task} | scoring tuning = {scoring} | preprocessing utama" + (f" + PCA {pca:.0%}" if pca else ""))

    X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.2, random_state=42,
                                              stratify=y if task == CLASSIFICATION else None)
    results, best_params, sk_models, specs = [], {}, {}, make_specs(task)

    print(f"\n=== scikit-learn (GridSearchCV {cv}-fold) ===")
    for name, spec in specs.items():
        search = tune(spec, X_tr, y_tr, task, dataset, cv=cv, scoring=scoring, pca=pca)
        model = sk_models[name] = search.best_estimator_
        best_params[name] = search.best_params_
        m = evaluate(model, X_va, y_va, task)
        extra = f" -> {describe_linear(model.named_steps['clf'])}" if name in (
            "Logistic Regression", "Linear Regression", "Ridge (L2)", "Lasso (L1)") else ""
        print(f"{name:20s} cv={abs(search.best_score_):.4f} val_{main_metric}={m[main_metric]:.4f} "
              f"params={search.best_params_}{extra}")
        results.append({"algorithm": name, "implementation": "scikit-learn", "fit_time_s": search.refit_time_,
                        "params": str(search.best_params_), **m})
        path = os.path.join(out_dir, "models", f"sklearn_{name.replace(' ', '_').replace('.', '')}.joblib")
        save_model(model, path)
        assert np.allclose(load_model(path).predict(X_va), model.predict(X_va)), f"load gagal: {name}"

    if not no_scratch:
        print("\n=== From scratch (input dan hyperparameter sama dengan sklearn) ===")
        for name, model in scratch_models(task, best_params).items():
            Xp_tr = scratch_features(specs[name], sk_models[name], X_tr)
            Xp_va = scratch_features(specs[name], sk_models[name], X_va)
            if name == "CART":  
                Xp_tr, Xp_va = Xp_tr.astype(object), Xp_va.astype(object)
            model, fit_time = timed_fit(model, Xp_tr, y_tr)
            m = evaluate(model, Xp_va, y_va, task)
            params = {k: v for k, v in vars(model).items() if k in (
                "max_depth", "min_samples_leaf", "k", "metric", "weights", "learning_rate", "n_iters",
                "regularization", "alpha", "jumlah_bin")}
            print(f"{name:20s} val_{main_metric}={m[main_metric]:.4f} fit={fit_time:.2f}s params={params}")
            results.append({"algorithm": name, "implementation": "from scratch", "fit_time_s": fit_time,
                            "params": str(params), **m})

    order = list(specs)
    results.sort(key=lambda r: (order.index(r["algorithm"]), r["implementation"]))
    table = pd.DataFrame([{k: v for k, v in r.items() if k not in ("confusion_matrix", "y_pred")} for r in results])
    table.to_csv(os.path.join(out_dir, "sklearn_vs_scratch.csv"), index=False)
    print(f"\n=== Perbandingan pada data validasi ({folder}) ===")
    print(table[["algorithm", "implementation"] + METRICS[task] + ["fit_time_s"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    plots = os.path.join(out_dir, "plots")
    if task == CLASSIFICATION:
        for metric in ("roc_auc", "f1", "accuracy"):
            plot_comparison(table, metric, dataset, os.path.join(plots, f"compare_{metric}.png"))
        plot_confusions(results, os.path.join(plots, "confusion_matrices.png"))
    else:
        for metric in ("rmse", "r2", "mae"):
            plot_comparison(table, metric, dataset, os.path.join(plots, f"compare_{metric}.png"))
        plot_regression(results, y_va, os.path.join(plots, "pred_vs_actual.png"))
        plot_regression(results, y_va, os.path.join(plots, "residuals.png"), residual=True)

    pred = pd.DataFrame({"id": test["id"]})
    for name, model in sk_models.items():
        pred[name] = predict_test(model, test[feat_cols], task)
    pred.to_csv(os.path.join(out_dir, "pred_test_sklearn.csv"), index=False)
    sk = table[table.implementation == "scikit-learn"].set_index("algorithm")[main_metric]
    best = sk.idxmax() if task == CLASSIFICATION else sk.idxmin()
    pred[["id", best]].rename(columns={best: "target"}).to_csv(
        os.path.join(out_dir, "submission_sklearn_best.csv"), index=False)
    print(f"\nModel sklearn terbaik (val {main_metric}): {best} | hasil di {os.path.relpath(out_dir, ROOT)}/")
    return table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="all", help='"data phising", "data bola", atau "all"')
    parser.add_argument("--cv", type=int, default=5)
    parser.add_argument("--scoring", default=None, help="metrik tuning, mis. f1 (default: roc_auc / RMSE)")
    parser.add_argument("--pca", type=float, default=None, help="tambahkan PCA, mis. 0.95 (default: tanpa PCA)")
    parser.add_argument("--no-scratch", action="store_true", help="hanya jalankan model sklearn")
    args = parser.parse_args()
    for folder in (DATASETS if args.data == "all" else [args.data]):
        run_dataset(folder, cv=args.cv, no_scratch=args.no_scratch, pca=args.pca,
                    scoring=args.scoring if args.data != "all" else None)


if __name__ == "__main__":
    main()
