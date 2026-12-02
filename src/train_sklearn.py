"""Poin 4: latih algoritma poin 1-3 dengan scikit-learn, bandingkan dengan versi from scratch.

Mendukung dua dataset sekaligus:
- "data phising" : klasifikasi biner (target 0 = aman, 1 = phishing), metrik utama F1.
- "data bola"    : regresi (target = rating pemain), metrik utama RMSE.
Jenis tugas dideteksi otomatis dari kolom target (bisa dipaksa dengan --task).

Alur per dataset:
1. Data cleaning   : buang baris duplikat pada data train (tanpa melihat kolom id).
2. Split           : train/validasi 80/20, random_state=42 (stratified untuk klasifikasi).
3. sklearn         : setiap model = Pipeline(preprocessing + model), di-tuning dengan
                     GridSearchCV 5-fold pada data train saja.
4. From scratch    : model anggota lain (bila modulnya ada di src/) dilatih dengan
                     hyperparameter yang sama dengan model sklearn terbaik bila memungkinkan.
5. Output          : output/<dataset>/ berisi tabel perbandingan, grafik, model (.joblib),
                     dan prediksi test (format sample_submission).

Jalankan:
    python src/train_sklearn.py                          # kedua dataset
    python src/train_sklearn.py --data "data phising"
    python src/train_sklearn.py --data "data bola" --no-scratch
"""
import argparse
import importlib
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from sklearn_models import (CLASSIFICATION, DEFAULT_SCORING, METRICS, REGRESSION,  # noqa: E402
                            describe_linear, detect_task, evaluate, load_model, make_specs,
                            predict_test, save_model, split_columns, timed_fit, tune)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASETS = ["data phising", "data bola"]

# Nama folder output dan label kelas per dataset
OUT_NAMES = {"data phising": "phishing", "data bola": "bola"}
CLASS_LABELS = {"data phising": ["aman", "phishing"]}

# Hyperparameter C4.5 from scratch (pruning-nya berbeda dengan ccp_alpha sklearn, jadi tidak
# bisa disamakan). Isi dengan parameter terbaik dari output train_c45.py bila sudah ada.
C45_SCRATCH_PARAMS = {"min_branch": 2, "confidence": 0.25}

# Model from scratch anggota lain (poin 2 dan 3). Sesuaikan nama modul/kelas dengan file di src/.
# Model ini diberi input yang sudah di-preprocess (imputasi + standarisasi + one-hot) yang
# sama persis dengan pasangan sklearn-nya. Antarmuka yang diharapkan: fit(X, y) dan predict(X).
# Jika modul belum ada, model dilewati tanpa error.
SCRATCH_EXTRA = {
    CLASSIFICATION: [
        # (nama algoritma, nama modul, nama kelas, kwargs konstruktor)
        ("Logistic Regression", "logistic_regression", "LogisticRegression", {}),
        ("KNN", "knn", "KNN", {}),
        ("Naive Bayes", "naive_bayes", "NaiveBayes", {}),
    ],
    REGRESSION: [
        # Nama algoritma harus sama dengan kunci di make_specs(REGRESSION) agar berpasangan.
        # Kelas LinearRegression (Fredo) memakai batch gradient descent. alpha="sklearn" berarti
        # alpha diambil dari hasil tuning sklearn (definisi alpha Fredo setara dengan Ridge/Lasso
        # sklearn: loss = MSE/2 + alpha/(2n)*||w||^2 untuk L2 dan MSE/2 + alpha*||w||_1 untuk L1).
        # n_iters besar agar gradient descent konvergen (2000 iterasi belum cukup).
        ("Linear Regression", "linear_regression", "LinearRegression",
         {"learning_rate": 0.02, "n_iters": 20000, "method": "batch", "tol": 1e-10}),
        ("Ridge (L2)", "linear_regression", "LinearRegression",
         {"learning_rate": 0.02, "n_iters": 20000, "method": "batch", "tol": 1e-10,
          "regularization": "l2", "alpha": "sklearn"}),
        ("Lasso (L1)", "linear_regression", "LinearRegression",
         {"learning_rate": 0.02, "n_iters": 20000, "method": "batch", "tol": 1e-10,
          "regularization": "l1", "alpha": "sklearn"}),
        ("KNN", "knn", "KNNRegressor", {}),
    ],
}

# Warna seri (urutan kategorikal tetap): slot 1 = from scratch, slot 2 = scikit-learn
COLORS = {"from scratch": "#257de0", "scikit-learn": "#f47230"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"
METRIC_LABELS = {"f1": "F1-score", "accuracy": "Accuracy", "rmse": "RMSE", "mae": "MAE",
                 "r2": "R²"}


def slug(name):
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")


# ---------------------------------------------------------------- data
def load_data(data_dir):
    train = pd.read_csv(os.path.join(data_dir, "train.csv"))
    test_path = os.path.join(data_dir, "test.csv")
    test = pd.read_csv(test_path) if os.path.exists(test_path) else None

    feat_cols = [c for c in train.columns if c not in ("id", "target")]
    n_before = len(train)
    train = train.drop_duplicates(subset=feat_cols + ["target"]).reset_index(drop=True)
    print(f"Cleaning: {n_before - len(train)} baris duplikat dibuang dari train ({len(train)} tersisa)")
    return train, test, feat_cols


def to_object_array(df, cat_cols):
    """Ubah DataFrame ke array object untuk model DTL from scratch (NaN tetap NaN)."""
    out = df.astype(object).to_numpy()
    for j, c in enumerate(df.columns):
        if c in cat_cols:
            out[:, j] = [np.nan if pd.isna(v) else str(v) for v in out[:, j]]
    return out


# ---------------------------------------------------------- from scratch
def scratch_dtl_models(best_params, cat_idx, task):
    """Bangun model DTL from scratch dengan hyperparameter yang disamakan ke sklearn.

    ID3, C4.5, dan DecisionTree (CART) from scratch dirancang untuk klasifikasi, jadi hanya
    dipakai pada dataset klasifikasi.
    """
    models = {}
    if task != CLASSIFICATION:
        print("[lewati] DTL from scratch: hanya untuk klasifikasi")
        return models
    try:
        from decision_tree import DecisionTree
        p = best_params.get("CART", {})
        models["CART"] = DecisionTree(max_depth=p.get("clf__max_depth"),
                                      min_samples_leaf=p.get("clf__min_samples_leaf", 1),
                                      categorical_features=cat_idx)
    except ImportError as e:
        print(f"[lewati] CART from scratch: {e}")
    try:
        from id3 import ID3Tree
        p = best_params.get("ID3", {})
        models["ID3"] = ID3Tree(max_depth=p.get("clf__max_depth"),
                                min_samples_leaf=p.get("clf__min_samples_leaf", 1),
                                categorical_features=cat_idx)
    except ImportError as e:
        print(f"[lewati] ID3 from scratch: {e}")
    try:
        from c45 import C45Tree
        models["C4.5"] = C45Tree(categorical_features=cat_idx, **C45_SCRATCH_PARAMS)
    except ImportError as e:
        print(f"[lewati] C4.5 from scratch: {e}")
    return models


def scratch_extra_models(task, best_params=None):
    models = {}
    for name, module, cls, kwargs in SCRATCH_EXTRA[task]:
        kwargs = dict(kwargs)
        if kwargs.get("alpha") == "sklearn":  # samakan kekuatan regularisasi dengan sklearn
            kwargs["alpha"] = (best_params or {}).get(name, {}).get("clf__alpha", 1.0)
        try:
            models[name] = getattr(importlib.import_module(module), cls)(**kwargs)
        except (ImportError, AttributeError):
            print(f"[lewati] {name} from scratch: {module}.{cls} belum tersedia di src/")
        except TypeError as e:  # kwargs tidak cocok dengan konstruktor
            print(f"[lewati] {name} from scratch: argumen konstruktor tidak cocok ({e})")
    return models


# ---------------------------------------------------------------- plot
def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_comparison(df, metric, title_suffix, path):
    algos = list(dict.fromkeys(df["algorithm"]))
    x = np.arange(len(algos))
    width = 0.38
    vmax = np.nanmax(df[metric].to_numpy(dtype=float))
    top = 1.08 if metric in ("f1", "accuracy", "r2") else vmax * 1.15
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for k, impl in enumerate(["from scratch", "scikit-learn"]):
        vals = [df.loc[(df.algorithm == a) & (df.implementation == impl), metric] for a in algos]
        vals = [float(v.iloc[0]) if len(v) else np.nan for v in vals]
        pos = x + (k - 0.5) * (width + 0.02)
        bars = ax.bar(pos, np.nan_to_num(vals), width, color=COLORS[impl], label=impl)
        for b, v in zip(bars, vals):
            label = "n/a" if np.isnan(v) else f"{v:.3f}"
            ax.text(b.get_x() + b.get_width() / 2, (0 if np.isnan(v) else max(v, 0)) + top * 0.01,
                    label, ha="center", va="bottom", fontsize=8, color=TEXT)
    label = METRIC_LABELS.get(metric, metric)
    ax.set_xticks(x, algos)
    ax.set_ylim(min(0, np.nanmin(df[metric].to_numpy(dtype=float))), top)
    ax.set_ylabel(label, color=TEXT2)
    ax.set_title(f"{label} pada data validasi ({title_suffix}): from scratch vs scikit-learn",
                 color=TEXT, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9, loc="upper right", ncol=2, bbox_to_anchor=(1, 1.12))
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusions(results, labels, path):
    items = [(r["algorithm"], r["implementation"], r["confusion_matrix"]) for r in results]
    n = len(items)
    cols = min(4, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.1 * cols, 2.9 * rows), squeeze=False)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    for ax, (algo, impl, cm) in zip(axes.ravel(), items):
        ax.imshow(cm, cmap="Blues", vmin=0)
        thr = cm.max() / 2
        for i in range(2):
            for j in range(2):
                ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=11,
                        color="white" if cm[i, j] > thr else TEXT)
        ax.set_xticks([0, 1], labels, fontsize=8)
        ax.set_yticks([0, 1], labels, fontsize=8)
        ax.set_xlabel("prediksi", fontsize=8, color=TEXT2)
        ax.set_ylabel("aktual", fontsize=8, color=TEXT2)
        ax.set_title(f"{algo}\n({impl})", fontsize=9, color=TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_pred_vs_actual(results, y_true, path):
    """Regresi: scatter prediksi vs aktual per model, garis diagonal = prediksi sempurna."""
    n = len(results)
    cols = min(4, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.1 * rows), squeeze=False)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    lo, hi = float(np.min(y_true)), float(np.max(y_true))
    for ax, r in zip(axes.ravel(), results):
        ax.scatter(y_true, r["y_pred"], s=5, alpha=0.35, color=COLORS[r["implementation"]],
                   linewidths=0)
        ax.plot([lo, hi], [lo, hi], color=TEXT2, linewidth=1)
        ax.set_xlim(lo - 1, hi + 1)
        ax.set_ylim(lo - 1, hi + 1)
        ax.set_xlabel("aktual", fontsize=8, color=TEXT2)
        ax.set_ylabel("prediksi", fontsize=8, color=TEXT2)
        ax.set_title(f"{r['algorithm']} ({r['implementation']})\nRMSE={r['rmse']:.3f}",
                     fontsize=9, color=TEXT)
        _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_residuals(results, y_true, path):
    """Regresi: residual (aktual - prediksi) vs prediksi; pola acak di sekitar 0 = model sehat."""
    n = len(results)
    cols = min(4, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.1 * rows), squeeze=False)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    res_all = [np.asarray(y_true, dtype=float) - r["y_pred"] for r in results]
    lim = float(np.max(np.abs(np.concatenate(res_all)))) * 1.05
    for ax, r, res in zip(axes.ravel(), results, res_all):
        ax.scatter(r["y_pred"], res, s=5, alpha=0.35, color=COLORS[r["implementation"]],
                   linewidths=0)
        ax.axhline(0, color=TEXT2, linewidth=1)
        ax.set_ylim(-lim, lim)
        ax.set_xlabel("prediksi", fontsize=8, color=TEXT2)
        ax.set_ylabel("residual", fontsize=8, color=TEXT2)
        ax.set_title(f"{r['algorithm']} ({r['implementation']})\nMAE={r['mae']:.3f}",
                     fontsize=9, color=TEXT)
        _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- run
def run_dataset(data_name, cv=5, task=None, no_scratch=False):
    out_dir = os.path.join(ROOT, "output", OUT_NAMES.get(data_name, slug(data_name)))
    model_dir = os.path.join(out_dir, "models")
    plot_dir = os.path.join(out_dir, "plots")
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(plot_dir, exist_ok=True)

    print(f"\n################ {data_name} ################")
    train, test, feat_cols = load_data(os.path.join(ROOT, data_name))
    X = train[feat_cols]
    y = train["target"].to_numpy()
    task = task or detect_task(y)
    if task == CLASSIFICATION:
        y = y.astype(int)
    scoring = DEFAULT_SCORING[task]
    metric_cols = METRICS[task]
    main_metric = "f1" if task == CLASSIFICATION else "rmse"
    num_cols, cat_cols = split_columns(X)
    print(f"Tugas: {task} (scoring tuning = {scoring})")
    print(f"Fitur numerik ({len(num_cols)}), fitur kategorikal ({len(cat_cols)}): {cat_cols}")

    X_tr, X_va, y_tr, y_va = train_test_split(
        X, y, test_size=0.2, random_state=42,
        stratify=y if task == CLASSIFICATION else None)

    results, best_params, sk_models = [], {}, {}
    specs = make_specs(task)

    # ------------------------------------------------------ scikit-learn
    print(f"\n=== scikit-learn (GridSearchCV {cv}-fold, scoring={scoring}) ===")
    for name, spec in specs.items():
        search = tune(name, spec, X_tr, y_tr, num_cols, cat_cols, cv=cv, task=task)
        model = search.best_estimator_
        params = {k: (type(v).__name__ if k == "clf" else v)
                  for k, v in search.best_params_.items()}
        best_params[name] = params
        sk_models[name] = model
        m = evaluate(model, X_va, y_va, task=task)
        linear = ("Logistic Regression", "Linear Regression", "Ridge (L2)", "Lasso (L1)")
        extra = f" -> {describe_linear(model.named_steps['clf'])}" if name in linear else ""
        cv_score = search.best_score_ if task == CLASSIFICATION else -search.best_score_
        print(f"{name:20s} cv_{main_metric}={cv_score:.4f} val_{main_metric}={m[main_metric]:.4f} "
              f"params={params}{extra}")
        results.append({"algorithm": name, "implementation": "scikit-learn",
                        "fit_time_s": search.refit_time_, "params": str(params), **m})

        path = os.path.join(model_dir, f"sklearn_{slug(name)}.joblib")
        save_model(model, path)
        reloaded = load_model(path)
        assert np.allclose(reloaded.predict(X_va), model.predict(X_va)), f"load gagal: {name}"

    # ------------------------------------------------------ from scratch
    if not no_scratch:
        print("\n=== From scratch (hyperparameter disamakan bila memungkinkan) ===")
        cat_idx = [feat_cols.index(c) for c in cat_cols]
        Xr_tr, Xr_va = to_object_array(X_tr, cat_cols), to_object_array(X_va, cat_cols)
        for name, model in scratch_dtl_models(best_params, cat_idx, task).items():
            model, fit_time = timed_fit(model, Xr_tr, y_tr)
            m = evaluate(model, Xr_va, y_va, task=task)
            params = {k: v for k, v in vars(model).items()
                      if k in ("max_depth", "min_samples_leaf", "min_branch", "confidence")}
            print(f"{name:20s} val_{main_metric}={m[main_metric]:.4f} fit={fit_time:.2f}s "
                  f"params={params}")
            results.append({"algorithm": name, "implementation": "from scratch",
                            "fit_time_s": fit_time, "params": str(params), **m})

        for name, model in scratch_extra_models(task, best_params).items():
            if name not in sk_models:
                continue
            # preprocessing identik dengan pasangan sklearn-nya (sudah di-fit pada X_tr)
            prep = sk_models[name].named_steps["prep"]
            Xp_tr, Xp_va = prep.transform(X_tr), prep.transform(X_va)
            try:
                model, fit_time = timed_fit(model, Xp_tr, y_tr)
                m = evaluate(model, Xp_va, y_va, task=task)
            except Exception as e:  # antarmuka kelas teman berbeda
                print(f"[lewati] {name} from scratch gagal dijalankan: {e}")
                continue
            print(f"{name:20s} val_{main_metric}={m[main_metric]:.4f} fit={fit_time:.2f}s")
            params = {k: v for k, v in vars(model).items()
                      if k in ("learning_rate", "n_iters", "method", "regularization", "alpha")}
            results.append({"algorithm": name, "implementation": "from scratch",
                            "fit_time_s": fit_time, "params": str(params or "default"), **m})

    # ------------------------------------------------------ simpan hasil
    order = list(specs.keys())
    results.sort(key=lambda r: (order.index(r["algorithm"]) if r["algorithm"] in order
                                else len(order), r["implementation"]))
    drop = ("confusion_matrix", "y_pred")
    table = pd.DataFrame([{k: v for k, v in r.items() if k not in drop} for r in results])
    table.to_csv(os.path.join(out_dir, "sklearn_vs_scratch.csv"), index=False)

    print(f"\n=== Perbandingan pada data validasi ({data_name}) ===")
    show = table[["algorithm", "implementation"] + metric_cols + ["fit_time_s"]]
    print(show.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    title = OUT_NAMES.get(data_name, data_name)
    if task == CLASSIFICATION:
        plot_comparison(table, "f1", title, os.path.join(plot_dir, "compare_f1.png"))
        plot_comparison(table, "accuracy", title, os.path.join(plot_dir, "compare_accuracy.png"))
        plot_confusions(results, CLASS_LABELS.get(data_name, ["0", "1"]),
                        os.path.join(plot_dir, "confusion_matrices.png"))
        plots = "compare_f1.png, compare_accuracy.png, confusion_matrices.png"
    else:
        plot_comparison(table, "rmse", title, os.path.join(plot_dir, "compare_rmse.png"))
        plot_comparison(table, "r2", title, os.path.join(plot_dir, "compare_r2.png"))
        plot_comparison(table, "mae", title, os.path.join(plot_dir, "compare_mae.png"))
        plot_pred_vs_actual(results, y_va, os.path.join(plot_dir, "pred_vs_actual.png"))
        plot_residuals(results, y_va, os.path.join(plot_dir, "residuals.png"))
        plots = ("compare_rmse.png, compare_r2.png, compare_mae.png, pred_vs_actual.png, "
                 "residuals.png")

    # Prediksi test oleh setiap model sklearn (probabilitas kelas 1 untuk klasifikasi, nilai
    # untuk regresi). Ini hasil run, bukan submisi: bonus Kaggle hanya menerima model from scratch.
    if test is not None:
        pred = pd.DataFrame({"id": test["id"]})
        for name, model in sk_models.items():
            pred[name] = predict_test(model, test[feat_cols], task=task)
        pred.to_csv(os.path.join(out_dir, "pred_test_sklearn.csv"), index=False)

        sk_table = table[table.implementation == "scikit-learn"]
        best_idx = (sk_table[main_metric].idxmax() if task == CLASSIFICATION
                    else sk_table[main_metric].idxmin())
        best = sk_table.loc[best_idx, "algorithm"]
        pd.DataFrame({"id": test["id"], "target": pred[best]}).to_csv(
            os.path.join(out_dir, "submission_sklearn_best.csv"), index=False)
        print(f"\nModel sklearn terbaik (val {main_metric}): {best}")

    rel = os.path.relpath(out_dir, ROOT).replace(os.sep, "/")
    print(f"Tabel  : {rel}/sklearn_vs_scratch.csv")
    print(f"Grafik : {rel}/plots/{{{plots}}}")
    print(f"Model  : {rel}/models/sklearn_*.joblib")
    print(f"Test   : {rel}/pred_test_sklearn.csv, {rel}/submission_sklearn_best.csv")
    return table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="all",
                        help='folder berisi train.csv dan test.csv, atau "all" untuk '
                             f"semua dataset ({', '.join(DATASETS)})")
    parser.add_argument("--task", choices=[CLASSIFICATION, REGRESSION], default=None,
                        help="paksa jenis tugas (default: deteksi otomatis dari target)")
    parser.add_argument("--cv", type=int, default=5)
    parser.add_argument("--no-scratch", action="store_true", help="hanya jalankan model sklearn")
    args = parser.parse_args()

    names = DATASETS if args.data == "all" else [args.data]
    for name in names:
        run_dataset(name, cv=args.cv, task=args.task, no_scratch=args.no_scratch)


if __name__ == "__main__":
    main()
