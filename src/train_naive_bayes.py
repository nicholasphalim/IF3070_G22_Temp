"""Pelatihan Naive Bayes from scratch untuk klasifikasi phishing.

Alur:
1. Baca data phishing hasil preprocessing (*_selected.csv, kolom fitur terurut dari korelasi terbesar).
2. Tuning jumlah fitur teratas (N) dan jumlah bin diskretisasi dengan 5-fold stratified CV (metrik ROC AUC,
   sama dengan metrik Kaggle).
3. Validasi hold-out 80/20 dengan parameter terbaik, dibandingkan dengan CategoricalNB scikit-learn.
4. Latih ulang di seluruh data train, simpan model, lalu buat submission Kaggle (peluang kelas 1).
5. Grafik hubungan fitur-kelas: P(bin | kelas) untuk setiap fitur terpilih.

Cara menjalankan (dari root repo):
    python src/train_naive_bayes.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.naive_bayes import CategoricalNB

from diskretisasi import Diskretisasi
from naive_bayes import NaiveBayes

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data phising")
OUTPUT_DIR = os.path.join(ROOT, "output")
SEED = 42
PILIHAN_N = [5, 10, 15, 20, 30, 40, 60]
PILIHAN_BIN = [5, 10, 20, 30, 50]


def latih(X_train, y_train, jumlah_bin):
    disk = Diskretisasi(jumlah_bin)
    disk.fit(X_train)
    model = NaiveBayes(alpha=1)
    model.fit(disk.transform(X_train).tolist(), list(y_train))
    model.diskretisasi_ = disk
    return model


def peluang_kelas_1(model, X):
    proba = model.predict_proba(model.diskretisasi_.transform(X).tolist())
    return np.array([p[model.kelas_.index(1)] for p in proba])


def tuning(X, y):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    baris = []
    for n in PILIHAN_N:
        for b in PILIHAN_BIN:
            auc = []
            for tr, va in skf.split(X, y):
                model = latih(X[tr][:, :n], y[tr], b)
                auc.append(roc_auc_score(y[va], peluang_kelas_1(model, X[va][:, :n])))
            baris.append({"jumlah_fitur": n, "jumlah_bin": b, "auc_mean": np.mean(auc), "auc_std": np.std(auc)})
            print(f"N={n:2d} bin={b:2d}  AUC={np.mean(auc):.4f} +- {np.std(auc):.4f}")
    return pd.DataFrame(baris)


def validasi(X, y, n, b):
    X_tr, X_va, y_tr, y_va = train_test_split(X[:, :n], y, test_size=0.2, stratify=y, random_state=SEED)
    model = latih(X_tr, y_tr, b)
    proba = peluang_kelas_1(model, X_va)
    pred = (proba >= 0.5).astype(int)

    # Pembanding scikit-learn pada bin yang sama. Kode kategori dibuat dari gabungan bin train+val
    # hanya agar CategoricalNB bisa membaca kategori yang tidak muncul di train.
    bin_tr, bin_va = model.diskretisasi_.transform(X_tr), model.diskretisasi_.transform(X_va)
    semua = np.vstack([bin_tr, bin_va])
    kode = np.column_stack([np.unique(semua[:, j], return_inverse=True)[1] for j in range(semua.shape[1])])
    sk = CategoricalNB(alpha=1, min_categories=kode.max(axis=0) + 1).fit(kode[:len(y_tr)], y_tr)
    sk_proba = sk.predict_proba(kode[len(y_tr):])[:, 1]

    return {
        "jumlah_fitur": n,
        "jumlah_bin": b,
        "scratch": {
            "accuracy": accuracy_score(y_va, pred),
            "precision": precision_score(y_va, pred),
            "recall": recall_score(y_va, pred),
            "f1": f1_score(y_va, pred),
            "roc_auc": roc_auc_score(y_va, proba),
        },
        "sklearn_CategoricalNB": {
            "accuracy": accuracy_score(y_va, (sk_proba >= 0.5).astype(int)),
            "roc_auc": roc_auc_score(y_va, sk_proba),
        },
        "selisih_peluang_maks": float(np.max(np.abs(proba - sk_proba))),
    }


def grafik_fitur_kelas(model, kolom, path):
    n = len(kolom)
    lebar = 5
    tinggi = (n + lebar - 1) // lebar
    fig, axes = plt.subplots(tinggi, lebar, figsize=(4 * lebar, 3 * tinggi), squeeze=False)
    for i, nama in enumerate(kolom):
        ax = axes[i // lebar][i % lebar]
        nilai = sorted(set(model.likelihood_[i][0]) | set(model.likelihood_[i][1]))
        x = np.arange(len(nilai))
        for geser, v, label in [(-0.2, 0, "legit (0)"), (0.2, 1, "phishing (1)")]:
            p = [model.likelihood_[i][v].get(a, model.cadangan_[i][v]) for a in nilai]
            ax.bar(x + geser, p, width=0.4, label=label)
        ax.set_title(nama, fontsize=9)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{a:g}" for a in nilai], fontsize=6, rotation=90)
        ax.set_ylabel("P(nilai | kelas)", fontsize=7)
    for j in range(n, tinggi * lebar):
        axes[j // lebar][j % lebar].axis("off")
    axes[0][0].legend(fontsize=7)
    fig.suptitle("Naive Bayes: P(bin fitur | kelas) untuk setiap fitur terpilih")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    train = pd.read_csv(os.path.join(DATA_DIR, "phishing_train_selected.csv"), dtype={"id": str})
    test = pd.read_csv(os.path.join(DATA_DIR, "phishing_test_selected.csv"), dtype={"id": str})
    kolom_semua = [c for c in train.columns if c not in ["id", "target"]]
    X = train[kolom_semua].to_numpy(dtype=float)
    y = train["target"].to_numpy()

    hasil_tuning = tuning(X, y)
    hasil_tuning.to_csv(os.path.join(OUTPUT_DIR, "naive_bayes_tuning.csv"), index=False)
    terbaik = hasil_tuning.loc[hasil_tuning["auc_mean"].idxmax()]
    n, b = int(terbaik["jumlah_fitur"]), int(terbaik["jumlah_bin"])
    print(f"Terbaik: N={n}, bin={b}, AUC CV={terbaik['auc_mean']:.4f}")

    hasil_validasi = validasi(X, y, n, b)
    with open(os.path.join(OUTPUT_DIR, "naive_bayes_validasi.json"), "w", encoding="utf-8") as f:
        json.dump(hasil_validasi, f, indent=2)
    print(json.dumps(hasil_validasi, indent=2))

    kolom = kolom_semua[:n]
    model = latih(X[:, :n], y, b)
    model.kolom_ = kolom
    path_model = os.path.join(OUTPUT_DIR, "naive_bayes.pkl")
    model.save(path_model)

    dimuat = NaiveBayes.load(path_model)
    X_test = test[dimuat.kolom_].to_numpy(dtype=float)
    proba_test = peluang_kelas_1(dimuat, X_test)
    assert np.array_equal(proba_test, peluang_kelas_1(model, X_test))
    pd.DataFrame({"id": test["id"], "target": proba_test}).to_csv(
        os.path.join(OUTPUT_DIR, "submission_naive_bayes.csv"), index=False)

    grafik_fitur_kelas(model, kolom, os.path.join(OUTPUT_DIR, "naive_bayes_fitur_kelas.png"))
    print("Disimpan: naive_bayes_tuning.csv, naive_bayes_validasi.json, naive_bayes.pkl, "
          "submission_naive_bayes.csv, naive_bayes_fitur_kelas.png")


if __name__ == "__main__":
    main()
