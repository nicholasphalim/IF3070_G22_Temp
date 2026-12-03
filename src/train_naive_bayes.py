"""Pelatihan Naive Bayes from scratch untuk klasifikasi phishing.

Alur:
1. Baca data phishing hasil preprocessing bersama kelompok (phishing_train_clean.csv).
2. Tuning jumlah fitur teratas (N, diurutkan dari |korelasi dengan target|) dan jumlah bin diskretisasi
   dengan 5-fold stratified CV (metrik ROC AUC, sama dengan metrik Kaggle). Urutan fitur dan batas bin
   selalu dihitung dari bagian train saja di setiap fold, jadi bagian validasi tidak bocor.
3. Validasi hold-out 80/20 dengan parameter terbaik (accuracy, precision, recall, F1, ROC AUC).
4. Latih ulang di seluruh data train, simpan model, lalu muat kembali untuk memastikan hasilnya sama.
5. Graf hubungan fitur dan variabel kelas (bonus Naive Bayes).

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

from diskretisasi import Diskretisasi
from naive_bayes import NaiveBayes

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data phising")
OUTPUT_DIR = os.path.join(ROOT, "output")
SEED = 42
PILIHAN_N = [5, 10, 15, 20, 30, 40, 60, 77]
PILIHAN_BIN = [5, 10, 20, 30, 50]
BATAS_KORELASI_ANTARFITUR = 0.5


def korelasi(X, y):
    X_tengah = X - X.mean(axis=0)
    y_tengah = y - y.mean()
    bawah = np.sqrt(np.sum(X_tengah ** 2, axis=0) * np.sum(y_tengah ** 2))
    return np.divide(X_tengah.T @ y_tengah, bawah, out=np.zeros(X.shape[1]), where=bawah > 0)


def urutkan_fitur(X, y):
    return np.argsort(-np.abs(korelasi(X, y.astype(float))), kind="stable")


def latih(X_train, y_train, jumlah_fitur, jumlah_bin):
    fitur = urutkan_fitur(X_train, y_train)[:jumlah_fitur]
    disk = Diskretisasi(jumlah_bin)
    disk.fit(X_train[:, fitur])
    model = NaiveBayes(alpha=1)
    model.fit(disk.transform(X_train[:, fitur]).tolist(), list(y_train))
    model.fitur_ = fitur
    model.diskretisasi_ = disk
    return model


def peluang_kelas_1(model, X):
    proba = model.predict_proba(model.diskretisasi_.transform(X[:, model.fitur_]).tolist())
    return np.array([p[model.kelas_.index(1)] for p in proba])


def tuning(X, y):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    baris = []
    for n in PILIHAN_N:
        for b in PILIHAN_BIN:
            auc = []
            for tr, va in skf.split(X, y):
                model = latih(X[tr], y[tr], n, b)
                auc.append(roc_auc_score(y[va], peluang_kelas_1(model, X[va])))
            baris.append({"jumlah_fitur": n, "jumlah_bin": b, "auc_mean": np.mean(auc), "auc_std": np.std(auc)})
            print(f"N={n:2d} bin={b:2d}  AUC={np.mean(auc):.4f} +- {np.std(auc):.4f}")
    return pd.DataFrame(baris)


def validasi(X, y, n, b):
    X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    model = latih(X_tr, y_tr, n, b)
    proba = peluang_kelas_1(model, X_va)
    pred = (proba >= 0.5).astype(int)
    return {
        "jumlah_fitur": n,
        "jumlah_bin": b,
        "accuracy": accuracy_score(y_va, pred),
        "precision": precision_score(y_va, pred),
        "recall": recall_score(y_va, pred),
        "f1": f1_score(y_va, pred),
        "roc_auc": roc_auc_score(y_va, proba),
    }


def graf_fitur_kelas(X, y, nama_fitur, path):
    # Struktur Naive Bayes sebagai Bayesian network: panah dari kelas ke setiap fitur
    # (tebal panah = |korelasi fitur dengan target|). Garis putus-putus antarfitur menandai pasangan
    # dengan |korelasi| > BATAS_KORELASI_ANTARFITUR, yaitu hubungan yang diabaikan asumsi independensi NB.
    n = len(nama_fitur)
    kor_target = np.abs(korelasi(X, y.astype(float)))
    kor_fitur = np.abs(np.corrcoef(X, rowvar=False))
    sudut = np.linspace(0, 2 * np.pi, n, endpoint=False)
    posisi = np.column_stack([np.cos(sudut), np.sin(sudut)])

    fig, ax = plt.subplots(figsize=(11, 11))
    for i in range(n):
        for j in range(i + 1, n):
            if kor_fitur[i, j] > BATAS_KORELASI_ANTARFITUR:
                ax.plot(*posisi[[i, j]].T, linestyle="--", color="gray", linewidth=0.8, zorder=1)
    for i in range(n):
        ax.annotate("", xy=posisi[i] * 0.93, xytext=(0, 0), zorder=2,
                    arrowprops=dict(arrowstyle="-|>", color="tab:blue", lw=1 + 8 * kor_target[i]))
        ax.text(*(posisi[i] * 1.03), f"{nama_fitur[i]}\n({kor_target[i]:.2f})", fontsize=8,
                ha="left" if posisi[i, 0] >= 0 else "right", va="center", zorder=3,
                bbox=dict(boxstyle="round", facecolor="white", edgecolor="tab:blue"))
    ax.text(0, 0, "target\n(phishing?)", fontsize=11, ha="center", va="center", zorder=4,
            bbox=dict(boxstyle="round", facecolor="tab:orange", edgecolor="black"))
    ax.set_xlim(-1.8, 1.8)
    ax.set_ylim(-1.4, 1.4)
    ax.axis("off")
    ax.set_title("Graf Naive Bayes: kelas -> fitur (angka = |korelasi dengan target|)\n"
                 f"garis putus-putus: |korelasi antarfitur| > {BATAS_KORELASI_ANTARFITUR}")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    train = pd.read_csv(os.path.join(DATA_DIR, "phishing_train_clean.csv"), dtype={"id": str})
    kolom_semua = [c for c in train.columns if c not in ["id", "target"]]
    X = train[kolom_semua].to_numpy(dtype=float)
    y = train["target"].to_numpy()

    hasil_tuning = tuning(X, y)
    terbaik = hasil_tuning.loc[hasil_tuning["auc_mean"].idxmax()]
    n, b = int(terbaik["jumlah_fitur"]), int(terbaik["jumlah_bin"])
    print(f"Terbaik: N={n}, bin={b}, AUC CV={terbaik['auc_mean']:.4f}")

    print(json.dumps(validasi(X, y, n, b), indent=2))

    model = latih(X, y, n, b)
    model.kolom_ = [kolom_semua[j] for j in model.fitur_]
    print("Fitur terpilih:", model.kolom_)
    path_model = os.path.join(OUTPUT_DIR, "naive_bayes.pkl")
    model.save(path_model)

    dimuat = NaiveBayes.load(path_model)
    assert np.array_equal(peluang_kelas_1(dimuat, X), peluang_kelas_1(model, X))
    print("Model dimuat ulang, prediksi sama")

    graf_fitur_kelas(X[:, model.fitur_], y, model.kolom_, os.path.join(OUTPUT_DIR, "naive_bayes_graf.png"))
    print("Disimpan: naive_bayes.pkl, naive_bayes_graf.png")


if __name__ == "__main__":
    main()
