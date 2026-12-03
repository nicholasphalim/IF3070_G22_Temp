"""Latih KNN from scratch pada data phishing (klasifikasi) dan data bola (regresi),
bandingkan dengan scikit-learn, simpan model, dan buat file submisi Kaggle.
Data mentah (train.csv dan test.csv) diproses dengan src/preprocessing.py.

Cara menjalankan (dari folder src):
    python train_knn.py            # dua-duanya
    python train_knn.py phishing   # klasifikasi saja
    python train_knn.py bola       # regresi saja
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor

from knn import KNN
from preprocessing import Preprocessing

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT = os.path.join(ROOT, "output")
os.makedirs(OUTPUT, exist_ok=True)

# lokasi data mentah dari Kaggle
FOLDER_PHISHING = os.path.join(ROOT, "data phising")
FOLDER_BOLA = os.path.join(ROOT, "data bola")

# kombinasi hyperparameter yang dicoba
# k genap juga dicoba karena k tidak harus ganjil (materi kuliah: "Myth: K value should be an odd-number")
DAFTAR_K = [5, 10, 11, 20, 21, 31]
DAFTAR_METRIC = ["euclidean", "manhattan"]
DAFTAR_WEIGHTS = ["uniform", "distance"]


def ambil_fitur(data):
    X = data.drop(columns=["id", "target"], errors="ignore").to_numpy(dtype=float)
    y = data["target"].to_numpy() if "target" in data.columns else None
    return X, y


def siapkan_data(dataset, folder, klasifikasi):
    # Split dulu, baru preprocessing. Preprocessing di-fit di bagian train (80%) saja,
    # supaya data validasi benar-benar belum pernah "dilihat".
    data_train = pd.read_csv(os.path.join(folder, "train.csv"), dtype={"id": str})
    data_test = pd.read_csv(os.path.join(folder, "test.csv"), dtype={"id": str})
    data_train = Preprocessing.hapus_duplikat(data_train)

    stratify = data_train["target"] if klasifikasi else None
    bagian_train, bagian_val = train_test_split(data_train, test_size=0.2, random_state=42, stratify=stratify)
    prep_split = Preprocessing(dataset).fit(bagian_train)
    X_train, y_train = ambil_fitur(prep_split.transform(bagian_train))
    X_val, y_val = ambil_fitur(prep_split.transform(bagian_val))

    # untuk model final: preprocessing di-fit ulang di seluruh data train, lalu diterapkan ke test
    prep_final = Preprocessing(dataset).fit(data_train)
    X, y = ambil_fitur(prep_final.transform(data_train))
    X_test, _ = ambil_fitur(prep_final.transform(data_test))
    prep_final.save(os.path.join(OUTPUT, f"preprocessing_{dataset}.json"))

    return X_train, X_val, y_train, y_val, X, y, X_test, data_test["id"]


def nilai_p(metric):
    # scikit-learn memakai minkowski: p=2 sama dengan euclidean, p=1 sama dengan manhattan
    if metric == "euclidean":
        return 2
    return 1


def evaluasi_klasifikasi(y_asli, y_prediksi, probabilitas_kelas_1):
    return {
        "auc": roc_auc_score(y_asli, probabilitas_kelas_1),
        "akurasi": accuracy_score(y_asli, y_prediksi),
        "presisi": precision_score(y_asli, y_prediksi),
        "recall": recall_score(y_asli, y_prediksi),
        "f1": f1_score(y_asli, y_prediksi),
    }


def evaluasi_regresi(y_asli, y_prediksi):
    return {
        "mae": mean_absolute_error(y_asli, y_prediksi),
        "rmse": np.sqrt(mean_squared_error(y_asli, y_prediksi)),
        "r2": r2_score(y_asli, y_prediksi),
    }


def jalankan_phishing():
    print("===== KNN klasifikasi (phishing) =====")
    X_train, X_val, y_train, y_val, X, y, X_test, id_test = siapkan_data("phishing", FOLDER_PHISHING, True)

    # grid search, parameter terbaik dipilih berdasarkan AUC (metrik leaderboard Kaggle klasifikasi)
    terbaik = None
    for k in DAFTAR_K:
        for metric in DAFTAR_METRIC:
            for weights in DAFTAR_WEIGHTS:
                model = KNN(k=k, metric=metric, weights=weights).fit(X_train, y_train)
                probabilitas = model.predict_proba(X_val)
                y_prediksi = model.classes_[np.argmax(probabilitas, axis=1)]
                hasil = evaluasi_klasifikasi(y_val, y_prediksi, probabilitas[:, 1])
                print(f"k={k} metric={metric} weights={weights} -> auc={hasil['auc']:.4f} f1={hasil['f1']:.4f}")

                if terbaik is None or hasil["auc"] > terbaik["hasil"]["auc"]:
                    terbaik = {"k": k, "metric": metric, "weights": weights, "hasil": hasil}

    k, metric, weights = terbaik["k"], terbaik["metric"], terbaik["weights"]
    print(f"\nParameter terbaik: k={k}, metric={metric}, weights={weights}")

    # pembanding scikit-learn dengan parameter yang sama
    model_sklearn = KNeighborsClassifier(n_neighbors=k, p=nilai_p(metric), weights=weights,
                                         algorithm="brute").fit(X_train, y_train)
    hasil_sklearn = evaluasi_klasifikasi(y_val, model_sklearn.predict(X_val),
                                         model_sklearn.predict_proba(X_val)[:, 1])

    print("\n                auc     akurasi presisi recall  f1")
    for nama, hasil in [("from scratch", terbaik["hasil"]), ("scikit-learn", hasil_sklearn)]:
        print(f"{nama:<15} {hasil['auc']:.4f}  {hasil['akurasi']:.4f}  {hasil['presisi']:.4f}  "
              f"{hasil['recall']:.4f}  {hasil['f1']:.4f}")

    # latih ulang di seluruh data train, simpan model, dan buat submisi
    model_final = KNN(k=k, metric=metric, weights=weights).fit(X, y)
    model_final.save(os.path.join(OUTPUT, "knn_phishing.json"))
    kolom_kelas_1 = list(model_final.classes_).index(1)
    probabilitas_test = model_final.predict_proba(X_test)[:, kolom_kelas_1]
    pd.DataFrame({"id": id_test, "target": probabilitas_test}).to_csv(
        os.path.join(OUTPUT, "submission_knn_phishing.csv"), index=False)
    print("Model disimpan ke output/knn_phishing.json, submisi ke output/submission_knn_phishing.csv\n")


def jalankan_bola():
    print("===== KNN regresi (bola) =====")
    X_train, X_val, y_train, y_val, X, y, X_test, id_test = siapkan_data("bola", FOLDER_BOLA, False)
    y_train, y_val, y = y_train.astype(float), y_val.astype(float), y.astype(float)

    # grid search, parameter terbaik dipilih berdasarkan RMSE (metrik leaderboard Kaggle regresi)
    terbaik = None
    for k in DAFTAR_K:
        for metric in DAFTAR_METRIC:
            for weights in DAFTAR_WEIGHTS:
                model = KNN(k=k, metric=metric, weights=weights, task="regression").fit(X_train, y_train)
                hasil = evaluasi_regresi(y_val, model.predict(X_val))
                print(f"k={k} metric={metric} weights={weights} -> rmse={hasil['rmse']:.4f} r2={hasil['r2']:.4f}")

                if terbaik is None or hasil["rmse"] < terbaik["hasil"]["rmse"]:
                    terbaik = {"k": k, "metric": metric, "weights": weights, "hasil": hasil}

    k, metric, weights = terbaik["k"], terbaik["metric"], terbaik["weights"]
    print(f"\nParameter terbaik: k={k}, metric={metric}, weights={weights}")

    model_sklearn = KNeighborsRegressor(n_neighbors=k, p=nilai_p(metric), weights=weights,
                                        algorithm="brute").fit(X_train, y_train)
    hasil_sklearn = evaluasi_regresi(y_val, model_sklearn.predict(X_val))

    print("\n                mae     rmse    r2")
    for nama, hasil in [("from scratch", terbaik["hasil"]), ("scikit-learn", hasil_sklearn)]:
        print(f"{nama:<15} {hasil['mae']:.4f}  {hasil['rmse']:.4f}  {hasil['r2']:.4f}")

    model_final = KNN(k=k, metric=metric, weights=weights, task="regression").fit(X, y)
    model_final.save(os.path.join(OUTPUT, "knn_bola.json"))
    pd.DataFrame({"id": id_test, "target": model_final.predict(X_test)}).to_csv(
        os.path.join(OUTPUT, "submission_knn_bola.csv"), index=False)
    print("Model disimpan ke output/knn_bola.json, submisi ke output/submission_knn_bola.csv\n")


if __name__ == "__main__":
    pilihan = "semua"
    if len(sys.argv) > 1:
        pilihan = sys.argv[1]

    if pilihan in ["phishing", "semua"]:
        jalankan_phishing()
    if pilihan in ["bola", "semua"]:
        jalankan_bola()
