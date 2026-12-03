"""
Implementasi K-Nearest Neighbors (KNN) from scratch untuk klasifikasi dan regresi, hanya memakai library numPy.
Data yang masuk harus sudah dipreprocess (semuanya angka, tidak ada yang NaN, sudah di-scale).

Referensi: Slide kuliah IF3070 "KNN - Naive Bayes" (2026)
"""

import json
import numpy as np


class KNN:
    def __init__(self, k=5, metric="euclidean", p=2, weights="uniform",
                 task="classification", batch_size=128):
        # k = jumlah tetangga terdekat
        # metric = "euclidean", "manhattan", atau "minkowski" (pakai p)
        # weights = "uniform" (semua tetangga sama) atau "distance" (tetangga dekat lebih berpengaruh)
        # task = "classification" atau "regression"
        # batch_size = banyak data test yang dihitung jaraknya sekaligus
        if metric not in ["euclidean", "manhattan", "minkowski"]:
            raise ValueError("metric harus euclidean, manhattan, atau minkowski")
        if weights not in ["uniform", "distance"]:
            raise ValueError("weights harus uniform atau distance")
        if task not in ["classification", "regression"]:
            raise ValueError("task harus classification atau regression")

        self.k = k
        self.metric = metric
        self.p = p
        self.weights = weights
        self.task = task
        self.batch_size = batch_size

    def ubah_ke_array(self, X):
        # ubah input ke array angka dan pastiin gaada NaN
        X = np.array(X, dtype=float)
        if np.isnan(X).any():
            raise ValueError("X masih ada NaN, lakukan imputasi dulu saat preprocessing")
        return X

    def fit(self, X, y):
        self.X_train_ = self.ubah_ke_array(X)
        self.y_train_ = np.array(y)
        if self.k < 1 or self.k > len(self.X_train_):
            raise ValueError("k harus antara 1 dan jumlah data train")

        if self.task == "classification":
            self.classes_ = np.unique(self.y_train_)  # kelas unik, terurut dari yang terkecil
        else:
            self.y_train_ = self.y_train_.astype(float)
        return self

    def hitung_jarak(self, X_batch):
        # hasil: matriks (jumlah data batch, jumlah data train)
        # jarak[i][j] = jarak antara data batch ke-i dan data train ke-j
        if self.metric == "euclidean":
            # (a - b)^2 = a^2 + b^2 - 2ab, supaya bisa dihitung dengan perkalian matriks (lebih cepat)
            a_kuadrat = np.sum(X_batch ** 2, axis=1).reshape(-1, 1)
            b_kuadrat = np.sum(self.X_train_ ** 2, axis=1).reshape(1, -1)
            jarak_kuadrat = a_kuadrat + b_kuadrat - 2 * (X_batch @ self.X_train_.T)
            # bisa sedikit negatif karena pembulatan komputer, jadi dibuat minimal 0
            return np.sqrt(np.maximum(jarak_kuadrat, 0))

        # manhattan (p=1) dan minkowski: jumlahkan |selisih|^p untuk setiap fitur
        p = 1 if self.metric == "manhattan" else self.p
        jarak = np.zeros((len(X_batch), len(self.X_train_)))
        for j in range(self.X_train_.shape[1]):
            selisih = np.abs(X_batch[:, j].reshape(-1, 1) - self.X_train_[:, j].reshape(1, -1))
            jarak += selisih ** p
        return jarak ** (1 / p)

    def cari_tetangga(self, X_batch):
        # hasil: index dan jarak k tetangga terdekat, ukuran (jumlah data batch, k)
        jarak = self.hitung_jarak(X_batch)
        # kind="stable": kalau jaraknya sama, data train dengan index lebih kecil didahulukan
        idx_tetangga = np.argsort(jarak, axis=1, kind="stable")[:, :self.k]
        jarak_tetangga = np.take_along_axis(jarak, idx_tetangga, axis=1)
        return idx_tetangga, jarak_tetangga

    def hitung_bobot(self, jarak_tetangga):
        if self.weights == "uniform":
            return np.ones(jarak_tetangga.shape)

        # bobot = 1 / jarak
        # kalau ada tetangga dengan jarak 0 (data sama persis), hanya tetangga itu yang dipakai
        ada_jarak_nol = np.any(jarak_tetangga == 0, axis=1).reshape(-1, 1)
        with np.errstate(divide="ignore"):
            bobot = 1 / jarak_tetangga
        return np.where(ada_jarak_nol, (jarak_tetangga == 0).astype(float), bobot)

    def tetangga_dan_bobot(self, X):
        # proses data test per batch, lalu gabungkan hasilnya
        if not hasattr(self, "X_train_"):
            raise ValueError("Model belum di-fit")
        X = self.ubah_ke_array(X)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if X.shape[1] != self.X_train_.shape[1]:
            raise ValueError("Jumlah kolom X berbeda dengan data train")

        semua_idx, semua_bobot = [], []
        for awal in range(0, len(X), self.batch_size):
            idx_tetangga, jarak_tetangga = self.cari_tetangga(X[awal:awal + self.batch_size])
            semua_idx.append(idx_tetangga)
            semua_bobot.append(self.hitung_bobot(jarak_tetangga))
        return np.vstack(semua_idx), np.vstack(semua_bobot)

    def predict_proba(self, X):
        # probabilitas kelas = total bobot tetangga di kelas itu / total bobot semua tetangga
        # (kalau weights="uniform", sama dengan proporsi tetangga di kelas itu)
        if self.task != "classification":
            raise ValueError("predict_proba hanya untuk task classification")

        idx_tetangga, bobot = self.tetangga_dan_bobot(X)
        label_tetangga = self.y_train_[idx_tetangga]
        probabilitas = np.zeros((len(idx_tetangga), len(self.classes_)))
        for j in range(len(self.classes_)):
            probabilitas[:, j] = np.sum(bobot * (label_tetangga == self.classes_[j]), axis=1)
        return probabilitas / np.sum(bobot, axis=1).reshape(-1, 1)

    def predict(self, X):
        if self.task == "classification":
            # kelas dengan suara terbanyak; kalau seri, argmax memilih kelas dengan label terkecil
            probabilitas = self.predict_proba(X)
            return self.classes_[np.argmax(probabilitas, axis=1)]

        # regresi: rata-rata (berbobot) nilai target tetangga
        idx_tetangga, bobot = self.tetangga_dan_bobot(X)
        return np.sum(bobot * self.y_train_[idx_tetangga], axis=1) / np.sum(bobot, axis=1)

    def score(self, X, y):
        # klasifikasi: akurasi, regresi: R^2
        prediksi = self.predict(X)
        y = np.array(y)
        if self.task == "classification":
            return np.mean(prediksi == y)
        y = y.astype(float)
        return 1 - np.sum((y - prediksi) ** 2) / np.sum((y - np.mean(y)) ** 2)

    def save(self, path):
        data = {
            "k": self.k, "metric": self.metric, "p": self.p, "weights": self.weights,
            "task": self.task, "batch_size": self.batch_size,
            "X_train": self.X_train_.tolist(), "y_train": self.y_train_.tolist(),
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        model = cls(k=data["k"], metric=data["metric"], p=data["p"], weights=data["weights"],
                    task=data["task"], batch_size=data["batch_size"])
        return model.fit(data["X_train"], data["y_train"])


if __name__ == "__main__":
    # Contoh dari ppt edunex KNN (pg 11-12): data Brightness dan Saturation
    # Ngetesnya jalanin "python knn.py"
    X_contoh = [[40, 20], [50, 50], [60, 90], [10, 25], [70, 70], [60, 10], [25, 80]]
    y_contoh = ["Red", "Blue", "Blue", "Red", "Blue", "Red", "Blue"]
    data_baru = [[20, 35]]

    model = KNN(k=5).fit(X_contoh, y_contoh)
    jarak = model.hitung_jarak(np.array(data_baru, dtype=float))[0]
    print("Jarak data baru (20, 35) ke setiap data train:")
    for i in range(len(X_contoh)):
        print(f"  {X_contoh[i]} {y_contoh[i]:<5} -> {jarak[i]:.2f}")

    for k in [1, 3, 5]:
        model = KNN(k=k).fit(X_contoh, y_contoh)
        idx_tetangga, _ = model.cari_tetangga(np.array(data_baru, dtype=float))
        prediksi = model.predict(data_baru)[0]
        print(f"k={k}: tetangga = {[X_contoh[i] for i in idx_tetangga[0]]}, prediksi = {prediksi}, "
              f"probabilitas {model.classes_.tolist()} = {model.predict_proba(data_baru)[0].round(2).tolist()}")
        assert prediksi == "Red"

    # contoh regresi: prediksi = rata-rata nilai 2 tetangga terdekat
    model_regresi = KNN(k=2, task="regression").fit([[1], [2], [3], [10]], [10, 20, 30, 100])
    hasil_regresi = model_regresi.predict([[1.5]])[0]
    print(f"Regresi k=2: prediksi untuk x=1.5 adalah {hasil_regresi} (rata-rata dari 10 dan 20)")
    assert hasil_regresi == 15

    print("Semua contoh berhasil")
