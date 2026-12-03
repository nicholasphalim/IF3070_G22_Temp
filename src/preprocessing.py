"""
Preprocessing utama (dipakai bersama oleh semua model) untuk data phishing dan data bola.
Hanya memakai NumPy dan pandas.

Semua statistik (median, mean, std, kategori, kolom yang dibuang) dihitung dari data train
lewat fit(), lalu diterapkan ke data apa pun (train, validasi, test) lewat transform().
Data train dan test tidak pernah digabung.

Tahap (sesuai spesifikasi):
1. Data Cleaning
   - data tidak valid  : phishing -> nilai -1 (tidak diketahui) di usia_domain dan
                         durasi_registrasi_domain dijadikan missing
                         bola -> level_liga dibulatkan ke 1-4, posisi kosong dengan atribut
                         kiper tinggi diisi "Kiper", pemain tanpa kontrak (nilai_pasar = 0 dan
                         gaji = 0) diberi klausul_pelepasan = 0
   - missing values    : numerik diisi median train, kategori diisi "missing"
   - duplikat          : dicek di data train (hapus_duplikat), baris test tidak pernah dibuang
2. Data Transformation
   - kolom yang sangat miring (skewed) diubah dengan log1p
   - encoding one-hot untuk kolom kategori (bola)
   - standarisasi z-score untuk kolom numerik
   - imbalance: target phishing sudah seimbang, jadi tidak ada resampling
3. Feature Selection
   - buang kolom konstan
   - buang kolom yang hampir identik dengan kolom lain (|korelasi| > 0.99)
     (batas dibuat ketat karena korelasi tinggi di seluruh data bisa menyesatkan: atribut kiper
     berkorelasi > 0.95 satu sama lain karena perbedaan kiper vs bukan kiper, padahal di antara
     kiper sendiri atribut itu berbeda dan sangat menentukan rating)
   - buang kolom yang hampir tidak berhubungan dengan target (|korelasi dengan target| < 0.01)
     (batas dibuat kecil supaya aman untuk semua model; korelasi hanya mengukur hubungan linear,
     jadi fitur yang berguna untuk decision tree bisa ikut terbuang kalau batasnya besar)
4. Dimensionality Reduction: class PCA tersedia, tapi tidak dipakai di data utama
   karena hasil validasi lebih buruk (KNN k=11 manhattan distance: phishing AUC 0.9817 -> 0.9672,
   bola RMSE 1.252 -> 1.639)

Referensi: Slide kuliah IF3070 "Data Preparation" (2026)

Cara menjalankan (dari folder src):
    python preprocessing.py
"""

import json
import os

import numpy as np
import pandas as pd

BATAS_KORELASI_REDUNDAN = 0.99
BATAS_KORELASI_TARGET = 0.01


class Preprocessing:
    def __init__(self, dataset):
        # dataset = "phishing" atau "bola"
        if dataset not in ["phishing", "bola"]:
            raise ValueError("dataset harus phishing atau bola")
        self.dataset = dataset

    # ------------------------------------------------------------- data cleaning
    def perbaiki_data(self, data):
        # memperbaiki data yang tidak valid; aturan tetap, tidak memakai statistik data
        data = data.copy()

        if self.dataset == "phishing":
            # -1 artinya "tidak diketahui", jadi dianggap missing
            for kolom in ["usia_domain", "durasi_registrasi_domain"]:
                data.loc[data[kolom] == -1, kolom] = np.nan

        else:
            # level liga seharusnya bilangan bulat 1-4, tapi ada noise desimal
            data["level_liga"] = data["level_liga"].round().clip(1, 4)

            # posisi kosong, tapi nilai tengah atribut kiper tinggi -> kiper
            # (di data train, semua kiper punya nilai tengah >= 45, pemain lain hampir semua <= 14)
            kolom_kiper = [c for c in data.columns if c.startswith("kiper_")]
            nilai_tengah_kiper = data[kolom_kiper].median(axis=1)
            data.loc[data["posisi_utama"].isna() & (nilai_tengah_kiper > 40), "posisi_utama"] = "Kiper"

            # pemain tanpa kontrak (nilai pasar dan gaji 0) tidak punya klausul pelepasan
            tanpa_kontrak = (data["nilai_pasar"] == 0) & (data["gaji"] == 0)
            data.loc[tanpa_kontrak & data["klausul_pelepasan"].isna(), "klausul_pelepasan"] = 0

        return data

    @staticmethod
    def hapus_duplikat(data_train):
        # hanya untuk data train; baris test tidak boleh dibuang karena semua id wajib ada di submisi
        kolom_fitur = [c for c in data_train.columns if c != "id"]
        duplikat = data_train.duplicated(subset=kolom_fitur)
        print(f"Baris duplikat di data train: {int(duplikat.sum())}")
        return data_train[~duplikat].reset_index(drop=True)

    # -------------------------------------------------------------------- fit
    def fit(self, data_train):
        data = self.perbaiki_data(data_train)
        fitur = [c for c in data.columns if c not in ["id", "target"]]

        self.kolom_kategori_ = [c for c in fitur if not pd.api.types.is_numeric_dtype(data[c])]
        self.kolom_numerik_ = [c for c in fitur if c not in self.kolom_kategori_]

        # missing values: median untuk numerik
        self.median_ = {c: float(data[c].median()) for c in self.kolom_numerik_}

        # kolom yang sangat miring diubah dengan log1p
        if self.dataset == "bola":
            # kolom uang; atribut kiper tidak di-log karena miringnya akibat dua kelompok (kiper/bukan)
            self.kolom_log_ = ["nilai_pasar", "gaji", "klausul_pelepasan"]
        else:
            # kolom hitungan: tidak negatif, punya lebih dari 2 nilai, dan skewness > 1
            self.kolom_log_ = []
            for c in self.kolom_numerik_:
                kolom = data[c].dropna()
                if kolom.min() >= 0 and kolom.nunique() > 2 and kolom.skew() > 1:
                    self.kolom_log_.append(c)

        # kategori yang ada di data train (ditambah "missing")
        self.kategori_ = {}
        for c in self.kolom_kategori_:
            self.kategori_[c] = sorted(data[c].fillna("missing").unique().tolist())

        # mean dan std untuk standarisasi (dihitung setelah imputasi dan log)
        numerik = self.isi_dan_log(data)
        self.mean_ = {c: float(numerik[c].mean()) for c in self.kolom_numerik_}
        self.std_ = {c: float(numerik[c].std()) for c in self.kolom_numerik_}

        # feature selection: buang kolom konstan dan kolom redundan
        self.kolom_dibuang_ = []
        hasil = self.ubah_ke_tabel(data)
        self.kolom_dibuang_ = self.cari_kolom_dibuang(hasil, data_train["target"].to_numpy(dtype=float))
        return self

    # -------------------------------------------------------------- transform
    def isi_dan_log(self, data):
        numerik = data[self.kolom_numerik_].astype(float).copy()
        for c in self.kolom_numerik_:
            numerik[c] = numerik[c].fillna(self.median_[c])
        for c in self.kolom_log_:
            numerik[c] = np.log1p(numerik[c])
        return numerik

    def ubah_ke_tabel(self, data):
        # data yang sudah diperbaiki -> tabel angka (imputasi, log, standarisasi, one-hot)
        numerik = self.isi_dan_log(data)
        for c in self.kolom_numerik_:
            if self.std_[c] > 0:
                numerik[c] = (numerik[c] - self.mean_[c]) / self.std_[c]
            else:
                numerik[c] = 0.0

        # one-hot: kategori yang tidak pernah muncul di train menjadi 0 di semua kolom
        bagian = [numerik]
        for c in self.kolom_kategori_:
            nilai = data[c].fillna("missing")
            one_hot = pd.DataFrame({f"{c}={k}": (nilai == k).astype(float) for k in self.kategori_[c]},
                                   index=data.index)
            bagian.append(one_hot)

        tabel = pd.concat(bagian, axis=1)
        return tabel.drop(columns=self.kolom_dibuang_)

    def transform(self, data):
        data = self.perbaiki_data(data)
        hasil = self.ubah_ke_tabel(data)
        hasil.insert(0, "id", data["id"].to_numpy())
        if "target" in data.columns:
            hasil["target"] = data["target"].to_numpy()
        return hasil.reset_index(drop=True)

    def fit_transform(self, data_train):
        return self.fit(data_train).transform(data_train)

    # ------------------------------------------------------- feature selection
    @staticmethod
    def cari_kolom_dibuang(tabel, y):
        nama_kolom = list(tabel.columns)
        X = tabel.to_numpy(dtype=float)

        # kolom konstan
        konstan = [j for j in range(X.shape[1]) if np.std(X[:, j]) == 0]
        dipakai = [j for j in range(X.shape[1]) if j not in konstan]

        # korelasi setiap kolom dengan target (untuk memilih kolom mana yang dipertahankan)
        X_tengah = X[:, dipakai] - X[:, dipakai].mean(axis=0)
        y_tengah = y - y.mean()
        korelasi_target = np.abs(X_tengah.T @ y_tengah) / (
            np.sqrt(np.sum(X_tengah ** 2, axis=0)) * np.sqrt(np.sum(y_tengah ** 2)))

        # kolom redundan: dari pasangan dengan |korelasi| > batas, buang yang korelasinya ke target lebih kecil
        matriks_korelasi = np.abs(np.corrcoef(X[:, dipakai], rowvar=False))
        redundan = set()
        for a in range(len(dipakai)):
            for b in range(a + 1, len(dipakai)):
                if a in redundan or b in redundan:
                    continue
                if matriks_korelasi[a][b] > BATAS_KORELASI_REDUNDAN:
                    if korelasi_target[a] >= korelasi_target[b]:
                        redundan.add(b)
                    else:
                        redundan.add(a)

        # kolom yang hampir tidak berhubungan dengan target
        tidak_relevan = [i for i in range(len(dipakai))
                         if i not in redundan and korelasi_target[i] < BATAS_KORELASI_TARGET]

        dibuang = konstan + [dipakai[i] for i in sorted(redundan)] + [dipakai[i] for i in tidak_relevan]
        return [nama_kolom[j] for j in sorted(dibuang)]

    # ------------------------------------------------------------- save / load
    def save(self, path):
        data = {
            "dataset": self.dataset,
            "kolom_numerik": self.kolom_numerik_,
            "kolom_kategori": self.kolom_kategori_,
            "median": self.median_,
            "kolom_log": self.kolom_log_,
            "mean": self.mean_,
            "std": self.std_,
            "kategori": self.kategori_,
            "kolom_dibuang": self.kolom_dibuang_,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        prep = cls(data["dataset"])
        prep.kolom_numerik_ = data["kolom_numerik"]
        prep.kolom_kategori_ = data["kolom_kategori"]
        prep.median_ = data["median"]
        prep.kolom_log_ = data["kolom_log"]
        prep.mean_ = data["mean"]
        prep.std_ = data["std"]
        prep.kategori_ = data["kategori"]
        prep.kolom_dibuang_ = data["kolom_dibuang"]
        return prep


class PCA:
    # Principal Component Analysis from scratch (untuk tahap Dimensionality Reduction)
    def __init__(self, persen_variansi=0.95):
        self.persen_variansi = persen_variansi

    def fit(self, X):
        X = np.array(X, dtype=float)
        self.rata_rata_ = X.mean(axis=0)
        X_tengah = X - self.rata_rata_

        # matriks kovarians lalu cari eigenvalue dan eigenvector-nya
        kovarians = (X_tengah.T @ X_tengah) / (len(X) - 1)
        nilai_eigen, vektor_eigen = np.linalg.eigh(kovarians)

        # eigh mengurutkan dari kecil ke besar, jadi dibalik
        urutan = np.argsort(nilai_eigen)[::-1]
        nilai_eigen = np.maximum(nilai_eigen[urutan], 0)
        vektor_eigen = vektor_eigen[:, urutan]

        # tanda vektor eigen bisa terbalik (+/-), dibuat konsisten supaya hasil reproducible:
        # elemen dengan nilai mutlak terbesar dibuat positif
        for i in range(vektor_eigen.shape[1]):
            if vektor_eigen[np.argmax(np.abs(vektor_eigen[:, i])), i] < 0:
                vektor_eigen[:, i] = -vektor_eigen[:, i]

        # ambil komponen sampai variansi kumulatif mencapai persen_variansi
        rasio = nilai_eigen / np.sum(nilai_eigen)
        jumlah_komponen = int(np.searchsorted(np.cumsum(rasio), self.persen_variansi) + 1)
        self.komponen_ = vektor_eigen[:, :jumlah_komponen]
        self.rasio_variansi_ = rasio[:jumlah_komponen]
        return self

    def transform(self, X):
        return (np.array(X, dtype=float) - self.rata_rata_) @ self.komponen_

    def fit_transform(self, X):
        return self.fit(X).transform(X)


if __name__ == "__main__":
    ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    OUTPUT = os.path.join(ROOT, "output")
    os.makedirs(OUTPUT, exist_ok=True)

    for dataset, folder in [("phishing", "data phising"), ("bola", "data bola")]:
        print(f"===== {dataset} =====")
        folder = os.path.join(ROOT, folder)
        data_train = pd.read_csv(os.path.join(folder, "train.csv"), dtype={"id": str})
        data_test = pd.read_csv(os.path.join(folder, "test.csv"), dtype={"id": str})

        data_train = Preprocessing.hapus_duplikat(data_train)
        prep = Preprocessing(dataset).fit(data_train)
        hasil_train = prep.transform(data_train)
        hasil_test = prep.transform(data_test)

        print(f"Kolom di-log: {prep.kolom_log_}")
        print(f"Kolom dibuang (konstan/redundan/tidak relevan): {prep.kolom_dibuang_}")
        print(f"Ukuran akhir: train {hasil_train.shape}, test {hasil_test.shape}")

        hasil_train.to_csv(os.path.join(folder, f"{dataset}_train_clean.csv"), index=False)
        hasil_test.to_csv(os.path.join(folder, f"{dataset}_test_clean.csv"), index=False)
        prep.save(os.path.join(OUTPUT, f"preprocessing_{dataset}.json"))
        print(f"Disimpan: {dataset}_train_clean.csv, {dataset}_test_clean.csv, "
              f"output/preprocessing_{dataset}.json\n")
