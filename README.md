## IF3070_G22_Temp

Tugas Besar 2 IF3070 Dasar Inteligensi Artifisial: implementasi algoritma pembelajaran mesin from scratch
(DTL, KNN/Logistic Regression, Naive Bayes, Linear Regression) dan perbandingannya dengan scikit-learn pada dua dataset:

- **Klasifikasi** situs phishing
- **Regresi** rating pemain sepak bola

## Struktur Repository

| Folder | Isi |
|--------|-----|
| `src/` | Source code (kelas model from scratch dan skrip pelatihan) |
| `docs/` | Laporan (.pdf) |
| `output/` | Hasil run algoritma (model tersimpan, submission, grafik) |

## Setup

Python 3.14 dengan library:

```
python -m pip install numpy pandas matplotlib scikit-learn ipykernel
```

## Cara Menjalankan

Semua perintah dijalankan dari root repository.

### 1. Preprocessing Bersama (Phishing & Bola)

```bash
python src/preprocessing.py
```

Menghasilkan `data phising/phishing_{train,test}_clean.csv`, `data bola/bola_{train,test}_clean.csv`, serta `output/preprocessing_{phishing,bola}.json`.

### 2. K-Nearest Neighbors (KNN)

```bash
python src/train_knn.py            # klasifikasi phishing & regresi bola
python src/train_knn.py phishing   # klasifikasi phishing saja
python src/train_knn.py bola       # regresi rating pemain bola saja
```

Output di `output/`: `knn_{phishing,bola}.json`, `preprocessing_{phishing,bola}.json`, dan `submission_knn_{phishing,bola}.csv`.

### 3. Linear Regression (Regresi Bola)

```bash
python src/train_linear_regression.py
python src/train_linear_regression.py --l2-alpha 3.0 --l1-alpha 0.1
```

Opsi tambahan: `--data-dir`, `--output-dir`, `--l2-alpha`, `--l1-alpha`. Output di `output/`: `linear_regression.json`, `preprocessing_bola.json`, `linear_regression_comparison.csv`, `linear_regression_diagnostics.png`, dan `submission_linear_regression.csv`.

### 4. Naive Bayes (Klasifikasi Phishing)

```bash
python src/train_naive_bayes.py
```

Input: `data phising/phishing_train_clean.csv` (hasil `src/preprocessing.py`). Output di `output/`: `naive_bayes.pkl` (model tersimpan) dan `naive_bayes_graf.png` (graf fitur-kelas).

### 5. Decision Tree Learning (CART) & Perbandingan scikit-learn

`DecisionTree` / `DecisionTreeRegressor` (`src/decision_tree.py`) dan perbandingan seluruh model from scratch dengan scikit-learn (CART, KNN, Naive Bayes, Linear/Ridge/Lasso) dapat dijalankan lewat `src/train_sklearn.py`:

```bash
python src/train_sklearn.py                         # semua dataset
python src/train_sklearn.py --data "data phising"   # klasifikasi phishing saja
python src/train_sklearn.py --data "data bola"      # regresi bola saja
```

Opsi tambahan: `--cv 5`, `--scoring <metrik>`, `--pca 0.95`, `--no-scratch`. Output disimpan di `output/sklearn/<dataset>/` (`sklearn_vs_scratch.csv`, `submission_sklearn_best.csv`, `models/`, `plots/`).

## Pembagian Tugas

| NIM | Nama | Tugas |
|-----|------|-------|
| 18224070 | Almer Zain Farisseno | Decision Tree Learning |
| 18224098 | Nicholas Putra Halim | KNN |
| 18224030 | Adham Sachadeva Purwadi | Naive Bayes |
| 18224074 | Fatin Sajid Darwis | Implementasi scikit-learn (3 algoritma) |
| 18224038 | Christian Wilfredo Pakpahan | Linear Regression |
