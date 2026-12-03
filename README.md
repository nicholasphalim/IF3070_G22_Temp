# IF3070_G22_Temp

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

Naive Bayes (klasifikasi phishing), dari root repo:

```
python src/train_naive_bayes.py
```

Input: `data phising/phishing_train_clean.csv` (hasil `preprocessing.py` kelompok). Output di `output/`:
`naive_bayes.pkl` (model tersimpan) dan `naive_bayes_graf.png` (graf fitur-kelas).

## Pembagian Tugas

| NIM | Nama | Tugas |
|-----|------|-------|
| 18224070 | Almer Zain Farisseno | Decision Tree Learning |
| 18224098 | Nicholas Putra Halim | KNN |
| 18224030 | Adham Sachadeva Purwadi | Naive Bayes |
| 18224074 | Fatin Sajid Darwis | Implementasi scikit-learn (3 algoritma) |
| 18224038 | Christian Wilfredo Pakpahan | Linear Regression |
