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

Input: `data phising/phishing_{train,test}_selected.csv`. Output di `output/`: `naive_bayes_tuning.csv`,
`naive_bayes_validasi.json`, `naive_bayes.pkl`, `submission_naive_bayes.csv`, `naive_bayes_fitur_kelas.png`.

## Pembagian Tugas

| NIM | Nama | Tugas |
|-----|------|-------|
| TODO | Almer | Decision Tree Learning |
| TODO | Nic | Logistic Regression / KNN |
| TODO | Sacha | Naive Bayes |
| TODO | Fatin | Implementasi scikit-learn (3 algoritma) |
| TODO | Fredo | Linear Regression |
