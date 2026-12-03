import numpy as np


# Diskretisasi equal-frequency: batas bin = kuantil data train, sehingga tiap bin berisi jumlah data yang kira-kira sama.
# Referensi: Dougherty, J., Kohavi, R., & Sahami, M. (1995). Supervised and Unsupervised Discretization
# of Continuous Features. Proceedings of the 12th International Conference on Machine Learning (ICML).
class Diskretisasi:

    def __init__(self, jumlah_bin=10):
        self.jumlah_bin = jumlah_bin

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.batas_ = []
        for j in range(X.shape[1]):
            kolom = X[:, j]
            if len(np.unique(kolom)) <= self.jumlah_bin:
                self.batas_.append(None)
            else:
                kuantil = np.linspace(0, 1, self.jumlah_bin + 1)[1:-1]
                self.batas_.append(np.unique(np.quantile(kolom, kuantil)))
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        hasil = X.copy()
        for j, batas in enumerate(self.batas_):
            if batas is not None:
                hasil[:, j] = np.searchsorted(batas, X[:, j], side="right")
        return hasil


if __name__ == "__main__":
    X_train = np.array([[1, 0.0], [2, 1.0], [3, 0.0], [4, 1.0], [5, 0.0], [6, 1.0]])
    d = Diskretisasi(jumlah_bin=2)
    d.fit(X_train)
    assert d.batas_[1] is None
    assert d.transform(X_train)[:, 0].tolist() == [0, 0, 0, 1, 1, 1]
    assert d.transform([[-100, 1.0], [100, 0.0]]).tolist() == [[0, 1.0], [1, 0.0]]
    print("Tes diskretisasi lolos")
