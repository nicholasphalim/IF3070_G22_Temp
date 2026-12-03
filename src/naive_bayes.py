import math
import pickle


def log(p):
    return math.log(p) if p > 0 else -math.inf


class NaiveBayes:

    # Laplace smoothing: P(ai|vj) = (n_c + alpha) / (n + alpha * k), alpha = 1 adalah add-one.
    # Referensi: Mitchell, T. M. (1997). Machine Learning. McGraw-Hill, bagian Naive Bayes (m-estimate).
    # alpha = 0 sama dengan rumus salindia Materi09 tanpa smoothing.
    def __init__(self, alpha=1):
        self.alpha = alpha

    def fit(self, X, y):

        self.kelas_ = sorted(set(y))
        self.prior_={}
        for v in self.kelas_:
            self.prior_[v] = y.count(v) / len(y)

        self.likelihood_ = {}
        self.cadangan_ = {}
        for i in range(len(X[0])):
            k = len(set(baris[i] for baris in X))
            self.likelihood_[i] = {}
            self.cadangan_[i] = {}
            for v in set(y):
                nilai = []
                for baris, label in zip(X, y):
                    if label == v:
                        nilai.append(baris[i])
                penyebut = len(nilai) + self.alpha * k
                self.likelihood_[i][v] = {}
                for a in set(nilai):
                    self.likelihood_[i][v][a] = (nilai.count(a) + self.alpha) / penyebut
                self.cadangan_[i][v] = self.alpha / penyebut


    # Log-probabilitas: log(P(vj) * prod P(ai|vj)) = log P(vj) + sum log P(ai|vj), argmax tidak berubah
    # karena log fungsi naik, dan penjumlahan tidak underflow seperti perkalian banyak peluang kecil.
    # Referensi: Manning, C. D., Raghavan, P., & Schütze, H. (2008). Introduction to Information Retrieval.
    # Cambridge University Press, bab 13.2 (Naive Bayes text classification).
    def skor_log(self, baris):
        skor = {}
        for v in self.prior_:
            s = log(self.prior_[v])
            for i, a in enumerate(baris):
                s += log(self.likelihood_[i][v].get(a, self.cadangan_[i][v]))
            skor[v] = s
        return skor

    def predict(self, X):
        hasil = []
        for baris in X:
            skor = self.skor_log(baris)
            hasil.append(max(skor, key=skor.get))
        return hasil

    # Peluang posterior P(vj|x) = skor(vj) / jumlah skor semua kelas (normalisasi teorema Bayes).
    # Dihitung sebagai exp(log skor - log skor terbesar) supaya exp tidak underflow (trik log-sum-exp).
    # Referensi: Murphy, K. P. (2012). Machine Learning: A Probabilistic Perspective. MIT Press, bagian 3.5.3.
    # Hasil: list baris, tiap baris berisi peluang kelas dengan urutan self.kelas_.
    def predict_proba(self, X):
        hasil = []
        for baris in X:
            skor = self.skor_log(baris)
            terbesar = max(skor.values())
            if terbesar == -math.inf:
                hasil.append([1 / len(self.kelas_)] * len(self.kelas_))
                continue
            e = [math.exp(skor[v] - terbesar) for v in self.kelas_]
            hasil.append([x / sum(e) for x in e])
        return hasil

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self.__dict__, f)

    @classmethod
    def load(cls, path):
        model = cls()
        with open(path, "rb") as f:
            model.__dict__.update(pickle.load(f))
        return model


if __name__ == "__main__":
    X = [["sunny","hot","high","weak"], ["sunny","hot","high","strong"],
         ["overcast","hot","high","weak"], ["rain","mild","high","weak"],
         ["rain","cool","normal","weak"], ["rain","cool","normal","strong"],
         ["overcast","cool","normal","strong"], ["sunny","mild","high","weak"],
         ["sunny","cool","normal","weak"], ["rain","mild","normal","weak"],
         ["sunny","mild","normal","strong"], ["overcast","mild","high","strong"],
         ["overcast","hot","normal","weak"], ["rain","mild","high","strong"]]
    y = ["no", "no", "yes", "yes", "yes", "no", "yes", "no", "yes", "yes", "yes", "yes", "yes", "no"]
    uji = ["sunny", "cool", "high", "strong"]

    tanpa_smoothing = NaiveBayes(alpha=0)
    tanpa_smoothing.fit(X, y)
    assert tanpa_smoothing.likelihood_[0]["yes"]["sunny"] == 2 / 9
    assert tanpa_smoothing.predict([uji]) == ["no"]
    print("Tes salindia (alpha=0) lolos")

    model = NaiveBayes()
    model.fit(X, y)
    print("P(Outlook|yes):", model.likelihood_[0]["yes"])
    print("Cadangan Outlook (nilai tak muncul):", model.cadangan_[0])
    assert model.likelihood_[0]["yes"]["sunny"] == 3 / 12
    assert model.cadangan_[0]["no"] == 1 / 8
    assert model.predict([uji]) == ["no"]
    print("Tes Laplace (alpha=1) lolos")

    X_lebar = [baris * 200 for baris in X]
    lebar = NaiveBayes()
    lebar.fit(X_lebar, y)
    assert lebar.predict([uji * 200]) == ["no"]
    print("Tes underflow (800 fitur) lolos")

    proba = tanpa_smoothing.predict_proba([uji])[0]
    assert tanpa_smoothing.kelas_ == ["no", "yes"]
    assert abs(proba[0] - 0.0206 / (0.0206 + 0.0053)) < 0.01 and abs(sum(proba) - 1) < 1e-12
    print("Tes predict_proba lolos:", [round(p, 3) for p in proba])

    import os, tempfile
    path = os.path.join(tempfile.mkdtemp(), "nb.pkl")
    model.save(path)
    dimuat = NaiveBayes.load(path)
    assert dimuat.predict_proba([uji]) == model.predict_proba([uji])
    print("Tes save/load lolos")
