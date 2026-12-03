import math


def log(p):
    return math.log(p) if p > 0 else -math.inf


class NaiveBayes:

    # Laplace smoothing: P(ai|vj) = (n_c + alpha) / (n + alpha * k), alpha = 1 adalah add-one.
    # Referensi: Mitchell, T. M. (1997). Machine Learning. McGraw-Hill, bagian Naive Bayes (m-estimate).
    # alpha = 0 sama dengan rumus salindia Materi09 tanpa smoothing.
    def __init__(self, alpha=1):
        self.alpha = alpha

    def fit(self, X, y):

        self.prior_={}
        for v in set(y):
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
    def predict(self, X):
        hasil = []
        for baris in X:
            skor = {}
            for v in self.prior_:
                s = log(self.prior_[v])
                for i, a in enumerate(baris):
                    s += log(self.likelihood_[i][v].get(a, self.cadangan_[i][v]))
                skor[v] = s
            hasil.append(max(skor, key=skor.get))
        return hasil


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
