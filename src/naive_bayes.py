class NaiveBayes:

    def fit(self, X, y):

        self.prior_={}
        for v in set(y):
            self.prior_[v] = y.count(v) / len(y)

        self.likelihood_ = {}
        for i in range(len(X[0])):
            self.likelihood_[i] = {}
            for v in set(y):
                nilai = []
                for baris, label in zip(X, y):
                    if label == v:
                        nilai.append(baris[i])
                self.likelihood_[i][v] = {}
                for a in set(nilai):
                    self.likelihood_[i][v][a] = nilai.count(a) / len(nilai)


    def predict(self, X):
        hasil = []
        for baris in X:
            skor = {}
            for v in self.prior_:
                s = self.prior_[v]
                for i, a in enumerate(baris):
                    s *= self.likelihood_[i][v].get(a, 0)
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
    model = NaiveBayes()
    model.fit(X, y)
    print("P(vj):", model.prior_)
    print("P(Outlook|yes):", model.likelihood_[0]["yes"])

    uji = ["sunny", "cool", "high", "strong"]
    prediksi = model.predict([uji])
    print("Prediksi", uji, "->", prediksi)
    assert prediksi == ["no"]
    print("Tes Play Tennis lolos")
