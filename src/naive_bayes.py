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
        for baris in X:                                  # setiap data baru
            skor = {}
            for v in self.prior_:                        # setiap kelas
                s = self.prior_[v]                       # mulai dari P(vj)
                for i, a in enumerate(baris):            # setiap fitur
                    s *= self.likelihood_[i][v].get(a, 0)    # kali P(ai|vj); nilai tak pernah muncul -> 0
                skor[v] = s
            hasil.append(max(skor, key=skor.get))        # argmax: kelas dengan skor terbesar
        return hasil


# Tes dengan contoh Play Tennis dari salindia Materi09.
# Hanya jalan kalau file ini dijalankan langsung, tidak saat di-import dari notebook.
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

    # Skor salindia: yes = 9/14*2/9*3/9*3/9*3/9 = 0.0053, no = 5/14*3/5*1/5*4/5*3/5 = 0.0206
    uji = ["sunny", "cool", "high", "strong"]
    prediksi = model.predict([uji])
    print("Prediksi", uji, "->", prediksi)
    assert prediksi == ["no"]
    print("Tes Play Tennis lolos")
