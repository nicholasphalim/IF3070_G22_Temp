"""Decision Tree (CART) dari nol menggunakan NumPy.

DecisionTree: klasifikasi dengan impurity gini. DecisionTreeRegressor: regresi dengan
pengurangan varians dan rata-rata target pada daun.

Mendukung fitur numerik (split biner `x <= t`), fitur kategorikal (split biner
`x == v`), nilai hilang (dikirim ke cabang dengan sampel terbanyak), class weight
(klasifikasi), serta save/load ke JSON.
"""
import json

import numpy as np


def _is_missing(v):
    return v is None or (isinstance(v, float) and np.isnan(v))


def _gini(counts):
    total = counts.sum()
    if total <= 0:
        return 0.0
    p = counts / total
    return 1.0 - float(np.sum(p * p))


class DecisionTree:
    def __init__(self, max_depth=None, min_samples_split=2, min_samples_leaf=1,
                 categorical_features=None, class_weight=None):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.categorical_features = list(categorical_features or [])
        self.class_weight = class_weight  
        self.tree_ = None

    def _prepare(self, X):
        """Ubah X menjadi daftar kolom: float (numerik, NaN = hilang) atau object (kategorikal)."""
        X = np.asarray(X, dtype=object)
        if X.ndim != 2:
            raise ValueError("X harus 2 dimensi")
        cat = set(self.categorical_features)
        cols = []
        for j in range(X.shape[1]):
            col = X[:, j]
            if j in cat:
                cols.append(np.array([None if _is_missing(v) else v for v in col], dtype=object))
            else:
                cols.append(np.array([np.nan if _is_missing(v) else float(v) for v in col], dtype=float))
        return cols

    @staticmethod
    def _left_mask(x, kind, value):
        """Kembalikan (mask_kiri, mask_hilang) untuk satu kolom dan satu aturan split."""
        if kind == "numeric":
            missing = np.isnan(x)
            left = x <= value
        else:
            missing = np.array([_is_missing(v) for v in x], dtype=bool)
            left = np.array([(not m) and v == value for v, m in zip(x, missing)], dtype=bool)
        return left, missing

    # -------------------------------------------------------------- training
    def fit(self, X, y):
        Xc = self._prepare(X)
        y = np.asarray(y)
        self.classes_, y_enc = np.unique(y, return_inverse=True)
        self.n_classes_ = len(self.classes_)
        self.n_features_ = len(Xc)
        if self.class_weight:
            w = np.array([float(self.class_weight.get(c, 1.0)) for c in self.classes_])[y_enc]
        else:
            w = np.ones(len(y_enc))
        self.tree_ = self._build(Xc, y_enc, w, depth=0)
        return self

    def _leaf(self, y, w):
        counts = np.bincount(y, weights=w, minlength=self.n_classes_)
        total = counts.sum()
        proba = counts / total if total > 0 else np.full(self.n_classes_, 1.0 / self.n_classes_)
        return {"leaf": True, "proba": proba.tolist(), "n": int(len(y))}

    def _build(self, Xc, y, w, depth):
        n = len(y)
        if (np.unique(y).size == 1 or n < self.min_samples_split
                or (self.max_depth is not None and depth >= self.max_depth)):
            return self._leaf(y, w)

        best = self._best_split(Xc, y, w)
        if best is None:
            return self._leaf(y, w)
        j, kind, value = best["feature"], best["kind"], best["value"]

        left_m, missing = self._left_mask(Xc[j], kind, value)
        n_left = int(np.sum(left_m & ~missing))
        n_right = int(np.sum(~left_m & ~missing))
        missing_left = n_left >= n_right  # nilai hilang ikut cabang terbesar
        go_left = left_m | (missing & missing_left)
        go_right = ~go_left

        return {
            "leaf": False,
            "feature": int(j),
            "kind": kind,
            "value": value,
            "missing_left": bool(missing_left),
            "n": n,
            "left": self._build([c[go_left] for c in Xc], y[go_left], w[go_left], depth + 1),
            "right": self._build([c[go_right] for c in Xc], y[go_right], w[go_right], depth + 1),
        }

    def _best_split(self, Xc, y, w):
        N = len(y)
        cat = set(self.categorical_features)
        best = None
        for j, x in enumerate(Xc):
            if j in cat:
                cand = self._best_categorical(x, y, w, N)
            else:
                cand = self._best_numeric(x, y, w, N)
            if cand is not None and cand["gain"] > 0 and (best is None or cand["gain"] > best["gain"]):
                best = {**cand, "feature": j}
        return best

    def _best_numeric(self, x, y, w, N):
        m = ~np.isnan(x)
        xv, yv, wv = x[m], y[m], w[m]
        n = len(xv)
        if n < 2:
            return None
        order = np.argsort(xv, kind="mergesort")
        xs = xv[order]
        onehot = np.zeros((n, self.n_classes_))
        onehot[np.arange(n), yv[order]] = wv[order]
        left = np.cumsum(onehot, axis=0)[:-1]
        total = onehot.sum(axis=0)
        right = total - left
        lw, rw = left.sum(axis=1), right.sum(axis=1)
        imp_l = 1.0 - np.sum((left / np.maximum(lw, 1e-12)[:, None]) ** 2, axis=1)
        imp_r = 1.0 - np.sum((right / np.maximum(rw, 1e-12)[:, None]) ** 2, axis=1)
        weighted = (lw * imp_l + rw * imp_r) / (lw + rw)

        nl = np.arange(1, n)
        nr = n - nl
        valid = (xs[1:] > xs[:-1]) & (nl >= self.min_samples_leaf) & (nr >= self.min_samples_leaf)
        if not valid.any():
            return None
        weighted = np.where(valid, weighted, np.inf)
        i = int(np.argmin(weighted))
        gain = (n / N) * (_gini(total) - weighted[i])
        return {"gain": float(gain), "kind": "numeric", "value": float((xs[i] + xs[i + 1]) / 2)}

    def _best_categorical(self, x, y, w, N):
        m = np.array([not _is_missing(v) for v in x], dtype=bool)
        xv, yv, wv = x[m], y[m], w[m]
        n = len(xv)
        if n < 2:
            return None
        total = np.bincount(yv, weights=wv, minlength=self.n_classes_)
        parent = _gini(total)
        best = None
        for v in set(xv.tolist()):
            is_v = np.array([val == v for val in xv], dtype=bool)
            nl = int(is_v.sum())
            nr = n - nl
            if nl < self.min_samples_leaf or nr < self.min_samples_leaf:
                continue
            lc = np.bincount(yv[is_v], weights=wv[is_v], minlength=self.n_classes_)
            rc = total - lc
            lw, rw = lc.sum(), rc.sum()
            weighted = (lw * _gini(lc) + rw * _gini(rc)) / (lw + rw)
            gain = (n / N) * (parent - weighted)
            if best is None or gain > best["gain"]:
                best = {"gain": float(gain), "kind": "categorical", "value": v}
        return best

    # ------------------------------------------------------------- inference
    def predict_proba(self, X):
        Xc = self._prepare(X)
        n = len(Xc[0]) if Xc else 0
        out = np.zeros((n, self.n_classes_))
        self._predict_node(self.tree_, Xc, np.arange(n), out)
        return out

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    def _predict_node(self, node, Xc, idx, out):
        if idx.size == 0:
            return
        if node["leaf"]:
            out[idx] = node["proba"]
            return
        left, missing = self._left_mask(Xc[node["feature"]][idx], node["kind"], node["value"])
        go_left = left | (missing & node["missing_left"])
        self._predict_node(node["left"], Xc, idx[go_left], out)
        self._predict_node(node["right"], Xc, idx[~go_left], out)

    def save(self, path):
        payload = {
            "max_depth": self.max_depth,
            "min_samples_split": self.min_samples_split,
            "min_samples_leaf": self.min_samples_leaf,
            "categorical_features": self.categorical_features,
            "classes": self.classes_.tolist(),
            "n_features": self.n_features_,
            "tree": self.tree_,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            p = json.load(f)
        model = cls(max_depth=p["max_depth"], min_samples_split=p["min_samples_split"],
                    min_samples_leaf=p["min_samples_leaf"],
                    categorical_features=p["categorical_features"])
        model.classes_ = np.array(p["classes"])
        model.n_classes_ = len(p["classes"])
        model.n_features_ = p["n_features"]
        model.tree_ = p["tree"]
        return model


class DecisionTreeRegressor(DecisionTree):
    """CART regresi: split memaksimalkan pengurangan varians, daun berisi rata-rata target.

    Mewarisi pembangunan pohon, penanganan fitur numerik/kategorikal, dan nilai hilang dari
    DecisionTree; hanya pemilihan split, nilai daun, dan prediksi yang berbeda.
    """

    def fit(self, X, y):
        Xc = self._prepare(X)
        y = np.asarray(y, dtype=float)
        self.n_features_ = len(Xc)
        self.tree_ = self._build(Xc, y, np.ones(len(y)), depth=0)
        return self

    def _leaf(self, y, w):
        return {"leaf": True, "value": float(np.mean(y)), "n": int(len(y))}

    def _best_split(self, Xc, y, w):
        N = len(y)
        cat = set(self.categorical_features)
        best = None
        for j, x in enumerate(Xc):
            if j in cat:
                cand = self._best_categorical_reg(x, y, N)
            else:
                cand = self._best_numeric_reg(x, y, N)
            if cand is not None and cand["gain"] > 0 and (best is None or cand["gain"] > best["gain"]):
                best = {**cand, "feature": j}
        return best

    def _best_numeric_reg(self, x, y, N):
        m = ~np.isnan(x)
        xv, yv = x[m], y[m]
        n = len(xv)
        if n < 2:
            return None
        order = np.argsort(xv, kind="mergesort")
        xs = xv[order]
        c = yv[order] - yv.mean()  # dipusatkan agar selisih kumulatif lebih stabil
        cum = np.cumsum(c)[:-1]
        cum2 = np.cumsum(c * c)[:-1]
        tot, tot2 = c.sum(), float(np.sum(c * c))
        nl = np.arange(1, n)
        nr = n - nl
        sse_l = cum2 - cum ** 2 / nl
        sse_r = (tot2 - cum2) - (tot - cum) ** 2 / nr
        valid = (xs[1:] > xs[:-1]) & (nl >= self.min_samples_leaf) & (nr >= self.min_samples_leaf)
        if not valid.any():
            return None
        weighted = np.where(valid, (sse_l + sse_r) / n, np.inf)  # varians tertimbang anak
        i = int(np.argmin(weighted))
        gain = (n / N) * (tot2 / n - weighted[i])
        return {"gain": float(gain), "kind": "numeric", "value": float((xs[i] + xs[i + 1]) / 2)}

    def _best_categorical_reg(self, x, y, N):
        m = np.array([not _is_missing(v) for v in x], dtype=bool)
        xv, yv = x[m], y[m]
        n = len(xv)
        if n < 2:
            return None
        c = yv - yv.mean()
        parent = float(np.sum(c * c)) / n
        best = None
        for v in set(xv.tolist()):
            is_v = np.array([val == v for val in xv], dtype=bool)
            nl = int(is_v.sum())
            nr = n - nl
            if nl < self.min_samples_leaf or nr < self.min_samples_leaf:
                continue
            cl, cr = c[is_v], c[~is_v]
            weighted = (np.sum(cl * cl) - cl.sum() ** 2 / nl + np.sum(cr * cr) - cr.sum() ** 2 / nr) / n
            gain = (n / N) * (parent - weighted)
            if best is None or gain > best["gain"]:
                best = {"gain": float(gain), "kind": "categorical", "value": v}
        return best

    # ------------------------------------------------------------- inference
    def predict(self, X):
        Xc = self._prepare(X)
        n = len(Xc[0]) if Xc else 0
        out = np.zeros(n)
        self._predict_node(self.tree_, Xc, np.arange(n), out)
        return out

    def _predict_node(self, node, Xc, idx, out):
        if idx.size == 0:
            return
        if node["leaf"]:
            out[idx] = node["value"]
            return
        left, missing = self._left_mask(Xc[node["feature"]][idx], node["kind"], node["value"])
        go_left = left | (missing & node["missing_left"])
        self._predict_node(node["left"], Xc, idx[go_left], out)
        self._predict_node(node["right"], Xc, idx[~go_left], out)

    def save(self, path):
        payload = {
            "task": "regression",
            "max_depth": self.max_depth,
            "min_samples_split": self.min_samples_split,
            "min_samples_leaf": self.min_samples_leaf,
            "categorical_features": self.categorical_features,
            "n_features": self.n_features_,
            "tree": self.tree_,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            p = json.load(f)
        model = cls(max_depth=p["max_depth"], min_samples_split=p["min_samples_split"],
                    min_samples_leaf=p["min_samples_leaf"],
                    categorical_features=p["categorical_features"])
        model.n_features_ = p["n_features"]
        model.tree_ = p["tree"]
        return model
