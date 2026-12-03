import json
import os
import numpy as np


class StandardScaler:
    def __init__(self):
        self.mean_ = None
        self.scale_ = None

    def fit(self, X):
        X = np.asarray(X, dtype=np.float64)
        self.mean_ = np.mean(X, axis=0)
        std = np.std(X, axis=0)
        self.scale_ = np.where(std == 0.0, 1.0, std)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=np.float64)
        return (X - self.mean_) / self.scale_

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    def to_dict(self):
        return {
            "mean": self.mean_.tolist() if self.mean_ is not None else None,
            "scale": self.scale_.tolist() if self.scale_ is not None else None,
        }

    @classmethod
    def from_dict(cls, data):
        scaler = cls()
        scaler.mean_ = np.asarray(data["mean"], dtype=np.float64) if data["mean"] is not None else None
        scaler.scale_ = np.asarray(data["scale"], dtype=np.float64) if data["scale"] is not None else None
        return scaler


class LinearRegression:
    def __init__(
        self,
        learning_rate=0.01,
        n_iters=1000,
        method="batch",
        batch_size=32,
        regularization=None,
        alpha=0.0,
        tol=1e-8,
        random_state=42,
        beta1=0.9,
        beta2=0.999,
        epsilon=1e-8,
    ):
        self.learning_rate = float(learning_rate)
        self.n_iters = int(n_iters)
        self.method = method
        self.batch_size = int(batch_size)
        self.regularization = regularization
        self.alpha = float(alpha)
        self.tol = float(tol)
        self.random_state = random_state
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.epsilon = float(epsilon)
        self.coef_ = None
        self.intercept_ = 0.0
        self.n_features_ = None
        self.loss_history_ = []

    def _loss_from_error(self, error, n_samples):
        mse_term = 0.5 * np.mean(error ** 2)
        if self.regularization == "l2":
            return float(mse_term + (self.alpha / (2.0 * n_samples)) * np.sum(self.coef_ ** 2))
        if self.regularization == "l1":
            return float(mse_term + self.alpha * np.sum(np.abs(self.coef_)))
        return float(mse_term)

    def _compute_loss(self, X, y):
        residual = (X @ self.coef_ + self.intercept_) - y
        return self._loss_from_error(residual, X.shape[0])

    def _soft_threshold(self, weights, threshold):
        return np.sign(weights) * np.maximum(np.abs(weights) - threshold, 0.0)

    def _fit_normal_equation(self, X, y):
        if self.regularization == "l1":
            raise ValueError("Normal equation does not support L1 regularization")
        n_samples, n_features = X.shape
        X_bias = np.hstack([np.ones((n_samples, 1), dtype=np.float64), X])
        gram = X_bias.T @ X_bias
        if self.regularization == "l2" and self.alpha > 0.0:
            reg_matrix = self.alpha * np.eye(n_features + 1, dtype=np.float64)
            reg_matrix[0, 0] = 0.0
            gram = gram + reg_matrix
        theta = np.linalg.pinv(gram) @ (X_bias.T @ y)
        self.intercept_ = float(theta[0])
        self.coef_ = theta[1:].astype(np.float64)
        self.loss_history_ = [self._compute_loss(X, y)]

    def _fit_batch_gd(self, X, y):
        n_samples, n_features = X.shape
        self.coef_ = np.zeros(n_features, dtype=np.float64)
        self.intercept_ = 0.0
        self.loss_history_ = []
        prev_loss = np.inf

        for _ in range(self.n_iters):
            preds = X @ self.coef_ + self.intercept_
            error = preds - y
            grad_w = (X.T @ error) / n_samples
            grad_b = float(np.mean(error))

            if self.regularization == "l2":
                grad_w = grad_w + (self.alpha / n_samples) * self.coef_
                self.coef_ = self.coef_ - self.learning_rate * grad_w
            elif self.regularization == "l1":
                updated_w = self.coef_ - self.learning_rate * grad_w
                self.coef_ = self._soft_threshold(updated_w, self.learning_rate * self.alpha)
            else:
                self.coef_ = self.coef_ - self.learning_rate * grad_w

            self.intercept_ = self.intercept_ - self.learning_rate * grad_b

            loss = self._loss_from_error(error, n_samples)
            self.loss_history_.append(loss)
            if abs(prev_loss - loss) < self.tol:
                break
            prev_loss = loss

    def _fit_mini_batch_gd(self, X, y):
        n_samples, n_features = X.shape
        self.coef_ = np.zeros(n_features, dtype=np.float64)
        self.intercept_ = 0.0
        self.loss_history_ = []
        rng = np.random.default_rng(self.random_state)
        prev_loss = np.inf
        batch_size = max(1, min(self.batch_size, n_samples))

        for _ in range(self.n_iters):
            indices = rng.permutation(n_samples)
            for start in range(0, n_samples, batch_size):
                batch_idx = indices[start : start + batch_size]
                X_b = X[batch_idx]
                y_b = y[batch_idx]
                m = X_b.shape[0]

                preds = X_b @ self.coef_ + self.intercept_
                error = preds - y_b
                grad_w = (X_b.T @ error) / m
                grad_b = float(np.mean(error))

                if self.regularization == "l2":
                    grad_w = grad_w + (self.alpha / n_samples) * self.coef_
                    self.coef_ = self.coef_ - self.learning_rate * grad_w
                elif self.regularization == "l1":
                    updated_w = self.coef_ - self.learning_rate * grad_w
                    self.coef_ = self._soft_threshold(updated_w, self.learning_rate * self.alpha)
                else:
                    self.coef_ = self.coef_ - self.learning_rate * grad_w

                self.intercept_ = self.intercept_ - self.learning_rate * grad_b

            loss = self._compute_loss(X, y)
            self.loss_history_.append(loss)
            if abs(prev_loss - loss) < self.tol:
                break
            prev_loss = loss

    def _fit_adam(self, X, y):
        n_samples, n_features = X.shape
        self.coef_ = np.zeros(n_features, dtype=np.float64)
        self.intercept_ = float(np.mean(y))
        self.loss_history_ = []
        m_w = np.zeros(n_features, dtype=np.float64)
        v_w = np.zeros(n_features, dtype=np.float64)
        m_b = 0.0
        v_b = 0.0
        prev_loss = np.inf

        for t in range(1, self.n_iters + 1):
            preds = X @ self.coef_ + self.intercept_
            error = preds - y
            grad_w = (X.T @ error) / n_samples
            grad_b = float(np.mean(error))

            if self.regularization == "l2":
                grad_w = grad_w + (self.alpha / n_samples) * self.coef_

            m_w = self.beta1 * m_w + (1.0 - self.beta1) * grad_w
            v_w = self.beta2 * v_w + (1.0 - self.beta2) * (grad_w ** 2)
            m_b = self.beta1 * m_b + (1.0 - self.beta1) * grad_b
            v_b = self.beta2 * v_b + (1.0 - self.beta2) * (grad_b ** 2)

            b1_corr = 1.0 - (self.beta1 ** t)
            b2_corr = 1.0 - (self.beta2 ** t)
            m_w_hat = m_w / b1_corr
            v_w_hat = v_w / b2_corr
            m_b_hat = m_b / b1_corr
            v_b_hat = v_b / b2_corr

            denom_w = np.sqrt(v_w_hat) + self.epsilon
            step_w = self.learning_rate * m_w_hat / denom_w

            if self.regularization == "l1":
                eff_lr = self.learning_rate / denom_w
                self.coef_ = self._soft_threshold(self.coef_ - step_w, eff_lr * self.alpha)
            else:
                self.coef_ = self.coef_ - step_w

            self.intercept_ = self.intercept_ - self.learning_rate * m_b_hat / (np.sqrt(v_b_hat) + self.epsilon)

            loss = self._loss_from_error(error, n_samples)
            self.loss_history_.append(loss)
            if abs(prev_loss - loss) < self.tol:
                break
            prev_loss = loss

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).ravel()
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        self.n_features_ = X.shape[1]

        if self.method == "normal_equation":
            self._fit_normal_equation(X, y)
        elif self.method == "batch":
            self._fit_batch_gd(X, y)
        elif self.method == "mini_batch":
            self._fit_mini_batch_gd(X, y)
        elif self.method == "adam":
            self._fit_adam(X, y)
        else:
            raise ValueError(f"Unknown method: {self.method}")
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        return X @ self.coef_ + self.intercept_

    def save(self, path):
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        payload = {
            "learning_rate": self.learning_rate,
            "n_iters": self.n_iters,
            "method": self.method,
            "batch_size": self.batch_size,
            "regularization": self.regularization,
            "alpha": self.alpha,
            "tol": self.tol,
            "random_state": self.random_state,
            "beta1": self.beta1,
            "beta2": self.beta2,
            "epsilon": self.epsilon,
            "coef": self.coef_.tolist() if self.coef_ is not None else None,
            "intercept": float(self.intercept_),
            "n_features": self.n_features_,
            "loss_history": self.loss_history_,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        model = cls(
            learning_rate=payload["learning_rate"],
            n_iters=payload["n_iters"],
            method=payload["method"],
            batch_size=payload["batch_size"],
            regularization=payload["regularization"],
            alpha=payload["alpha"],
            tol=payload["tol"],
            random_state=payload["random_state"],
            beta1=payload.get("beta1", 0.9),
            beta2=payload.get("beta2", 0.999),
            epsilon=payload.get("epsilon", 1e-8),
        )
        model.coef_ = np.asarray(payload["coef"], dtype=np.float64) if payload["coef"] is not None else None
        model.intercept_ = float(payload["intercept"])
        model.n_features_ = payload["n_features"]
        model.loss_history_ = payload.get("loss_history", [])
        return model


def mean_absolute_error(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()
    return float(np.mean(np.abs(y_true - y_pred)))


def mean_squared_error(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()
    return float(np.mean((y_true - y_pred) ** 2))


def root_mean_squared_error(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def r2_score(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    if ss_tot == 0.0:
        return 0.0
    return float(1.0 - (ss_res / ss_tot))
