"""Linear regression from scratch — two solvers and full diagnostics.

* Gradient descent (works at any scale, shows the optimisation)
* Normal equation (exact closed-form solution)

Plus the regression diagnostics that actually matter: R², adjusted R², RMSE,
MAE, and per-feature coefficients.
"""
from __future__ import annotations

import numpy as np


class LinearRegression:
    def __init__(self, method="gradient", lr=0.05, epochs=2000, l2=0.0):
        assert method in ("gradient", "normal")
        self.method = method
        self.lr = lr
        self.epochs = epochs
        self.l2 = l2                 # ridge penalty
        self.coef_ = None            # weights (per feature)
        self.intercept_ = 0.0
        self.history_ = []

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        Xb = np.c_[np.ones(len(X)), X]      # prepend bias column

        if self.method == "normal":
            theta = self._normal_equation(Xb, y)
        else:
            theta = self._gradient_descent(Xb, y)

        self.intercept_ = theta[0]
        self.coef_ = theta[1:]
        return self

    def _normal_equation(self, Xb, y):
        n_features = Xb.shape[1]
        reg = self.l2 * np.eye(n_features)
        reg[0, 0] = 0.0                      # never penalise the bias term
        return np.linalg.solve(Xb.T @ Xb + reg, Xb.T @ y)

    def _gradient_descent(self, Xb, y):
        rng = np.random.default_rng(0)
        theta = rng.normal(0, 0.01, Xb.shape[1])
        n = len(y)
        for _ in range(self.epochs):
            err = Xb @ theta - y
            grad = (Xb.T @ err) / n
            grad[1:] += (self.l2 / n) * theta[1:]
            theta -= self.lr * grad
            self.history_.append(float((err ** 2).mean()))
        return theta

    def predict(self, X):
        return np.asarray(X, dtype=float) @ self.coef_ + self.intercept_

    # -- diagnostics --------------------------------------------------------

    def score(self, X, y):
        """R² — fraction of variance explained."""
        y = np.asarray(y, dtype=float).ravel()
        ss_res = np.sum((y - self.predict(X)) ** 2)
        ss_tot = np.sum((y - y.mean()) ** 2)
        return 1 - ss_res / ss_tot

    def report(self, X, y, feature_names=None):
        y = np.asarray(y, dtype=float).ravel()
        pred = self.predict(X)
        resid = y - pred
        n, p = len(y), len(self.coef_)
        r2 = self.score(X, y)
        adj_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1)
        names = feature_names or [f"x{i}" for i in range(p)]
        return {
            "r2": r2,
            "adj_r2": adj_r2,
            "rmse": float(np.sqrt((resid ** 2).mean())),
            "mae": float(np.abs(resid).mean()),
            "intercept": float(self.intercept_),
            "coefficients": dict(zip(names, self.coef_.tolist())),
        }
