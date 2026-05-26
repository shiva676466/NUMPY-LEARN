"""Chapter 13 — exercise solutions."""

import numpy as np

rng = np.random.default_rng(0)


def fit_normal_eq(X, y): return np.linalg.solve(X.T @ X, X.T @ y)
def mse(X, y, b): return np.mean((y - X @ b) ** 2)


def fit_gd(X, y, lr=0.01, n_steps=2000):
    n, d = X.shape; b = np.zeros(d)
    for _ in range(n_steps):
        b -= lr * (2 / n) * X.T @ (X @ b - y)
    return b


# 1
X = rng.standard_normal((500, 3))
true_beta = np.array([2.0, -1.0, 3.5])
y = X @ true_beta + 0.1 * rng.standard_normal(500)
b1 = fit_normal_eq(X, y)
print("1. normal eq:", b1.round(3))

# 2
b2 = fit_gd(X, y, lr=0.05, n_steps=2000)
print("2. grad desc:", b2.round(3))
print("   match? max abs diff =", np.abs(b1 - b2).max().round(5))

# 3
Xb = np.concatenate([np.ones((500, 1)), X], axis=1)
yb = Xb @ np.array([10.0, 2.0, -1.0, 3.5]) + 0.1 * rng.standard_normal(500)
b3 = fit_normal_eq(Xb, yb)
print("3. with intercept:", b3.round(3))

# 4
X_test = rng.standard_normal((200, 3))
y_test = X_test @ true_beta + 0.1 * rng.standard_normal(200)
y_pred = X_test @ b1
r2 = 1 - ((y_test - y_pred) ** 2).sum() / ((y_test - y_test.mean()) ** 2).sum()
print("4. test MSE:", mse(X_test, y_test, b1).round(4), " R²:", round(r2, 4))

# 5: explored in examples.py
