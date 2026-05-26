"""Chapter 13 — Linear regression from scratch."""

import numpy as np


def s(t):
    print("\n" + "=" * 60 + "\n" + t + "\n" + "=" * 60)


def add_bias(X):
    return np.concatenate([np.ones((len(X), 1)), X], axis=1)


def mse(X, y, beta):
    return np.mean((y - X @ beta) ** 2)


def fit_normal_eq(X, y):
    return np.linalg.solve(X.T @ X, X.T @ y)


def fit_gd(X, y, lr=0.01, n_steps=2000, verbose=False):
    n, d = X.shape
    beta = np.zeros(d)
    for step in range(n_steps):
        grad = (2 / n) * X.T @ (X @ beta - y)
        beta -= lr * grad
        if verbose and step % 200 == 0:
            print(f"step {step:5d}  loss = {mse(X, y, beta):.6f}")
    return beta


# ---------------------------------------------------------------
s("Generate synthetic data")
rng = np.random.default_rng(0)
n_samples = 500
d = 3
X_raw = rng.standard_normal((n_samples, d))
true_beta_full = np.array([5.0, 2.0, -1.0, 3.5])   # [intercept, w1, w2, w3]
X = add_bias(X_raw)
y = X @ true_beta_full + 0.3 * rng.standard_normal(n_samples)
print("X shape :", X.shape)
print("y shape :", y.shape)


# ---------------------------------------------------------------
s("Fit using the normal equation")
beta_ne = fit_normal_eq(X, y)
print("true     :", true_beta_full)
print("estimated:", beta_ne.round(3))
print("MSE      :", round(mse(X, y, beta_ne), 4))


# ---------------------------------------------------------------
s("Fit using gradient descent")
beta_gd = fit_gd(X, y, lr=0.05, n_steps=2000, verbose=True)
print("\ntrue     :", true_beta_full)
print("estimated:", beta_gd.round(3))
print("MSE      :", round(mse(X, y, beta_gd), 4))


# ---------------------------------------------------------------
s("Both methods agree")
print("max abs diff between methods:", np.abs(beta_ne - beta_gd).max())


# ---------------------------------------------------------------
s("R² on a held-out test set")
X_test_raw = rng.standard_normal((200, d))
X_test = add_bias(X_test_raw)
y_test = X_test @ true_beta_full + 0.3 * rng.standard_normal(200)
y_pred = X_test @ beta_ne
ss_res = ((y_test - y_pred) ** 2).sum()
ss_tot = ((y_test - y_test.mean()) ** 2).sum()
r2 = 1 - ss_res / ss_tot
print(f"test MSE: {((y_test - y_pred) ** 2).mean():.4f}")
print(f"test R² : {r2:.4f}")


# ---------------------------------------------------------------
s("Why standardize: scale-mismatched features")
X_bad_raw = X_raw.copy()
X_bad_raw[:, 1] *= 1000      # blow up feature 1
X_bad = add_bias(X_bad_raw)
y_bad = X_bad @ true_beta_full + 0.3 * rng.standard_normal(n_samples)

print("Without standardization (small lr to avoid divergence):")
beta_bad = fit_gd(X_bad, y_bad, lr=1e-7, n_steps=2000)
print("  final loss:", round(mse(X_bad, y_bad, beta_bad), 2), "(still huge)")

print("\nWith standardization:")
mu, sd = X_bad_raw.mean(0), X_bad_raw.std(0)
X_bad_std = add_bias((X_bad_raw - mu) / sd)
beta_std = fit_gd(X_bad_std, y_bad, lr=0.05, n_steps=2000)
print("  final loss:", round(mse(X_bad_std, y_bad, beta_std), 4))
