"""Chapter 14 — PCA exercise solutions."""

import numpy as np


def pca(X, k):
    Xc = X - X.mean(0)
    vals, vecs = np.linalg.eigh(Xc.T @ Xc / (len(X) - 1))
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    return Xc @ vecs[:, :k], vecs[:, :k], vals


rng = np.random.default_rng(0)

# 1
data = rng.multivariate_normal([0, 0], [[1, 0.9], [0.9, 1]], 1000)
_, c, _ = pca(data, 1)
print("1. PC1:", c[:, 0].round(3))

# 2
latent = rng.standard_normal((1000, 3))
load = rng.standard_normal((3, 20))
X = latent @ load + 0.05 * rng.standard_normal((1000, 20))
_, _, v = pca(X, 20)
print("\n2. top-3 ratio:", (v[:3] / v.sum()).round(3),
      "sum =", (v[:3] / v.sum()).sum().round(3))

# 3
print("\n3. all ratios:", (v / v.sum()).round(3))

# 4 — sign-equivalence already in examples.py

# 5
X = rng.standard_normal((300, 50))
Z, c, _ = pca(X, 5)
X_recon = Z @ c.T + X.mean(0)
print("\n5. recon MSE:", ((X - X_recon) ** 2).mean().round(4))
