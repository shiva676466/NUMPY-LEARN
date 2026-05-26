"""Chapter 14 — PCA from scratch."""

import numpy as np


def s(t):
    print("\n" + "=" * 60 + "\n" + t + "\n" + "=" * 60)


def pca(X, n_components):
    X_centered = X - X.mean(axis=0)
    cov = (X_centered.T @ X_centered) / (len(X) - 1)
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    components = vecs[:, :n_components]
    return X_centered @ components, components, vals


def pca_svd(X, n_components):
    X_centered = X - X.mean(axis=0)
    U, s, Vt = np.linalg.svd(X_centered, full_matrices=False)
    components = Vt[:n_components].T            # (d, k)
    return X_centered @ components, components, (s ** 2) / (len(X) - 1)


rng = np.random.default_rng(0)


s("2-D correlated data, reduce to 1-D")
data = rng.multivariate_normal([0, 0], [[1, 0.9], [0.9, 1]], size=1000)
Z, comps, vals = pca(data, n_components=1)
print("first PC direction :", comps[:, 0].round(3), "  (~[1/√2, 1/√2])")
print("explained variance :", (vals / vals.sum()).round(3))
print("reduced shape      :", Z.shape)


s("20-D dataset with 3 'signal' columns + noise")
n, d, k_signal = 1000, 20, 3
latent = rng.standard_normal((n, k_signal))
loading = rng.standard_normal((k_signal, d))
X = latent @ loading + 0.05 * rng.standard_normal((n, d))
_, _, vals = pca(X, n_components=d)
ratio = vals / vals.sum()
print("top-5 variance ratio:", ratio[:5].round(3))
print("cumulative top 3    :", ratio[:3].sum().round(3))


s("Compare cov-based and SVD-based PCA")
Z1, _, _ = pca(X, n_components=3)
Z2, _, _ = pca_svd(X, n_components=3)
# they can differ in sign — compare absolute values
print("same up to sign? :", np.allclose(np.abs(Z1), np.abs(Z2), atol=1e-8))


s("Reconstruction from k=5 components")
X = rng.standard_normal((500, 50))
mean = X.mean(axis=0)
Z, comps, _ = pca(X, n_components=5)
X_recon = Z @ comps.T + mean
err = np.mean((X - X_recon) ** 2)
print(f"reconstruction MSE: {err:.4f}")
print(f"data variance     : {X.var():.4f}")
print(f"fraction captured : {1 - err / X.var():.3f}")
