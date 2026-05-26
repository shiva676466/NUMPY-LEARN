"""Chapter 15 — K-Means exercise solutions."""

import numpy as np


def assign(X, C):
    diff = X[:, None, :] - C[None, :, :]
    return (diff ** 2).sum(axis=2).argmin(axis=1)


def update(X, lbl, k):
    return np.stack([X[lbl == i].mean(0) if (lbl == i).any() else np.zeros(X.shape[1]) for i in range(k)])


def kmeans(X, k, n_iters=100, seed=0):
    rng = np.random.default_rng(seed)
    C = X[rng.choice(len(X), size=k, replace=False)].copy()
    for _ in range(n_iters):
        lbl = assign(X, C)
        Cn = update(X, lbl, k)
        if np.allclose(C, Cn): break
        C = Cn
    return lbl, C


def inertia(X, lbl, C):
    return ((X - C[lbl]) ** 2).sum()


rng = np.random.default_rng(0)

# 1
tc = np.array([[0, 0], [5, 5], [-3, 4]])
X = np.concatenate([rng.standard_normal((100, 2)) * 0.4 + c for c in tc])
lbl, C = kmeans(X, 3, seed=1)
print("1. recovered:", C.round(2))

# 2 — qualitative; user explores noise level

# 3
for k in range(1, 8):
    l, c = kmeans(X, k, seed=1)
    print(f"   k={k}  inertia={inertia(X, l, c):.1f}")

# 4 — implemented in examples.py
