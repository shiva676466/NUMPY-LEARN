"""Chapter 15 — K-Means from scratch."""

import numpy as np


def s(t):
    print("\n" + "=" * 60 + "\n" + t + "\n" + "=" * 60)


def assign(X, centers):
    diff = X[:, np.newaxis, :] - centers[np.newaxis, :, :]
    dist = np.sqrt((diff ** 2).sum(axis=2))
    return dist.argmin(axis=1)


def update(X, labels, k):
    centers = np.zeros((k, X.shape[1]))
    for i in range(k):
        members = X[labels == i]
        if len(members):
            centers[i] = members.mean(axis=0)
    return centers


def kmeans(X, k, n_iters=100, seed=0):
    rng = np.random.default_rng(seed)
    centers = X[rng.choice(len(X), size=k, replace=False)].copy()
    for it in range(n_iters):
        labels = assign(X, centers)
        new_centers = update(X, labels, k)
        if np.allclose(centers, new_centers):
            print(f"  converged at iteration {it}")
            break
        centers = new_centers
    return labels, centers


def inertia(X, labels, centers):
    diff = X - centers[labels]
    return (diff ** 2).sum()


# ---------------------------------------------------------------
s("Three blobs in 2-D")
rng = np.random.default_rng(0)
true_centers = np.array([[0, 0], [5, 5], [-3, 4]])
X = np.concatenate([
    rng.standard_normal((150, 2)) * 0.5 + true_centers[0],
    rng.standard_normal((150, 2)) * 0.5 + true_centers[1],
    rng.standard_normal((150, 2)) * 0.5 + true_centers[2],
])
labels, centers = kmeans(X, k=3, seed=1)
print("recovered centers (some permutation of):")
print(centers.round(2))
print("true centers:")
print(true_centers)
print("inertia:", round(inertia(X, labels, centers), 2))


# ---------------------------------------------------------------
s("Elbow plot — inertia vs k")
inertias = []
for k in range(1, 11):
    lbl, ctr = kmeans(X, k=k, seed=1)
    inertias.append(inertia(X, lbl, ctr))

for k, iv in zip(range(1, 11), inertias):
    bar = "#" * int(iv / max(inertias) * 50)
    print(f"k={k:2d}  inertia={iv:8.1f}  {bar}")
print("Look for the 'elbow' — large drop, then small drops after k=3.")


# ---------------------------------------------------------------
s("k-means++ initialization")
def init_pp(X, k, rng):
    n = len(X)
    centers = [X[rng.integers(n)]]
    for _ in range(k - 1):
        diff = X[:, None, :] - np.stack(centers)[None, :, :]
        d2 = (diff ** 2).sum(axis=2).min(axis=1)   # squared dist to nearest center
        probs = d2 / d2.sum()
        next_idx = rng.choice(n, p=probs)
        centers.append(X[next_idx])
    return np.stack(centers).copy()


rng = np.random.default_rng(2)
centers_pp = init_pp(X, 3, rng)
print("k-means++ picked these initial centers:")
print(centers_pp.round(2))
