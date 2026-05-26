"""Chapter 5 — Broadcasting: runnable examples."""

import numpy as np


def s(t):
    print("\n" + "=" * 60 + "\n" + t + "\n" + "=" * 60)


s("Scalar + array")
print(np.array([1, 2, 3]) + 10)


s("1-D + 2-D — add row vector to every row")
a = np.array([[1, 2, 3], [4, 5, 6]])
b = np.array([10, 20, 30])
print("a + b =\n", a + b)


s("Column + row — outer-sum table")
col = np.array([[1], [2], [3]])
row = np.array([10, 20, 30])
print("col + row =\n", col + row)


s("Broadcasting failure")
try:
    np.zeros((3, 4)) + np.zeros((3, 2))
except ValueError as e:
    print("Got error:", e)


s("Pairwise distance (the killer example)")
rng = np.random.default_rng(0)
points = rng.random((6, 2))
diff = points[:, np.newaxis, :] - points[np.newaxis, :, :]   # (6, 6, 2)
dist = np.sqrt((diff ** 2).sum(axis=2))                       # (6, 6)
print("points shape :", points.shape)
print("diff shape   :", diff.shape)
print("dist shape   :", dist.shape)
print("dist:\n", dist.round(3))
print("dist is symmetric:", np.allclose(dist, dist.T))


s("Center an 'image' (subtract per-channel mean)")
img = rng.random((4, 4, 3))                  # tiny 4x4 RGB image
mean_per_channel = img.mean(axis=(0, 1))     # shape (3,)
centered = img - mean_per_channel            # broadcasts (4,4,3) - (3,)
print("means before centering:", img.mean(axis=(0, 1)).round(3))
print("means after centering :", centered.mean(axis=(0, 1)).round(3))


s("Standardize columns of a dataset")
X = rng.standard_normal((1000, 5)) * np.array([1, 10, 100, 1, 1]) + 5
mu = X.mean(axis=0)
sd = X.std(axis=0)
Xn = (X - mu) / sd
print("mean per col after standardize :", Xn.mean(axis=0).round(3))
print("std  per col after standardize :", Xn.std(axis=0).round(3))
