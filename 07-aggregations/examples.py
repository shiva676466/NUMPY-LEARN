"""Chapter 7 — Aggregations: runnable examples."""

import numpy as np


def s(t):
    print("\n" + "=" * 60 + "\n" + t + "\n" + "=" * 60)


s("Whole-array aggregations")
a = np.array([[1, 2, 3], [4, 5, 6]])
print("a:\n", a)
print("sum :", a.sum(), "  mean:", a.mean(), "  max:", a.max())
print("argmax (flat):", a.argmax(), "  std:", round(a.std(), 3))


s("axis = the axis you collapse")
print("a.sum(axis=0) (columns->):", a.sum(axis=0), "  shape:", a.sum(axis=0).shape)
print("a.sum(axis=1) (rows   ->):", a.sum(axis=1), "  shape:", a.sum(axis=1).shape)


s("keepdims=True for broadcasting")
row_means = a.mean(axis=1, keepdims=True)
print("row_means shape:", row_means.shape)
centered = a - row_means
print("centered:\n", centered)


s("argmax along an axis — ML's bread and butter")
probs = np.array([
    [0.1, 0.7, 0.2],
    [0.6, 0.1, 0.3],
    [0.2, 0.2, 0.6],
])
preds = probs.argmax(axis=1)
print("probs:\n", probs)
print("predicted class per row:", preds)


s("argsort — sort one array by another")
names = np.array(["alice", "bob", "carol", "dan"])
ages  = np.array([30, 25, 35, 28])
order = np.argsort(ages)
print("order:", order)
print("sorted by age:", names[order])


s("Per-column stats then standardize")
rng = np.random.default_rng(0)
X = rng.standard_normal((1000, 5)) * np.array([1, 10, 100, 1, 1]) + 5
print("before  - means:", X.mean(axis=0).round(2))
print("before  - stds :", X.std(axis=0).round(2))
X_std = (X - X.mean(axis=0)) / X.std(axis=0)
print("after   - means:", X_std.mean(axis=0).round(3))
print("after   - stds :", X_std.std(axis=0).round(3))
