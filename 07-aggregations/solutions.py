"""Chapter 7 — exercise solutions."""

import numpy as np

# 1
a = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
print("sum axis=0 (shape (3,)):", a.sum(axis=0))
print("sum axis=1 (shape (3,)):", a.sum(axis=1))

# 2
col_means = a.mean(axis=0, keepdims=True)   # shape (1, 3)
print("\ncentered:\n", a - col_means)

# 3
scores = np.array([
    [80, 90, 70],
    [60, 65, 70],
    [95, 85, 90],
    [50, 55, 60],
    [75, 80, 85],
])
best = scores.mean(axis=1).argmax()
print("\nbest student index:", best, "with avg", scores.mean(axis=1)[best])

# 4
rng = np.random.default_rng(0)
probs = rng.random((100, 10))
probs /= probs.sum(axis=1, keepdims=True)
preds = probs.argmax(axis=1)
print("\npreds shape:", preds.shape, "  first 10:", preds[:10])

# 5
arr = np.array([5, 2, 8, 1, 9, 3])
idx = np.argsort(arr)
print("\nsorted values:", arr[idx])
print("indices       :", idx)
