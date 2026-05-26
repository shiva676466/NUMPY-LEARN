"""Chapter 9 — exercise solutions."""

import numpy as np

# 1
rng = np.random.default_rng(0)
print("uniform:", rng.random(5).round(3))
print("normal :", rng.standard_normal(5).round(3))

# 2
rng = np.random.default_rng(1)
samples = rng.normal(100, 15, 1000)
print(f"\nmean ≈ {samples.mean():.2f}, std ≈ {samples.std():.2f}")

# 3
flips = rng.random(10_000) < 0.3
print(f"\nbiased coin: heads = {flips.mean():.4f}")

# 4
X = rng.standard_normal((1000, 5))
perm = rng.permutation(1000)
X_train, X_test = X[perm[:800]], X[perm[800:]]
print("\nshapes:", X_train.shape, X_test.shape)

# 5
data = rng.multivariate_normal([0, 0], [[1, 0.9], [0.9, 1]], size=1000)
print("\nempirical corr:", np.corrcoef(data, rowvar=False).round(3))
