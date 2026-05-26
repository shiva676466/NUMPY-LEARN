"""Chapter 9 — Random: runnable examples."""

import numpy as np


def s(t):
    print("\n" + "=" * 60 + "\n" + t + "\n" + "=" * 60)


rng = np.random.default_rng(42)


s("Basic distributions")
print("uniform   :", rng.random(5).round(3))
print("normal    :", rng.standard_normal(5).round(3))
print("integers  :", rng.integers(0, 100, 5))
print("choice    :", rng.choice(["a", "b", "c"], size=8))


s("Reproducibility from seeding")
r1 = np.random.default_rng(0).random(5)
r2 = np.random.default_rng(0).random(5)
print("r1 == r2 ?", np.array_equal(r1, r2))


s("Normal distribution statistics")
samples = rng.normal(loc=100, scale=15, size=10_000)
print(f"empirical mean: {samples.mean():.2f}  (target 100)")
print(f"empirical std : {samples.std():.2f}  (target 15)")


s("Biased coin")
flips = rng.random(10_000) < 0.3
print(f"empirical heads rate: {flips.mean():.4f}  (target 0.3)")


s("Train/test split")
n = 1000
X = rng.standard_normal((n, 5))
y = rng.integers(0, 2, n)
perm = rng.permutation(n)
n_train = int(0.8 * n)
train_idx, test_idx = perm[:n_train], perm[n_train:]
print("X_train:", X[train_idx].shape, " X_test:", X[test_idx].shape)
print("y_train:", y[train_idx].shape, " y_test:", y[test_idx].shape)


s("Multivariate normal with correlation 0.9")
mean = np.array([0, 0])
cov = np.array([[1, 0.9], [0.9, 1]])
data = rng.multivariate_normal(mean, cov, size=2000)
empirical = np.corrcoef(data, rowvar=False)
print("empirical correlation matrix:\n", empirical.round(3))
