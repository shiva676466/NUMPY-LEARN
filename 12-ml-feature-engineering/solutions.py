"""Chapter 12 — exercise solutions."""

import numpy as np

rng = np.random.default_rng(0)


# 1
class Standardizer:
    def fit(self, X):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-8; return self
    def transform(self, X): return (X - self.mu) / self.sd


X = rng.standard_normal((1000, 5))
sc = Standardizer().fit(X)
X_new = rng.standard_normal((200, 5))
out = sc.transform(X_new)
print("1. new-data mean ~ 0:", out.mean(0).round(3))

# 2
def one_hot(y, n): return np.eye(n)[y]
print("\n2.\n", one_hot(np.array([0, 1, 2, 1, 0]), 3))

# 3
def split(X, y, test_size=0.25, seed=0):
    rng = np.random.default_rng(seed)
    p = rng.permutation(len(X))
    n_test = int(test_size * len(X))
    return X[p[n_test:]], X[p[:n_test]], y[p[n_test:]], y[p[:n_test]]

X, y = rng.standard_normal((400, 3)), rng.integers(0, 2, 400)
Xtr, Xte, ytr, yte = split(X, y, 0.25)
print("\n3. train:", Xtr.shape, " test:", Xte.shape)

# 4
x = np.linspace(-3, 3, 100).reshape(-1, 1)
F = np.concatenate([x ** k for k in range(1, 5)], axis=1)
print("\n4. shape:", F.shape)

# 5
A = rng.standard_normal((6, 4))
A[1, 2] = A[3, 0] = A[5, 3] = np.nan
med = np.nanmedian(A, axis=0)
nan_loc = np.isnan(A)
A[nan_loc] = np.take(med, np.where(nan_loc)[1])
print("\n5. any NaN left?", np.isnan(A).any())
