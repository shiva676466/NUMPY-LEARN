"""Chapter 12 — Feature engineering: runnable examples."""

import numpy as np


def s(t):
    print("\n" + "=" * 60 + "\n" + t + "\n" + "=" * 60)


rng = np.random.default_rng(0)


class Standardizer:
    def fit(self, X):
        self.mu = X.mean(axis=0)
        self.sd = X.std(axis=0) + 1e-8
        return self
    def transform(self, X):
        return (X - self.mu) / self.sd
    def fit_transform(self, X):
        return self.fit(X).transform(X)


def one_hot(y, n_classes):
    return np.eye(n_classes)[y]


def train_test_split(X, y, test_size=0.2, seed=42):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(X))
    n_test = int(test_size * len(X))
    test, train = perm[:n_test], perm[n_test:]
    return X[train], X[test], y[train], y[test]


s("Standardizer")
X_train = rng.standard_normal((1000, 4)) * np.array([1, 10, 100, 1000]) + 50
sc = Standardizer().fit(X_train)
X_train_std = sc.transform(X_train)
print("train mean (per col):", X_train_std.mean(axis=0).round(3))
print("train std  (per col):", X_train_std.std(axis=0).round(3))


s("One-hot")
y = np.array([0, 1, 2, 1, 0])
oh = one_hot(y, 3)
print("y     :", y)
print("one-hot:\n", oh)
print("back  :", oh.argmax(axis=1))


s("Train/test split")
X = rng.standard_normal((1000, 5))
y = rng.integers(0, 3, 1000)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2)
print("train:", X_tr.shape, y_tr.shape)
print("test :", X_te.shape, y_te.shape)


s("Polynomial features")
x = np.linspace(-2, 2, 10).reshape(-1, 1)
feats = np.concatenate([x, x ** 2, x ** 3], axis=1)
print("x shape:", x.shape, "  feats shape:", feats.shape)
print(feats.round(2))


s("Missing data — fill with column median")
X = rng.standard_normal((5, 3))
X[0, 0] = np.nan
X[2, 1] = np.nan
X[4, 2] = np.nan
print("before:\n", X)
medians = np.nanmedian(X, axis=0)
nan_loc = np.isnan(X)
X[nan_loc] = np.take(medians, np.where(nan_loc)[1])
print("after:\n", X.round(3))
