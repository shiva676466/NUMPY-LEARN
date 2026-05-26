# Chapter 12 — Feature Engineering (NumPy only)

You've learned the mechanics. From here on, we use NumPy to do real machine learning, with no libraries beyond NumPy itself. We start with the most underrated step of any ML pipeline: **getting your data into the right shape and scale**.

Bad features beat any algorithm. Good features sometimes make algorithm choice irrelevant.

## The shape of ML data

The convention across all ML libraries (scikit-learn, PyTorch, etc.) is:

- `X` — features. Shape `(n_samples, n_features)`. Rows are samples, columns are features.
- `y` — targets. Shape `(n_samples,)` for regression or single-class classification. `(n_samples, n_classes)` for one-hot.

**Internalize this layout.** Almost everything you'll do in ML moves between this shape and computed quantities derived from it.

## Standardization (z-score scaling)

Most ML algorithms work better when features have similar scales. If feature A ranges from 0 to 1 and feature B from 0 to 1,000,000, B will dominate distance calculations and gradient updates.

The standard fix is to transform each feature to have mean 0 and standard deviation 1:

```python
mu = X.mean(axis=0)        # (n_features,)
sd = X.std(axis=0)         # (n_features,)
X_std = (X - mu) / sd
```

Three lines. **The same per-column means and stds you compute on the training set must be applied to test data** — *do not* recompute on test data, or you'll leak distribution info. Save `mu` and `sd` from training.

```python
class Standardizer:
    def fit(self, X):
        self.mu = X.mean(axis=0)
        self.sd = X.std(axis=0) + 1e-8     # avoid division by zero
        return self
    def transform(self, X):
        return (X - self.mu) / self.sd
    def fit_transform(self, X):
        return self.fit(X).transform(X)
```

The `+ 1e-8` is a defensive guard against a feature that happens to be constant (std = 0).

## Min-max normalization

Map every feature into [0, 1]:

```python
def minmax(X):
    xmin = X.min(axis=0)
    xmax = X.max(axis=0)
    return (X - xmin) / (xmax - xmin + 1e-8)
```

Useful for image pixels (already 0-255 → 0-1) and when you want bounded outputs. **Sensitive to outliers** — one extreme value compresses everything else.

## One-hot encoding for categorical targets

Suppose `y = [0, 2, 1, 0, 2]` represents class labels. To feed a neural network, you usually want one-hot rows:

```
0 -> [1, 0, 0]
2 -> [0, 0, 1]
1 -> [0, 1, 0]
```

The vectorized one-liner:

```python
def one_hot(y, n_classes):
    return np.eye(n_classes)[y]
```

Yes, really — that one line. We're using fancy indexing into the identity matrix. `np.eye(3)` is a 3×3 identity. Indexing it with `[0, 2, 1, 0, 2]` picks rows 0, 2, 1, 0, 2 — giving the one-hot encoding.

To go back (one-hot → integer labels):

```python
labels = onehot.argmax(axis=1)
```

## Train/test split

We saw this in chapter 9 — here it is wrapped up cleanly:

```python
def train_test_split(X, y, test_size=0.2, seed=42):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(X))
    n_test = int(test_size * len(X))
    test, train = perm[:n_test], perm[n_test:]
    return X[train], X[test], y[train], y[test]
```

This is exactly what `sklearn.model_selection.train_test_split` does. **The seed is critical** — without it your test set changes every run and you can't trust comparisons.

## K-fold cross-validation

A more robust alternative: instead of one split, split data into K equal folds and train K times, each time holding out one fold for validation.

```python
def kfold_indices(n, k, seed=42):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    folds = np.array_split(perm, k)
    for i in range(k):
        val = folds[i]
        train = np.concatenate([folds[j] for j in range(k) if j != i])
        yield train, val
```

Use as:

```python
for train_idx, val_idx in kfold_indices(len(X), k=5):
    X_train, X_val = X[train_idx], X[val_idx]
    ...
```

## Polynomial features (the "trick" feature)

A linear model can fit a quadratic curve if you give it `x**2` as an extra column:

```python
def add_polynomial_features(X, degree=2):
    cols = [X]
    for d in range(2, degree + 1):
        cols.append(X ** d)
    return np.concatenate(cols, axis=1)
```

Originally `X` has shape `(n, d)`, after `add_polynomial_features(X, 3)` it has `(n, 3*d)`. This is how you fit non-linear relationships with a linear model.

## Missing values

NumPy uses `np.nan` for missing floats. Standard ways to handle:

```python
# Drop rows with any NaN
mask = ~np.isnan(X).any(axis=1)
X_clean = X[mask]

# Impute with column means
col_mean = np.nanmean(X, axis=0)
nan_locs = np.isnan(X)
X[nan_locs] = np.take(col_mean, np.where(nan_locs)[1])
```

For real ML, more sophisticated methods exist — KNN imputation, model-based imputation, etc. But "drop rows" or "impute with mean/median" is a defensible baseline.

## Recap

- ML data is always `(n_samples, n_features)`.
- Standardize features (z-score) — same mu/sd on train and test.
- One-hot encode categorical labels with `np.eye(n_classes)[y]`.
- Always split train/test with a fixed seed.
- Polynomial features turn a linear model into a non-linear one.

## Exercises

1. Implement `Standardizer` as a class. Fit on a random (1000, 5) matrix, then transform a fresh (200, 5) matrix using the *fitted* mu/sd. Verify the result has approximately zero mean per column on the new data only if the new data is similarly distributed.
2. Write `one_hot(y, n_classes)`. Test on `y = [0, 1, 2, 1, 0]` with 3 classes.
3. Implement `train_test_split(X, y, test_size=0.25)`. Verify proportions.
4. Given `x = np.linspace(-3, 3, 100)`, build a feature matrix containing columns `x`, `x²`, `x³`, `x⁴`. Print its shape.
5. Given an array with NaNs, fill each NaN with the **column median** using `np.nanmedian`.

Solutions in `solutions.py`. Next: [Chapter 13 — Linear regression](../13-ml-linear-regression/lesson.md).
