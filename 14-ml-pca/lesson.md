# Chapter 14 — PCA from Scratch

Principal Component Analysis (PCA) is the most-used dimensionality-reduction technique in machine learning. It takes high-dimensional data and projects it onto a smaller number of "directions" that capture most of the variance.

PCA is also one of those algorithms that **sounds intimidating but is just two lines of NumPy**.

## The intuition

Imagine 2-D data shaped like a long ellipse — most of the variation is along one diagonal direction. If we had to compress this into a 1-D summary, we'd project every point onto that diagonal. That diagonal is the **first principal component**: the direction of maximum variance.

For higher-dimensional data, PCA finds the top-k orthogonal directions of variance and projects the data onto them.

## The recipe

Given data `X` of shape `(n, d)`:

1. **Center the data**: subtract the mean from each column.
2. **Compute the covariance matrix**: `C = (1/(n-1)) Xᵀ X`.
3. **Eigendecompose C**: `C = V diag(λ) Vᵀ`. The eigenvectors `V` are the principal components; the eigenvalues `λ` are the variances along them.
4. **Sort by eigenvalue descending**: largest variance first.
5. **Pick top k**: keep the first k eigenvectors as the projection matrix.
6. **Project**: `X_reduced = X_centered @ V_top_k`. Shape `(n, k)`.

That's it. The whole algorithm in six lines of NumPy.

```python
def pca(X, n_components):
    X_centered = X - X.mean(axis=0)
    cov = (X_centered.T @ X_centered) / (len(X) - 1)
    vals, vecs = np.linalg.eigh(cov)            # eigh: real-symmetric
    order = np.argsort(vals)[::-1]
    vals = vals[order]
    vecs = vecs[:, order]
    components = vecs[:, :n_components]
    return X_centered @ components, components, vals
```

A few notes:

- `np.linalg.eigh` is the right call here — `cov` is real and symmetric. Eigh returns eigenvalues in ascending order, which is why we reverse with `[::-1]`.
- `vecs[:, i]` is the i-th eigenvector (stored as the i-th column of `vecs`).
- The return tuple includes the components (so you can transform new data later) and the eigenvalues (so you can ask "how much variance does each component capture?").

## Explained variance ratio

```python
explained_variance_ratio = vals / vals.sum()
```

This tells you what fraction of the total variance each component captures. The classic "scree plot" plots these in order, and you pick the smallest k that captures ~95% of variance.

## When to use PCA

- **Visualization:** project a 50-dim dataset to 2-D so you can plot it.
- **Speeding up downstream algorithms:** dropping from 1000 to 50 features makes everything faster.
- **Noise reduction:** the lowest-variance components are often noise.
- **Decorrelation:** PCA-transformed data has zero correlation between components by construction.

## When NOT to use PCA

- When your data is **highly non-linear**. PCA is a linear method. For curvy manifolds, t-SNE or UMAP.
- When you need to **explain features to a human**. PCA components are weighted sums of original features — they don't map to anything intuitive.
- When you have very few features already. PCA on 5 features is overkill.

## The SVD shortcut

There's an equivalent formulation using SVD:

```python
def pca_svd(X, n_components):
    X_centered = X - X.mean(axis=0)
    U, s, Vt = np.linalg.svd(X_centered, full_matrices=False)
    components = Vt[:n_components]
    return X_centered @ components.T, components.T, (s ** 2) / (len(X) - 1)
```

The SVD form is **more numerically stable** (avoids forming `XᵀX`, which squares the condition number). For real production code, prefer this. scikit-learn's `PCA` uses SVD under the hood.

## A bigger example: visualizing MNIST in 2-D

MNIST images are 28×28 = 784 pixels. PCA can take that down to 2 for plotting:

```python
# images: shape (n, 784); labels: shape (n,)
X_reduced, _, _ = pca(images, n_components=2)
# X_reduced: shape (n, 2) — now plot scatter(X_reduced[:, 0], X_reduced[:, 1], c=labels)
```

Even with just 2 components, you can typically see the 10 digit classes form distinguishable clusters.

## Recap

- PCA finds top-k directions of maximum variance.
- Algorithm: center → covariance → eigendecompose → take top k.
- Six lines of NumPy from scratch.
- Use SVD form in production for stability.

## Exercises

1. Generate 1000 samples of 2-D data with strong correlation (try `cov = [[1, 0.9], [0.9, 1]]`). Apply PCA with `n_components=1`. Inspect the principal component vector — it should point along the diagonal.
2. Apply PCA to a (1000, 20) dataset where only the first 3 columns carry signal and the rest are random noise. Confirm that the top 3 components capture most of the variance.
3. Plot the explained variance ratio. (If matplotlib isn't installed, just print it.)
4. Verify the equivalence of `pca` (covariance form) and `pca_svd` on the same dataset — the projected data should be the same up to a sign flip.
5. Reduce a synthetic 50-dimensional dataset to 5 dimensions, then "reconstruct" via `X_reduced @ components.T + mean`. Report reconstruction error.

Solutions in `solutions.py`. Next: [Chapter 15 — K-Means](../15-ml-kmeans/lesson.md).
