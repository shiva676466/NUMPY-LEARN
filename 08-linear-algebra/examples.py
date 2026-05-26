"""Chapter 8 — Linear algebra: runnable examples."""

import numpy as np


def s(t):
    print("\n" + "=" * 60 + "\n" + t + "\n" + "=" * 60)


s("Dot product")
a = np.array([1, 2, 3])
b = np.array([4, 5, 6])
print("a @ b =", a @ b)


s("Matrix multiplication: @ vs *")
A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6], [7, 8]])
print("A * B (element-wise):\n", A * B)
print("A @ B (matrix mult) :\n", A @ B)


s("Batched matmul")
batch = np.zeros((4, 2, 3))
W = np.ones((3, 5))
out = batch @ W
print("input shape:", batch.shape, " W shape:", W.shape, " output shape:", out.shape)


s("Solve Ax = b")
A = np.array([[1.0, 2.0], [3.0, 5.0]])
b = np.array([1.0, 2.0])
x = np.linalg.solve(A, b)
print("x =", x)
print("A @ x =", A @ x, " (should equal b)")


s("Inverse demo (but prefer solve!)")
Ainv = np.linalg.inv(A)
print("A @ Ainv =\n", (A @ Ainv).round(10))


s("Norm")
v = np.array([3.0, 4.0])
print("L2 norm of [3, 4]:", np.linalg.norm(v))


s("Eigenvalues — and PCA preview")
# Generate correlated data
rng = np.random.default_rng(0)
n = 200
x = rng.standard_normal(n)
y = 0.7 * x + 0.3 * rng.standard_normal(n)
X = np.column_stack([x, y])
X -= X.mean(axis=0)
cov = X.T @ X / (n - 1)
print("Covariance matrix:\n", cov.round(3))
vals, vecs = np.linalg.eigh(cov)
print("Eigenvalues (sorted ascending):", vals.round(3))
print("Variance explained by top component:",
      round(vals[-1] / vals.sum() * 100, 1), "%")


s("Linear regression in one line (the normal equation)")
n_samples, n_features = 100, 3
X = rng.standard_normal((n_samples, n_features))
true_beta = np.array([1.5, -2.0, 0.5])
y = X @ true_beta + 0.1 * rng.standard_normal(n_samples)
beta = np.linalg.solve(X.T @ X, X.T @ y)
print("true beta:", true_beta)
print("est. beta:", beta.round(3))
