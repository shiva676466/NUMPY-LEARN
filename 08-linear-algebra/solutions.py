"""Chapter 8 — exercise solutions."""

import numpy as np

# 1
A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6], [7, 8]])
print("A * B =\n", A * B)
print("A @ B =\n", A @ B)

# 2:  2x + y = 5,  x + 3y = 10
M = np.array([[2.0, 1.0], [1.0, 3.0]])
rhs = np.array([5.0, 10.0])
x = np.linalg.solve(M, rhs)
print("\n2. x, y =", x, " — check:", M @ x)

# 3
v = np.array([1, 2, 2])
print("\n3. L2 norm:", np.linalg.norm(v), " (sqrt(1+4+4) = 3)")

# 4
vals = np.linalg.eigvals(np.array([[2, 0], [0, 3]]))
print("\n4. eigenvalues:", vals, "  (expected 2 and 3)")

# 5
rng = np.random.default_rng(0)
X = rng.standard_normal((100, 3))
y = rng.standard_normal(100)
beta = np.linalg.solve(X.T @ X, X.T @ y)
print("\n5. beta:", beta, "  shape:", beta.shape)
