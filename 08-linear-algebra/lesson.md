# Chapter 8 — Linear Algebra

Linear algebra is the language of machine learning. Forward passes in neural networks, ordinary least squares, PCA, recommendation systems — all of them are matrix operations. NumPy gives you the full toolbox through plain operators and the `np.linalg` module.

You don't need to be a math major. You need to understand five operations:

1. Dot product / inner product
2. Matrix multiplication
3. Matrix inverse and solving `Ax = b`
4. Eigenvalues / eigenvectors
5. SVD

That's enough for 95% of ML work.

## The dot product

For two 1-D arrays of the same length:

```python
a = np.array([1, 2, 3])
b = np.array([4, 5, 6])
np.dot(a, b)        # 32  =  1*4 + 2*5 + 3*6
a @ b               # 32  -- same thing, modern syntax
```

The dot product is the sum of element-wise products. It's the most fundamental operation in linear algebra — measuring how aligned two vectors are.

## Matrix multiplication: the `@` operator

```python
A = np.array([[1, 2],
              [3, 4]])         # 2x2
B = np.array([[5, 6],
              [7, 8]])         # 2x2
A @ B
# array([[19, 22],
#        [43, 50]])
```

Recall the rule: to multiply an `(m, k)` matrix by a `(k, n)` matrix, the **inner dimensions must match**. The result is `(m, n)`. If you've taken any linear algebra class, you know this — but `np.matmul` and `@` follow it strictly. The error message when shapes don't match is helpful:

```python
np.zeros((3, 4)) @ np.zeros((5, 6))
# ValueError: matmul: Input operand 1 has a mismatch in its core dimension...
```

### `*` vs `@` — the difference you absolutely must remember

```python
A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6], [7, 8]])

A * B    # element-wise (Hadamard) product:  [[5, 12], [21, 32]]
A @ B    # matrix multiplication:            [[19, 22], [43, 50]]
```

Both work, both give a 2×2, but they mean entirely different things. **If you read mathematical notation, `AB` is `A @ B`.** `A * B` is the element-wise product (sometimes written `A ⊙ B`).

### Matrix × vector

```python
A = np.array([[1, 2, 3],
              [4, 5, 6]])      # (2, 3)
x = np.array([1, 0, -1])       # (3,)
A @ x                          # [-2  -2]   shape (2,)
```

A `(2, 3)` matrix times a `(3,)` vector gives a `(2,)` vector. This is "applying the linear transformation `A` to the vector `x`."

### Batched matmul

`@` (and `np.matmul`) automatically broadcasts over leading dimensions. A 3-D `@` 2-D operation does matmul on the last two axes for every "slice" of the first axis:

```python
batch = np.zeros((32, 4, 5))      # 32 matrices, each 4x5
W = np.zeros((5, 8))              # one 5x8 weight matrix
out = batch @ W                   # shape (32, 4, 8)
```

This is the **batched matrix multiplication** that powers every transformer, every CNN, every modern neural net.

## Special and identity matrices

```python
I = np.eye(4)       # 4x4 identity
A @ I               # equals A
```

The identity matrix `I` is the multiplicative identity: `A I = I A = A`.

## Transpose

```python
A.T                       # transpose
A.T.shape                 # if A is (m, n), A.T is (n, m)
(A @ B).T == B.T @ A.T    # the famous "reverse-and-flip" identity
```

## The inverse and `solve`

If `A` is a square invertible matrix, `np.linalg.inv(A)` is its inverse: a matrix `Ainv` such that `A @ Ainv == I`.

```python
A = np.array([[1.0, 2.0],
              [3.0, 5.0]])
Ainv = np.linalg.inv(A)
A @ Ainv          # ~= identity (up to floating-point noise)
```

To solve a system of equations `A x = b`:

```python
b = np.array([1.0, 2.0])
x = np.linalg.solve(A, b)   # gives the x that satisfies Ax = b
```

**Important:** *do not* write `x = np.linalg.inv(A) @ b`. Even though it gives the same answer mathematically, `np.linalg.solve` is **faster** and **more numerically stable**. Always use `solve` when you want `x`, not the inverse.

When `A` isn't square, or might be singular, use `np.linalg.lstsq` — the least-squares solver. We'll use it in chapter 13 for the "normal equation" form of linear regression.

## Norms

`np.linalg.norm` computes vector and matrix norms:

```python
v = np.array([3.0, 4.0])
np.linalg.norm(v)               # 5.0     (Euclidean/L2 norm)
np.linalg.norm(v, ord=1)        # 7.0     (L1 norm, sum of absolutes)
np.linalg.norm(v, ord=np.inf)   # 4.0     (max-abs)
```

For 2-D inputs you can also get the Frobenius norm (default), spectral norm, etc.

## Eigenvalues and eigenvectors

The eigenvalues `λ` and eigenvectors `v` of a matrix `A` satisfy `A v = λ v`. They describe the "natural directions" along which `A` simply stretches space.

```python
A = np.array([[4.0, 1.0],
              [2.0, 3.0]])
vals, vecs = np.linalg.eig(A)
print(vals)        # eigenvalues
print(vecs)        # eigenvectors, one per column

# Verify: A v should equal lambda v
for i in range(2):
    print(np.allclose(A @ vecs[:, i], vals[i] * vecs[:, i]))   # True
```

For real symmetric matrices (very common in ML — covariance matrices, for example), use `np.linalg.eigh` instead. It's faster and gives real-valued, sorted eigenvalues.

Why does this matter? **PCA is just the eigendecomposition of a covariance matrix.** We'll build it in chapter 14.

## SVD — singular value decomposition

SVD factors any matrix `A` (even non-square) into `U @ diag(s) @ Vt`:

```python
U, s, Vt = np.linalg.svd(A)
```

It's the most numerically stable matrix decomposition and underlies PCA, recommendation systems, and least-squares regression. For now, just know it exists; we'll use it later.

## Determinant, trace, rank

```python
np.linalg.det(A)        # determinant — zero means singular
np.trace(A)             # sum of diagonal
np.linalg.matrix_rank(A)
```

You'll occasionally use these for debugging matrices. `det == 0` is the canonical "this matrix can't be inverted" sign.

## A complete ML moment: linear regression in two lines

Given features `X` (shape `(n_samples, n_features)`) and targets `y` (shape `(n_samples,)`), the closed-form solution to ordinary least squares is `β = (XᵀX)⁻¹ Xᵀy`. In NumPy:

```python
beta = np.linalg.solve(X.T @ X, X.T @ y)
```

That's it. We'll use this in chapter 13 and compare it with gradient descent.

## Recap

- `@` is matrix multiplication. `*` is element-wise. **Don't confuse them.**
- `np.linalg.solve(A, b)` solves `Ax = b` — never invert if you can solve.
- `np.linalg.eig` / `eigh` for eigenvalues; `svd` for the universal decomposition.
- These tools are the entire bedrock of classical ML algorithms.

## Exercises

1. Given `A = np.array([[1, 2], [3, 4]])` and `B = np.array([[5, 6], [7, 8]])`, compute both `A * B` and `A @ B`. Confirm they're different.
2. Solve the system `2x + y = 5, x + 3y = 10` using `np.linalg.solve`.
3. Compute the L2 norm of `v = np.array([1, 2, 2])`. Verify by hand.
4. Find the eigenvalues of `np.array([[2, 0], [0, 3]])`. Are they what you expected?
5. Given a random `(100, 3)` matrix `X` and a random `(100,)` vector `y`, fit `beta = solve(X.T @ X, X.T @ y)`. Print `beta`'s shape.

Solutions in `solutions.py`. Next: [Chapter 9 — Random numbers](../09-random/lesson.md).
