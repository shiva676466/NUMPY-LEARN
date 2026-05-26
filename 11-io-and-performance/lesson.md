# Chapter 11 — I/O and Performance

This chapter covers two things that don't fit anywhere else but matter a lot in practice: saving/loading data to disk, and the mindset needed to write *fast* NumPy code.

## Saving and loading

The native NumPy binary format is `.npy`. It saves the array's data, shape, and dtype.

```python
a = np.arange(100).reshape(10, 10)
np.save("a.npy", a)             # writes a.npy
b = np.load("a.npy")
np.array_equal(a, b)            # True
```

To save multiple arrays in one file, use `.npz`:

```python
np.savez("data.npz", X=X, y=y)
data = np.load("data.npz")
X_back, y_back = data["X"], data["y"]
```

For text, use `np.savetxt` and `np.loadtxt`:

```python
np.savetxt("data.csv", a, delimiter=",", fmt="%.4f")
back = np.loadtxt("data.csv", delimiter=",")
```

Use `.npy` for "I'm passing data between my own NumPy scripts" — it's fast and exact. Use CSV when humans or other tools need to read the file.

**Compressed save** (.npz with compression) saves a lot of disk for sparse-ish data:

```python
np.savez_compressed("data.npz", X=X, y=y)
```

## Memory-mapped arrays

For arrays too big to fit in RAM:

```python
a = np.memmap("huge.dat", dtype="float32", mode="w+", shape=(1_000_000, 100))
a[0, 0] = 3.14      # writes directly to disk
del a               # flush
```

You can read and write slices without loading the entire array. Useful for huge datasets. You won't need this in most projects.

## The performance mindset

Writing fast NumPy is mostly about avoiding three things:

### 1. Don't iterate in Python.

If you're writing a `for` loop over array elements, stop. There's almost always a vectorized form. The performance penalty for a Python loop is 50×–500×.

```python
# Slow
total = 0
for x in arr:
    total += x ** 2

# Fast
total = (arr ** 2).sum()
```

### 2. Don't make unnecessary copies.

```python
# Slow — creates a temporary array
b = a + 1
b = b * 2
b = b - 3

# Faster — chained but still creates temporaries
b = (a + 1) * 2 - 3

# Fastest if you can do it in-place
b = a.copy()
b += 1
b *= 2
b -= 3
```

For huge arrays, in-place operations save memory *and* time (no allocation overhead).

### 3. Don't fight broadcasting.

If you can express something with broadcasting, do — it's almost always faster than an explicit loop and shorter to write.

```python
# Slow
out = np.zeros((n, m))
for i in range(n):
    for j in range(m):
        out[i, j] = a[i] * b[j]

# Fast
out = a[:, np.newaxis] * b[np.newaxis, :]
```

### Tools for measuring

Always **measure**, never guess.

```python
import time
t = time.time()
result = my_function(big_array)
print(f"{time.time() - t:.3f} s")
```

For more precision in Jupyter, use `%timeit`. In scripts, `timeit` from the standard library works.

## Memory layout: C vs Fortran order

NumPy stores arrays in **row-major** order by default (called "C order"). The last axis varies fastest in memory: in a 2-D array, consecutive elements of a row are next to each other in memory; consecutive elements of a column are not.

```python
a = np.arange(12).reshape(3, 4)
a.flags["C_CONTIGUOUS"]    # True
a.T.flags["C_CONTIGUOUS"]  # False — transpose is a view with reversed order
```

This matters when you iterate or do certain operations. Summing along the last axis is faster than summing along the first axis on a C-order array, because the data the CPU needs is contiguous. For most code you'll never need to think about this — but if a function is unexpectedly slow, `np.ascontiguousarray(a)` to force a contiguous copy may help.

## `einsum` — the swiss army knife

`np.einsum` lets you specify any tensor contraction in a compact string. It's the secret weapon of fast NumPy code. The notation:

```python
A = np.arange(12).reshape(3, 4)
B = np.arange(20).reshape(4, 5)

A @ B                       # matrix multiplication
np.einsum("ij,jk->ik", A, B)  # same thing
```

Reading: `"ij,jk->ik"` means "A has axes (i, j), B has axes (j, k), output has axes (i, k) — sum over the repeated `j`."

Examples:

```python
np.einsum("ii->", A)          # trace
np.einsum("ij->ji", A)        # transpose
np.einsum("ij->j", A)         # column sums
np.einsum("ij,ij->", A, A)    # sum of element-wise products
np.einsum("ij,j->i", A, x)    # matrix-vector multiply
```

`einsum` is sometimes slower than the dedicated function (`@` is usually optimal for matmul). Use it when the contraction doesn't have a one-liner equivalent — it's *unbeatable* for clarity in tricky tensor operations.

## A note on what NumPy *can't* do well

- **Loops with control flow:** if every iteration depends on the previous, you can't vectorize. Use [Numba](https://numba.pydata.org) or rewrite in C.
- **GPU compute:** NumPy is CPU-only. For GPU, use CuPy (drop-in replacement) or PyTorch/JAX.
- **Sparse matrices:** use `scipy.sparse`. NumPy is for dense arrays.

## Recap

- `np.save` / `np.load` for fast binary I/O; `np.savez` for multi-array; `np.savetxt` for CSV.
- Avoid Python loops. Avoid unnecessary copies. Use broadcasting.
- Measure with `time.time()` or `%timeit`. Never guess about speed.
- `einsum` is the universal contraction notation.

## Exercises

1. Save a 100×100 random array to `arr.npy`, load it back, check they're equal. Delete the file.
2. Save two arrays `X` and `y` together using `savez`. Load and confirm.
3. Time both `a.sum(axis=0)` and `a.sum(axis=1)` on a (10000, 10000) C-order array. Which is faster and why?
4. Compute `(a * b).sum()` using `einsum`. Verify the result matches.
5. Re-express the pairwise-distance computation from chapter 5 using `einsum`. (Bonus: time both.)

Solutions in `solutions.py`. Next: [Chapter 12 — Feature engineering](../12-ml-feature-engineering/lesson.md).
