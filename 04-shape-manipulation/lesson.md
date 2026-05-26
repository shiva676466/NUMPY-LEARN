# Chapter 4 — Shape Manipulation

The same data can be arranged in different shapes. A list of 12 numbers can be viewed as a 1×12 row, a 12×1 column, a 3×4 grid, a 2×2×3 cube, and so on. NumPy lets you switch between these views cheaply — usually without copying any data — using a handful of core operations.

This chapter is short but **load-bearing**: shape errors are by far the most common bugs in NumPy and ML code. Get fluent with reshape, transpose, and the stacking functions, and 90% of those bugs disappear.

## `reshape` — rearrange the shape, keep the data

```python
a = np.arange(12)        # shape (12,)  : [0 1 2 ... 11]
a.reshape(3, 4)
# array([[ 0,  1,  2,  3],
#        [ 4,  5,  6,  7],
#        [ 8,  9, 10, 11]])

a.reshape(2, 6)
a.reshape(4, 3)
a.reshape(2, 2, 3)       # 3-D works too
```

The rule: the **product of the new shape must equal the size**. You can't reshape 12 elements into (3, 5) — that's 15 slots.

### The `-1` trick

If you let NumPy figure out one dimension, pass `-1`:

```python
a.reshape(3, -1)      # NumPy computes: 12 / 3 = 4, so shape (3, 4)
a.reshape(-1, 6)      # 12 / 6 = 2, so shape (2, 6)
a.reshape(-1)         # flatten to 1-D
```

You'll use `reshape(-1, ...)` constantly in ML, especially when an algorithm wants a "batch" of feature vectors and you have an image dataset.

### `reshape` returns a view (usually)

When possible, reshape returns a view — no data is copied:

```python
a = np.arange(12)
b = a.reshape(3, 4)
b[0, 0] = 999
print(a[0])    # 999 — same memory
```

It can fall back to a copy in rare cases involving non-contiguous arrays, but for normal code, treat reshape as a view operation.

## Transpose — swap axes

For 2-D, `.T` flips rows and columns:

```python
a = np.array([[1, 2, 3],
              [4, 5, 6]])    # shape (2, 3)

a.T
# array([[1, 4],
#        [2, 5],
#        [3, 6]])             shape (3, 2)
```

`a.T` is the matrix transpose you know from linear algebra. **It's a view, not a copy** — same memory, different access pattern.

For higher dimensions, use `np.transpose(a, axes=...)` or `a.transpose(...)` to reorder axes:

```python
a = np.zeros((2, 3, 4))          # shape (2, 3, 4)
a.transpose(2, 0, 1).shape       # (4, 2, 3)  — old axis 2 is now first, old 0 second, old 1 third
```

This is very common when moving image data between conventions — e.g., (height, width, channels) ↔ (channels, height, width).

## `flatten` vs `ravel` — both make 1-D, with one difference

```python
a = np.arange(12).reshape(3, 4)
a.flatten()    # always a copy
a.ravel()      # a view when possible (a copy otherwise)
```

Prefer `ravel` when you're just going to read; use `flatten` when you want a fresh independent copy.

## Adding and removing axes: `expand_dims` and `squeeze`

In ML you constantly need to *insert* an axis of length 1 — for example, turn a 1-D vector of 100 features into a "batch of 1" with shape (1, 100):

```python
v = np.array([1, 2, 3])           # shape (3,)
v[np.newaxis, :]                  # shape (1, 3)   — row vector
v[:, np.newaxis]                  # shape (3, 1)   — column vector
np.expand_dims(v, 0)              # same as the row version
np.expand_dims(v, 1)              # same as the column version
```

`np.newaxis` is just an alias for `None`. Using it in indexing inserts an axis of length 1.

Going the other way — collapse axes of length 1:

```python
a = np.zeros((1, 5, 1))           # shape (1, 5, 1)
a.squeeze().shape                 # (5,)        — both length-1 axes removed
a.squeeze(0).shape                # (5, 1)      — only axis 0
```

You'll need `expand_dims` constantly because operations like matrix multiplication and broadcasting require shapes to line up just right.

## Stacking arrays

Three core functions:

```python
a = np.array([1, 2, 3])
b = np.array([4, 5, 6])

np.concatenate([a, b])       # [1 2 3 4 5 6]            — joins along an existing axis
np.stack([a, b])             # [[1 2 3], [4 5 6]]       — adds a NEW axis
np.stack([a, b], axis=1)     # [[1 4], [2 5], [3 6]]
```

`concatenate` extends an existing dimension; `stack` adds a new dimension. For 2-D the convenience shortcuts are:

```python
np.vstack([a, b])    # stack vertically → shape (2, 3) here
np.hstack([a, b])    # stack horizontally → shape (6,) here
np.column_stack([a, b])   # treats 1-D as columns → shape (3, 2)
```

For 2-D inputs, `vstack` joins along axis 0 (more rows) and `hstack` joins along axis 1 (more columns). It does what you'd expect visually.

## Splitting arrays

The opposite of stacking:

```python
a = np.arange(12).reshape(3, 4)
np.split(a, 2, axis=1)   # split into 2 along axis 1 → two (3, 2) arrays
np.hsplit(a, 2)          # same thing for 2-D
np.vsplit(a, 3)          # split rows into 3 equal chunks
```

If the split isn't even, use `np.array_split` instead — it doesn't require an exact division.

## Putting it together — a real ML moment

Say you have 1000 images, each 28×28×3 (RGB), and you want a flat feature vector per image to feed into a basic ML model:

```python
images = np.zeros((1000, 28, 28, 3))      # 1000 RGB 28x28 images
flat = images.reshape(1000, -1)           # shape (1000, 2352)
```

One line. The `-1` says "figure it out": 28×28×3 = 2352. Now you have 1000 feature vectors of length 2352, ready for any standard ML algorithm.

## Recap — the cheatsheet

| Operation | Function |
|---|---|
| Change shape (same data) | `a.reshape(new_shape)` |
| Flatten to 1-D (view) | `a.ravel()` |
| Flatten to 1-D (copy) | `a.flatten()` |
| Transpose (2-D) | `a.T` |
| Reorder axes (n-D) | `a.transpose(axes_tuple)` |
| Insert axis of length 1 | `a[np.newaxis, :]` or `np.expand_dims(a, axis)` |
| Remove axes of length 1 | `a.squeeze()` |
| Join along existing axis | `np.concatenate([a, b], axis=...)` |
| Join along new axis | `np.stack([a, b], axis=...)` |
| Split | `np.split`, `np.array_split` |

## Exercises

1. Take `np.arange(24)` and reshape it to:
   - shape (4, 6)
   - shape (2, 3, 4)
   - shape (8, -1)   — using the `-1` trick
2. Transpose a (5, 3) matrix and confirm the new shape is (3, 5).
3. Given `v = np.array([1, 2, 3, 4])`, turn it into a column vector of shape (4, 1) using `np.newaxis`.
4. Stack three 1-D arrays of length 5 into a (3, 5) matrix.
5. Split a (6, 4) array into two (3, 4) arrays along axis 0.

Solutions in `solutions.py`. Next: [Chapter 5 — Broadcasting](../05-broadcasting/lesson.md).
