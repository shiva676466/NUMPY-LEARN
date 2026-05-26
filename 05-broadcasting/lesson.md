# Chapter 5 — Broadcasting

If you remember nothing else from this entire course, remember **broadcasting**. It is the single most powerful idea in NumPy. Once it clicks, you write code that would take 20 lines of nested loops in pure Python as 1 line of NumPy.

## The motivating question

Suppose you have a 100-image dataset, each image 28×28 pixels in grayscale:

```python
images = np.random.random((100, 28, 28))   # 100 images
mean = images.mean()                       # one scalar — the average pixel
```

You want to subtract that scalar from every single pixel. The naive code:

```python
for i in range(100):
    for r in range(28):
        for c in range(28):
            images[i, r, c] -= mean
```

In NumPy:

```python
centered = images - mean
```

**One line.** No loops. How does NumPy know to subtract `mean` from every element? **Broadcasting.**

## What broadcasting is

When you do arithmetic between two arrays of different shapes, NumPy does **not** crash. Instead it tries to *stretch* one or both arrays to a common shape — but without actually copying any data. If the stretching follows the rules (below), it works. If it doesn't, you get an error.

The simplest case is a scalar with an array:

```python
np.array([1, 2, 3]) + 10       # [11 12 13]
```

The scalar 10 is treated *as if* it were `[10, 10, 10]`, then added element-wise. NumPy doesn't actually allocate `[10, 10, 10]` — it just reads 10 over and over. That's the "without copying" part. Broadcasting is **free**.

## The three rules

When NumPy tries to broadcast two arrays:

**Rule 1.** If the two arrays have different numbers of dimensions, prepend `1`s to the shape of the smaller one until they match.

**Rule 2.** Walk through the shapes from right to left. At each axis, the two sizes must either be **equal**, or **one of them must be 1**. Otherwise → error.

**Rule 3.** An axis of size 1 is "stretched" to match the other one.

That's it. Three rules. Let's apply them.

## Example 1: 1-D + 2-D

```python
a = np.array([[1, 2, 3],
              [4, 5, 6]])     # shape (2, 3)
b = np.array([10, 20, 30])    # shape (3,)
a + b
```

Apply the rules:

- Shapes: `(2, 3)` and `(3,)`.
- Rule 1: `(3,)` becomes `(1, 3)`.
- Rule 2 (right to left): axis -1 has sizes 3 and 3 ✓. Axis -2 has sizes 2 and 1 ✓.
- Rule 3: the size-1 axis gets stretched to 2.
- Final broadcast shape: `(2, 3)`. `b` is treated as if it were `[[10, 20, 30], [10, 20, 30]]`.

Result:

```python
# array([[11, 22, 33],
#        [14, 25, 36]])
```

This means **"add `b` to every row of `a`."** Read that pattern carefully — it's everywhere in ML (think: adding a bias vector to every sample in a batch).

## Example 2: Column vector + row vector

A surprisingly powerful pattern:

```python
col = np.array([[1], [2], [3]])    # shape (3, 1)
row = np.array([10, 20, 30])       # shape (3,)
col + row
```

Apply the rules:

- Shapes: `(3, 1)` and `(3,)` → after rule 1: `(3, 1)` and `(1, 3)`.
- Rule 2: axis -1 has sizes 1 and 3 ✓. Axis -2 has sizes 3 and 1 ✓.
- Both axes need stretching. Final broadcast shape: `(3, 3)`.

```python
# array([[11, 21, 31],
#        [12, 22, 32],
#        [13, 23, 33]])
```

You just built the full addition table for `col[i] + row[j]` in one operation — **no nested loop**. This trick (column + row → 2-D grid) is the basis of computing pairwise distances, outer products, lookup tables, and a thousand other things.

## Example 3: When broadcasting FAILS

```python
a = np.zeros((3, 4))
b = np.zeros((3, 2))
a + b   # ERROR: shapes (3,4) and (3,2) not aligned
```

Walking right to left: axis -1 has 4 and 2 — neither equals the other, neither is 1 → error. The error message NumPy gives is `operands could not be broadcast together with shapes (3,4) (3,2)`. **When you see that error, mentally walk through the rules and find the axis where neither size is 1 and they don't match.**

## How to MAKE broadcasting work

Often you have two arrays that *should* combine but the shapes don't fit. Reshape one to insert a length-1 axis:

```python
images = np.zeros((100, 28, 28))      # 100 grayscale images
row_means = images.mean(axis=2)        # shape (100, 28) — mean per row

# I want: subtract each image's per-row means from each pixel in that row.
# images shape: (100, 28, 28)
# row_means:    (100, 28)
# Right-to-left: 28 vs 28 (the columns), 28 vs 100  — mismatch!
# We need row_means to have a "column" axis of size 1.

result = images - row_means[:, :, np.newaxis]   # row_means shape becomes (100, 28, 1)
# Now (100, 28, 28) and (100, 28, 1) broadcast cleanly.
```

That `[:, :, np.newaxis]` is one of the most useful tricks in NumPy. **Whenever shapes refuse to broadcast, insert a `np.newaxis` (or `None`) where you need a length-1 axis to align things.**

## The killer example: pairwise distances

Suppose you have 100 points in 3-D space, shape `(100, 3)`. You want a (100, 100) matrix where entry `(i, j)` is the Euclidean distance between point `i` and point `j`.

Naive (slow):

```python
n = 100
dist = np.zeros((n, n))
for i in range(n):
    for j in range(n):
        dist[i, j] = np.sqrt(((points[i] - points[j]) ** 2).sum())
```

Broadcasting (~100× faster, one line):

```python
diff = points[:, np.newaxis, :] - points[np.newaxis, :, :]   # shape (100, 100, 3)
dist = np.sqrt((diff ** 2).sum(axis=2))                       # shape (100, 100)
```

What happened?

- `points[:, np.newaxis, :]` has shape `(100, 1, 3)`.
- `points[np.newaxis, :, :]` has shape `(1, 100, 3)`.
- They broadcast against each other to `(100, 100, 3)`. Element `(i, j, :)` is `points[i] - points[j]`.
- Square, sum along axis 2 (the coordinate axis), sqrt → `(100, 100)`.

**This is the heart of K-Means, K-Nearest-Neighbors, and many other algorithms.** We'll build K-Means from this exact pattern in chapter 15.

## Common mistakes

**Mistake 1: forgetting that 1-D shapes left-align with the rightmost axis.**
`(3,)` aligns with the *last* axis, not the first. To broadcast against the first axis, reshape to `(3, 1)` or use `[:, np.newaxis]`.

**Mistake 2: trying to broadcast (5, 3) and (3, 5).**
These don't broadcast. They have the same total size but their axes don't line up. You probably want `a @ b` (matrix multiply) — see chapter 8.

**Mistake 3: using broadcasting where you wanted matrix multiply.**
`a * b` is element-wise. `a @ b` is matrix multiplication. Element-wise on two non-matching shapes will try to broadcast and may quietly do the wrong thing.

## Recap

- Broadcasting lets arrays of different shapes combine **as if** the smaller one were tiled to match the bigger one, **without copying data**.
- The rules: pad with 1s on the left, then each axis must match or be 1.
- Use `np.newaxis` / `None` to add length-1 axes where you need to align shapes.
- Broadcasting + a length-1 axis = pairwise everything, in one line.

## Exercises

1. Make a 3×3 array `a`. Add the vector `[100, 200, 300]` to every row. Then add it to every column instead.
2. Build a 10×10 "multiplication table" using broadcasting (`m[i, j] = (i+1) * (j+1)`). One line.
3. Given `x = np.arange(5)` and `y = np.arange(5)`, build the 5×5 grid `g` where `g[i, j] = x[i]**2 + y[j]**2`. No loops.
4. Given `points = np.random.random((50, 2))`, compute the 50×50 pairwise Euclidean distance matrix.
5. Given an image array of shape `(H, W, 3)`, subtract the per-channel mean from every pixel. (Hint: compute the mean with `axis=(0, 1)`.)

Solutions in `solutions.py`. Next: [Chapter 6 — Math & universal functions](../06-math-and-ufuncs/lesson.md).
