# Chapter 7 — Aggregations

An aggregation collapses an array (or a part of it) down to a smaller summary: a sum, a mean, a max, an index. This chapter is short because the functions are simple — but you'll use them constantly, and the **`axis` parameter** is where most bugs happen.

## The core functions

```python
np.sum(a)        # add everything up
np.mean(a)       # average
np.std(a)        # standard deviation
np.var(a)        # variance
np.min(a)        # smallest value
np.max(a)        # largest value
np.median(a)     # 50th percentile
np.percentile(a, 75)   # any percentile

np.argmin(a)     # INDEX of the smallest
np.argmax(a)     # INDEX of the largest
np.argsort(a)    # indices that would sort a

np.any(a)        # True if any element is truthy
np.all(a)        # True if all elements are truthy
np.count_nonzero(a)    # how many non-zero
np.cumsum(a)     # running sum
np.cumprod(a)    # running product
```

These all also exist as methods: `a.sum()`, `a.mean()`, etc. The method form is shorter and slightly preferred. Use whichever feels natural.

## The whole-array case

```python
a = np.array([[1, 2, 3],
              [4, 5, 6]])
a.sum()         # 21
a.mean()        # 3.5
a.max()         # 6
a.argmax()      # 5  -- flat index of the max
```

When called without `axis`, aggregations collapse the entire array to a single scalar (or single index, for argmin/argmax).

## The `axis` parameter — the thing you'll keep getting wrong at first

```python
a = np.array([[1, 2, 3],
              [4, 5, 6]])

a.sum(axis=0)    # [5 7 9]      sums COLUMNS (collapsed axis 0)
a.sum(axis=1)    # [6 15]       sums ROWS    (collapsed axis 1)
```

The phrasing that confuses everyone: **`axis=0` does NOT mean "operate on axis 0"; it means "collapse axis 0."** Or said differently, "iterate axis 0 and aggregate along it."

A mental model that helps: **the shape of the result has the chosen axis removed.**

- `a.shape == (2, 3)`.
- `a.sum(axis=0)` removes axis 0 → result shape `(3,)`.
- `a.sum(axis=1)` removes axis 1 → result shape `(2,)`.

If you can predict the result shape before running the code, you're fluent.

### Multiple axes at once

You can collapse several axes:

```python
a = np.zeros((10, 20, 30))
a.sum(axis=(0, 1)).shape    # (30,)        — collapsed both axis 0 and axis 1
a.sum(axis=(1, 2)).shape    # (10,)
```

### `keepdims=True` — the broadcasting helper

By default the collapsed axis is gone. Pass `keepdims=True` and it becomes length 1 instead — which keeps shapes aligned for broadcasting:

```python
a = np.array([[1, 2, 3],
              [4, 5, 6]])

a.sum(axis=1)                  # shape (2,)
a.sum(axis=1, keepdims=True)   # shape (2, 1)

# Why this matters — subtract row means from each row:
row_means = a.mean(axis=1, keepdims=True)   # (2, 1)
centered = a - row_means                     # (2, 3) - (2, 1) broadcasts cleanly
```

Without `keepdims=True`, `row_means` would be `(2,)`, which broadcasts against the **columns** of `a`, not the rows — and gives the wrong answer silently. **Always use `keepdims=True` when you're going to broadcast the result back against the original.**

## `argmin` / `argmax` — the index of the extremum

```python
a = np.array([3, 1, 4, 1, 5, 9, 2, 6])
a.argmax()      # 5     -- position of the 9
a.argmin()      # 1     -- position of the first 1
```

For 2-D, `argmax` returns the *flat* index by default — usually not what you want. Pass `axis`:

```python
m = np.array([[1, 9, 3],
              [4, 5, 6]])
m.argmax()             # 1     (flat — the 9)
m.argmax(axis=0)       # [1 0 1]   index of the max IN EACH COLUMN
m.argmax(axis=1)       # [1 2]     index of the max IN EACH ROW
```

In ML, `argmax(axis=1)` is how you turn a 2-D array of class probabilities into a 1-D vector of predicted class labels. You will do this thousands of times.

## Sorting and `argsort`

```python
a = np.array([3, 1, 4, 1, 5, 9, 2, 6])
np.sort(a)         # [1 1 2 3 4 5 6 9]   — sorted copy
a.sort()           # in-place sort (no return value)
np.argsort(a)      # indices that would sort a
```

`argsort` is the indirect form — instead of returning the sorted values, it returns the indices. Why does that matter? Because you can sort one array *by* another:

```python
names = np.array(["alice", "bob", "carol", "dan"])
ages = np.array([30, 25, 35, 28])

order = np.argsort(ages)
names[order]    # ['bob', 'dan', 'alice', 'carol']   — sorted by age!
```

This is the NumPy equivalent of `sorted(zip(names, ages), key=lambda x: x[1])` but vectorized.

## `any` / `all` — boolean reductions

```python
a = np.array([0, 1, 2, 3])
a.any()        # True   — at least one is non-zero
a.all()        # False  — not all are non-zero (the 0)

(a > 5).any()  # False
(a >= 0).all() # True
```

Useful for sanity checks: `assert (X >= 0).all(), "negative inputs!"`.

## Putting it all together: per-column stats

In real ML workflows you constantly compute per-feature stats on a (samples × features) array:

```python
X = ...                           # shape (1000, 20) — 1000 samples, 20 features

means = X.mean(axis=0)            # (20,)  — mean of each feature
stds  = X.std(axis=0)             # (20,)
mins  = X.min(axis=0)
maxs  = X.max(axis=0)

X_standardized = (X - means) / stds   # broadcasts (1000,20) - (20,) cleanly
```

That last line is the most common preprocessing step in all of machine learning.

## Recap

- Aggregations collapse arrays to summaries.
- `axis` is "the axis to collapse." The result shape has that axis removed.
- Use `keepdims=True` when you'll broadcast the result back.
- `argmax(axis=1)` is the workhorse for turning probability rows into class predictions.
- `argsort` lets you sort one array by another.

## Exercises

1. Given `a = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])`, compute the sum along rows and along columns. State the resulting shapes before running.
2. Given the same `a`, subtract the column means from every row.
3. Given a (5, 3) array of test scores (rows = students, cols = subjects), find which student has the highest *average* score. (Hint: `mean(axis=1).argmax()`.)
4. Given a (100, 10) array `probs` of class probabilities (rows sum to 1), produce a length-100 vector of predicted class labels.
5. Sort `arr = np.array([5, 2, 8, 1, 9, 3])` AND get the original indices in that sorted order.

Solutions in `solutions.py`. Next: [Chapter 8 — Linear algebra](../08-linear-algebra/lesson.md).
