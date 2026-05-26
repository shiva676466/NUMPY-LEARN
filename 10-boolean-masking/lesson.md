# Chapter 10 — Boolean Masking & `where`

You already saw boolean indexing in chapter 3 (`a[a > 5]`). This chapter goes deeper: how to express conditional logic in vectorized form. The mental shift to make is that **in NumPy, you don't write `if/else` over array elements — you build masks and combine them.**

## Recap: comparison creates a mask

```python
a = np.array([1, 5, 3, 8, 2])
mask = a > 3       # array([False, True, False, True, False])
```

This boolean array is a **mask**. You use it three ways:

1. Filter: `a[mask]` — get only the elements where mask is True.
2. Count: `mask.sum()` — count True values (True is 1).
3. Assign: `a[mask] = 0` — modify only those elements.

```python
(a > 3).sum()      # 2  — how many elements > 3
(a > 3).mean()     # 0.4 — fraction of elements > 3
```

`.mean()` on a boolean mask gives the **fraction** that's True. Useful for quick stats: "what fraction of my data is positive?" = `(x > 0).mean()`.

## Combining conditions

The three boolean operators on arrays are `&`, `|`, `~` — and **you must parenthesize**:

```python
a = np.arange(10)
a[(a > 2) & (a < 7)]    # [3 4 5 6]
a[(a < 2) | (a > 7)]    # [0 1 8 9]
a[~(a > 5)]             # same as a[a <= 5]
```

Why the parens? Because in Python, `&` has lower precedence than `>` only sometimes — in expressions like `a > 2 & a < 7` it parses as `a > (2 & a) < 7`, which is wrong. **Always parenthesize each comparison.** Build it into muscle memory.

## `np.where` — vectorized if/else

`np.where(condition, value_if_true, value_if_false)` is the single most useful function for conditional logic:

```python
a = np.array([-3, -1, 0, 2, 5])
np.where(a > 0, a, -a)        # [3 1 0 2 5]   — absolute value
np.where(a > 0, 1, -1)         # [-1 -1 -1 1 1]  — sign
np.where(a > 0, a, 0)          # [0 0 0 2 5]    — ReLU!
```

That last one is exactly the ReLU activation function. We saw `np.maximum(x, 0)` does the same thing — both are idiomatic.

`np.where` can also be called with just one argument — it then returns the **indices** where the condition is true (think: "where is this true?"):

```python
a = np.array([10, 20, 30, 40, 50])
np.where(a > 25)         # (array([2, 3, 4]),)   — note: tuple
```

The result is a tuple, with one array per dimension. For 1-D arrays it's a tuple of length 1 (just unpack it). For 2-D:

```python
b = np.array([[1, 6, 3],
              [8, 2, 5]])
rows, cols = np.where(b > 4)
print(rows, cols)        # [0 1 1] [1 0 2]
b[rows, cols]            # [6 8 5]
```

## `np.select` — multi-branch if/elif/else

If you have more than two branches, `np.select` is the cleanest tool:

```python
a = np.array([-3, -1, 0, 2, 5, 10])
conds = [a < 0, a == 0, (a > 0) & (a < 5), a >= 5]
choices = ["negative", "zero", "small positive", "large positive"]
np.select(conds, choices, default="?")
# array(['negative', 'negative', 'zero', 'small positive', 'small positive', 'large positive'])
```

The conditions are checked in order; the first True wins. The default is used if none match.

## `np.clip` — keep values in a range

```python
a = np.array([-2, 0, 5, 11, 7])
np.clip(a, 0, 10)        # [0 0 5 10 7]   — everything in [0, 10]
```

This is the vectorized form of `min(max(x, lo), hi)` for every element. Wildly useful: clipping gradients in training, clipping pixel values to [0, 255], clipping log inputs to avoid `log(0)`.

## `nonzero` — indices of True values

`np.nonzero(mask)` is essentially the single-argument form of `where`:

```python
a = np.array([0, 3, 0, 5, 0, 7])
idx, = np.nonzero(a)     # (the comma unpacks the tuple)
print(idx)               # [1 3 5]
```

The two are interchangeable; `where` is more common.

## A bigger example: outlier removal

Suppose you have a (1000, 5) dataset and want to drop rows where any feature is more than 3 standard deviations from the mean:

```python
X = ...                                  # shape (1000, 5)
mu = X.mean(axis=0)                      # (5,)
sd = X.std(axis=0)                       # (5,)
z = np.abs((X - mu) / sd)                # (1000, 5)  — z-scores
keep = (z < 3).all(axis=1)               # (1000,)    — True if all features are OK
X_clean = X[keep]
print(f"Kept {keep.sum()} of {len(X)} rows")
```

Four lines. No loops. This is what makes NumPy worth learning — the mental model lets you express filtering rules at the level of *what you mean*, not *how to iterate*.

## Recap

- Comparisons return masks. Filter, count, mean, or assign with them.
- `&`, `|`, `~` for combining masks — **always parenthesize**.
- `np.where(cond, a, b)` is vectorized if/else.
- `np.where(cond)` alone returns the indices where condition is True.
- `np.select` for multi-branch logic.
- `np.clip` for "keep in range."

## Exercises

1. Given `a = np.arange(20)`, count how many elements are divisible by 3.
2. Given `a = np.array([-5, 3, -1, 0, 7])`, use `np.where` to produce `[1, 3, 1, 0, 7]` — replace negatives with their absolute value.
3. Using `np.select`, label each integer in `range(10)` as `"small"` (< 3), `"medium"` (3-6), or `"large"` (> 6).
4. Clip the elements of `np.linspace(-3, 3, 7)` to the range [-1, 1].
5. Given `X = rng.standard_normal((500, 4))`, drop rows where any value has |z| > 2.

Solutions in `solutions.py`. Next: [Chapter 11 — I/O and performance](../11-io-and-performance/lesson.md).
