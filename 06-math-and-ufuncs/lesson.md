# Chapter 6 — Math & Universal Functions

A **universal function** (ufunc) is a function that operates on an array element by element. Every arithmetic operator (`+`, `-`, `*`, `/`, `**`, `%`) is actually calling a ufunc behind the scenes. NumPy ships with about 60 ufuncs covering every mathematical operation you'll need. Knowing them well is the difference between writing slow loops and writing fast NumPy.

## The principle: vectorization

A ufunc takes one or more arrays and produces an array, operating element-wise but in C. **Never write a Python `for` loop over array elements when a ufunc exists.** The speedup is typically 10×–100×.

```python
x = np.arange(1_000_000)

# Slow — Python loop
out = np.zeros_like(x, dtype=float)
for i in range(len(x)):
    out[i] = np.sqrt(x[i])

# Fast — ufunc
out = np.sqrt(x)
```

These produce the same result, but the second one is roughly 100× faster.

## The arithmetic ufuncs

You already know these from chapter 1:

```python
a + b      # np.add(a, b)
a - b      # np.subtract(a, b)
a * b      # np.multiply(a, b)
a / b      # np.divide(a, b)
a // b     # np.floor_divide(a, b)
a % b      # np.mod(a, b)
a ** b     # np.power(a, b)
-a         # np.negative(a)
```

The operator forms and function forms are interchangeable. Operators are nicer for code; the function forms are useful when you want to pass them as arguments (e.g., to `reduce` — see below).

## Math functions

```python
np.sqrt(x)             # square root
np.exp(x)              # e^x
np.log(x)              # natural log
np.log2(x)             # log base 2
np.log10(x)            # log base 10
np.log1p(x)            # log(1 + x), numerically stable for tiny x
np.expm1(x)            # exp(x) - 1, numerically stable for tiny x

np.sin(x), np.cos(x), np.tan(x)
np.arcsin(x), np.arccos(x), np.arctan(x)
np.arctan2(y, x)       # like atan2 — handles all quadrants

np.abs(x)              # absolute value
np.sign(x)             # -1, 0, or 1
np.floor(x), np.ceil(x), np.round(x)
np.maximum(a, b)       # element-wise max of two arrays
np.minimum(a, b)       # element-wise min of two arrays
```

A subtlety: `np.maximum` is **element-wise** between two arrays; `np.max` returns the maximum value within a single array (that's an aggregation, chapter 7). Two completely different functions despite the similar names.

## Comparison ufuncs — they return boolean arrays

```python
a = np.array([1, 2, 3, 4, 5])
a > 2          # [False False True True True]
a == 3         # [False False True False False]
a != 0         # [True ... True]
```

These return boolean arrays, which you can feed directly into boolean indexing (chapter 3). Logical ufuncs:

```python
np.logical_and(a > 1, a < 5)
np.logical_or(a < 2, a > 4)
np.logical_not(a > 2)
# Or with bitwise operators (preferred for boolean arrays):
(a > 1) & (a < 5)
```

## Watch out: divide-by-zero and log of zero

By default, NumPy lets these slide with a warning and produces `inf` or `nan`:

```python
np.array([1.0, 0.0, -1.0]) / 0   # RuntimeWarning, returns [inf nan -inf]
np.log(np.array([1.0, 0.0]))     # RuntimeWarning, returns [0. -inf]
np.log(np.array([-1.0]))         # RuntimeWarning, returns [nan]
```

This is a feature, not a bug — your computation continues with `nan`/`inf`, and you can `np.isnan(x)` / `np.isinf(x)` later. But if you'd rather crash on bad math:

```python
np.seterr(divide='raise', invalid='raise')   # now it throws an error
```

## In-place operations

Most ufuncs have an in-place form via the `out=` argument, and the operator equivalents `+=`, `-=`, `*=`, `/=` already work in place:

```python
a = np.arange(10).astype(float)
a += 1                     # in-place, no new allocation
np.sqrt(a, out=a)          # in-place sqrt
```

For huge arrays, in-place ops save memory.

## Reductions on ufuncs (`reduce`, `accumulate`)

Every ufunc has a `.reduce()` method that collapses an axis. The most useful are `np.add.reduce` (which is just `sum`) and `np.multiply.reduce` (a *product*).

```python
np.add.reduce(np.arange(5))         # 0+1+2+3+4 = 10
np.multiply.reduce(np.arange(1, 6)) # 1*2*3*4*5 = 120 — factorial of 5!
```

And `.accumulate()` gives the running version:

```python
np.add.accumulate(np.arange(5))     # [0 1 3 6 10]   cumulative sum
np.multiply.accumulate(np.arange(1, 6))  # [1 2 6 24 120]
```

You'll usually use the named versions (`np.cumsum`, `np.cumprod`) but it's good to know they're all ufunc reductions under the hood.

## A note on `nan` ufuncs

Most reductions and aggregations have `nan`-safe versions: `np.nansum`, `np.nanmean`, `np.nanmax`, etc. They skip `NaN` values instead of propagating them. Useful when you have missing data.

```python
a = np.array([1.0, 2.0, np.nan, 4.0])
a.sum()           # nan      — the nan poisons the result
np.nansum(a)      # 7.0      — ignores the nan
```

## Why this matters for ML

In ML, almost every operation is a ufunc:

- **Activation functions** like ReLU, sigmoid, tanh: each is a one-line ufunc.
- **Loss functions** like mean squared error: subtract, square, mean. Each is a ufunc.
- **Gradients**: ditto.

Example — sigmoid in NumPy:

```python
def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))
```

That's it. Works on any-shape input thanks to broadcasting and ufuncs.

ReLU:

```python
def relu(x):
    return np.maximum(x, 0)
```

One line, no loop, blazingly fast on millions of values.

## Recap

- Ufuncs are element-wise vectorized operations: 10×–100× faster than loops.
- All arithmetic operators are ufuncs.
- Math functions (`sqrt`, `exp`, `log`, `sin`, ...) are ufuncs.
- Comparison ops return boolean arrays.
- `nan` and `inf` propagate by default — use `np.nansum` / `np.nanmean` etc. to skip NaNs.

## Exercises

1. Given `x = np.linspace(0, 2*np.pi, 100)`, compute `y = sin(x) * exp(-x/3)`.
2. Implement `sigmoid(x) = 1 / (1 + exp(-x))` and apply it to `np.array([-5, -1, 0, 1, 5])`.
3. Implement `relu(x) = max(x, 0)` using `np.maximum`. Test on `[-3, -1, 0, 2, 5]`.
4. Given `a = np.array([1.0, 0.0, -1.0])`, what does `np.log(a)` produce? Then suppress the warning and apply `np.where` to replace `nan`/`-inf` with `-999`.
5. Compute `factorial(10)` using `np.multiply.reduce`.

Solutions in `solutions.py`. Next: [Chapter 7 — Aggregations](../07-aggregations/lesson.md).
