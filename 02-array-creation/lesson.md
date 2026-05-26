# Chapter 2 — Array Creation

In practice, you almost never type out arrays by hand. You build them. NumPy gives you a dozen "factory" functions for that. This chapter introduces all of them and — more importantly — teaches you *when to reach for which one*.

## From a Python list (or list of lists)

```python
import numpy as np

a = np.array([1, 2, 3])              # 1-D
b = np.array([[1, 2, 3], [4, 5, 6]]) # 2-D
c = np.array([[[1, 2], [3, 4]],
              [[5, 6], [7, 8]]])     # 3-D
```

`np.array` looks at the structure of what you give it and figures out the shape automatically. The dtype is also inferred from the values — pass integers, get an `int64` array; pass at least one float, get a `float64` array.

You can be explicit if you want:

```python
np.array([1, 2, 3], dtype=np.float32)   # forces float32
```

## Arrays full of a single value

These are the workhorses. You'll use `zeros` constantly when initializing weight matrices, accumulators, masks, and so on.

```python
np.zeros(5)                # [0. 0. 0. 0. 0.]            shape (5,)
np.zeros((3, 4))           # 3x4 grid of zeros
np.ones((2, 3))            # 2x3 grid of ones
np.full((2, 2), 7)         # 2x2 grid where every value is 7
np.full((2, 2), 3.14)      # works for floats too
```

A few things to internalize here:

- The **shape** is always passed as a tuple for 2-D and higher: `(3, 4)`, not `3, 4` directly. A bare integer like `np.zeros(5)` is fine because it's unambiguous as 1-D.
- The **default dtype is `float64`** for `zeros`, `ones`, and `empty`. If you want integers, say so: `np.zeros((3, 4), dtype=np.int32)`.

### `np.empty` — fast but dangerous

```python
np.empty((1000, 1000))   # allocates memory, leaves it uninitialized
```

`empty` is faster than `zeros` because it doesn't bother filling the memory — but the values you get are whatever was sitting in that memory before (random garbage). Only use it when you're about to fill every cell yourself. **For learning, just use `zeros`.**

## Ranges of numbers

There are two functions for this, and beginners constantly confuse them. Let's nail it down once.

### `np.arange` — like Python's `range`

```python
np.arange(10)           # [0 1 2 3 4 5 6 7 8 9]      (stop only)
np.arange(2, 10)        # [2 3 4 5 6 7 8 9]          (start, stop)
np.arange(0, 1, 0.1)    # [0. 0.1 0.2 ... 0.9]       (start, stop, step)
```

Just like Python's `range`: **stop is exclusive**. `np.arange(0, 10)` does not include 10.

**Watch out:** `arange` with a floating-point step can give surprising lengths because of floating-point arithmetic. `np.arange(0, 1, 0.1)` happens to give 10 values, but `np.arange(0, 1.1, 0.1)` might give 11 or 12 depending on rounding. **For evenly-spaced floats, prefer `linspace`.**

### `np.linspace` — N evenly-spaced points

```python
np.linspace(0, 1, 5)      # [0.   0.25 0.5  0.75 1.  ]
np.linspace(0, 10, 11)    # [0. 1. 2. 3. 4. 5. 6. 7. 8. 9. 10.]
```

`linspace(start, stop, num)` gives you exactly `num` points, **and stop is inclusive by default**. This is what you want when plotting curves: "give me 100 x values from -π to π so I can plot a sine wave."

```python
# Classic use case
x = np.linspace(-np.pi, np.pi, 100)
y = np.sin(x)
```

### The rule of thumb

- Need integers like 0, 1, 2, ..., N-1? Use `arange`.
- Need evenly-spaced floats with a guaranteed count? Use `linspace`.

## The identity matrix

```python
np.eye(3)
# array([[1., 0., 0.],
#        [0., 1., 0.],
#        [0., 0., 1.]])

np.eye(3, 5)   # non-square: 3 rows, 5 cols, 1s on the diagonal
```

You'll use `eye` when initializing identity transforms, doing linear algebra, or testing.

## Like another array

Frequently you want a new array that matches the shape and dtype of an existing one — but filled with zeros or ones. NumPy has dedicated functions for this:

```python
a = np.array([[1, 2, 3],
              [4, 5, 6]])

np.zeros_like(a)   # same shape and dtype as a, filled with 0
np.ones_like(a)    # same, filled with 1
np.full_like(a, 7) # same, filled with 7
np.empty_like(a)   # same, uninitialized
```

This is a very common pattern in machine learning: "make me an accumulator the same shape as my weights."

## Random arrays — preview

This whole topic gets its own chapter (chapter 9), but for now know that:

```python
rng = np.random.default_rng(42)         # 42 is the seed
rng.random((3, 3))                      # 3x3 uniform [0, 1)
rng.standard_normal((3, 3))             # 3x3 N(0, 1)
rng.integers(0, 10, (3, 3))             # 3x3 ints in [0, 10)
```

Use the new `Generator` API (`default_rng`), not the old `np.random.rand` / `np.random.randn` functions. The old API still works but is considered legacy.

## Choosing dtype on creation

You can pass `dtype=` to almost every creation function:

```python
np.zeros((3, 3), dtype=np.float32)
np.ones((3, 3), dtype=np.int8)
np.array([1, 2, 3], dtype=np.float64)
```

When does dtype matter?

- **Memory:** `float32` uses half the memory of `float64`. For huge arrays (think: image datasets), this matters.
- **Speed:** In some cases `float32` is faster on GPUs and SIMD instructions.
- **Precision:** `float32` has ~7 decimal digits of precision; `float64` has ~15. For most ML the difference is invisible — `float32` is the standard in deep learning.
- **Integer overflow:** as we saw in chapter 1, picking too small an int type silently wraps around.

**Default to `float64` until you have a reason to change it.**

## Cheatsheet — when to use what

| You want | Use |
|---|---|
| Array from a literal Python list | `np.array(list)` |
| Array of all zeros | `np.zeros(shape)` |
| Array of all ones | `np.ones(shape)` |
| Array of any constant | `np.full(shape, value)` |
| Identity matrix | `np.eye(n)` |
| Sequence of integers | `np.arange(start, stop, step)` |
| Evenly spaced floats | `np.linspace(start, stop, num)` |
| Shape matches existing array | `np.zeros_like(a)`, `np.ones_like(a)`, `np.full_like(a, v)` |
| Random | `rng = np.random.default_rng(seed)`, then `rng.random(...)` |

## Exercises

1. Create a 1-D array of the first 20 even numbers.
2. Create a 4×4 matrix where every value is 9.
3. Create 50 evenly spaced points between -1 and 1 (inclusive on both ends).
4. Given `a = np.array([[1, 2], [3, 4]])`, create another array of the same shape and dtype, but filled with -1.
5. Create a 3×3 matrix of standard-normal random numbers using `default_rng` with seed 0.

Solutions in `solutions.py`. When done, head to [Chapter 3 — Indexing & slicing](../03-indexing-slicing/lesson.md).
