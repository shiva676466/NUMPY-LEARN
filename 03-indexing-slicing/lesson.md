# Chapter 3 — Indexing & Slicing

Getting data out of arrays is something you do constantly, and NumPy gives you a richer toolbox than Python lists. You have **four** ways to index, and they're all useful:

1. **Basic indexing** — single elements, by integer position
2. **Slicing** — ranges, like Python lists (but multi-dimensional)
3. **Fancy indexing** — pick any set of indices using an integer array
4. **Boolean indexing** — pick elements that match a condition

Once you can move between these four fluently, you write almost no `for` loops.

## 1. Basic indexing

For 1-D arrays, this looks just like a Python list:

```python
a = np.array([10, 20, 30, 40, 50])
a[0]    # 10
a[-1]   # 50
```

For higher dimensions, **use one bracket pair with comma-separated indices** — *not* `a[i][j]`. Both work, but the comma form is faster and idiomatic:

```python
b = np.array([[1, 2, 3],
              [4, 5, 6],
              [7, 8, 9]])

b[0, 0]      # 1     (row 0, col 0)
b[1, 2]      # 6     (row 1, col 2)
b[-1, -1]    # 9     (last row, last col)
```

The reason `b[i, j]` is preferred over `b[i][j]`: `b[i]` first creates a new 1-D view of row `i`, then `[j]` indexes into that. The comma form does it in one step.

## 2. Slicing

Standard Python slice syntax `start:stop:step` works on each axis:

```python
a = np.arange(10)        # [0 1 2 3 4 5 6 7 8 9]
a[2:5]                   # [2 3 4]      stop is exclusive
a[::2]                   # [0 2 4 6 8]  every other
a[::-1]                  # [9 8 7 ... 0] reversed
```

For 2-D, give a slice per axis, separated by commas:

```python
b = np.array([[ 1,  2,  3,  4],
              [ 5,  6,  7,  8],
              [ 9, 10, 11, 12]])

b[0, :]        # [1 2 3 4]          row 0, all cols
b[:, 0]        # [1 5 9]            all rows, col 0
b[0:2, 1:3]    # [[2 3], [6 7]]     rows 0-1, cols 1-2
b[:, ::-1]     # reverse columns
```

A bare `:` means "all of this axis." That's the most common slice you'll write.

### Slicing returns a VIEW, not a copy

This is one of the most important things in the whole course. **Pay attention.**

```python
a = np.arange(10)
b = a[3:7]      # slice
b[0] = 999      # modify b
print(a)        # [ 0 1 2 999 4 5 6 7 8 9]   <-- a CHANGED!
```

A slice is a **view** — a new array object that points to the same underlying memory as the original. Modifying the view modifies the original. This is by design: it lets NumPy avoid copying data when you don't need to.

If you want a real copy, call `.copy()`:

```python
b = a[3:7].copy()
b[0] = 999      # a is untouched now
```

How do you know if something is a view? Check `.base`:

```python
b = a[3:7]
b.base is a       # True  — b is a view of a
c = a.copy()
c.base is None    # True  — c is its own data
```

Why does this matter? Two reasons:

- **Performance:** slicing huge arrays is free if you don't need a copy.
- **Bugs:** if you forget about it, you'll silently corrupt other variables.

## 3. Fancy indexing (integer array indexing)

You can pass an array of indices to grab elements out of order or with repetition:

```python
a = np.array([10, 20, 30, 40, 50])
a[[0, 2, 4]]       # [10 30 50]
a[[0, 0, 0, 1]]    # [10 10 10 20]   — repeats are fine
```

For 2-D, you can fancy-index along each axis:

```python
b = np.array([[ 1,  2,  3],
              [ 4,  5,  6],
              [ 7,  8,  9]])

rows = [0, 2]
cols = [1, 2]
b[rows, cols]      # [2 9]   — picks b[0,1] and b[2,2]
```

Notice that NumPy pairs `rows` and `cols` element-wise — it does **not** give you a 2×2 grid. To get a 2×2 grid, you need to broadcast indices (covered properly in chapter 5):

```python
b[np.ix_(rows, cols)]
# array([[2, 3],
#        [8, 9]])
```

**Fancy indexing always returns a copy, never a view.** This is a quiet but important difference from slicing.

## 4. Boolean indexing

Pass an array of booleans the same shape as the axis you're indexing, and NumPy keeps the elements where the mask is `True`:

```python
a = np.array([10, 20, 30, 40, 50])
mask = np.array([True, False, True, False, True])
a[mask]            # [10 30 50]
```

The real power comes when you build the mask from a comparison:

```python
a > 25             # [False False True True True]
a[a > 25]          # [30 40 50]
```

`a > 25` returns a boolean array the same shape as `a`. Indexing `a` with it keeps only the elements where the comparison is `True`. **This is how you filter in NumPy — no `for` loop, no `if`, no list comprehension.**

You can combine conditions with `&` (and), `|` (or), `~` (not) — **always with parentheses, because of Python's operator precedence**:

```python
a[(a > 15) & (a < 45)]    # [20 30 40]
a[(a < 15) | (a > 45)]    # [10 50]
```

Do **not** use Python's `and` / `or` / `not` on arrays — those expect a single True/False and will throw "The truth value of an array is ambiguous." Use the bitwise operators `&`, `|`, `~`.

You can also assign through a boolean mask:

```python
a = np.array([1, -2, 3, -4, 5])
a[a < 0] = 0
print(a)          # [1 0 3 0 5]   — clip negatives to zero
```

This pattern shows up everywhere: "wherever this condition holds, set the value to ..."

## Combining all four

In real code you mix these freely:

```python
images = np.zeros((100, 28, 28))   # 100 images, each 28x28

# Grab images 5, 10, 15 — the top-left 14x14 of each
crops = images[[5, 10, 15], :14, :14]
print(crops.shape)     # (3, 14, 14)
```

That's fancy indexing on axis 0 combined with slicing on axes 1 and 2. Powerful and one line.

## Assigning vs reading

Everything above worked for *reading* values. Assignment uses the exact same syntax:

```python
a = np.zeros((3, 3))
a[0, 0] = 1                # single element
a[1, :] = [4, 5, 6]        # whole row
a[:, 0] = 9                # whole column (broadcasts)
a[a == 0] = -1             # all zeros become -1
```

That last form — assigning through a boolean mask — is the NumPy equivalent of a `for ... if ...` loop.

## Common pitfalls

**Pitfall 1: forgetting that slices are views.**
You modify a slice and silently change the original. Always `.copy()` when you need independence.

**Pitfall 2: using `and` / `or` on arrays.**
Use `&` / `|` / `~` and parenthesize.

**Pitfall 3: confusing fancy indexing shapes.**
`b[[0, 2], [1, 2]]` is **not** a 2×2 grid — it's `[b[0,1], b[2,2]]`. For a grid use `np.ix_` or broadcasting.

**Pitfall 4: shape mismatches in assignment.**
`a[:, 0] = [1, 2, 3]` works only if `a` has 3 rows. Get the shape right and NumPy is happy.

## Exercises

1. Given `a = np.arange(20).reshape(4, 5)`, extract:
   - the third row
   - the last column
   - the 2×2 top-left block
   - every other column
2. Given `a = np.array([3, 1, 4, 1, 5, 9, 2, 6, 5, 3])`, return all elements greater than 3.
3. Replace all odd numbers in `np.arange(10)` with -1.
4. Given a 2-D array `b`, write one line that selects the rows whose first element is positive.
5. Make a 5×5 array of zeros. Set the diagonal to 1 using fancy indexing (don't use `np.eye`).

Solutions in `solutions.py`. Next: [Chapter 4 — Shape manipulation](../04-shape-manipulation/lesson.md).
