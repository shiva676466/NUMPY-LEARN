# Chapter 1 — Foundations

## What is NumPy, really?

NumPy is a Python library built around **one single data structure**: the **`ndarray`** (n-dimensional array). Almost every other tool in the Python data and machine learning ecosystem — pandas, scikit-learn, PyTorch, TensorFlow, OpenCV, SciPy — is built on top of `ndarray` or speaks its language. If you understand `ndarray`, the rest of the ecosystem clicks into place.

So what is an `ndarray`? It is a **rectangular grid of values, all of the same type, stored together in one contiguous block of memory**. That sentence sounds simple but every word is doing work, so let's unpack it.

### "Rectangular grid"

A Python list can hold anything — `[1, "hello", [3, 4]]` is fine. A NumPy array is more restrictive: it must be a clean grid. A 1-D array is a row of numbers. A 2-D array is a table (rows × columns). A 3-D array is a stack of tables. And so on, up to as many dimensions as you want. This rigidity is the *price* you pay for NumPy. The *payoff* is speed.

### "All of the same type"

Every element in an array has the same data type — for example, all 64-bit floats (`float64`), or all 32-bit integers (`int32`). You don't get to mix `int` and `str` in the same array. Again, this is the price. And again, the payoff is speed: when the computer knows every element is exactly 8 bytes, it can do math on millions of them at once.

### "One contiguous block of memory"

A Python list is actually a list of *pointers* to Python objects scattered around in memory. To add two lists element-by-element, Python has to chase a pointer for each element, decode the object, find the value, and so on. A NumPy array is just a big slab of bytes laid out next to each other in RAM. That means modern CPUs can chew through it using vectorized instructions (SIMD) and tight inner loops written in C. **This is why NumPy is 10×–100× faster than Python for numerical work.**

## Why does NumPy exist?

Because Python is slow at math. Try this thought experiment: you want to add 1,000,000 numbers to another 1,000,000 numbers, element by element. In pure Python:

```python
a = list(range(1_000_000))
b = list(range(1_000_000))
c = [a[i] + b[i] for i in range(1_000_000)]
```

This takes ~80 milliseconds on a modern laptop. In NumPy:

```python
import numpy as np
a = np.arange(1_000_000)
b = np.arange(1_000_000)
c = a + b
```

This takes ~1 millisecond. **Roughly 80× faster, and the code is shorter.** That ratio gets much larger for more complex operations, and that's the whole game. Without NumPy, modern machine learning in Python would be impossible.

## Your first array

Open Python and follow along:

```python
import numpy as np   # the universal convention — always import as np

a = np.array([1, 2, 3, 4, 5])
print(a)             # [1 2 3 4 5]
print(type(a))       # <class 'numpy.ndarray'>
```

You just made a NumPy array. Two things to notice immediately:

1. There are **no commas** in the printed output. That's how NumPy distinguishes its own array printouts from Python list printouts. If you see commas, it's a list; if you see spaces, it's an array.
2. `type(a)` is `numpy.ndarray`. That's the type of every NumPy array, regardless of shape or dtype.

## The five attributes you'll use every day

Every array has metadata attached. These five attributes are the ones you'll inspect constantly:

```python
a = np.array([[1, 2, 3],
              [4, 5, 6]])

print(a.shape)     # (2, 3)       — 2 rows, 3 columns
print(a.ndim)      # 2            — number of dimensions
print(a.size)      # 6            — total number of elements
print(a.dtype)     # int64        — the data type of each element
print(a.itemsize)  # 8            — bytes per element (int64 = 8 bytes)
```

**`shape`** is the most important. It's a tuple describing the size along each dimension. `(2, 3)` means 2 along the first axis and 3 along the second — i.e., 2 rows and 3 columns. You will look at `.shape` a hundred times a day for the rest of your career.

**`ndim`** is just `len(shape)`. A 1-D array has ndim 1, a 2-D array has ndim 2, etc.

**`size`** is the product of the shape — total number of elements.

**`dtype`** is the data type. Common ones: `int32`, `int64`, `float32`, `float64`, `bool`. We'll dig into dtypes more later, but for now: NumPy picks one automatically based on the values you gave it.

**`itemsize`** is how many bytes each element takes. Useful when thinking about memory.

## The mental model: axes

When you go beyond 1-D, you need a clear mental picture of **axes**. The rule is simple but everyone gets it wrong at first, so we'll be explicit:

```python
a = np.array([[1, 2, 3],
              [4, 5, 6]])
# shape: (2, 3)
```

- **Axis 0** runs **down the rows** (the "vertical" direction). Length 2.
- **Axis 1** runs **across the columns** (the "horizontal" direction). Length 3.

Whenever you see `axis=0` in a NumPy function, it means "operate down the rows" — collapsing rows together. `axis=1` means "operate across columns" — collapsing columns together. We'll see this again and again in the aggregations chapter. **The axis number corresponds to the position in the shape tuple.**

In 3-D, axis 0 is depth (which "sheet" you're on), axis 1 is rows within a sheet, axis 2 is columns. Higher dimensions follow the same pattern.

## Lists vs. arrays — the subtle but huge difference

A common mistake is treating arrays like lists. Look at this:

```python
list_a = [1, 2, 3]
list_b = [4, 5, 6]
print(list_a + list_b)        # [1, 2, 3, 4, 5, 6]   <-- concatenation!

arr_a = np.array([1, 2, 3])
arr_b = np.array([4, 5, 6])
print(arr_a + arr_b)          # [5 7 9]              <-- element-wise!
```

**For lists, `+` means concatenate. For NumPy arrays, `+` means element-wise add.** This is true of every arithmetic operator: `+`, `-`, `*`, `/`, `**`, `%`. NumPy operations are **element-wise by default**. This is one of the reasons NumPy is so concise — you almost never write a `for` loop.

```python
arr_a * 3       # [3 6 9]    — multiply every element by 3
arr_a ** 2      # [1 4 9]    — square every element
arr_a + arr_b   # [5 7 9]    — element-wise add
arr_a * arr_b   # [4 10 18]  — element-wise multiply (NOT matrix multiply)
```

That last one trips up many beginners coming from a math background. `arr_a * arr_b` is **not** matrix multiplication; it's element-wise (also called the *Hadamard product*). For real matrix multiplication, use `@` or `np.matmul` (chapter 8).

## A common gotcha: integer overflow

NumPy uses the smallest int type it thinks it needs. Watch what happens:

```python
small = np.array([100, 100], dtype=np.int8)   # int8 holds -128 to 127
print(small + small)  # [-56 -56]   <-- overflowed silently!
```

`int8` can only hold values from -128 to 127. `100 + 100 = 200` wraps around to `-56`. NumPy does **not** raise an error during arithmetic — it silently overflows, the same way C does. (NumPy 2.x *does* raise an error when you try to *construct* an int8 array with values that don't fit, like `np.array([200], dtype=np.int8)` — but arithmetic still wraps quietly.) **When in doubt, use `float64` (the default for floating-point arrays) or `int64`.** If you read someone else's array from a file and arithmetic on it gives nonsense, check the dtype first.

## Why are we not just using Python lists?

Three reasons, summarized:

1. **Speed.** ~10×–100× faster for math because the data is contiguous and typed.
2. **Memory.** A list of 1,000,000 floats takes ~28 MB in Python (each float is a full PyObject). The same data in a NumPy `float64` array takes 8 MB. Roughly 3.5× less.
3. **Expressiveness.** `a + b`, `a * 3`, `a > 0` all work element-wise. You write almost no loops. Code is shorter and easier to read once you're fluent.

## Recap

- NumPy provides `ndarray`: a typed, rectangular, contiguous-in-memory grid of values.
- The five attributes to know: `.shape`, `.ndim`, `.size`, `.dtype`, `.itemsize`.
- The mental model is **axes**, and axis numbers correspond to positions in the shape tuple.
- Arithmetic on arrays is **element-wise** by default. This is the source of NumPy's speed and elegance.
- Watch out for integer dtype overflow.

---

## Exercises

Open `examples.py` and play with the code. Then try these. Solutions are in `solutions.py`.

1. Create a NumPy array containing the numbers 10, 20, 30, 40, 50. Print its `shape`, `dtype`, and `size`.
2. Create a 2-D array with shape (3, 4) using *any* values you like. Print its `ndim`.
3. Make two 1-D arrays of length 4 and compute their element-wise product. Compare to what `list * list` would do (try it!).
4. Create an array `[1, 2, 3]` with `dtype=np.int8`. Multiply it by 100. Explain what happened.

When you've done all four, move on to [Chapter 2 — Array creation](../02-array-creation/lesson.md).
