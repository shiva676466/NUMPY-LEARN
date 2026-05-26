"""
Chapter 1 — Foundations: runnable examples.

Run this file with:  python examples.py
Then change things and re-run. Break it. Fix it. That's how this sticks.
"""

import numpy as np


def section(title):
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


# ---------------------------------------------------------------
section("1. Your first array")
# ---------------------------------------------------------------
a = np.array([1, 2, 3, 4, 5])
print("a =", a)
print("type(a) =", type(a))


# ---------------------------------------------------------------
section("2. The five attributes")
# ---------------------------------------------------------------
b = np.array([[1, 2, 3],
              [4, 5, 6]])
print("b =")
print(b)
print("b.shape    =", b.shape)
print("b.ndim     =", b.ndim)
print("b.size     =", b.size)
print("b.dtype    =", b.dtype)
print("b.itemsize =", b.itemsize, "bytes per element")
print("total mem  =", b.size * b.itemsize, "bytes")


# ---------------------------------------------------------------
section("3. Lists vs arrays — the crucial difference")
# ---------------------------------------------------------------
list_a = [1, 2, 3]
list_b = [4, 5, 6]
print("list + list (concatenates):", list_a + list_b)

arr_a = np.array([1, 2, 3])
arr_b = np.array([4, 5, 6])
print("arr  + arr  (element-wise):", arr_a + arr_b)
print("arr  * arr  (element-wise):", arr_a * arr_b)
print("arr  * 3    (scalar mult) :", arr_a * 3)
print("arr  ** 2   (element-wise):", arr_a ** 2)


# ---------------------------------------------------------------
section("4. Speed comparison — Python list vs NumPy")
# ---------------------------------------------------------------
import time

N = 1_000_000

py_a = list(range(N))
py_b = list(range(N))
t0 = time.time()
py_c = [py_a[i] + py_b[i] for i in range(N)]
t_py = time.time() - t0
print(f"Python list add ({N:,} elements): {t_py*1000:.1f} ms")

np_a = np.arange(N)
np_b = np.arange(N)
t0 = time.time()
np_c = np_a + np_b
t_np = time.time() - t0
print(f"NumPy array add ({N:,} elements): {t_np*1000:.2f} ms")
print(f"NumPy is ~{t_py/t_np:.0f}x faster")


# ---------------------------------------------------------------
section("5. Axes — the mental model")
# ---------------------------------------------------------------
m = np.array([[1, 2, 3],
              [4, 5, 6]])
print("m has shape", m.shape)
print("axis 0 runs down rows    (length", m.shape[0], ")")
print("axis 1 runs across cols  (length", m.shape[1], ")")
print("Sum along axis 0 (collapse rows)   :", m.sum(axis=0))   # [5 7 9]
print("Sum along axis 1 (collapse columns):", m.sum(axis=1))   # [6 15]


# ---------------------------------------------------------------
section("6. The integer overflow gotcha")
# ---------------------------------------------------------------
small = np.array([100, 100], dtype=np.int8)   # 100 fits in int8 (-128..127)
print("int8 max is 127. Watch:")
print("small         =", small)
print("small + small =", small + small, "<-- silent overflow! 200 wraps to -56")
print("Use float64 or int64 to be safe in real work.")
