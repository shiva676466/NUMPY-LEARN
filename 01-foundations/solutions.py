"""Chapter 1 — Foundations: exercise solutions."""

import numpy as np


# 1. Array of 10, 20, 30, 40, 50 — print shape, dtype, size
a = np.array([10, 20, 30, 40, 50])
print("Exercise 1:")
print("  shape =", a.shape)   # (5,)
print("  dtype =", a.dtype)   # int64 on most systems
print("  size  =", a.size)    # 5


# 2. 2-D array with shape (3, 4), print ndim
b = np.array([[1, 2, 3, 4],
              [5, 6, 7, 8],
              [9, 10, 11, 12]])
print("\nExercise 2:")
print("  ndim =", b.ndim)     # 2


# 3. Two 1-D arrays of length 4, element-wise product; compare to list * list
arr_x = np.array([1, 2, 3, 4])
arr_y = np.array([5, 6, 7, 8])
print("\nExercise 3:")
print("  arr_x * arr_y       =", arr_x * arr_y)  # [5 12 21 32] — element-wise
# Note: list * list isn't valid in Python; list * int repeats. Beginners often
# expect list * list to work like NumPy. It doesn't.


# 4. int8 overflow demo
c = np.array([1, 2, 3], dtype=np.int8)
print("\nExercise 4:")
print("  c        =", c)
print("  c * 100  =", c * 100)
# Why? int8 holds -128..127. 1*100=100 fits, 2*100=200 wraps to -56,
# 3*100=300 wraps to 44. NumPy does C-style modular arithmetic on overflow.
