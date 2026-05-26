"""Chapter 3 — exercise solutions."""

import numpy as np

# 1
a = np.arange(20).reshape(4, 5)
print("a =\n", a)
print("third row     :", a[2, :])
print("last column   :", a[:, -1])
print("top-left 2x2  :\n", a[:2, :2])
print("every other col:\n", a[:, ::2])

# 2
b = np.array([3, 1, 4, 1, 5, 9, 2, 6, 5, 3])
print("\n2. b[b > 3] =", b[b > 3])

# 3
c = np.arange(10)
c[c % 2 == 1] = -1
print("\n3.", c)

# 4
d = np.array([[1, 2], [-3, 4], [5, -6], [-7, -8]])
print("\n4. positive-first-element rows:\n", d[d[:, 0] > 0])

# 5
m = np.zeros((5, 5))
i = np.arange(5)
m[i, i] = 1
print("\n5.\n", m)
