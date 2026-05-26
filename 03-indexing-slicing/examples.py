"""Chapter 3 — Indexing & Slicing: runnable examples."""

import numpy as np


def section(t):
    print("\n" + "=" * 60 + "\n" + t + "\n" + "=" * 60)


section("Basic indexing")
b = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
print("b =\n", b)
print("b[0, 0] =", b[0, 0])
print("b[1, 2] =", b[1, 2])
print("b[-1, -1] =", b[-1, -1])


section("Slicing")
a = np.arange(10)
print("a =", a)
print("a[2:5]  =", a[2:5])
print("a[::2]  =", a[::2])
print("a[::-1] =", a[::-1])
print()
print("2-D slicing on b:")
print("b[0, :]    =", b[0, :])
print("b[:, 0]    =", b[:, 0])
print("b[0:2, 1:] =\n", b[0:2, 1:])


section("Slicing returns a VIEW")
a = np.arange(10)
view = a[3:7]
view[0] = 999
print("After modifying view, a =", a)
# a is changed!

a = np.arange(10)
copy = a[3:7].copy()
copy[0] = 999
print("After modifying a .copy(), a =", a)
# a is unchanged.


section("Fancy indexing (always returns a copy)")
a = np.array([10, 20, 30, 40, 50])
print("a[[0, 2, 4]]    =", a[[0, 2, 4]])
print("a[[0, 0, 0, 1]] =", a[[0, 0, 0, 1]])

print("\n2-D fancy:")
print("b[[0, 2], [1, 2]] =", b[[0, 2], [1, 2]], "  <-- pairs, not grid")
print("b[np.ix_([0, 2], [1, 2])] =\n", b[np.ix_([0, 2], [1, 2])], "  <-- grid")


section("Boolean indexing")
a = np.array([10, 20, 30, 40, 50])
print("a > 25:           ", a > 25)
print("a[a > 25]:        ", a[a > 25])
print("a[(a>15)&(a<45)]: ", a[(a > 15) & (a < 45)])

x = np.array([1, -2, 3, -4, 5])
x[x < 0] = 0
print("clip negatives:   ", x)


section("Combined: slice + fancy")
images = np.zeros((100, 28, 28))
images[5, 0, 0] = 1.0  # mark image 5
crops = images[[5, 10, 15], :14, :14]
print("crops shape:", crops.shape)
print("crops[0, 0, 0] (should be 1.0):", crops[0, 0, 0])


section("Assignment patterns")
m = np.zeros((3, 3))
m[0, 0] = 1
m[1, :] = [4, 5, 6]
m[:, 0] = 9
print("m =\n", m)
m[m == 0] = -1
print("after m[m == 0] = -1:\n", m)
