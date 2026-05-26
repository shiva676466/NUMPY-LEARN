"""Chapter 4 — exercise solutions."""

import numpy as np

# 1
a = np.arange(24)
print("(4, 6):\n", a.reshape(4, 6))
print("\n(2, 3, 4):\n", a.reshape(2, 3, 4))
print("\n(8, -1):", a.reshape(8, -1).shape)

# 2
m = np.zeros((5, 3))
print("\ntranspose shape:", m.T.shape)

# 3
v = np.array([1, 2, 3, 4])
col = v[:, np.newaxis]
print("\ncolumn vector shape:", col.shape, "\n", col)

# 4
a, b, c = np.array([1, 2, 3, 4, 5]), np.array([6, 7, 8, 9, 10]), np.array([11, 12, 13, 14, 15])
print("\nstacked:\n", np.stack([a, b, c]), " shape:", np.stack([a, b, c]).shape)

# 5
big = np.arange(24).reshape(6, 4)
top, bot = np.vsplit(big, 2)
print("\ntop:\n", top)
print("bot:\n", bot)
