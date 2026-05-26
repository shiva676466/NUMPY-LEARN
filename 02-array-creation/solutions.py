"""Chapter 2 — exercise solutions."""

import numpy as np

# 1. First 20 even numbers
print("1.", np.arange(0, 40, 2))                # [0 2 4 ... 38]
# also valid: np.arange(2, 42, 2)               # if you want starting from 2

# 2. 4x4 matrix of 9s
print("2.\n", np.full((4, 4), 9))

# 3. 50 points between -1 and 1 inclusive
print("3.", np.linspace(-1, 1, 50))

# 4. Same shape/dtype as a, filled with -1
a = np.array([[1, 2], [3, 4]])
print("4.\n", np.full_like(a, -1))

# 5. 3x3 standard normal with seed 0
rng = np.random.default_rng(0)
print("5.\n", rng.standard_normal((3, 3)))
