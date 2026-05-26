"""Chapter 10 — exercise solutions."""

import numpy as np

# 1
a = np.arange(20)
print("divisible by 3:", (a % 3 == 0).sum())

# 2
a = np.array([-5, 3, -1, 0, 7])
print("abs via where:", np.where(a < 0, -a, a))

# 3
x = np.arange(10)
conds = [x < 3, (x >= 3) & (x <= 6), x > 6]
print(np.select(conds, ["small", "medium", "large"], default=""))

# 4
print(np.clip(np.linspace(-3, 3, 7), -1, 1))

# 5
rng = np.random.default_rng(0)
X = rng.standard_normal((500, 4))
X[::25] += 5
z = np.abs((X - X.mean(axis=0)) / X.std(axis=0))
keep = (z < 2).all(axis=1)
print("kept", keep.sum(), "of", len(X))
