"""Chapter 6 — exercise solutions."""

import numpy as np

# 1
x = np.linspace(0, 2 * np.pi, 100)
y = np.sin(x) * np.exp(-x / 3)
print("1. first 5:", y[:5].round(3))

# 2
def sigmoid(x): return 1.0 / (1.0 + np.exp(-x))
print("2. sigmoid([-5,-1,0,1,5]) =", sigmoid(np.array([-5, -1, 0, 1, 5])).round(4))

# 3
def relu(x): return np.maximum(x, 0)
print("3. relu([-3,-1,0,2,5]) =", relu(np.array([-3, -1, 0, 2, 5])))

# 4
a = np.array([1.0, 0.0, -1.0])
with np.errstate(divide="ignore", invalid="ignore"):
    r = np.log(a)
r = np.where(np.isfinite(r), r, -999)
print("4. log result:", r)

# 5
print("5. 10! =", np.multiply.reduce(np.arange(1, 11)))
