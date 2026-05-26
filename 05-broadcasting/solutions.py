"""Chapter 5 — exercise solutions."""

import numpy as np

# 1
a = np.zeros((3, 3))
v = np.array([100, 200, 300])
print("add to every row:\n", a + v)
print("add to every col:\n", a + v[:, np.newaxis])

# 2
i = np.arange(1, 11)[:, np.newaxis]
j = np.arange(1, 11)[np.newaxis, :]
print("\nmultiplication table:\n", i * j)

# 3
x = np.arange(5)
y = np.arange(5)
g = x[:, np.newaxis] ** 2 + y[np.newaxis, :] ** 2
print("\ng[i, j] = x[i]^2 + y[j]^2:\n", g)

# 4
rng = np.random.default_rng(0)
points = rng.random((50, 2))
diff = points[:, np.newaxis, :] - points[np.newaxis, :, :]
dist = np.sqrt((diff ** 2).sum(axis=2))
print("\ndist shape:", dist.shape, " min:", dist.min(), " max:", round(dist.max(), 3))

# 5
img = rng.random((10, 10, 3))
mean_per_chan = img.mean(axis=(0, 1))
centered = img - mean_per_chan
print("\nper-channel mean after centering:", centered.mean(axis=(0, 1)).round(8))
