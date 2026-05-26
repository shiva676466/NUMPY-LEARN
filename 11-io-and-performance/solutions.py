"""Chapter 11 — exercise solutions."""

import os
import tempfile
import time
import numpy as np

TMP = tempfile.gettempdir()

# 1
p1 = os.path.join(TMP, "arr.npy")
a = np.random.random((100, 100))
np.save(p1, a)
b = np.load(p1)
print("1. equal?", np.array_equal(a, b))
os.remove(p1)

# 2
p2 = os.path.join(TMP, "data.npz")
X, y = np.arange(20).reshape(5, 4), np.arange(5)
np.savez(p2, X=X, y=y)
back = np.load(p2)
print("2. X equal?", np.array_equal(X, back["X"]), " y equal?", np.array_equal(y, back["y"]))
os.remove(p2)

# 3
a = np.random.random((10000, 10000))
t = time.time(); a.sum(axis=0); print(f"3. axis=0: {(time.time()-t)*1000:.1f} ms")
t = time.time(); a.sum(axis=1); print(f"   axis=1: {(time.time()-t)*1000:.1f} ms")

# 4
a = np.arange(10).astype(float)
b = np.arange(10, 20).astype(float)
print("4. (a*b).sum() =", (a * b).sum(), "  einsum =", np.einsum("i,i->", a, b))

# 5
pts = np.random.random((300, 4))
sq = (pts ** 2).sum(axis=1)
d = np.sqrt(np.clip(sq[:, None] + sq[None, :] - 2 * np.einsum("ij,kj->ik", pts, pts), 0, None))
diff = pts[:, None, :] - pts[None, :, :]
d2 = np.sqrt((diff ** 2).sum(axis=2))
print("5. einsum match broadcasting?", np.allclose(d, d2))
