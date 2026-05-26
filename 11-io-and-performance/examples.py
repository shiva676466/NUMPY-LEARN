"""Chapter 11 — I/O and performance: runnable examples."""

import os
import tempfile
import time
import numpy as np

TMP = tempfile.gettempdir()


def s(t):
    print("\n" + "=" * 60 + "\n" + t + "\n" + "=" * 60)


s("save / load .npy")
path = os.path.join(TMP, "arr.npy")
a = np.arange(100).reshape(10, 10)
np.save(path, a)
b = np.load(path)
print("round-trip equal?", np.array_equal(a, b))
os.remove(path)


s("savez for multiple arrays")
path = os.path.join(TMP, "data.npz")
X = np.arange(20).reshape(5, 4)
y = np.arange(5)
np.savez(path, X=X, y=y)
data = np.load(path)
print("X:", data["X"])
print("y:", data["y"])
os.remove(path)


s("Loop vs vectorized")
arr = np.arange(1_000_000, dtype=float)

t0 = time.time()
total_loop = 0
for x in arr:
    total_loop += x ** 2
t_loop = time.time() - t0

t0 = time.time()
total_vec = (arr ** 2).sum()
t_vec = time.time() - t0

print(f"loop  : {t_loop*1000:.0f} ms ({total_loop:.0f})")
print(f"vec   : {t_vec*1000:.2f} ms ({total_vec:.0f})")
print(f"speedup: ~{t_loop/t_vec:.0f}x")


s("C-order vs sum axis")
a = np.random.random((5000, 5000))
t0 = time.time(); a.sum(axis=0); t0_ = time.time() - t0
t1 = time.time(); a.sum(axis=1); t1_ = time.time() - t1
print(f"sum axis=0: {t0_*1000:.1f} ms")
print(f"sum axis=1: {t1_*1000:.1f} ms")
print("axis=1 is usually faster on C-order arrays")


s("einsum demos")
A = np.arange(12).reshape(3, 4).astype(float)
B = np.arange(20).reshape(4, 5).astype(float)
print("matmul via @     ==", (A @ B).sum())
print("matmul via einsum==", np.einsum("ij,jk->ik", A, B).sum())
print("trace of square  :", np.einsum("ii->", np.eye(5) * 3))
print("transpose shape  :", np.einsum("ij->ji", A).shape)
print("sum of all elem  :", np.einsum("ij->", A))


s("Pairwise distances: broadcasting vs einsum")
rng = np.random.default_rng(0)
pts = rng.random((500, 5))

t0 = time.time()
diff = pts[:, None, :] - pts[None, :, :]
d_bc = np.sqrt((diff ** 2).sum(axis=2))
t_bc = time.time() - t0

# einsum trick: |a - b|^2 = |a|^2 + |b|^2 - 2 a.b
t0 = time.time()
sq = (pts ** 2).sum(axis=1)
d_es = np.sqrt(np.clip(sq[:, None] + sq[None, :] - 2 * np.einsum("ij,kj->ik", pts, pts), 0, None))
t_es = time.time() - t0

print(f"broadcasting: {t_bc*1000:.1f} ms")
print(f"einsum trick: {t_es*1000:.1f} ms")
print("same result?", np.allclose(d_bc, d_es))
