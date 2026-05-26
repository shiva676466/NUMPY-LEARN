"""Chapter 6 — Math & ufuncs: runnable examples."""

import numpy as np
import time


def s(t):
    print("\n" + "=" * 60 + "\n" + t + "\n" + "=" * 60)


s("Loop vs ufunc speed")
x = np.arange(1_000_000, dtype=float)
t0 = time.time()
out = np.zeros_like(x)
for i in range(len(x)):
    out[i] = np.sqrt(x[i])
t_loop = time.time() - t0

t0 = time.time()
out2 = np.sqrt(x)
t_ufunc = time.time() - t0
print(f"loop  : {t_loop*1000:.0f} ms")
print(f"ufunc : {t_ufunc*1000:.2f} ms")
print(f"speedup: ~{t_loop/t_ufunc:.0f}x")


s("Standard math ufuncs")
x = np.linspace(0, 2*np.pi, 5)
print("x       :", x.round(2))
print("sin(x)  :", np.sin(x).round(2))
print("cos(x)  :", np.cos(x).round(2))
print("exp(x)  :", np.exp(x).round(2))
print("log(1+x):", np.log1p(x).round(2))


s("element-wise max/min vs aggregation")
a = np.array([1, 2, 3])
b = np.array([3, 2, 1])
print("np.maximum(a, b):", np.maximum(a, b), "  <-- element-wise")
print("np.max(a):        ", np.max(a),         "  <-- aggregation")


s("Activation functions in one line")
def sigmoid(x): return 1.0 / (1.0 + np.exp(-x))
def relu(x):    return np.maximum(x, 0)
def tanh(x):    return np.tanh(x)

z = np.array([-5, -1, 0, 1, 5], dtype=float)
print("z     :", z)
print("sigm  :", sigmoid(z).round(3))
print("relu  :", relu(z))
print("tanh  :", tanh(z).round(3))


s("NaN propagation and nan-safe versions")
a = np.array([1.0, 2.0, np.nan, 4.0])
print("a.sum()   :", a.sum(), " <-- nan")
print("nansum(a) :", np.nansum(a))
print("nanmean(a):", np.nanmean(a))


s("Reduce and accumulate")
print("add.reduce(arange(5))      =", np.add.reduce(np.arange(5)))
print("multiply.reduce(1..5)      =", np.multiply.reduce(np.arange(1, 6)))
print("add.accumulate(arange(5))  =", np.add.accumulate(np.arange(5)))


s("Suppressing NaN/inf warnings cleanly")
with np.errstate(divide="ignore", invalid="ignore"):
    out = np.log(np.array([1.0, 0.0, -1.0]))
out = np.where(np.isfinite(out), out, -999.0)
print(out)
