"""Chapter 10 — Boolean masking: runnable examples."""

import numpy as np


def s(t):
    print("\n" + "=" * 60 + "\n" + t + "\n" + "=" * 60)


s("Mask basics")
a = np.array([1, 5, 3, 8, 2])
m = a > 3
print("mask    :", m)
print("a[m]    :", a[m])
print("m.sum() :", m.sum(), " (count > 3)")
print("m.mean():", m.mean(), " (fraction > 3)")


s("Combining masks")
a = np.arange(10)
print("(a > 2) & (a < 7):", a[(a > 2) & (a < 7)])
print("(a < 2) | (a > 7):", a[(a < 2) | (a > 7)])
print("~(a > 5)         :", a[~(a > 5)])


s("np.where")
a = np.array([-3, -1, 0, 2, 5])
print("abs    :", np.where(a > 0, a, -a))
print("sign   :", np.where(a > 0, 1, np.where(a < 0, -1, 0)))
print("ReLU   :", np.where(a > 0, a, 0))


s("np.where for indices")
a = np.array([10, 20, 30, 40, 50])
idx, = np.where(a > 25)
print("indices > 25:", idx)

b = np.array([[1, 6, 3], [8, 2, 5]])
rows, cols = np.where(b > 4)
print("b > 4 rows/cols:", rows, cols, " values:", b[rows, cols])


s("np.select — multi-branch")
a = np.array([-3, -1, 0, 2, 5, 10])
conds = [a < 0, a == 0, (a > 0) & (a < 5), a >= 5]
labels = ["negative", "zero", "small+", "large+"]
print(np.select(conds, labels, default="?"))


s("np.clip")
print("clip([-2, 0, 5, 11, 7], 0, 10):", np.clip([-2, 0, 5, 11, 7], 0, 10))


s("Outlier removal (z-score)")
rng = np.random.default_rng(0)
X = rng.standard_normal((1000, 5))
X[::50] += 8                              # plant some outliers
z = np.abs((X - X.mean(axis=0)) / X.std(axis=0))
keep = (z < 3).all(axis=1)
print(f"kept {keep.sum()} of {len(X)} rows")
