"""Chapter 4 — Shape manipulation: runnable examples."""

import numpy as np


def s(t):
    print("\n" + "=" * 60 + "\n" + t + "\n" + "=" * 60)


s("reshape and the -1 trick")
a = np.arange(12)
print("(3, 4):\n", a.reshape(3, 4))
print("(-1, 6):\n", a.reshape(-1, 6))
print("(2, 2, 3):\n", a.reshape(2, 2, 3))


s("reshape is a view")
a = np.arange(12)
b = a.reshape(3, 4)
b[0, 0] = 999
print("a[0] after modifying b:", a[0])


s("Transpose")
m = np.array([[1, 2, 3], [4, 5, 6]])
print("m.shape =", m.shape, "  m.T.shape =", m.T.shape)
print("m.T =\n", m.T)

# 3-D axis reorder
img = np.zeros((10, 20, 3))   # (H, W, C)
chw = img.transpose(2, 0, 1)  # (C, H, W)
print("HWC -> CHW:", img.shape, "->", chw.shape)


s("expand_dims / newaxis / squeeze")
v = np.array([1, 2, 3])
print("v.shape           :", v.shape)
print("v[None, :].shape  :", v[np.newaxis, :].shape)
print("v[:, None].shape  :", v[:, np.newaxis].shape)

a = np.zeros((1, 5, 1))
print("squeeze fully:", a.squeeze().shape)
print("squeeze axis 0:", a.squeeze(0).shape)


s("concatenate vs stack")
a = np.array([1, 2, 3])
b = np.array([4, 5, 6])
print("concatenate:", np.concatenate([a, b]))
print("stack (axis=0):\n", np.stack([a, b]))
print("stack (axis=1):\n", np.stack([a, b], axis=1))


s("hstack / vstack / column_stack")
print("vstack:\n", np.vstack([a, b]))
print("hstack:", np.hstack([a, b]))
print("column_stack:\n", np.column_stack([a, b]))


s("split")
m = np.arange(12).reshape(3, 4)
print("m =\n", m)
left, right = np.hsplit(m, 2)
print("hsplit -> left:\n", left)
print("hsplit -> right:\n", right)


s("Real ML moment: flatten images")
images = np.zeros((1000, 28, 28, 3))
flat = images.reshape(1000, -1)
print("Before:", images.shape, "  After:", flat.shape)
