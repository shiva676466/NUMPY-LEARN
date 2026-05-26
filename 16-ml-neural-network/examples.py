"""Chapter 16 — Neural network from scratch."""

import numpy as np


def relu(z):
    return np.maximum(z, 0)


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def cross_entropy(p, Y):
    return -np.mean(np.sum(Y * np.log(p + 1e-12), axis=1))


def forward(X, W1, b1, W2, b2):
    z1 = X @ W1 + b1
    a1 = relu(z1)
    z2 = a1 @ W2 + b2
    p = softmax(z2)
    return p, (z1, a1, z2)


def backward(X, Y, p, cache, W2):
    z1, a1, z2 = cache
    n = len(X)
    dz2 = (p - Y) / n
    dW2 = a1.T @ dz2
    db2 = dz2.sum(axis=0)
    da1 = dz2 @ W2.T
    dz1 = da1 * (z1 > 0)
    dW1 = X.T @ dz1
    db1 = dz1.sum(axis=0)
    return dW1, db1, dW2, db2


def train(X, y, hidden=32, n_classes=3, lr=0.1, n_steps=2000, seed=0):
    rng = np.random.default_rng(seed)
    d = X.shape[1]
    W1 = rng.standard_normal((d, hidden)) * np.sqrt(2 / d)
    b1 = np.zeros(hidden)
    W2 = rng.standard_normal((hidden, n_classes)) * np.sqrt(2 / hidden)
    b2 = np.zeros(n_classes)
    Y = np.eye(n_classes)[y]

    for step in range(n_steps):
        p, cache = forward(X, W1, b1, W2, b2)
        loss = cross_entropy(p, Y)
        dW1, db1, dW2, db2 = backward(X, Y, p, cache, W2)
        W1 -= lr * dW1; b1 -= lr * db1
        W2 -= lr * dW2; b2 -= lr * db2
        if step % 200 == 0:
            acc = (p.argmax(1) == y).mean()
            print(f"step {step:4d}  loss={loss:.4f}  acc={acc:.3f}")

    return W1, b1, W2, b2


def predict(X, W1, b1, W2, b2):
    p, _ = forward(X, W1, b1, W2, b2)
    return p.argmax(axis=1)


# ---------------------------------------------------------------
# Three Gaussian blobs in 2-D
# ---------------------------------------------------------------
print("=" * 60)
print("Training a 2-layer network on 3-class 2-D data")
print("=" * 60)

rng = np.random.default_rng(0)
centers = np.array([[0, 0], [4, 0], [2, 3]])
X_parts, y_parts = [], []
for i, c in enumerate(centers):
    X_parts.append(rng.standard_normal((200, 2)) * 0.6 + c)
    y_parts.append(np.full(200, i))
X = np.concatenate(X_parts)
y = np.concatenate(y_parts)

# Shuffle
perm = rng.permutation(len(X))
X, y = X[perm], y[perm]

# 80/20 split
n_train = int(0.8 * len(X))
X_train, y_train = X[:n_train], y[:n_train]
X_test,  y_test  = X[n_train:], y[n_train:]

W1, b1, W2, b2 = train(X_train, y_train, hidden=16, n_classes=3,
                       lr=0.5, n_steps=2000, seed=1)

train_acc = (predict(X_train, W1, b1, W2, b2) == y_train).mean()
test_acc = (predict(X_test, W1, b1, W2, b2) == y_test).mean()
print(f"\ntrain accuracy: {train_acc:.3f}")
print(f"test  accuracy: {test_acc:.3f}")


# ---------------------------------------------------------------
# Decision boundary, ASCII
# ---------------------------------------------------------------
print("\nDecision boundary (a/b/c for each class):")
xs = np.linspace(-3, 6, 60)
ys = np.linspace(-3, 5, 25)
gridX, gridY = np.meshgrid(xs, ys)
grid = np.column_stack([gridX.ravel(), gridY.ravel()])
preds = predict(grid, W1, b1, W2, b2).reshape(gridY.shape)

symbols = np.array([".", "*", "#"])
for row in reversed(preds):
    print("".join(symbols[row]))
print("\nTrue centers were at:", centers.tolist())
