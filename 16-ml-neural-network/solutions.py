"""Chapter 16 — Neural network exercise hints / sketches.

The main implementation is in examples.py — exercises here are sketches that
extend it.
"""

import numpy as np
import examples as nn   # reuse the trained pieces


# 1: same as examples.py main script — training itself is the solution.

# 3: tanh variant. Replace relu with tanh and its derivative is (1 - tanh^2).
def forward_tanh(X, W1, b1, W2, b2):
    z1 = X @ W1 + b1
    a1 = np.tanh(z1)
    z2 = a1 @ W2 + b2
    p = nn.softmax(z2)
    return p, (z1, a1, z2)

def backward_tanh(X, Y, p, cache, W2):
    z1, a1, z2 = cache
    n = len(X)
    dz2 = (p - Y) / n
    dW2 = a1.T @ dz2
    db2 = dz2.sum(0)
    da1 = dz2 @ W2.T
    dz1 = da1 * (1 - a1 ** 2)             # derivative of tanh
    dW1 = X.T @ dz1
    db1 = dz1.sum(0)
    return dW1, db1, dW2, db2


# 4: a second hidden layer. The pattern repeats — three weight matrices, three bias vectors.
def forward_two_hidden(X, W1, b1, W2, b2, W3, b3):
    z1 = X @ W1 + b1;  a1 = nn.relu(z1)
    z2 = a1 @ W2 + b2; a2 = nn.relu(z2)
    z3 = a2 @ W3 + b3; p = nn.softmax(z3)
    return p, (z1, a1, z2, a2, z3)

def backward_two_hidden(X, Y, p, cache, W2, W3):
    z1, a1, z2, a2, z3 = cache
    n = len(X)
    dz3 = (p - Y) / n
    dW3 = a2.T @ dz3; db3 = dz3.sum(0)
    da2 = dz3 @ W3.T
    dz2 = da2 * (z2 > 0)
    dW2 = a1.T @ dz2; db2 = dz2.sum(0)
    da1 = dz2 @ W2.T
    dz1 = da1 * (z1 > 0)
    dW1 = X.T @ dz1;  db1 = dz1.sum(0)
    return dW1, db1, dW2, db2, dW3, db3


print("Solutions sketches loaded. See lesson.md and examples.py for full neural net.")
