# Chapter 16 — Neural Network from Scratch

This is the final chapter — the moment everything you've learned comes together. We're going to build a working **two-layer neural network with backpropagation**, training it on synthetic data, using nothing but NumPy. No PyTorch. No TensorFlow. No autograd. Just `@`, `*`, broadcasting, and chain-rule derivatives you can verify on paper.

If you can write the code below from scratch by the end of this chapter, you understand how deep learning *actually works*.

## The architecture

A 2-layer network:

```
input (n, d_in)
   │
   │  W1 (d_in, h),  b1 (h,)
   ▼
hidden, pre-activation:    z1 = X @ W1 + b1            (n, h)
hidden, post-activation:   a1 = relu(z1)               (n, h)
   │
   │  W2 (h, d_out),  b2 (d_out,)
   ▼
output, pre-activation:    z2 = a1 @ W2 + b2            (n, d_out)
output:                    ŷ = softmax(z2)              (n, d_out) — probabilities
```

We'll use **ReLU** in the hidden layer, **softmax** at the output (for classification into `d_out` classes), and **cross-entropy** as the loss. The training algorithm is gradient descent.

## The forward pass

```python
def relu(z):
    return np.maximum(z, 0)

def softmax(z):
    # subtract max per row for numerical stability
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)

def forward(X, W1, b1, W2, b2):
    z1 = X @ W1 + b1
    a1 = relu(z1)
    z2 = a1 @ W2 + b2
    p  = softmax(z2)
    return p, (z1, a1, z2)        # second return = "cache" for backprop
```

Every step is a one-liner. The "cache" stores intermediates we'll need during backpropagation.

### The numerical-stability trick in softmax

`exp(z)` overflows quickly for large z. The trick: subtracting the max from each row doesn't change the softmax output (it's mathematically identical) but keeps everything in a safe range. **Memorize this pattern** — it shows up in every softmax implementation in every ML framework.

## The loss: cross-entropy

For one-hot labels `Y` (shape `(n, d_out)`):

```python
def cross_entropy(p, Y):
    # p: predicted probabilities (n, d_out); Y: one-hot (n, d_out)
    eps = 1e-12   # avoid log(0)
    return -np.mean(np.sum(Y * np.log(p + eps), axis=1))
```

Cross-entropy is large when the model puts low probability on the correct class and small when it's confident and correct.

## The backward pass — the only part that requires derivative work

If you sit down with chain rule (and use the very nice fact that "softmax + cross-entropy" simplifies dramatically), you get:

```
dz2 = (p - Y) / n             # gradient at output pre-activation
dW2 = a1ᵀ @ dz2                # gradient w.r.t. W2
db2 = dz2.sum(axis=0)
da1 = dz2 @ W2ᵀ
dz1 = da1 * (z1 > 0)           # ReLU's derivative is 1 where z > 0, 0 else
dW1 = Xᵀ @ dz1
db1 = dz1.sum(axis=0)
```

That's the complete backward pass. **No autograd. Just matrix multiplications and element-wise operations**, every one of which you've practiced in this course.

In code:

```python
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
```

## The training loop

```python
def train(X, y, hidden=32, n_classes=3, lr=0.1, n_steps=2000, seed=0):
    rng = np.random.default_rng(seed)
    d = X.shape[1]
    W1 = rng.standard_normal((d, hidden)) * np.sqrt(2 / d)    # He init for ReLU
    b1 = np.zeros(hidden)
    W2 = rng.standard_normal((hidden, n_classes)) * np.sqrt(2 / hidden)
    b2 = np.zeros(n_classes)
    Y = np.eye(n_classes)[y]                                  # one-hot labels

    for step in range(n_steps):
        p, cache = forward(X, W1, b1, W2, b2)
        loss = cross_entropy(p, Y)
        dW1, db1, dW2, db2 = backward(X, Y, p, cache, W2)
        W1 -= lr * dW1
        b1 -= lr * db1
        W2 -= lr * dW2
        b2 -= lr * db2
        if step % 200 == 0:
            acc = (p.argmax(axis=1) == y).mean()
            print(f"step {step:4d}  loss={loss:.4f}  acc={acc:.3f}")

    return W1, b1, W2, b2
```

That is a **complete feedforward neural network training algorithm**. Read it slowly. Every line is something you learned earlier in this course.

## Initialization — why `np.sqrt(2 / d)`?

Initializing weights too large makes activations and gradients explode; too small and they vanish. The "He initialization" scheme (`std = sqrt(2 / fan_in)`) is the standard for ReLU networks. It keeps the variance of activations roughly constant from layer to layer.

## Predicting on new data

```python
def predict(X, W1, b1, W2, b2):
    p, _ = forward(X, W1, b1, W2, b2)
    return p.argmax(axis=1)
```

## What's next after this?

Everything in deep learning is a variation on the code above:

- **More layers:** just chain more `(W, b)` pairs.
- **Different activations:** swap `relu` for `tanh` or `sigmoid`.
- **Better optimizers (Adam, etc.):** more sophisticated update rules than `W -= lr * dW`.
- **Convolutional layers:** the linear `X @ W` is replaced by convolution, but the principle is the same.
- **Autograd (PyTorch, JAX):** the framework computes the backward pass for you, but it's doing exactly the kind of chain-rule derivations we did by hand.

**You're not learning a new thing when you pick up PyTorch — you're learning a more convenient way to do what you just did here.**

## Recap

- Forward: `X → z1 → a1 → z2 → p`. All matrix multiplies and ufuncs.
- Loss: cross-entropy on softmax outputs.
- Backward: chain rule, expressed in NumPy. Six lines.
- Update weights with gradient descent: `W -= lr * dW`.
- Initialize with He's rule for ReLU networks.

## Exercises

1. Generate a 3-class 2-D dataset (three Gaussian blobs). Train your network and report accuracy.
2. Plot the decision boundary by predicting on a grid of points (no matplotlib needed — just print which class each grid cell belongs to).
3. Replace ReLU with `tanh` and adjust the derivative. Compare convergence.
4. Add a second hidden layer. Note that the backward pass extends one more step.
5. Train on a noisier dataset and observe overfitting — train accuracy approaches 1 while test accuracy lags.

Solutions in `solutions.py`.

---

# You're done

You finished the curriculum. You've built linear regression, PCA, K-Means, and a neural network — entirely from NumPy. You can read any NumPy code, you understand broadcasting and axes deeply, and the path forward to PyTorch / TensorFlow / JAX is just learning syntax — the *concepts* you already know.

Go build something.
