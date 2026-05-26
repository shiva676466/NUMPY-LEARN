# Chapter 13 — Linear Regression from Scratch

This is your first real machine learning algorithm — built entirely from NumPy. We'll do it two ways: the **closed-form solution** (one matrix equation) and **gradient descent** (the iterative method that scales to every modern model). Both are five-line affairs.

## The setup

You have:

- Features `X` of shape `(n, d)` — `n` samples with `d` features each.
- Targets `y` of shape `(n,)` — the value you want to predict.

You want to find a weight vector `β` (shape `(d,)`) such that

```
ŷ = X β     ≈     y
```

i.e., the prediction for sample `i` is a weighted sum of its features. That weighted sum is the simplest possible model, and 50% of "real" machine learning is just clever versions of it.

**Including a bias (intercept):** convention is to prepend a column of 1s to `X`, then `β[0]` becomes the intercept.

```python
def add_bias(X):
    return np.concatenate([np.ones((len(X), 1)), X], axis=1)
```

After this, `X` has shape `(n, d+1)`.

## The loss function

We define "good fit" using **mean squared error**:

```
MSE(β) = (1/n) * Σᵢ (yᵢ - xᵢᵀβ)²
       = (1/n) * (y - Xβ)ᵀ(y - Xβ)
```

In NumPy:

```python
def mse(X, y, beta):
    return np.mean((y - X @ beta) ** 2)
```

## Method 1: the closed-form solution (the "normal equation")

If you take the derivative of MSE with respect to `β`, set it to zero, and solve, you get:

```
β = (XᵀX)⁻¹ Xᵀy
```

In NumPy (using `solve`, not `inv`):

```python
def fit_normal_equation(X, y):
    return np.linalg.solve(X.T @ X, X.T @ y)
```

That's the whole training algorithm. **One line.** It produces the optimal β analytically, in closed form. For small to medium problems (up to maybe 10,000 features), this is what you should use.

For huge problems (millions of features) or when `XᵀX` is ill-conditioned, use `np.linalg.lstsq(X, y)` instead — it uses SVD and is more numerically robust.

## Method 2: gradient descent

The closed form doesn't generalize to most ML models (logistic regression, neural networks, etc.). For those, you need **gradient descent**: iteratively nudge `β` in the direction that reduces the loss.

The gradient of MSE with respect to β:

```
∇L = (2/n) * Xᵀ(Xβ - y)
```

(Derive this once on paper — it'll never confuse you again.)

Then update:

```
β ← β - α * ∇L
```

where α (alpha) is the **learning rate**. In code:

```python
def fit_gradient_descent(X, y, lr=0.01, n_steps=1000):
    n, d = X.shape
    beta = np.zeros(d)
    for step in range(n_steps):
        grad = (2 / n) * X.T @ (X @ beta - y)
        beta -= lr * grad
    return beta
```

Five-line training loop. **This is the essential pattern of all modern ML.** Replace the model and the gradient and you have logistic regression, neural networks, transformers. Everything.

### Tuning the learning rate

If `lr` is too large, β oscillates wildly or even diverges. If too small, you wait forever. The classic strategy: start at `0.01`, watch the loss go down each step, halve the rate if it explodes, double it if it's crawling.

A good safety check: print loss every 100 steps.

```python
if step % 100 == 0:
    print(f"step {step:5d}  loss = {mse(X, y, beta):.4f}")
```

If loss isn't monotonically decreasing, your learning rate is too big.

## Evaluating

Once you have β, you can predict and measure error:

```python
y_pred = X_test @ beta
mse_test = np.mean((y_test - y_pred) ** 2)

# R² — fraction of variance explained
ss_res = np.sum((y_test - y_pred) ** 2)
ss_tot = np.sum((y_test - y_test.mean()) ** 2)
r2 = 1 - ss_res / ss_tot
```

R² of 0 means the model is no better than predicting the mean. R² of 1 means perfect prediction.

## Why both methods?

| Closed form | Gradient descent |
|---|---|
| Optimal in one shot | Iterative |
| Doesn't scale beyond ~10k features | Scales to billions |
| Only works for OLS | Works for any differentiable loss |
| `O(d³)` per fit | `O(nd)` per step |

You learn the closed form once and then use it as a sanity check: train both, they should converge to the same answer. We do exactly that in `examples.py`.

## A subtle gotcha — feature scaling

Gradient descent is *very* sensitive to feature scales. If feature 0 ranges in [0, 1] and feature 1 in [0, 1000], the gradient is enormous in dimension 1 and tiny in dimension 0. The path to the minimum zigzags. **Standardize your features before gradient descent.** The closed form doesn't care.

## Recap

- Linear regression: find β so `X β ≈ y`. Loss is MSE.
- Closed form: `β = solve(XᵀX, Xᵀy)`. One line.
- Gradient descent: `β ← β - α · (2/n) Xᵀ(Xβ - y)`. Five-line training loop.
- Add a bias by prepending a column of 1s.
- Standardize features before gradient descent.

## Exercises

1. Generate synthetic data: `X` shape (500, 3), true β = `[2.0, -1.0, 3.5]`, `y = X @ true_beta + noise`. Fit using the normal equation and confirm.
2. Fit the same data using your `fit_gradient_descent` function with `lr=0.01, n_steps=2000`. Compare to the closed-form solution.
3. Add a bias column to `X` and refit. Verify your model now learns an intercept.
4. Compute MSE and R² on a separate test set. R² should be very close to 1 if noise is small.
5. Without standardizing, change feature 1 to range in [0, 1000] and watch gradient descent struggle. Then standardize and watch it work.

Solutions in `solutions.py`. Next: [Chapter 14 — PCA](../14-ml-pca/lesson.md).
