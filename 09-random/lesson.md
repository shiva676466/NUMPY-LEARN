# Chapter 9 — Random Numbers

Randomness is everywhere in ML: initializing weights, splitting train/test sets, shuffling batches, simulating data, sampling, dropout. NumPy's modern random API is centered on a single object — the **`Generator`** — and you should use it for everything.

## The right way: `default_rng`

```python
import numpy as np
rng = np.random.default_rng(seed=42)
```

That's the canonical first line of any NumPy program that uses randomness. `default_rng` returns a `Generator` object. You call methods on it to get random arrays.

```python
rng.random((3, 3))           # uniform in [0, 1)
rng.standard_normal((3, 3))  # standard normal N(0, 1)
rng.normal(loc=5, scale=2, size=(3, 3))   # general normal
rng.integers(0, 10, (3, 3))  # ints in [0, 10), inclusive low / exclusive high
rng.choice([1, 2, 3, 4], size=10, replace=True)
```

### Why not the old `np.random.rand` / `np.random.randn`?

You'll see lots of old code using `np.random.seed(42)` and then `np.random.rand(3, 3)`. **That API still works but is legacy.** The modern `Generator` is faster, has a better algorithm (PCG64 instead of Mersenne Twister), and avoids the global-state footgun where one library reseeds the RNG and corrupts everyone else's randomness.

**Rule:** create your own `rng = np.random.default_rng(seed)` and never touch `np.random.seed`.

## Seeding — reproducibility

```python
rng1 = np.random.default_rng(42)
rng2 = np.random.default_rng(42)
print(rng1.random(3) == rng2.random(3))   # all True
```

Seeding gives you reproducible results. **In ML, always seed your RNG** — when you're debugging a model that "sometimes works and sometimes doesn't," step 1 is to fix the seed.

What seed should you pick? Anything. `42`, `0`, `1337`. The value doesn't matter; only that it's *fixed*. Don't seed with `time.time()` if you want reproducibility — that defeats the purpose.

## The distributions you'll actually use

```python
# Uniform [0, 1)
rng.random((10,))

# Uniform on an arbitrary interval
rng.uniform(low=-1, high=1, size=(10,))

# Standard normal (mean 0, std 1)
rng.standard_normal(10)

# General normal
rng.normal(loc=100, scale=15, size=1000)   # IQ-like

# Integers
rng.integers(0, 100, size=10)              # 10 ints in [0, 100)

# Pick from a set
colors = np.array(["red", "green", "blue"])
rng.choice(colors, size=20)

# Boolean / coin flip
rng.random(10) < 0.3        # ~30% True

# Bernoulli, Binomial, Poisson — all available
rng.binomial(n=10, p=0.3, size=100)
rng.poisson(lam=4, size=100)
```

These cover roughly 99% of what you'll need. For exotic distributions (beta, gamma, exponential, etc.), they're all methods on `Generator` — check `dir(rng)`.

## Shuffling and permutations

```python
a = np.arange(10)
rng.shuffle(a)              # in-place, returns None
print(a)                    # e.g. [3 7 1 9 0 4 8 6 2 5]

perm = rng.permutation(10)  # returns a new array, doesn't modify
```

For 2-D arrays, `rng.shuffle(a)` shuffles along axis 0 (rows) — exactly what you want when shuffling samples in a dataset.

## A bigger pattern: train/test split

A very common ML workflow:

```python
n_samples = 1000
X = rng.standard_normal((n_samples, 20))
y = rng.integers(0, 2, n_samples)

# Random split: 80% train, 20% test
perm = rng.permutation(n_samples)
n_train = int(0.8 * n_samples)
train_idx, test_idx = perm[:n_train], perm[n_train:]

X_train, y_train = X[train_idx], y[train_idx]
X_test,  y_test  = X[test_idx],  y[test_idx]
```

That's it. No sklearn needed. We'll use this pattern in chapters 12 and 13.

## Sampling with and without replacement

```python
rng.choice(10, size=5, replace=True)    # may repeat
rng.choice(10, size=5, replace=False)   # never repeats — like dealing cards
```

**With replacement** is the default. **Without replacement** is how you build random subsets / mini-batches without picking the same row twice.

## Generating correlated normals (preview of PCA)

You can sample from a multivariate normal with a given covariance matrix:

```python
mean = np.array([0.0, 0.0])
cov = np.array([[1.0, 0.8],
                [0.8, 1.0]])
data = rng.multivariate_normal(mean, cov, size=500)
```

This generates 500 (x, y) points where x and y have correlation 0.8. We'll use exactly this to demonstrate PCA in chapter 14.

## Why isolating randomness matters

In ML you typically need several independent streams of randomness — one for initializing weights, one for shuffling data, one for dropout, etc. The clean way:

```python
master_rng = np.random.default_rng(42)
data_rng, model_rng, dropout_rng = (
    np.random.default_rng(master_rng.bit_generator.spawn(1)[0]) for _ in range(3)
)
```

For a course like this it's overkill — but for real production, see [NumPy's docs on `spawn`](https://numpy.org/doc/stable/reference/random/parallel.html). The takeaway: never share one global RNG across your code.

## Recap

- `rng = np.random.default_rng(seed)` is your first line.
- Methods on `rng` give random arrays in any distribution you need.
- Seed it for reproducibility. **Always seed in ML code.**
- `rng.permutation(n)` is the cleanest way to split datasets.

## Exercises

1. Create a `Generator` seeded with 0. Draw 5 uniform numbers, then 5 normal numbers. Run the program twice — confirm you get the same values.
2. Generate 1000 samples from N(mean=100, std=15). Confirm the empirical mean is within 1 of 100 and the empirical std is within 1 of 15.
3. Simulate 10,000 coin flips with a biased coin (P(heads) = 0.3) and report the empirical heads rate.
4. Given `X = rng.standard_normal((1000, 5))`, split into 80% train / 20% test with a random permutation. Print the shapes.
5. Generate a 1000-sample bivariate normal with correlation 0.9 between the two variables. Estimate the correlation from the sample to confirm.

Solutions in `solutions.py`. Next: [Chapter 10 — Boolean masking](../10-boolean-masking/lesson.md).
