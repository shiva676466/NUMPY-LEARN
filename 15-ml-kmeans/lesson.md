# Chapter 15 — K-Means from Scratch

K-Means is the most-taught clustering algorithm and the perfect showcase for everything you've learned. The whole algorithm is **broadcasting + argmin + mean**, and we'll write it in 15 lines.

## The setup

You have `X` of shape `(n, d)`: `n` points in `d`-dimensional space. You believe these points form `k` natural clusters. K-Means finds them by alternating two steps:

1. **Assign** each point to the nearest cluster center.
2. **Update** each center to be the mean of the points assigned to it.

Repeat until centers stop moving. That's it.

## Step-by-step

### Initialization

You need `k` starting centers. The simplest way: pick `k` random points from your dataset.

```python
def init_centers(X, k, rng):
    idx = rng.choice(len(X), size=k, replace=False)
    return X[idx].copy()
```

(Smarter initialization — `k-means++` — picks points spread out from each other. Worth implementing as an exercise. The basic version above usually works.)

### Step 1: assignment

For each point, find the nearest center. This is **exactly the pairwise-distance pattern from chapter 5**:

```python
def assign(X, centers):
    # X: (n, d)  ;  centers: (k, d)
    # diff: (n, k, d)
    diff = X[:, np.newaxis, :] - centers[np.newaxis, :, :]
    dist = np.sqrt((diff ** 2).sum(axis=2))   # (n, k)
    return dist.argmin(axis=1)                # (n,) — index of nearest center
```

Three lines. The same broadcasting trick. **This is why we drilled chapter 5 — every clustering / neighbor algorithm reduces to this pattern.**

### Step 2: update

For each cluster, take the mean of all points assigned to it:

```python
def update(X, labels, k):
    centers = np.zeros((k, X.shape[1]))
    for i in range(k):
        members = X[labels == i]
        if len(members):
            centers[i] = members.mean(axis=0)
    return centers
```

There's a (small) Python loop here, but it's over `k` (the number of clusters, typically 3–50), not over `n` (could be millions). Acceptable.

A fully vectorized update is possible with `np.add.at` or `bincount`, but it obscures the algorithm. Keep it readable.

### The main loop

```python
def kmeans(X, k, n_iters=100, seed=0):
    rng = np.random.default_rng(seed)
    centers = init_centers(X, k, rng)
    for _ in range(n_iters):
        labels = assign(X, centers)
        new_centers = update(X, labels, k)
        if np.allclose(centers, new_centers):
            break
        centers = new_centers
    return labels, centers
```

Done. Convergence check: if the centers didn't move (within floating-point tolerance), we're at a fixed point and can stop early.

## How to evaluate

The objective K-Means minimizes is **inertia** — the sum of squared distances from each point to its assigned center:

```python
def inertia(X, labels, centers):
    diff = X - centers[labels]
    return (diff ** 2).sum()
```

Lower is better. To pick `k`, run K-Means for several values and look at the "elbow" in the inertia plot.

## Caveats — what K-Means is bad at

- **Non-spherical clusters.** K-Means assumes clusters are roughly round. If your data forms two crescent moons, K-Means will cut them in half. Use DBSCAN or spectral clustering for those shapes.
- **Different cluster sizes / densities.** Big sparse clusters get fractured.
- **You have to know `k`.** Real-world clusters don't come with labels saying how many groups there are.
- **Sensitive to initialization.** Run it several times with different seeds and pick the lowest-inertia run.

Despite all that, K-Means is fast, easy, and a very reasonable first thing to try.

## Recap

- K-Means: alternate assignment and centroid update.
- Assignment is the broadcasting pairwise-distance pattern + `argmin(axis=1)`.
- The update is one loop over `k` (acceptable since `k` is small).
- Inertia is the objective; lower means tighter clusters.
- Re-run with different seeds; pick the best.

## Exercises

1. Generate a 2-D dataset with 3 well-separated Gaussian blobs. Run your `kmeans(X, 3)` and verify the recovered centers are close to the true centers.
2. Increase noise / overlap and see at what point K-Means starts failing.
3. Implement `inertia`. Plot inertia vs `k` for `k=1..10` and look for the elbow.
4. Implement `k-means++` initialization: pick the first center at random, then each subsequent center with probability proportional to the squared distance from the nearest already-chosen center.
5. Bonus: time your K-Means on a (10000, 50) dataset and compare to a naive `for`-loop assignment step.

Solutions in `solutions.py`. Next: [Chapter 16 — Neural network](../16-ml-neural-network/lesson.md).
