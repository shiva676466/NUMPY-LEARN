# NUMPY-LEARN

**A complete, self-contained course on NumPy — from your very first array to building machine learning algorithms from scratch.**

This repository is designed so that you do not need any other resource. Every concept is explained from first principles, every code block is runnable, and every chapter ends with practical examples that connect what you just learned to real problems.

---

## Who this is for

- You know basic Python (variables, lists, functions, loops) and want to learn NumPy properly.
- You eventually want to do data science, machine learning, or scientific computing — and you keep hearing that "everything starts with NumPy."
- You want **understanding**, not just a cheatsheet.

If you don't know Python yet, learn the basics first (variables, lists, `def`, `for`, `if`) — that's enough. Come back here.

---

## How to use this repo

1. Go through the chapters **in order**. Each one builds on the previous.
2. Open the `lesson.md` file in each chapter folder and read it slowly.
3. Run the `examples.py` file in that folder. Modify it. Break it. Fix it.
4. Do the exercises at the end of each lesson. Solutions are in `solutions.py`.
5. Don't skip the ML chapters — that's where it all comes together.

### Setup

```bash
# Install NumPy (and matplotlib for a few visualization examples)
pip install numpy matplotlib
```

That's it. No other dependencies in the whole course.

---

## The curriculum

### Part I — Foundations (you can't skip these)

| # | Chapter | What you'll learn |
|---|---------|-------------------|
| 01 | [Foundations](01-foundations/lesson.md) | What NumPy is, why it exists, your first `ndarray`, the mental model |
| 02 | [Array creation](02-array-creation/lesson.md) | All the ways to build arrays: from lists, `zeros`, `ones`, `arange`, `linspace`, `full`, `eye`, random |
| 03 | [Indexing & slicing](03-indexing-slicing/lesson.md) | Basic indexing, slicing, fancy indexing, boolean indexing, views vs copies |
| 04 | [Shape manipulation](04-shape-manipulation/lesson.md) | `reshape`, `transpose`, `ravel`, `flatten`, `expand_dims`, `squeeze`, stacking, splitting |

### Part II — Core operations

| # | Chapter | What you'll learn |
|---|---------|-------------------|
| 05 | [Broadcasting](05-broadcasting/lesson.md) | The single most important NumPy concept — how arrays of different shapes interact |
| 06 | [Math & universal functions](06-math-and-ufuncs/lesson.md) | Element-wise math, `ufuncs`, vectorization, why loops are slow |
| 07 | [Aggregations](07-aggregations/lesson.md) | `sum`, `mean`, `std`, `min`, `max`, `argmin`, `argmax`, the `axis` parameter |
| 08 | [Linear algebra](08-linear-algebra/lesson.md) | Dot products, matrix multiplication, inverse, `solve`, eigenvalues, SVD |

### Part III — Advanced

| # | Chapter | What you'll learn |
|---|---------|-------------------|
| 09 | [Random numbers](09-random/lesson.md) | The modern `Generator` API, distributions, seeding, sampling |
| 10 | [Boolean masking & `where`](10-boolean-masking/lesson.md) | Filtering, conditional logic, `np.where`, `np.select`, `np.clip` |
| 11 | [I/O & performance](11-io-and-performance/lesson.md) | Saving/loading arrays, memory layout, vectorization patterns, `einsum` |

### Part IV — Machine learning from scratch (NumPy only)

| # | Chapter | What you'll build |
|---|---------|-------------------|
| 12 | [Feature engineering](12-ml-feature-engineering/lesson.md) | Standardization, normalization, one-hot encoding, train/test split |
| 13 | [Linear regression](13-ml-linear-regression/lesson.md) | Gradient descent from scratch, the normal equation, evaluating models |
| 14 | [PCA](14-ml-pca/lesson.md) | Principal Component Analysis — dimensionality reduction with eigendecomposition |
| 15 | [K-Means](15-ml-kmeans/lesson.md) | Clustering algorithm built entirely with broadcasting and `argmin` |
| 16 | [Neural network](16-ml-neural-network/lesson.md) | A working feedforward neural network with backprop — no PyTorch, no TensorFlow, just NumPy |

---

## The promise

By the time you finish chapter 16, you will:

- Read NumPy code the way you read English.
- Know **why** vectorization is fast (not just that it is).
- Understand broadcasting so deeply you can predict the shape of any operation in your head.
- Have built linear regression, PCA, K-Means, and a neural network — **from scratch, with no ML libraries**.
- Be ready to learn pandas, scikit-learn, PyTorch, or TensorFlow with zero confusion about the underlying tensor mechanics.

---

## A note on style

The lessons are **conversational**, not academic. They explain *why* things work the way they do, not just *what* the syntax is. When something is tricky or counter-intuitive, the lesson stops and addresses it directly. When there's a common mistake, the lesson shows you the mistake first so you recognize it later.

Code is the source of truth — read it, run it, change it.

---

Good luck. Start with [Chapter 1](01-foundations/lesson.md).
