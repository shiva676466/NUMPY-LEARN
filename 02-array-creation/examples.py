"""Chapter 2 — Array creation: runnable examples."""

import numpy as np


def section(t):
    print("\n" + "=" * 60 + "\n" + t + "\n" + "=" * 60)


section("From Python lists")
print(np.array([1, 2, 3]))
print(np.array([[1, 2, 3], [4, 5, 6]]))


section("zeros / ones / full")
print("zeros((3, 4)):\n", np.zeros((3, 4)))
print("\nones((2, 3)):\n", np.ones((2, 3)))
print("\nfull((2, 2), 7):\n", np.full((2, 2), 7))


section("arange vs linspace")
print("arange(0, 10, 2)        =", np.arange(0, 10, 2))
print("linspace(0, 1, 5)       =", np.linspace(0, 1, 5))
print("linspace(-pi, pi, 9)    =", np.linspace(-np.pi, np.pi, 9))


section("Identity matrix")
print("eye(4):\n", np.eye(4))


section("_like family")
a = np.array([[1, 2, 3], [4, 5, 6]])
print("a =\n", a)
print("zeros_like(a):\n", np.zeros_like(a))
print("full_like(a, -1):\n", np.full_like(a, -1))


section("Random (preview)")
rng = np.random.default_rng(42)
print("uniform 3x3:\n", rng.random((3, 3)))
print("\nstandard normal 3x3:\n", rng.standard_normal((3, 3)))
print("\nintegers in [0, 10) 3x3:\n", rng.integers(0, 10, (3, 3)))


section("dtype control")
print("default dtype of zeros:", np.zeros(3).dtype)        # float64
print("forced int8:           ", np.zeros(3, dtype=np.int8).dtype)
print("memory (1000 float32): ", np.zeros(1000, dtype=np.float32).nbytes, "bytes")
print("memory (1000 float64): ", np.zeros(1000, dtype=np.float64).nbytes, "bytes")
