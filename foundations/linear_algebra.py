# math/linear_algebra.py
# ─────────────────────────────────────────────────────────────
# Covers: Tensors, Eigenvalues, Vector Spaces, Spectral Norm
# Relevance: Every forward pass is a matrix multiplication.
#            Eigenvalues tell you if your network will explode.
# ─────────────────────────────────────────────────────────────

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

import numpy as np
from utils.visualize import header, section, result, note, warn

# ── TWEAK these to experiment ──────────────────────────────
HIDDEN_DIM   = 512      # size of a weight matrix
INIT_SCALE   = 0.01     # weight initialization scale
TENSOR_SHAPE = (2, 3, 4, 5)  # e.g. (batch, seq, heads, dim)
# ───────────────────────────────────────────────────────────


def demo_tensors():
    section("Tensors — What data looks like inside a network")

    scalar = np.array(3.14)
    vector = np.array([1.0, 2.0, 3.0])
    matrix = np.random.randn(4, 4)
    tensor = np.random.randn(*TENSOR_SHAPE)

    result("Scalar (0-D) shape", scalar.shape)
    result("Vector (1-D) shape", vector.shape)
    result("Matrix (2-D) shape", matrix.shape)
    result(f"4-D Tensor shape (batch×seq×heads×dim)", tensor.shape)
    result("Total elements in tensor", tensor.size)

    note("A transformer attention head is literally a 4-D tensor operation.")


def demo_linear_transform():
    section("Linear Transformation — what a layer does to data")

    x = np.array([1.0, 0.0])          # input vector (2D point)
    W = np.array([[2.0, 1.0],          # weight matrix
                  [0.0, 3.0]])

    x_transformed = W @ x

    result("Input vector x", x)
    result("Weight matrix W (2×2)", "see below")
    print(f"    [[{W[0,0]}, {W[0,1]}],")
    print(f"     [{W[1,0]}, {W[1,1]}]]")
    result("Transformed x  (W @ x)", x_transformed)
    note("A neural layer = W @ x + b, then activation. That's it.")


def demo_eigenvalues():
    section("Eigenvalues — The Stability Diagnostic")

    # Simulate a random weight matrix like in a real network
    W = np.random.randn(HIDDEN_DIM, HIDDEN_DIM) * INIT_SCALE

    eigenvalues = np.linalg.eigvals(W)
    max_eig = np.max(np.abs(eigenvalues))
    spectral_norm = np.linalg.norm(W, ord=2)

    result("Weight matrix shape", W.shape)
    result("Max |eigenvalue|", max_eig)
    result("Spectral norm (≈ max |eig|)", spectral_norm)

    if max_eig > 1.0:
        warn(f"Max eigenvalue = {max_eig:.3f} > 1.0 → gradients may EXPLODE")
    else:
        note(f"Max eigenvalue = {max_eig:.4f} < 1.0 → stable initialization ✓")

    # Spectral normalization: divide W by its spectral norm
    W_normalized = W / spectral_norm
    result("After spectral norm — max |eig|", np.max(np.abs(np.linalg.eigvals(W_normalized))))
    note("Spectral normalization keeps eigenvalues ≤ 1. Used in GANs to stabilize Discriminator.")


def demo_pca_intuition():
    section("PCA — Eigenvectors as Principal Directions")

    # Correlated 2D data
    np.random.seed(42)
    x1 = np.random.randn(100)
    x2 = 0.8 * x1 + 0.2 * np.random.randn(100)
    X  = np.stack([x1, x2], axis=1)   # shape (100, 2)

    C = (X.T @ X) / len(X)            # covariance matrix
    eigenvalues, eigenvectors = np.linalg.eigh(C)

    # Sort by descending eigenvalue
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues  = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]

    result("Eigenvalue PC1 (variance explained)", eigenvalues[0])
    result("Eigenvalue PC2 (variance explained)", eigenvalues[1])
    result("PC1 direction", eigenvectors[:, 0].round(3))
    note("PCA eigenvectors are the directions of max variance. "
         "Same math underlies the attention key/query projections.")


def run():
    header("LINEAR ALGEBRA — The Language of Deep Learning")
    demo_tensors()
    demo_linear_transform()
    demo_eigenvalues()
    demo_pca_intuition()


if __name__ == "__main__":
    run()