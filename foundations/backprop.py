# math/backprop.py
# ─────────────────────────────────────────────────────────────
# Covers: Chain Rule, Forward Pass, Backward Pass,
#         Vanishing Gradients, Gradient Clipping
# Relevance: This IS how every neural network learns.
# ─────────────────────────────────────────────────────────────

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

import numpy as np
from utils.visualize import header, section, result, note, warn

# ── TWEAK ──────────────────────────────────────────────────
N_LAYERS   = 10       # depth of network (try 50 to see vanishing)
HIDDEN     = 4        # width
LR         = 0.01     # learning rate
CLIP_NORM  = 1.0      # gradient clipping threshold
# ───────────────────────────────────────────────────────────


def sigmoid(x):      return 1 / (1 + np.exp(-np.clip(x, -500, 500)))
def sigmoid_grad(x): s = sigmoid(x); return s * (1 - s)
def relu(x):         return np.maximum(0, x)
def relu_grad(x):    return (x > 0).astype(float)


def demo_manual_backprop():
    section("Manual Backprop — 2-Layer Network from Scratch")

    np.random.seed(0)
    W1 = np.random.randn(3, 4) * 0.1
    W2 = np.random.randn(4, 1) * 0.1
    x  = np.random.randn(1, 3)
    y  = np.array([[1.0]])

    # ── Forward pass ──
    z1 = x @ W1          # (1, 4)
    a1 = relu(z1)         # (1, 4)
    z2 = a1 @ W2          # (1, 1)
    a2 = sigmoid(z2)      # (1, 1)  — output probability
    loss = 0.5 * (a2 - y) ** 2

    result("Forward → Loss", loss[0, 0])

    # ── Backward pass (chain rule) ──
    dL_da2 = a2 - y                            # ∂L/∂a2
    dL_dz2 = dL_da2 * sigmoid_grad(z2)        # ∂L/∂z2
    dL_dW2 = a1.T @ dL_dz2                    # ∂L/∂W2
    dL_da1 = dL_dz2 @ W2.T                    # ∂L/∂a1
    dL_dz1 = dL_da1 * relu_grad(z1)           # ∂L/∂z1
    dL_dW1 = x.T @ dL_dz1                     # ∂L/∂W1

    result("Gradient W1 norm", np.linalg.norm(dL_dW1))
    result("Gradient W2 norm", np.linalg.norm(dL_dW2))

    note("Each gradient says: 'how much does changing this weight affect the loss?'")


def demo_vanishing_gradient():
    section(f"Vanishing Gradients — {N_LAYERS}-Layer Sigmoid Network")

    np.random.seed(1)
    weights = [np.random.randn(HIDDEN, HIDDEN) * 0.1 for _ in range(N_LAYERS)]
    x = np.random.randn(1, HIDDEN)

    # Forward pass — collect activations
    activations = [x]
    pre_acts    = []
    for W in weights:
        z = activations[-1] @ W
        pre_acts.append(z)
        activations.append(sigmoid(z))

    # Backward pass — track gradient magnitude per layer
    grad = np.ones_like(activations[-1])
    grad_norms = []

    for i in reversed(range(N_LAYERS)):
        grad = grad * sigmoid_grad(pre_acts[i])
        grad = grad @ weights[i].T
        grad_norms.append(np.linalg.norm(grad))

    print(f"\n  Layer gradient norms (from output → input):")
    for i, g in enumerate(grad_norms):
        bar = "█" * max(1, int(g * 5000))
        bar = bar[:40]  # cap display
        print(f"    Layer {N_LAYERS-i:>2}: {g:.2e}  {bar}")

    if grad_norms[-1] < 1e-6:
        warn("Gradient at layer 1 is nearly ZERO → layer learns nothing!")
        note("Fix: Use ReLU instead of sigmoid, add residual connections, use BatchNorm.")
    else:
        note("Gradients are flowing. Try increasing N_LAYERS to see vanishing.")


def demo_gradient_clipping():
    section("Gradient Clipping — Preventing Explosion")

    # Simulate large gradients (as happen with LSTMs / RNNs)
    raw_grad = np.array([15.0, -23.0, 8.0, -42.0])
    grad_norm = np.linalg.norm(raw_grad)

    if grad_norm > CLIP_NORM:
        clipped = raw_grad * (CLIP_NORM / grad_norm)
    else:
        clipped = raw_grad

    result("Raw gradient", raw_grad)
    result("Raw gradient norm", grad_norm)
    result("Clipped gradient", clipped.round(4))
    result("Clipped gradient norm", np.linalg.norm(clipped))
    note(f"Clipping preserves direction but caps magnitude at {CLIP_NORM}. "
         "Used in every LLM trainer (clip_grad_norm_ in PyTorch).")


def run():
    header("BACKPROPAGATION — The Engine of Learning")
    demo_manual_backprop()
    demo_vanishing_gradient()
    demo_gradient_clipping()


if __name__ == "__main__":
    run()