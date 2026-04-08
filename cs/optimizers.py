# cs/optimizers.py
# ─────────────────────────────────────────────────────────────
# Covers: SGD, SGD+Momentum, Adam, Lion
#         Saddle point escape, adaptive learning rates
# Relevance: Optimizer choice directly affects what your model learns.
# ─────────────────────────────────────────────────────────────

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
from utils.visualize import header, section, result, note, warn

# ── TWEAK ──────────────────────────────────────────────────
LR      = 0.01
STEPS   = 200
BETA1   = 0.9     # Adam / Lion momentum
BETA2   = 0.999   # Adam second moment
EPS     = 1e-8
# ───────────────────────────────────────────────────────────


# ── Loss landscape: Rosenbrock "banana" function ──────────
# f(x,y) = (1-x)² + 100(y-x²)²   — minimum at (1,1)
# Classic optimizer benchmark. Hard for vanilla SGD.

def rosenbrock(p):
    x, y = p
    return (1 - x)**2 + 100 * (y - x**2)**2

def rosenbrock_grad(p):
    x, y = p
    dx = -2*(1 - x) - 400*x*(y - x**2)
    dy = 200*(y - x**2)
    return np.array([dx, dy])


class SGD:
    def __init__(self, lr=LR):
        self.lr = lr

    def step(self, p, g, state):
        return p - self.lr * g, state


class SGDMomentum:
    def __init__(self, lr=LR, mu=0.9):
        self.lr, self.mu = lr, mu

    def step(self, p, g, state):
        v = state.get('v', np.zeros_like(p))
        v = self.mu * v - self.lr * g
        state['v'] = v
        return p + v, state


class Adam:
    def __init__(self, lr=LR, b1=BETA1, b2=BETA2, eps=EPS):
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps

    def step(self, p, g, state):
        t  = state.get('t', 0) + 1
        m  = state.get('m', np.zeros_like(p))
        v  = state.get('v', np.zeros_like(p))
        m  = self.b1 * m + (1 - self.b1) * g
        v  = self.b2 * v + (1 - self.b2) * g**2
        m_ = m / (1 - self.b1**t)   # bias correction
        v_ = v / (1 - self.b2**t)
        state.update({'t': t, 'm': m, 'v': v})
        return p - self.lr * m_ / (np.sqrt(v_) + self.eps), state


class Lion:
    """EvoLved Sign Momentum — Google Brain 2023.
    Uses only sign of update → no second moment → ~3x less memory than Adam."""
    def __init__(self, lr=LR*0.1, b1=BETA1, b2=0.99, wd=0.01):
        self.lr, self.b1, self.b2, self.wd = lr, b1, b2, wd

    def step(self, p, g, state):
        m = state.get('m', np.zeros_like(p))
        update = np.sign(self.b1 * m + (1 - self.b1) * g)
        m = self.b2 * m + (1 - self.b2) * g
        state['m'] = m
        return p - self.lr * (update + self.wd * p), state


def run_optimizer(optimizer, name, p0=np.array([-1.5, 1.5]), steps=STEPS):
    p     = p0.copy()
    state = {}
    losses = []
    for _ in range(steps):
        g = rosenbrock_grad(p)
        p, state = optimizer.step(p, g, state)
        losses.append(rosenbrock(p))
    final_loss = losses[-1]
    final_pos  = p
    return final_loss, final_pos, losses


def demo_optimizer_comparison():
    section("Optimizer Race — Rosenbrock Banana Function")
    note("Minimum at (1, 1) with loss = 0. All start at (-1.5, 1.5).")
    print()

    optimizers = [
        (SGD(),          "SGD (vanilla)"),
        (SGDMomentum(),  "SGD + Momentum"),
        (Adam(),         "Adam"),
        (Lion(),         "Lion"),
    ]

    for opt, name in optimizers:
        loss, pos, _ = run_optimizer(opt, name)
        dist = np.linalg.norm(pos - np.array([1.0, 1.0]))
        bar  = "█" * max(1, int((1 - min(1, loss/500)) * 20))
        print(f"  {name:<22} loss={loss:>10.4f}  dist_to_min={dist:.4f}  {bar}")

    note("Adam and Lion converge much closer to the true minimum. "
         "SGD gets stuck. Momentum helps but is still far off.")


def demo_adaptive_lr():
    section("Why Adaptive Learning Rates Matter")

    # Simulate two parameters with very different gradient scales
    # param_a: gradients always ~1000 (large feature)
    # param_b: gradients always ~0.001 (rare feature)

    grads_a = np.ones(50) * 1000.0
    grads_b = np.ones(50) * 0.001

    # SGD with fixed LR: LR must be tiny to not blow up param_a
    # → param_b barely moves
    fixed_lr = 1e-5
    result("SGD update on param_a (grad=1000)", grads_a[0] * fixed_lr)
    result("SGD update on param_b (grad=0.001)", grads_b[0] * fixed_lr)
    warn("With fixed LR: param_b update is 10⁶x smaller than param_a. It never learns.")

    # Adam normalizes by RMS of past gradients
    rms_a = np.sqrt(np.mean(grads_a**2))
    rms_b = np.sqrt(np.mean(grads_b**2))
    result("\nAdam effective LR for param_a", LR / rms_a)
    result("Adam effective LR for param_b", LR / rms_b)
    note("Adam gives each parameter its own effective learning rate. "
         "This is why it's the default for transformers with embedding layers "
         "(where token frequencies vary by 1000x).")


def run():
    header("OPTIMIZATION THEORY — Why Your Optimizer Choice Matters")
    demo_optimizer_comparison()
    demo_adaptive_lr()


if __name__ == "__main__":
    run()