# math/information_theory.py
# ─────────────────────────────────────────────────────────────
# Covers: Entropy, Cross-Entropy Loss, KL-Divergence,
#         Perplexity (the LLM quality metric)
# Relevance: Every LLM loss function is information theory.
# ─────────────────────────────────────────────────────────────

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

import numpy as np
from utils.visualize import header, section, result, note, warn

# ── TWEAK ──────────────────────────────────────────────────
# Model output probabilities (must sum to 1)
P_TRUE  = np.array([0.0, 0.0, 1.0, 0.0])   # true label — class 2
Q_MODEL = np.array([0.1, 0.2, 0.6, 0.1])   # model prediction
# Try making Q_MODEL = [0.25, 0.25, 0.25, 0.25] (uniform) — watch loss spike
# ───────────────────────────────────────────────────────────

EPS = 1e-12   # avoid log(0)


def entropy(p):
    p = p[p > EPS]
    return -np.sum(p * np.log2(p))


def cross_entropy(p_true, q_model):
    mask = p_true > EPS
    return -np.sum(p_true[mask] * np.log(q_model[mask] + EPS))


def kl_divergence(p, q):
    mask = (p > EPS) & (q > EPS)
    return np.sum(p[mask] * np.log(p[mask] / q[mask]))


def demo_entropy():
    section("Shannon Entropy — How 'surprised' are you?")

    distributions = {
        "Certain  (p=[0,0,1,0])":    np.array([0.0, 0.0, 1.0, 0.0]),
        "Confident(p=[0.05,.05,.85,.05])": np.array([0.05, 0.05, 0.85, 0.05]),
        "Uniform  (p=[.25,.25,.25,.25])":  np.array([0.25, 0.25, 0.25, 0.25]),
    }

    for name, p in distributions.items():
        h = entropy(p)
        result(f"H({name})", f"{h:.4f} bits")

    note("Max entropy = log2(num_classes) = 2.0 bits for 4 classes. "
         "A uniform model has NO idea — maximum confusion.")


def demo_cross_entropy():
    section("Cross-Entropy Loss — The LLM's Training Signal")

    ce = cross_entropy(P_TRUE, Q_MODEL)
    result("True distribution  P", P_TRUE)
    result("Model prediction   Q", Q_MODEL)
    result("Cross-Entropy Loss H(P,Q)", ce)

    # Compare with a bad model
    Q_bad = np.array([0.25, 0.25, 0.25, 0.25])
    result("Uniform model CE loss", cross_entropy(P_TRUE, Q_bad))

    # Compare with a perfect model
    Q_perfect = np.array([0.001, 0.001, 0.997, 0.001])
    result("Near-perfect model CE loss", cross_entropy(P_TRUE, Q_perfect))

    note("Cross-entropy = KL(P||Q) + H(P). "
         "Since H(P)=0 for one-hot labels, CE loss == KL divergence here.")


def demo_kl_divergence():
    section("KL-Divergence — Measuring Distribution Distance")

    kl = kl_divergence(P_TRUE + EPS, Q_MODEL)
    result("KL(P_true || Q_model)", kl)

    # Asymmetry demo
    Q1 = np.array([0.6, 0.2, 0.1, 0.1])
    Q2 = np.array([0.1, 0.1, 0.2, 0.6])
    result("KL(Q1 || Q2)", kl_divergence(Q1, Q2))
    result("KL(Q2 || Q1)", kl_divergence(Q2, Q1))

    warn("KL is NOT symmetric! KL(P||Q) ≠ KL(Q||P)")
    note("In RLHF: KL(policy || base_model) penalizes drift from the base LLM. "
         "High β = stay close to base. Low β = more freedom to optimize reward.")


def demo_perplexity():
    section("Perplexity — How LLMs Are Evaluated")

    # Perplexity = 2^(cross_entropy in bits) or exp(CE in nats)
    # Lower = better. Random 4-class model: PPL = 4.0

    sentences = {
        "Good model (CE=0.5)":  0.5,
        "OK model   (CE=1.2)":  1.2,
        "Bad model   (CE=2.0)": 2.0,
        "Random      (CE=ln4)": np.log(4),
    }

    print()
    for name, ce_nats in sentences.items():
        ppl = np.exp(ce_nats)
        result(f"PPL — {name}", f"{ppl:.2f}")

    note("GPT-2 had PPL ~35 on WikiText. GPT-4 is estimated <10. "
         "PPL=1 means the model predicts every token perfectly.")


def run():
    header("INFORMATION THEORY — The Math Behind Every LLM Loss")
    demo_entropy()
    demo_cross_entropy()
    demo_kl_divergence()
    demo_perplexity()


if __name__ == "__main__":
    run()