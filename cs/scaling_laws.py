# cs/scaling_laws.py
# ─────────────────────────────────────────────────────────────
# Covers: Chinchilla Scaling Laws, FLOPs estimation,
#         Compute-optimal training, real model comparisons
# Relevance: Know this before designing any large model run.
# ─────────────────────────────────────────────────────────────

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
from utils.visualize import header, section, result, note, warn

# ── TWEAK — your hypothetical training run ──────────────────
YOUR_PARAMS  = 7e9    # 7 billion parameters
YOUR_TOKENS  = 1e12   # 1 trillion tokens
YOUR_GPUS    = 8      # number of A100s
GPU_TFLOPS   = 312e12 # A100 = 312 TFLOPs (bf16)
GPU_EFF      = 0.4    # MFU (model FLOPs utilization) — typical ~35-45%
# ───────────────────────────────────────────────────────────


def estimate_flops(params, tokens):
    """Kaplan et al. 2020: C ≈ 6·N·D"""
    return 6 * params * tokens


def chinchilla_optimal(compute_budget):
    """
    Hoffmann et al. 2022 (Chinchilla):
      N_opt ≈ 0.1174 * C^0.5
      D_opt = C / (6 * N_opt)
    """
    N_opt = 0.1174 * (compute_budget ** 0.5)
    D_opt = compute_budget / (6 * N_opt)
    return N_opt, D_opt


def training_time_days(compute_flops, n_gpus, gpu_tflops, efficiency):
    """Estimate wall-clock training time."""
    effective_tflops = n_gpus * gpu_tflops * efficiency
    seconds = compute_flops / effective_tflops
    return seconds / 86400   # convert to days


def demo_flops_estimator():
    section("FLOPs Estimator — Your Training Run")

    total_flops = estimate_flops(YOUR_PARAMS, YOUR_TOKENS)
    days = training_time_days(total_flops, YOUR_GPUS, GPU_TFLOPS, GPU_EFF)

    result("Parameters",         f"{YOUR_PARAMS/1e9:.1f}B")
    result("Training tokens",    f"{YOUR_TOKENS/1e12:.1f}T")
    result("Total FLOPs (6ND)",  f"{total_flops:.2e}")
    result("Estimated train time", f"{days:.1f} days "
           f"({YOUR_GPUS} × A100 @ {GPU_EFF*100:.0f}% MFU)")

    note("This is a rough estimate. Real MFU varies with batch size, "
         "sequence length, parallelism strategy, and interconnect speed.")


def demo_chinchilla_optimum():
    section("Chinchilla — Compute-Optimal Model Sizing")

    # Different budgets
    budgets = {
        "1e20 FLOPs (small research run)": 1e20,
        "1e22 FLOPs (Chinchilla scale)":   1e22,
        "1e23 FLOPs (LLaMA-3 scale)":      1e23,
        "1e24 FLOPs (GPT-4 estimate)":     1e24,
    }

    print(f"\n  {'Budget':<40} {'Opt Params':>12} {'Opt Tokens':>12}")
    print("  " + "─" * 66)
    for name, budget in budgets.items():
        N, D = chinchilla_optimal(budget)
        print(f"  {name:<40} {N/1e9:>10.1f}B {D/1e9:>10.1f}B")

    note("Key insight: params and tokens should scale EQUALLY with compute. "
         "Most models before Chinchilla were parameter-rich but data-poor.")


def demo_real_model_audit():
    section("Real Model Audit — Were They Chinchilla-Optimal?")

    models = [
        ("GPT-3",      175e9,  300e9),
        ("Chinchilla",  70e9, 1400e9),
        ("LLaMA-1 7B",   7e9, 1000e9),
        ("LLaMA-3 8B",   8e9, 15000e9),
        ("Mistral 7B",   7e9, 1000e9),
    ]

    print(f"\n  {'Model':<18} {'Params':>8} {'Tokens':>10} {'Ratio D/N':>10} {'Status'}")
    print("  " + "─" * 65)

    for name, N, D in models:
        compute = estimate_flops(N, D)
        N_opt, D_opt = chinchilla_optimal(compute)
        ratio = D / N
        status = "✓ optimal" if 15 < ratio < 25 else ("data-rich ↑" if ratio > 25 else "undertrained ↓")
        print(f"  {name:<18} {N/1e9:>6.0f}B {D/1e9:>8.0f}B {ratio:>10.0f}x  {status}")

    note("LLaMA-3 trained 8B params on 15T tokens (ratio=1875x). "
         "Chinchilla says ~20x is optimal for compute. "
         "But for inference efficiency, over-training small models makes sense!")


def demo_scaling_intuition():
    section("Scaling Intuition — Doubling Data vs Doubling Params")

    base_loss = 2.5   # hypothetical baseline CE loss

    # Power law: L ∝ N^(-0.076) and L ∝ D^(-0.095)  (Chinchilla paper)
    param_scale = 2.0
    data_scale  = 2.0
    alpha_N = 0.076
    alpha_D = 0.095

    new_loss_params = base_loss * (param_scale ** -alpha_N)
    new_loss_data   = base_loss * (data_scale  ** -alpha_D)

    result("Baseline loss",               base_loss)
    result("Loss after 2× params",        f"{new_loss_params:.4f}  (Δ {new_loss_params-base_loss:.4f})")
    result("Loss after 2× data",          f"{new_loss_data:.4f}  (Δ {new_loss_data-base_loss:.4f})")

    note("More data gives better returns per FLOP than more parameters. "
         "This is why Mistral 7B beats much larger models trained on less data.")


def run():
    header("SCALING LAWS — Know Before You Train")
    demo_flops_estimator()
    demo_chinchilla_optimum()
    demo_real_model_audit()
    demo_scaling_intuition()


if __name__ == "__main__":
    run()