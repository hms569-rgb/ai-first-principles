# cs/attention_complexity.py
# ─────────────────────────────────────────────────────────────
# Covers: Scaled Dot-Product Attention, O(n²) cost,
#         Memory wall, FlashAttention intuition, sparse patterns
# Relevance: Context length is THE bottleneck in modern LLMs.
# ─────────────────────────────────────────────────────────────

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
from utils.visualize import header, section, result, note, warn

# ── TWEAK ──────────────────────────────────────────────────
D_MODEL  = 512     # hidden dimension
N_HEADS  = 8       # number of attention heads
D_K      = D_MODEL // N_HEADS   # dim per head
# ───────────────────────────────────────────────────────────


def softmax(x):
    e = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def scaled_dot_product_attention(Q, K, V, mask=None):
    """
    Attention(Q, K, V) = softmax(QKᵀ / √d_k) · V
    Q, K, V: (seq_len, d_k)
    """
    d_k = Q.shape[-1]
    scores = Q @ K.T / np.sqrt(d_k)      # (n, n) — THIS is the O(n²) term
    if mask is not None:
        scores = scores + mask            # causal masking
    weights = softmax(scores)             # (n, n) attention map
    return weights @ V, weights


def demo_attention_forward():
    section("Scaled Dot-Product Attention — Forward Pass")

    np.random.seed(42)
    seq_len = 8
    Q = np.random.randn(seq_len, D_K) * 0.1
    K = np.random.randn(seq_len, D_K) * 0.1
    V = np.random.randn(seq_len, D_K) * 0.1

    output, weights = scaled_dot_product_attention(Q, K, V)

    result("Q, K, V shape", Q.shape)
    result("Attention weight matrix shape", weights.shape)
    result("Output shape", output.shape)

    print(f"\n  Attention weights (row=query, col=key attended to):")
    for row in weights:
        bars = "".join("█" * int(v * 10) for v in row)
        print(f"    {bars}")

    note(f"√d_k = {np.sqrt(D_K):.2f}. Without this scaling, dot-products grow with d_k "
         "→ softmax saturates → gradients vanish. GPT paper called this 'attention collapse'.")


def demo_complexity():
    section("O(n²) Complexity — The Context Length Wall")

    context_lengths = [512, 2048, 8192, 32768, 128000, 1_000_000]

    print(f"\n  {'Context Length':>16} {'Attn Matrix (MB)':>18} {'vs 512':>10} {'Feasible?':>12}")
    print("  " + "─" * 60)

    base_mem = None
    for n in context_lengths:
        # Each attention score is float32 (4 bytes), n×n matrix per head
        mem_bytes = n * n * N_HEADS * 4
        mem_mb    = mem_bytes / 1e6
        if base_mem is None:
            base_mem = mem_mb
        ratio = mem_mb / base_mem
        feasible = "✓" if mem_mb < 40_000 else "✗ OOM"
        print(f"  {n:>16,} {mem_mb:>16.1f} MB {ratio:>9.0f}x  {feasible}")

    warn("At 128k tokens: attention matrix alone = ~500GB. You need FlashAttention.")
    note("FlashAttention (Dao et al. 2022) reorders computation to never materialize "
         "the full n×n matrix in HBM. Same math, O(n²) FLOPs, but O(n) memory.")


def demo_causal_mask():
    section("Causal Masking — Why Autoregressive Models Can't Look Ahead")

    n = 5
    causal_mask = np.tril(np.ones((n, n)))
    inv_mask    = (1 - causal_mask) * -1e9   # -inf for future positions

    print(f"\n  Causal mask (1=can attend, 0=blocked):")
    for row in causal_mask.astype(int):
        print("    " + " ".join(str(v) for v in row))

    note("Token i can only attend to tokens 0..i. This is why GPT generates "
         "left-to-right. BERT uses no mask (bidirectional) but can't generate.")


def demo_kv_cache():
    section("KV Cache — Why Inference is Different from Training")

    # During generation, K and V for all previous tokens are CACHED
    # so we only compute attention for the NEW token
    batch_size = 1
    n_layers   = 32
    seq_len    = 4096

    # Memory for storing KV cache
    kv_per_layer = 2 * batch_size * seq_len * D_MODEL * 4   # 2 = K+V, 4 bytes
    total_kv_mb  = (kv_per_layer * n_layers) / 1e6

    result("Seq length (context)", seq_len)
    result("Layers", n_layers)
    result("KV Cache size (MB)", f"{total_kv_mb:.1f} MB")
    result("KV Cache at 128k context (MB)", f"{total_kv_mb * 128000/seq_len:.1f} MB")

    note("For LLaMA-3 70B at 128k context, KV cache alone needs ~140GB. "
         "This is why GQA (Grouped Query Attention) was invented — sharing K,V "
         "across query heads reduces cache size by 4-8x.")


def run():
    header("ATTENTION COMPLEXITY — Context Length is Compute")
    demo_attention_forward()
    demo_complexity()
    demo_causal_mask()
    demo_kv_cache()


if __name__ == "__main__":
    run()