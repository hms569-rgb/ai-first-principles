# systems/feedback_loop.py
# ─────────────────────────────────────────────────────────────
# Covers: Recommendation bias spiral, distribution shift,
#         counterfactual logging, inverse propensity weighting
# Relevance: Every deployed AI model creates its own training data.
# ─────────────────────────────────────────────────────────────

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
from utils.visualize import header, section, result, note, warn

# ── TWEAK ──────────────────────────────────────────────────
N_ITEMS    = 10      # items in the catalog
N_USERS    = 1000    # users per round
N_ROUNDS   = 15      # training rounds
AMPLIFY    = 1.5     # how strongly the model boosts popular items
EXPLORE    = 0.05    # fraction of random (counterfactual) exposure
# ───────────────────────────────────────────────────────────

np.random.seed(42)

# True (hidden) quality of each item — model doesn't know this
TRUE_QUALITY = np.random.dirichlet(np.ones(N_ITEMS) * 2)

# Initial model: slightly biased toward item 0
INIT_PROBS = np.ones(N_ITEMS) / N_ITEMS
INIT_PROBS[0] *= 1.3
INIT_PROBS /= INIT_PROBS.sum()


def simulate_round(probs, n_users, amplify, explore_rate=0.0):
    """One round: expose items → get clicks → update model."""
    # With exploration: random exposure for some fraction
    explore_mask  = np.random.rand(n_users) < explore_rate
    n_explore     = explore_mask.sum()
    n_exploit     = n_users - n_explore

    # Exploit clicks (model-recommended)
    if n_exploit > 0:
        seen_exploit  = np.random.multinomial(n_exploit, probs)
    else:
        seen_exploit  = np.zeros(N_ITEMS, dtype=int)

    # Explore clicks (random exposure)
    if n_explore > 0:
        uniform_probs = np.ones(N_ITEMS) / N_ITEMS
        seen_explore  = np.random.multinomial(n_explore, uniform_probs)
    else:
        seen_explore  = np.zeros(N_ITEMS, dtype=int)

    seen  = seen_exploit + seen_explore
    clicks = np.round(seen * TRUE_QUALITY).astype(int)

    # Model update: amplify based on raw clicks (naive)
    new_probs = probs * amplify * (clicks + 1)
    new_probs /= new_probs.sum()
    return new_probs, clicks.sum()


def demo_bias_spiral():
    section("Bias Amplification Spiral — No Exploration")

    probs = INIT_PROBS.copy()
    print(f"\n  Round  Item0_share  Item9_share  Top_item  Total_clicks")
    print("  " + "─" * 58)

    for r in range(N_ROUNDS):
        probs, clicks = simulate_round(probs, N_USERS, AMPLIFY, explore_rate=0.0)
        top = np.argmax(probs)
        print(f"  {r+1:>5}  {probs[0]:>10.3f}  {probs[9]:>11.3f}  "
              f"item_{top:<3}       {clicks:>5}")

    warn(f"\n  After {N_ROUNDS} rounds: item 0 share = {probs[0]:.3f} "
         f"(started at {INIT_PROBS[0]:.3f})")
    warn(f"  True quality of item 0: {TRUE_QUALITY[0]:.3f}  "
         f"(best item: {np.argmax(TRUE_QUALITY)} = {TRUE_QUALITY.max():.3f})")
    note("The model converges on item 0 not because it's best, "
         "but because it had a 30% head start. Distribution shift is complete.")


def demo_counterfactual_fix():
    section(f"Counterfactual Logging Fix — {EXPLORE*100:.0f}% Random Exploration")

    probs = INIT_PROBS.copy()
    print(f"\n  Round  Item0_share  Best_item_share  Converging?")
    print("  " + "─" * 52)

    best_item = np.argmax(TRUE_QUALITY)

    for r in range(N_ROUNDS):
        probs, _ = simulate_round(probs, N_USERS, AMPLIFY, explore_rate=EXPLORE)
        converging = "✓" if np.argmax(probs) == best_item else "✗"
        print(f"  {r+1:>5}  {probs[0]:>10.3f}  {probs[best_item]:>15.3f}  {converging}")

    note(f"With just {EXPLORE*100:.0f}% random exploration, the model gets signal "
         "from under-served items and converges toward the truly best content.")


def demo_distribution_shift():
    section("Distribution Shift — Train vs Deploy Mismatch")

    print("""
  Timeline of a typical recommendation system failure:

  Month 1:  Model trained on 2023 user data. Works great.
  Month 3:  Trend shifts — new content type emerges.
            Training data: 0% new content.
            User interest: 40% new content.
            Model: recommends 0% new content.
            → Users churning.

  Month 6:  Model retrained on recent data (includes new content).
            But: training data is now biased by month 1-3 recommendations.
            Items that were suppressed have NO click data.
            Model still under-recommends them.

  Fix: Inverse Propensity Weighting (IPW)
    weight_i = 1 / P(item_i was shown)
    Upweight clicks from rarely-shown items.
    Downweight clicks from over-shown items.
    Result: unbiased estimate of true item quality.
    """)

    # Simple IPW demo
    shown_probs   = np.array([0.8, 0.1, 0.05, 0.03, 0.02])
    raw_clicks    = np.array([80,  8,   4,    2,    2])   # click counts
    ipw_clicks    = raw_clicks / shown_probs               # re-weighted

    print("  Item  Shown_prob  Raw_clicks  IPW_clicks  (true quality rank)")
    for i, (sp, rc, ic) in enumerate(zip(shown_probs, raw_clicks, ipw_clicks)):
        print(f"  {i}     {sp:.2f}        {rc:>4}        {ic:>8.1f}")

    note("Item 4 had only 2 raw clicks but IPW reveals it performs as well as item 0. "
         "Without IPW, it would have been cut from the catalog.")


def run():
    header("SYSTEMS THINKING — Feedback Loops & Distribution Shift")
    demo_bias_spiral()
    demo_counterfactual_fix()
    demo_distribution_shift()


if __name__ == "__main__":
    run()