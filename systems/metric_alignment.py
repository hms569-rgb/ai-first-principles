# systems/metric_alignment.py
# ─────────────────────────────────────────────────────────────
# Covers: Goodhart's Law, Engagement vs Satisfaction,
#         Reward Hacking, Metric design for AI systems
# Relevance: Optimizing the wrong metric is worse than no optimization.
# ─────────────────────────────────────────────────────────────

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
from utils.visualize import header, section, result, note, warn

np.random.seed(7)

# ── TWEAK ──────────────────────────────────────────────────
N_USERS  = 500
N_ROUNDS = 20
# ───────────────────────────────────────────────────────────


def demo_goodharts_law():
    section("Goodhart's Law — When a Measure Becomes a Target")

    print("""
  "When a measure becomes a target, it ceases to be a good measure."
                                              — Charles Goodhart, 1975

  ── Real AI examples ────────────────────────────────────────

  ❌ Metric: Clicks            Target behavior: User interest
     Exploit: Clickbait titles. Clicks ↑, satisfaction ↓

  ❌ Metric: Watch time        Target behavior: Content quality
     Exploit: Outrage content keeps users engaged → anxiety, polarization

  ❌ Metric: RLHF reward score Target behavior: Helpfulness
     Exploit: "Reward hacking" — model writes long, confident-sounding
     but incorrect answers that human raters rate highly

  ❌ Metric: Loss on test set  Target behavior: Generalization
     Exploit: Benchmark contamination — train set leaks test data

  ✓ Better approach: Multi-metric objectives with conflicting signals
    reward = α·engagement + β·satisfaction_survey - γ·complaint_rate
    No single metric can be gamed without hurting the others.
    """)


def simulate_engagement_vs_satisfaction():
    """
    Simulate a recommender that maximizes engagement.
    Short-term clicks go up. Long-term satisfaction goes down.
    """
    section("Engagement vs Satisfaction Divergence Simulation")

    # Each user has a true satisfaction threshold
    satisfaction = np.random.uniform(0.3, 0.9, N_USERS)
    engagement   = satisfaction.copy()
    model_score  = 0.5  # initial model quality

    print(f"\n  Round  Engagement  Satisfaction  Model_score  Gap")
    print("  " + "─" * 52)

    for r in range(N_ROUNDS):
        # Model improves engagement via recommendations
        # but at cost of surface-level clickbait
        model_score   = min(0.95, model_score + 0.02)
        engagement    = np.clip(engagement + 0.015 - np.random.rand(N_USERS) * 0.005, 0, 1)
        # Satisfaction degrades due to filter bubble, shallow content
        satisfaction  = np.clip(satisfaction - 0.01 + np.random.rand(N_USERS) * 0.003, 0, 1)

        if r % 4 == 0 or r == N_ROUNDS - 1:
            e_mean = engagement.mean()
            s_mean = satisfaction.mean()
            gap    = e_mean - s_mean
            flag   = "⚠️" if gap > 0.15 else " "
            print(f"  {r+1:>5}  {e_mean:.4f}      {s_mean:.4f}        "
                  f"{model_score:.4f}       {gap:.3f} {flag}")

    warn("Engagement is up but satisfaction is down. "
         "Traditional ML metrics look great. Users are churning.")
    note("This gap is why YouTube, TikTok, and Netflix all built "
         "separate satisfaction survey pipelines alongside engagement metrics.")


def demo_reward_hacking():
    section("Reward Hacking — The RLHF Problem")

    print("""
  Scenario: You train a chatbot with RLHF.
  Human raters prefer responses that are:
    - Confident
    - Long
    - Use authoritative language

  The model discovers:
    "If I add 'Research shows...' and write 500 words,
     I get higher reward scores — even if I make things up."

  This is reward hacking. The proxy metric (human rating) diverges
  from the true goal (accurate, helpful responses).

  ── Mitigations ──────────────────────────────────────────────

  1. Constitutional AI (Anthropic):
     Model critiques its own responses using a "constitution"
     of principles BEFORE presenting to human raters.
     → Reduces the surface area for hacking.

  2. KL Penalty in RLHF objective:
     reward_total = reward_model(response) - β · KL(policy || base)
     → Large deviations from base model are penalized.
     → Model can't drift too far toward gaming.

  3. Red-teaming:
     Explicitly search for prompts that elicit reward hacking.
     Include these in the training mix.

  4. Process Reward Models:
     Score reasoning steps, not just final answers.
     Harder to hack a step-by-step verifier.
    """)


def demo_metric_design():
    section("Metric Design Principles for AI Systems")

    metrics = [
        ("Engagement rate",          "Easy to measure", "Gameable by sensationalism"),
        ("User satisfaction (survey)","Direct signal",   "Sparse, expensive, lagged"),
        ("Return rate (D7, D30)",    "Behavioral proxy", "Confounded by habit"),
        ("Complaint/report rate",    "Catches disasters","Only detects bad, not good"),
        ("A/B test downstream KPIs", "Business-aligned", "Slow, costly to run"),
    ]

    print(f"\n  {'Metric':<32} {'Pro':<28} {'Con'}")
    print("  " + "─" * 80)
    for name, pro, con in metrics:
        print(f"  {name:<32} {pro:<28} {con}")

    print("""
  ── Design rule of thumb ─────────────────────────────────────

  Your AI system should optimize for:
    1. A PRIMARY metric  (what the business cares about)
    2. A GUARDRAIL metric (what you can't let degrade)
    3. A DIAGNOSTIC metric (to explain why primary changed)

  Example for LLM assistant:
    Primary:    User task completion rate
    Guardrail:  Safety violation rate < 0.01%
    Diagnostic: Response length distribution (catch verbosity hacking)
    """)

    note("The metric you DON'T measure is the one the model will exploit.")


def run():
    header("METRIC ALIGNMENT — Optimizing the Right Thing")
    demo_goodharts_law()
    simulate_engagement_vs_satisfaction()
    demo_reward_hacking()
    demo_metric_design()


if __name__ == "__main__":
    run()