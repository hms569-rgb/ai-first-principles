#!/usr/bin/env python3
# main.py — AI First Principles Entry Point
# ─────────────────────────────────────────────────────────────
# Usage:
#   python main.py                    → runs all modules
#   python main.py --topic linalg     → run specific topic
#   python main.py --list             → show all topics
# ─────────────────────────────────────────────────────────────

import sys
import argparse

TOPICS = {
    "linalg":     ("foundations.linear_algebra",          "Linear Algebra — Tensors, Eigenvalues, PCA"),
    "backprop":   ("foundations.backprop",                "Backpropagation — Chain Rule from Scratch"),
    "info":       ("foundations.information_theory",      "Information Theory — Entropy, KL-Divergence"),
    "optimizers": ("cs.optimizers",                "Optimization — SGD, Adam, Lion"),
    "scaling":    ("cs.scaling_laws",              "Scaling Laws — Chinchilla, FLOPs"),
    "attention":  ("cs.attention_complexity",      "Attention — O(n²) Complexity, KV Cache"),
    "feedback":   ("systems.feedback_loop",        "Feedback Loops — Bias Spirals"),
    "cot":        ("systems.cot_prompting",        "Chain-of-Thought — System 1 vs 2"),
    "metrics":    ("systems.metric_alignment",     "Metric Alignment — Goodhart's Law"),
}


def run_module(module_path: str):
    import importlib
    mod = importlib.import_module(module_path)
    mod.run()


def list_topics():
    print("\n  Available topics (use with --topic):\n")
    for key, (_, description) in TOPICS.items():
        print(f"    {key:<14} {description}")
    print()


def main():
    parser = argparse.ArgumentParser(
        description="AI First Principles — Personal Reference Sandbox",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                    # run all topics
  python main.py --topic linalg     # linear algebra only
  python main.py --topic backprop   # backpropagation only
  python main.py --list             # show all topics
        """
    )
    parser.add_argument("--topic", type=str, help="Topic key to run (see --list)")
    parser.add_argument("--list",  action="store_true", help="List all available topics")
    args = parser.parse_args()

    if args.list:
        list_topics()
        return

    if args.topic:
        topic = args.topic.lower()
        if topic not in TOPICS:
            print(f"\n  ✗ Unknown topic '{topic}'. Run with --list to see options.\n")
            sys.exit(1)
        module_path, description = TOPICS[topic]
        print(f"\n  Running: {description}\n")
        run_module(module_path)
        return

    # No args — run everything
    print("""
╔══════════════════════════════════════════════════════════╗
║         AI FIRST PRINCIPLES — FULL DEMO                  ║
║         Run with --topic <name> to focus on one area     ║
╚══════════════════════════════════════════════════════════╝
    """)

    for key, (module_path, description) in TOPICS.items():
        try:
            run_module(module_path)
            input("\n  [ Press Enter to continue to next topic... ]\n")
        except KeyboardInterrupt:
            print("\n\n  Stopped. Re-run with --topic to go deeper.\n")
            break


if __name__ == "__main__":
    main()