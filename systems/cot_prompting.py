# systems/cot_prompting.py
# ─────────────────────────────────────────────────────────────
# Covers: System 1 vs System 2 thinking, Few-shot learning,
#         Chain-of-Thought prompting, prompt as a program
# Relevance: Prompt design is model architecture at inference time.
# ─────────────────────────────────────────────────────────────

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from utils.visualize import header, section, result, note, warn


def demo_system1_vs_system2():
    section("System 1 vs System 2 — Two Modes of Reasoning")

    print("""
  ┌─────────────────────────────────────────────────────────┐
  │  SYSTEM 1 (Fast)              SYSTEM 2 (Slow)           │
  ├─────────────────────────────────────────────────────────┤
  │  Pattern matching             Step-by-step reasoning    │
  │  Automatic, effortless        Deliberate, effortful     │
  │  Prone to cognitive bias      Can override System 1     │
  │                                                         │
  │  AI equivalent:               AI equivalent:            │
  │  Standard LLM forward pass    Chain-of-Thought / o1     │
  │  "What word fits here?"       "Let me reason through…"  │
  └─────────────────────────────────────────────────────────┘

  Classic trick question (System 1 fails):
    "A bat and ball cost $1.10. The bat costs $1 more than the ball.
     How much does the ball cost?"

    System 1 answer (wrong): $0.10
    System 2 answer (right):
      Let ball = x
      bat = x + 1.00
      x + (x + 1.00) = 1.10
      2x = 0.10  →  x = $0.05 ✓
    """)

    note("The SAME model weights produce different quality answers when "
         "given space to reason. This is why 'think step by step' works.")


def demo_few_shot():
    section("Few-Shot Learning — Runtime Meta-Learning")

    print("""
  Few-shot works because transformers learn an implicit meta-learner
  during pretraining. The prompt IS the program.

  ── 0-shot (no examples) ───────────────────────────────────
  Prompt:  "Classify sentiment: 'The movie was awful.'"
  Risk:    Model may output in unexpected format.

  ── 1-shot (one example) ───────────────────────────────────
  Prompt:  "Classify sentiment.
            Input: 'I loved it!' → Positive
            Input: 'The movie was awful.' → "
  Better:  Model learns the output format from one example.

  ── 3-shot (three examples) ────────────────────────────────
  Prompt:  "Classify sentiment.
            Input: 'I loved it!'          → Positive
            Input: 'It was mediocre.'     → Neutral
            Input: 'Total waste of time.' → Negative
            Input: 'The movie was awful.' → "
  Best:    Model sees the label space and format clearly.

  Key insight: No weights were updated. You just changed the
  CONTEXT — the model's "working memory" — and that changed
  the computation graph it executes.
    """)

    note("Few-shot is not fine-tuning. It's in-context learning — "
         "the model adapts behavior purely from the attention mechanism.")


def build_cot_prompt(problem: str, examples: list[dict]) -> str:
    """
    Build a Chain-of-Thought prompt programmatically.
    examples: list of {problem, reasoning, answer}
    """
    prompt = "Solve each problem by reasoning step by step.\n\n"
    for ex in examples:
        prompt += f"Problem: {ex['problem']}\n"
        prompt += f"Reasoning: {ex['reasoning']}\n"
        prompt += f"Answer: {ex['answer']}\n\n"
    prompt += f"Problem: {problem}\nReasoning:"
    return prompt


def demo_cot_builder():
    section("Chain-of-Thought Prompt Builder")

    examples = [
        {
            "problem":   "If a train travels 60 mph for 2.5 hours, how far does it go?",
            "reasoning": "distance = speed × time = 60 × 2.5 = 150",
            "answer":    "150 miles"
        },
        {
            "problem":   "A store sells 3 apples for $1.20. How much for 7 apples?",
            "reasoning": "price per apple = 1.20/3 = $0.40. 7 × 0.40 = $2.80",
            "answer":    "$2.80"
        }
    ]

    new_problem = "A tank fills in 4 hours alone, another in 6 hours. Together, how long?"

    prompt = build_cot_prompt(new_problem, examples)

    print("\n  ── Generated Prompt ─────────────────────────────────────")
    for line in prompt.split('\n'):
        print(f"  {line}")
    print("  ─────────────────────────────────────────────────────────")

    correct_reasoning = ("Rate_A = 1/4, Rate_B = 1/6. "
                         "Combined = 1/4 + 1/6 = 5/12. "
                         "Time = 12/5 = 2.4 hours")
    print(f"\n  Expected model completion:\n  {correct_reasoning}")
    print(f"  Answer: 2.4 hours (or 2h 24min)")

    note("The prompt structure acts as a 'reasoning template.' "
         "The model's attention copies the step-by-step pattern from examples.")


def demo_process_reward():
    section("Process Reward Models — Training System 2 (o1 / R1 style)")

    print("""
  Standard RLHF: reward only the FINAL answer.
    → Model learns to produce correct-looking answers
    → May use flawed shortcuts ("Outcome Reward Model")

  Process Reward Model (PRM): reward each REASONING STEP.
    → Model learns correct chains of thought
    → Detects and corrects errors mid-reasoning
    → More robust generalization

  Training signal:
    Step 1: "Let x = ball price"          → reward: +0.9 (valid setup)
    Step 2: "bat = x + 1"                 → reward: +0.9 (correct)
    Step 3: "x + x + 1 = 1.10"           → reward: +0.9 (correct)
    Step 4: "x = 0.10"  ← ERROR          → reward: -0.8 (penalized)
    Step 5: "x = 0.05"  (corrected)      → reward: +1.0

  Result: model learns to CHECK its own steps.
  This is what makes o1/o3 and DeepSeek-R1 qualitatively different.
    """)

    note("The 'thinking tokens' in o1 are not shown to the user but are "
         "optimized by PRM during RL training. System 2 is literally baked in.")


def run():
    header("COGNITIVE SCIENCE — System 1/2 & Prompting as Programming")
    demo_system1_vs_system2()
    demo_few_shot()
    demo_cot_builder()
    demo_process_reward()


if __name__ == "__main__":
    run()