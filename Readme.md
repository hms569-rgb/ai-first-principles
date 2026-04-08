# 🧠 AI First Principles — Personal Reference Project

A living sandbox covering the math, CS theory, and systems thinking behind modern AI.
Open it whenever you're discussing AI — run any module to see concepts in action.

---

## ⚡ Setup (do this once)

```bash
# 1. Clone / open this folder in VS Code

# 2. Create a virtual environment
python -m venv venv

# 3. Activate it
# macOS / Linux:
source venv/bin/activate
# Windows:
venv\Scripts\activate

# 4. Install dependencies
pip install -r requirements.txt
```

---

## 🚀 How to Run

### Run everything (full demo)
```bash
python main.py
```

### Run a specific topic
```bash
python main.py --topic linalg        # Linear algebra & eigenvalues
python main.py --topic backprop      # Manual backpropagation
python main.py --topic info          # Entropy & KL-Divergence
python main.py --topic optimizers    # SGD vs Adam vs Lion
python main.py --topic scaling       # Chinchilla scaling laws
python main.py --topic attention     # Attention complexity
python main.py --topic feedback      # Bias feedback loop
python main.py --topic cot           # Chain-of-Thought prompting
python main.py --topic metrics       # Metric misalignment
```

### Run a file directly
```bash
python foundations/linear_algebra.py
python foundations/backprop.py
python cs/optimizers.py
# etc.
```

---

## 📁 Project Structure

```
ai-first-principles/
│
├── foundations/
│   ├── linear_algebra.py       # Tensors, eigenvalues, PCA, spectral norm
│   ├── backprop.py             # Chain rule from scratch, vanishing gradients
│   └── information_theory.py  # Entropy, KL-divergence, cross-entropy
│
├── cs/
│   ├── optimizers.py           # SGD, Momentum, Adam, Lion — side by side
│   ├── scaling_laws.py         # Chinchilla calculator, FLOPs estimator
│   └── attention_complexity.py # O(n²) cost, FlashAttention intuition
│
├── systems/
│   ├── feedback_loop.py        # Recommendation bias spiral simulator
│   ├── cot_prompting.py        # System 1 vs 2, CoT prompt builder
│   └── metric_alignment.py    # Engagement vs satisfaction divergence
│
├── utils/
│   └── visualize.py            # Shared print/plot helpers
│
├── main.py                     # Entry point — run any/all modules
├── requirements.txt
└── README.md
```

---

## 💡 Tips

- Every file is **self-contained** — tweak numbers at the top and re-run
- Look for `# TWEAK:` comments — those are the interesting knobs
- Files print explanations alongside results so you understand *why*