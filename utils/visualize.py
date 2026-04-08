# utils/visualize.py
# Shared helpers for printing and plotting across all modules.

def header(title: str):
    width = 60
    print("\n" + "═" * width)
    print(f"  {title}")
    print("═" * width)

def section(title: str):
    print(f"\n── {title} {'─' * (50 - len(title))}")

def result(label: str, value):
    if isinstance(value, float):
        print(f"  {label:<35} {value:.6f}")
    else:
        print(f"  {label:<35} {value}")

def note(text: str):
    print(f"\n  💡 {text}")

def warn(text: str):
    print(f"\n  ⚠️  {text}")

def separator():
    print("\n" + "─" * 60)