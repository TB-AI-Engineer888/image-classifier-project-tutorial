"""Train the dog and cat classifier and print test accuracy."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from classifier import run_training


def main() -> None:
    result = run_training()
    print(f"test loss: {result['loss']:.4f}")
    print(f"test accuracy: {result['accuracy']:.4f}")
    print(f"class indices: {result['class_indices']}")


if __name__ == "__main__":
    main()
