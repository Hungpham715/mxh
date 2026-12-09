"""CLI entry point: python -m src.evaluation.compute_precision."""
import sys

from src.evaluation.compute_precision.entry import main

if __name__ == "__main__":
    sys.exit(main())
