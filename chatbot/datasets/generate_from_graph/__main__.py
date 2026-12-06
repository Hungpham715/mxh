"""Command-line entry point for graph dataset generation."""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from datasets.generate_from_graph.generator import generate
from datasets.io import write_models


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", choices=["fake", "neo4j"], default="fake")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument(
        "--per-action",
        type=int,
        default=0,
        help="entities to sample per template (0 = canonical templates only)",
    )
    parser.add_argument(
        "--snapshot-version",
        help="immutable graph snapshot identifier (for example processed manifest sha256)",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cases = asyncio.run(
        generate(
            args.provider,
            args.seed,
            args.limit,
            args.execute,
            args.per_action,
            args.snapshot_version,
        )
    )
    count = write_models(args.out, cases)
    print(f"wrote {count} candidate cases to {args.out} (not gold; human review required)")


if __name__ == "__main__":
    main()
