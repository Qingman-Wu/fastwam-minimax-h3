"""Reject unsafe manifest-only upgrades of legacy post-Refiner caches."""

from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raise RuntimeError(
        "Manifest-only post-Refiner cache upgrades are forbidden. "
        "Schema-4 payloads lack implementation and cache-key provenance. "
        "Run convert_h3_post_refiner_cache.py with the preserved schema-3 "
        f"source {args.source_dir}, a new empty schema-5 output directory "
        f"(not {args.output_dir}), and model {args.model_dir}."
    )


if __name__ == "__main__":
    main()
