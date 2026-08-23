"""Verify representative schema-5 payloads against schema-3 Qwen + Refiner."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from fastwam.datasets.h3_condition_cache import (
    H3_REFINED_CACHE_SUFFIX,
    _load_cache_manifest,
    h3_condition_tensor_digest,
    h3_refined_cache_key,
    load_h3_condition_cache_file,
)
from fastwam.models.minimax_h3.video_dit import load_h3_condition_refiner


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--refined-dir", type=Path, required=True)
    parser.add_argument("--transformer-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-samples", type=int, default=16)
    return parser.parse_args()


def _quantile_sample(items: list, count: int) -> list:
    if count <= 0:
        raise ValueError("--num-samples must be positive")
    if count >= len(items):
        return items
    if count == 1:
        return [items[0]]
    return [
        items[round(index * (len(items) - 1) / (count - 1))]
        for index in range(count)
    ]


@torch.no_grad()
def main() -> None:
    args = parse_args()
    source_manifest = _load_cache_manifest(args.source_dir)
    refined_manifest = _load_cache_manifest(args.refined_dir)
    source_paths = sorted(
        args.source_dir.glob("*.h3-qwen-prenorm-layer50-v3.pt")
    )
    if not source_paths:
        raise FileNotFoundError(f"No schema-3 payloads in {args.source_dir}")
    candidate_count = min(len(source_paths), max(args.num_samples * 8, 64))
    size_ordered = sorted(source_paths, key=lambda path: (path.stat().st_size, path.name))
    candidate_paths = _quantile_sample(size_ordered, candidate_count)
    candidates = [
        (
            path,
            load_h3_condition_cache_file(path, manifest=source_manifest),
        )
        for path in candidate_paths
    ]
    candidates.sort(
        key=lambda item: (item[1]["prompt_embeds"].shape[0], item[0].name)
    )
    selected = _quantile_sample(candidates, min(args.num_samples, len(candidates)))
    device = torch.device(args.device)
    refiner = load_h3_condition_refiner(
        args.transformer_dir, device=device, dtype=torch.bfloat16
    )
    lengths = [int(source["prompt_embeds"].shape[0]) for _, source in selected]
    offsets = [0]
    for length in lengths:
        offsets.append(offsets[-1] + length)
    packed = torch.cat(
        [source["prompt_embeds"] for _, source in selected]
    ).to(device)
    expected_packed = refiner(
        packed,
        torch.tensor(offsets, device=device, dtype=torch.int32),
    ).to(torch.bfloat16).cpu()
    for index, (source_path, source) in enumerate(selected):
        source_key = source_path.name.split(".", 1)[0]
        refined_key = h3_refined_cache_key(source_key, refined_manifest)
        refined_path = (
            args.refined_dir / f"{refined_key}{H3_REFINED_CACHE_SUFFIX}"
        )
        refined = load_h3_condition_cache_file(
            refined_path, manifest=refined_manifest
        )
        payload = torch.load(
            refined_path, map_location="cpu", weights_only=True
        )
        source_digest = h3_condition_tensor_digest(
            source["prompt_embeds"], source["prompt_token_tags"]
        )
        if payload["source_tensor_sha256"] != source_digest:
            raise ValueError(
                f"Schema-5 source tensor digest mismatch in {refined_path}"
            )
        expected = expected_packed[offsets[index] : offsets[index + 1]]
        torch.testing.assert_close(
            refined["prompt_embeds"], expected, atol=0.0, rtol=0.0
        )
        torch.testing.assert_close(
            refined["prompt_token_tags"],
            source["prompt_token_tags"],
            atol=0,
            rtol=0,
        )
    print(
        "schema5_direct_qwen_refiner_parity=PASS "
        f"samples={len(selected)} min_rows={min(lengths)} "
        f"max_rows={max(lengths)} unique_row_counts={len(set(lengths))}"
    )


if __name__ == "__main__":
    main()
