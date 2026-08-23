"""Convert schema-3 Qwen rows into frozen H3 post-Refiner conditions."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist

from fastwam.datasets.h3_condition_cache import (
    H3_REFINED_CACHE_SCHEMA_VERSION,
    H3_REFINED_CACHE_SUFFIX,
    _load_cache_manifest,
    build_h3_refined_cache_manifest,
    h3_condition_tensor_digest,
    h3_refined_cache_key,
    initialize_h3_refined_condition_cache,
    load_h3_condition_cache_file,
    save_h3_refined_condition_cache_file,
)
from fastwam.models.minimax_h3.text_encoder import h3_qwen_artifact_fingerprints
from fastwam.models.minimax_h3.video_dit import load_h3_condition_refiner


SCHEMA_VERSION = H3_REFINED_CACHE_SCHEMA_VERSION
OUTPUT_SUFFIX = H3_REFINED_CACHE_SUFFIX


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return f"sha256:{digest.hexdigest()}"


def _refiner_artifact_paths(transformer_dir: Path) -> tuple[Path, ...]:
    index_path = transformer_dir / "model.safetensors.index.json"
    config_path = transformer_dir / "config.json"
    index = json.loads(index_path.read_text())["weight_map"]
    prefixes = ("condition_proj.", "token_refiner.")
    shard_names = sorted(
        {shard for key, shard in index.items() if key.startswith(prefixes)}
    )
    return (config_path, index_path, *(transformer_dir / name for name in shard_names))


def _artifact_stat_signature(paths: tuple[Path, ...]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        stat = path.stat()
        digest.update(f"{path.name}\0{stat.st_size}\0{stat.st_mtime_ns}\0".encode())
    return f"sha256:{digest.hexdigest()}"


def _refiner_fingerprint(transformer_dir: Path) -> str:
    paths = _refiner_artifact_paths(transformer_dir)
    digest = hashlib.sha256()
    for path in paths[:2]:
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    for path in paths[2:]:
        digest.update(path.name.encode())
        digest.update(_sha256_file(path).encode())
    return f"sha256:{digest.hexdigest()}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--transformer-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-files", type=int)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


@torch.no_grad()
def main() -> None:
    args = parse_args()
    source_manifest_path = args.source_dir / "h3-qwen-cache-manifest.json"
    source_manifest = _load_cache_manifest(args.source_dir)
    if source_manifest.get("schema_version") != 3:
        raise ValueError("Post-Refiner conversion requires a schema-3 source cache")
    source_files = sorted(
        args.source_dir.glob("*.h3-qwen-prenorm-layer50-v3.pt")
    )
    if args.max_files is not None:
        source_files = source_files[: args.max_files]
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    if world_size <= 0 or not 0 <= rank < world_size:
        raise ValueError(f"Invalid rank/world_size: {rank}/{world_size}")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")
    if world_size > 1 and not dist.is_initialized():
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", init_method="env://")
    source_files = source_files[rank::world_size]
    if not source_files:
        raise FileNotFoundError(
            f"No schema-3 cache files assigned to rank {rank} in {args.source_dir}"
        )

    refiner_paths = _refiner_artifact_paths(args.transformer_dir)
    if rank == 0:
        refiner_fingerprint = _refiner_fingerprint(args.transformer_dir)
        qwen_fingerprints = h3_qwen_artifact_fingerprints(
            args.transformer_dir.parent, include_weight_shards=True
        )
        qwen_weight_shards_fingerprint = qwen_fingerprints[
            "qwen_weight_shards_fingerprint"
        ]
        qwen_weight_shards_stat_signature = qwen_fingerprints[
            "qwen_weight_shards_stat_signature"
        ]
        manifest = build_h3_refined_cache_manifest(
            source_manifest=source_manifest,
            source_manifest_sha256=_sha256_file(source_manifest_path),
            refiner_fingerprint=refiner_fingerprint,
            refiner_artifact_stat_signature=_artifact_stat_signature(
                refiner_paths
            ),
            qwen_weight_shards_fingerprint=qwen_weight_shards_fingerprint,
            qwen_weight_shards_stat_signature=(
                qwen_weight_shards_stat_signature
            ),
        )
        initialize_h3_refined_condition_cache(args.output_dir, manifest)
    if dist.is_initialized():
        dist.barrier()
    manifest = _load_cache_manifest(args.output_dir)

    refiner = load_h3_condition_refiner(
        args.transformer_dir,
        device=(
            f"cuda:{local_rank}"
            if args.device.startswith("cuda") and world_size > 1
            else args.device
        ),
        dtype=torch.bfloat16,
    )
    device = next(refiner.parameters()).device
    written = 0
    skipped = 0
    for start in range(0, len(source_files), args.batch_size):
        pending = []
        for source_path in source_files[start : start + args.batch_size]:
            source_cache_key = source_path.name.split(".", 1)[0]
            cache_key = h3_refined_cache_key(source_cache_key, manifest)
            output_path = args.output_dir / f"{cache_key}{OUTPUT_SUFFIX}"
            source = load_h3_condition_cache_file(
                source_path, manifest=source_manifest
            )
            embeddings = source["prompt_embeds"]
            tags = source["prompt_token_tags"]
            source_tensor_sha256 = h3_condition_tensor_digest(
                embeddings, tags
            )
            if output_path.exists() and not args.overwrite:
                try:
                    load_h3_condition_cache_file(
                        output_path, manifest=manifest
                    )
                    output_payload = torch.load(
                        output_path,
                        map_location="cpu",
                        weights_only=True,
                    )
                    if (
                        output_payload.get("source_tensor_sha256")
                        != source_tensor_sha256
                    ):
                        raise ValueError(
                            "cached target source digest does not match "
                            "the current schema-3 source tensor"
                        )
                except (KeyError, RuntimeError, ValueError) as error:
                    print(
                        f"rank={rank} regenerating invalid cache "
                        f"path={output_path} error={error}",
                        flush=True,
                    )
                else:
                    skipped += 1
                    continue
            pending.append(
                (
                    source_path,
                    source_cache_key,
                    output_path,
                    embeddings,
                    tags,
                    source_tensor_sha256,
                )
            )
        if not pending:
            continue
        lengths = [item[3].shape[0] for item in pending]
        offsets = [0]
        for length in lengths:
            offsets.append(offsets[-1] + int(length))
        packed = torch.cat([item[3] for item in pending]).to(device)
        cu = torch.tensor(offsets, device=device, dtype=torch.int32)
        refined_packed = refiner(packed, cu).to(torch.bfloat16).cpu()
        for item_index, item in enumerate(pending):
            (
                source_path,
                source_cache_key,
                output_path,
                _,
                tags,
                source_tensor_sha256,
            ) = item
            # A contiguous slice can still share the full packed batch storage.
            # Clone so torch.save writes only this sample, not the ~128x batch.
            refined = refined_packed[
                offsets[item_index] : offsets[item_index + 1]
            ].clone()
            save_h3_refined_condition_cache_file(
                output_path,
                manifest=manifest,
                source_cache_key=source_cache_key,
                source_mode="schema3-reuse",
                source_filename=source_path.name,
                source_tensor_sha256=source_tensor_sha256,
                embeddings=refined,
                token_tags=tags,
            )
            written += 1
        if written and written % max(args.batch_size * 20, 100) == 0:
            print(
                f"rank={rank} progress written={written} skipped={skipped} "
                f"assigned={len(source_files)}",
                flush=True,
            )
    print(
        f"POST_REFINER_CACHE_COMPLETE rank={rank} written={written} "
        f"skipped={skipped} assigned={len(source_files)} output={args.output_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
