"""Verify every locally loaded H3 tensor against checkpoint shard contents."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

from fastwam.models.minimax_h3.video_dit import load_h3_video_backbone


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--transformer-dir",
        type=Path,
        default=Path("/root/wuqingman/models/MiniMax-H3/FL2VA/transformer"),
    )
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def _update_digest(
    digest: Any,
    name: str,
    tensor: torch.Tensor,
) -> None:
    value = tensor.detach().cpu().contiguous()
    digest.update(name.encode("utf-8"))
    digest.update(b"\0")
    digest.update(str(value.dtype).encode("ascii"))
    digest.update(b"\0")
    digest.update(str(tuple(value.shape)).encode("ascii"))
    digest.update(b"\0")
    digest.update(memoryview(value.view(torch.uint8).numpy()))
    digest.update(b"\0")


@torch.no_grad()
def main() -> None:
    args = parse_args()
    index_path = args.transformer_dir / "model.safetensors.index.json"
    weight_map = json.loads(index_path.read_text())["weight_map"]
    model = load_h3_video_backbone(
        args.transformer_dir,
        device=args.device,
        dtype=torch.bfloat16,
    )
    loaded_state = model.state_dict()
    target_keys = set(loaded_state)
    missing_from_index = target_keys - set(weight_map)
    if missing_from_index:
        raise KeyError(
            f"Checkpoint index is missing local target keys: "
            f"{sorted(missing_from_index)[:10]}"
        )
    jobs: dict[str, list[str]] = defaultdict(list)
    for key in sorted(target_keys):
        jobs[weight_map[key]].append(key)
    source_digest = hashlib.sha256()
    loaded_digest = hashlib.sha256()
    tensor_count = 0
    element_count = 0
    for shard_name in sorted(jobs):
        with safe_open(
            args.transformer_dir / shard_name,
            framework="pt",
            device="cpu",
        ) as handle:
            shard_keys = set(handle.keys())
            for key in jobs[shard_name]:
                if key not in shard_keys:
                    raise KeyError(
                        f"Index maps {key!r} to {shard_name}, but shard lacks it"
                    )
                source = handle.get_tensor(key)
                loaded = loaded_state[key].detach().cpu()
                if source.shape != loaded.shape or source.dtype != loaded.dtype:
                    raise ValueError(
                        f"Loader shape/dtype mismatch for {key}: "
                        f"checkpoint={source.shape}/{source.dtype}, "
                        f"loaded={loaded.shape}/{loaded.dtype}"
                    )
                if not torch.equal(source, loaded):
                    max_abs = float(
                        (source.float() - loaded.float()).abs().max()
                    )
                    raise ValueError(
                        f"Loader content mismatch for {key}: "
                        f"max_abs_diff={max_abs}"
                    )
                _update_digest(source_digest, key, source)
                _update_digest(loaded_digest, key, loaded)
                tensor_count += 1
                element_count += source.numel()
    source_sha256 = source_digest.hexdigest()
    loaded_sha256 = loaded_digest.hexdigest()
    if source_sha256 != loaded_sha256:
        raise ValueError("Aggregate checkpoint/loader digest mismatch")
    print(
        "h3_checkpoint_loader_integrity=PASS "
        f"tensors={tensor_count} elements={element_count} "
        f"sha256={source_sha256}"
    )


if __name__ == "__main__":
    main()
