"""Verify live Qwen, schema-3, live Refiner, and schema-5 on real samples."""

from __future__ import annotations

from pathlib import Path

import hydra
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from PIL import Image

from fastwam.datasets.h3_condition_cache import (
    _load_cache_manifest,
    h3_condition_cache_path,
    load_h3_condition_cache_file,
)
from fastwam.models.minimax_h3.text_encoder import MiniMaxH3TextConditioner
from fastwam.models.minimax_h3.video_dit import load_h3_condition_refiner
from fastwam.utils.config_resolvers import register_default_resolvers


register_default_resolvers()


def _to_pil(first_frame: torch.Tensor) -> Image.Image:
    pixels = (
        ((first_frame.detach().float().cpu().clamp(-1, 1) + 1.0) * 127.5)
        .round()
        .clamp(0, 255)
        .to(torch.uint8)
        .permute(1, 2, 0)
        .numpy()
    )
    return Image.fromarray(pixels)


def _representative_indices(length: int, count: int) -> list[int]:
    if length <= 0:
        raise ValueError("Dataset must not be empty")
    if count <= 0:
        raise ValueError("parity_samples must be positive")
    count = min(length, count)
    if count == 1:
        return [0]
    return [
        round(index * (length - 1) / (count - 1))
        for index in range(count)
    ]


@hydra.main(config_path="../configs", config_name="train", version_base="1.3")
@torch.no_grad()
def main(cfg: DictConfig) -> None:
    source_dir = Path(str(cfg.source_qwen_cache_dir))
    refined_dir = Path(str(cfg.post_refiner_cache_dir))
    source_manifest = _load_cache_manifest(source_dir)
    refined_manifest = _load_cache_manifest(refined_dir)
    dataset_config = OmegaConf.to_container(cfg.data.train, resolve=True)
    if not isinstance(dataset_config, dict):
        raise ValueError("data.train must resolve to a dataset config")
    dataset_config["h3_condition_cache_dir"] = None
    dataset_config["text_embedding_cache_dir"] = None
    dataset_config["h3_vae_cache_dir"] = None
    dataset = instantiate(dataset_config)
    strict_getter = getattr(dataset, "get_strict", None)
    if not callable(strict_getter):
        raise TypeError("Live Qwen parity requires dataset.get_strict(index)")

    model_path = Path(str(cfg.model.model_path))
    device = torch.device(str(cfg.get("parity_device", "cuda:0")))
    conditioner = MiniMaxH3TextConditioner.from_pretrained(
        model_path,
        device=device,
        dtype=torch.bfloat16,
    )
    refiner = load_h3_condition_refiner(
        model_path / "transformer",
        device=device,
        dtype=torch.bfloat16,
    )
    sample_count = int(cfg.get("parity_samples", 16))
    anchors = _representative_indices(len(dataset), sample_count)
    max_probe = int(cfg.get("parity_max_probe", 100))
    row_counts = []
    source_keys = set()
    resolved_indices = []
    for anchor in anchors:
        selected = None
        for offset in range(max_probe + 1):
            sample_index = min(anchor + offset, len(dataset) - 1)
            sample = strict_getter(sample_index)
            first_frame = sample["video"][:, 0]
            instruction = str(sample["prompt"])
            source_path = h3_condition_cache_path(
                source_dir, first_frame, instruction
            )
            refined_path = h3_condition_cache_path(
                refined_dir, first_frame, instruction
            )
            source_key = source_path.name.split(".", 1)[0]
            if (
                source_path.is_file()
                and refined_path.is_file()
                and source_key not in source_keys
            ):
                selected = (
                    sample_index,
                    first_frame,
                    instruction,
                    source_path,
                    refined_path,
                    source_key,
                )
                break
        if selected is None:
            raise FileNotFoundError(
                f"No complete schema-3/schema-5 pair within {max_probe} "
                f"samples of representative anchor {anchor}"
            )
        (
            sample_index,
            first_frame,
            instruction,
            source_path,
            refined_path,
            source_key,
        ) = selected
        source_keys.add(source_key)
        resolved_indices.append(sample_index)
        cached_qwen = load_h3_condition_cache_file(
            source_path, manifest=source_manifest
        )
        live = conditioner.encode(
            [_to_pil(first_frame)],
            [instruction],
        )
        live_rows = live.embeddings
        live_tags = live.token_tags
        cached_rows = cached_qwen["prompt_embeds"].to(device)
        cached_tags = cached_qwen["prompt_token_tags"].to(device)
        torch.testing.assert_close(
            live_rows, cached_rows, atol=0.0, rtol=0.0
        )
        torch.testing.assert_close(
            live_tags, cached_tags, atol=0, rtol=0
        )

        cu_seqlens = torch.tensor(
            [0, live_rows.shape[0]],
            device=device,
            dtype=torch.int32,
        )
        refined_live = refiner(live_rows, cu_seqlens)
        refined_cached = refiner(cached_rows, cu_seqlens)
        torch.testing.assert_close(
            refined_live, refined_cached, atol=0.0, rtol=0.0
        )
        cached_refined = load_h3_condition_cache_file(
            refined_path, manifest=refined_manifest
        )
        torch.testing.assert_close(
            refined_live.cpu(),
            cached_refined["prompt_embeds"],
            atol=0.0,
            rtol=0.0,
        )
        torch.testing.assert_close(
            live_tags.cpu(),
            cached_refined["prompt_token_tags"],
            atol=0,
            rtol=0,
        )
        row_counts.append(int(live_rows.shape[0]))
        print(
            "live_qwen_three_way_sample=PASS "
            f"index={sample_index} rows={live_rows.shape[0]} "
            f"source_key={source_key}",
            flush=True,
        )
    print(
        "live_qwen_three_way_parity=PASS "
        f"samples={len(resolved_indices)} min_rows={min(row_counts)} "
        f"max_rows={max(row_counts)} "
        f"unique_row_counts={len(set(row_counts))} "
        f"indices={resolved_indices}",
        flush=True,
    )


if __name__ == "__main__":
    main()
