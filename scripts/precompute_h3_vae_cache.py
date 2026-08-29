"""Precompute deterministic keyframes and resampleable video VAE posteriors."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import pickle
from pathlib import Path

import hydra
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm

from fastwam.datasets.h3_vae_cache import (
    h3_vae_cache_path,
    initialize_h3_vae_cache,
    load_h3_vae_cache,
    save_h3_vae_cache,
)
from fastwam.models.minimax_h3.video_vae import MiniMaxH3VAEAdapter
from fastwam.utils.config_resolvers import register_default_resolvers
from fastwam.utils.logging_config import setup_logging


register_default_resolvers()


def _existing_cache_is_valid(
    cache_dir: str | Path,
    *,
    video: torch.Tensor,
    path: Path,
) -> bool:
    if not path.is_file():
        return False
    try:
        load_h3_vae_cache(cache_dir, video=video)
    except (
        EOFError,
        KeyError,
        OSError,
        pickle.UnpicklingError,
        RuntimeError,
        ValueError,
    ) as error:
        logging.getLogger(__name__).warning(
            "Regenerating invalid H3 VAE cache %s: %s",
            path,
            error,
        )
        return False
    return True


def _distributed_context() -> tuple[int, int, int]:
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        torch.cuda.set_device(local_rank)
    return rank, world_size, local_rank


def _strict_dataset_getter(dataset):
    getter = getattr(dataset, "get_strict", None)
    if not callable(getter):
        raise TypeError(
            "H3 VAE cache precomputation requires a callable "
            "`get_strict(index)` dataset API"
        )
    return getter


class _StrictVideoSubset(torch.utils.data.Dataset):
    """Map rank-local indices through the non-substituting dataset path."""

    def __init__(self, dataset, indices: list[int]) -> None:
        self.dataset = dataset
        self.indices = tuple(int(index) for index in indices)
        _strict_dataset_getter(dataset)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> torch.Tensor:
        sample = _strict_dataset_getter(self.dataset)(self.indices[index])
        return sample["video"]


def _build_strict_video_loader(
    dataset,
    indices: list[int],
    *,
    batch_size: int,
    num_workers: int,
) -> torch.utils.data.DataLoader:
    return torch.utils.data.DataLoader(
        _StrictVideoSubset(dataset, indices),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        multiprocessing_context="spawn" if num_workers > 0 else None,
    )


def _encode_and_save_clips(
    cache_dir: str | Path,
    *,
    vae: MiniMaxH3VAEAdapter,
    videos: list[torch.Tensor],
    device: torch.device,
) -> list[Path]:
    """Encode prefetched clips independently and save per-clip payloads."""

    if not videos:
        return []
    paths = []
    for video in videos:
        batched = video.unsqueeze(0).to(
            device=device, dtype=torch.float32, non_blocking=True
        )
        keyframe = vae.encode_keyframe_condition(
            batched[:, :, 0], seed=42
        )[0]
        mean, logvar = vae.encode_video_posterior(batched)
        paths.append(
            save_h3_vae_cache(
                cache_dir,
                video=video,
                clean_keyframe_latents=keyframe,
                video_posterior_mean=mean[0],
                video_posterior_logvar=logvar[0],
            )
        )
    return paths


def _fingerprint_directory(path: Path) -> str:
    files = sorted(
        item
        for item in path.rglob("*")
        if item.is_file()
        and (
            item.suffix in {".json", ".safetensors"}
            or item.name.endswith(".py")
        )
    )
    digest = hashlib.sha256()
    for item in files:
        digest.update(str(item.relative_to(path)).encode())
        digest.update(b"\0")
        with item.open("rb") as handle:
            for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
    return f"sha256:{digest.hexdigest()}"


@hydra.main(config_path="../configs", config_name="train", version_base="1.3")
def main(cfg: DictConfig) -> None:
    setup_logging(log_level=logging.INFO)
    rank, world_size, local_rank = _distributed_context()
    dataset_config = OmegaConf.to_container(cfg.data.train, resolve=True)
    if not isinstance(dataset_config, dict):
        raise ValueError("data.train must resolve to a dataset config")
    cache_dir = cfg.get("vae_cache_dir") or dataset_config.get("h3_vae_cache_dir")
    if cache_dir is None:
        raise ValueError(
            "Set +vae_cache_dir=... or data.train.h3_vae_cache_dir"
        )
    processor_config = {
        key: value
        for key, value in dataset_config.items()
        if key
        not in {
            "h3_condition_cache_dir",
            "h3_vae_cache_dir",
            "text_embedding_cache_dir",
        }
    }
    processor_signature = "sha256:" + hashlib.sha256(
        json.dumps(
            processor_config, sort_keys=True, separators=(",", ":"), default=str
        ).encode()
    ).hexdigest()
    dataset_config["h3_condition_cache_dir"] = None
    dataset_config["text_embedding_cache_dir"] = None
    dataset_config["h3_vae_cache_dir"] = None
    dataset = instantiate(dataset_config)
    _strict_dataset_getter(dataset)

    component_dir = Path(str(cfg.model.model_path)) / "video_vae"
    fingerprint = _fingerprint_directory(component_dir)
    overwrite = bool(cfg.get("overwrite", False))
    initialize_h3_vae_cache(
        cache_dir,
        vae_fingerprint=fingerprint,
        processor_signature=processor_signature,
        overwrite=overwrite,
    )
    if not torch.cuda.is_available():
        raise RuntimeError("H3 VAE cache precomputation requires CUDA")
    device = torch.device(f"cuda:{local_rank}")
    vae = MiniMaxH3VAEAdapter(
        component_dir, device=device, dtype=torch.float32
    )
    prefetch_batch_size = int(cfg.get("vae_cache_prefetch_batch_size", 1))
    if prefetch_batch_size < 1:
        raise ValueError("vae_cache_prefetch_batch_size must be positive")
    cache_num_workers = int(
        cfg.get("vae_cache_num_workers", cfg.get("num_workers", 0))
    )
    if cache_num_workers < 0:
        raise ValueError("vae_cache_num_workers must be non-negative")

    sample_count = len(dataset)
    max_samples = cfg.get("max_samples")
    if max_samples is not None:
        sample_count = min(sample_count, int(max_samples))
    indices = list(range(rank, sample_count, world_size))
    loader = _build_strict_video_loader(
        dataset,
        indices,
        batch_size=prefetch_batch_size,
        num_workers=cache_num_workers,
    )
    progress = tqdm(
        total=len(indices), disable=rank != 0, desc="H3 FP32 VAE cache"
    )
    written = 0
    skipped = 0
    pending_videos: list[torch.Tensor] = []

    def flush_pending() -> None:
        nonlocal written
        if not pending_videos:
            return
        batch_size = len(pending_videos)
        _encode_and_save_clips(
            cache_dir,
            vae=vae,
            videos=pending_videos,
            device=device,
        )
        pending_videos.clear()
        written += batch_size
        progress.update(batch_size)
        if rank == 0:
            progress.set_postfix(written=written, skipped=skipped)

    for video_batch in loader:
        for video in video_batch.unbind(dim=0):
            path = h3_vae_cache_path(cache_dir, video)
            if not overwrite and _existing_cache_is_valid(
                cache_dir, video=video, path=path
            ):
                skipped += 1
                progress.update()
                continue
            pending_videos.append(video)
            if len(pending_videos) == prefetch_batch_size:
                flush_pending()
    flush_pending()
    progress.close()
    if rank == 0:
        logging.getLogger(__name__).info(
            "H3 VAE cache complete: written=%d skipped=%d directory=%s",
            written,
            skipped,
            cache_dir,
        )


if __name__ == "__main__":
    main()
