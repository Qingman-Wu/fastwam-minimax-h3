"""Strictly audit every H3 VAE cache reference in the training dataset."""

from __future__ import annotations

import json
import os
import uuid
from collections import Counter
from pathlib import Path

import hydra
import torch.distributed as dist
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from fastwam.datasets.h3_vae_cache import (
    H3_VAE_CACHE_KEYS,
    H3_VAE_CACHE_MANIFEST,
    h3_vae_cache_path,
    load_h3_vae_cache_manifest,
)
from fastwam.utils.config_resolvers import register_default_resolvers


register_default_resolvers()


def _distributed_context() -> tuple[int, int]:
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group("gloo")
    return rank, world_size


def _gather(value, world_size: int):
    if world_size == 1:
        return [value]
    values = [None] * world_size
    dist.all_gather_object(values, value)
    return values


@hydra.main(config_path="../configs", config_name="train", version_base="1.3")
def main(cfg: DictConfig) -> None:
    rank, world_size = _distributed_context()
    audit_cfg = cfg.get("vae_cache_audit", {})
    dataset_config = OmegaConf.to_container(cfg.data.train, resolve=True)
    if not isinstance(dataset_config, dict):
        raise ValueError("data.train must resolve to a dataset config")
    cache_value = audit_cfg.get("cache_dir") or dataset_config.get(
        "h3_vae_cache_dir"
    )
    if cache_value is None:
        raise ValueError(
            "Set +vae_cache_audit.cache_dir=... or "
            "+data.train.h3_vae_cache_dir=..."
        )
    cache_dir = Path(str(cache_value)).expanduser()
    manifest = load_h3_vae_cache_manifest(cache_dir)
    output_path = Path(
        str(
            audit_cfg.get(
                "output_path",
                "artifacts/h3_vae_cache_full_audit.json",
            )
        )
    )
    expected_sample_count = int(
        audit_cfg.get("expected_sample_count", 277713)
    )
    max_recorded_errors = int(audit_cfg.get("max_recorded_errors", 20))
    max_samples_value = audit_cfg.get("max_samples")
    max_samples = (
        None if max_samples_value is None else int(max_samples_value)
    )
    allow_partial = bool(audit_cfg.get("allow_partial", False))
    if allow_partial and max_samples is None:
        raise ValueError("Partial VAE audit requires vae_cache_audit.max_samples")

    dataset_config["h3_condition_cache_dir"] = None
    dataset_config["text_embedding_cache_dir"] = None
    dataset_config["h3_vae_cache_dir"] = str(cache_dir)
    dataset = instantiate(dataset_config)
    strict_getter = getattr(dataset, "get_strict", None)
    if not callable(strict_getter):
        raise TypeError("VAE cache audit requires dataset.get_strict(index)")
    dataset_length = len(dataset)
    audit_length = (
        dataset_length
        if max_samples is None
        else min(dataset_length, max_samples)
    )
    local_errors = []
    local_referenced_files: set[str] = set()
    local_latent_t_histogram = Counter()
    local_audited = 0
    local_missing_files: set[str] = set()
    for sample_index in range(rank, audit_length, world_size):
        try:
            sample = strict_getter(sample_index)
            missing_keys = [
                key for key in H3_VAE_CACHE_KEYS if key not in sample
            ]
            if missing_keys:
                raise KeyError(
                    f"Sample is missing VAE cache keys: {missing_keys}"
                )
            path = h3_vae_cache_path(cache_dir, sample["video"])
            local_referenced_files.add(path.name)
            local_latent_t_histogram[
                int(sample["video_posterior_mean"].shape[1])
            ] += 1
            local_audited += 1
        except FileNotFoundError as error:
            missing_path = getattr(error, "filename", None)
            if missing_path:
                local_missing_files.add(Path(missing_path).name)
            if len(local_errors) < max_recorded_errors:
                local_errors.append(
                    {
                        "sample_index": sample_index,
                        "type": type(error).__name__,
                        "message": str(error),
                        "missing_path": missing_path,
                    }
                )
        except Exception as error:
            if len(local_errors) < max_recorded_errors:
                local_errors.append(
                    {
                        "sample_index": sample_index,
                        "type": type(error).__name__,
                        "message": str(error),
                    }
                )

    errors = [
        error
        for rank_errors in _gather(local_errors, world_size)
        for error in rank_errors
    ]
    referenced_files: set[str] = set()
    for rank_files in _gather(local_referenced_files, world_size):
        referenced_files.update(rank_files)
    missing_files: set[str] = set()
    for rank_files in _gather(local_missing_files, world_size):
        missing_files.update(rank_files)
    audited_sample_count = sum(_gather(local_audited, world_size))
    latent_t_histogram = Counter()
    for rank_histogram in _gather(
        dict(local_latent_t_histogram), world_size
    ):
        latent_t_histogram.update(rank_histogram)

    if rank == 0:
        cache_files = {
            path.name for path in cache_dir.glob("*.h3-vae-v1.pt")
        }
        manifest_files = {H3_VAE_CACHE_MANIFEST}
        foreign_files = sorted(
            path.name
            for path in cache_dir.iterdir()
            if path.is_file()
            and path.name not in cache_files
            and path.name not in manifest_files
            and not path.name.startswith(".")
        )
        unreferenced_files = sorted(cache_files - referenced_files)
        missing_files.update(referenced_files - cache_files)
        complete_reference_audit = (
            max_samples is None
            and dataset_length == expected_sample_count
            and audited_sample_count == expected_sample_count
        )
        passed = (
            not errors
            and not missing_files
            and not unreferenced_files
            and not foreign_files
            and complete_reference_audit
        )
        report = {
            "schema_version": 1,
            "passed": passed,
            "cache_dir": str(cache_dir),
            "manifest": manifest,
            "strict_getter_used": True,
            "dataset_length": dataset_length,
            "expected_sample_count": expected_sample_count,
            "audited_sample_count": audited_sample_count,
            "cache_file_count": len(cache_files),
            "referenced_file_count": len(referenced_files),
            "latent_t_histogram": {
                str(key): latent_t_histogram[key]
                for key in sorted(latent_t_histogram)
            },
            "complete_reference_audit": complete_reference_audit,
            "missing_referenced_files": sorted(missing_files),
            "unreferenced_cache_files": unreferenced_files,
            "foreign_files": foreign_files,
            "errors": errors,
        }
        output_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = output_path.with_name(
            f".{output_path.name}.tmp.{uuid.uuid4().hex}"
        )
        temporary.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n"
        )
        os.replace(temporary, output_path)
        print(
            "H3_VAE_CACHE_AUDIT "
            f"passed={passed} samples={audited_sample_count} "
            f"files={len(cache_files)} references={len(referenced_files)} "
            f"errors={len(errors)} missing={len(missing_files)} "
            f"unreferenced={len(unreferenced_files)}"
        )
        if not passed and not allow_partial:
            raise SystemExit(1)
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
