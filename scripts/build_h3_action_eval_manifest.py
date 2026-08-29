"""Build deterministic smoke or formal H3 action-evaluation manifests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import hydra
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm

from fastwam.datasets.h3_condition_cache import (
    H3_REFINED_CACHE_SCHEMA_VERSION,
    H3_REFINED_CACHE_SUFFIX,
    _load_cache_manifest,
    h3_condition_cache_path,
)
from fastwam.evaluation.h3_action_prediction import (
    MANIFEST_SCHEMA_VERSION,
    SELECTION_PROTOCOL,
    build_dataset_identity,
    locate_dataset_index,
    sample_has_padding,
    sample_data_fingerprint,
    select_formal_samples,
    sha256_file,
    suite_name_from_dataset_dir,
    validate_formal_manifest_layout,
    write_sample_manifest,
)
from fastwam.utils.config_resolvers import register_default_resolvers
from fastwam.utils.logging_config import setup_logging


register_default_resolvers()


def _cache_identity_for_sample(
    cache_dir: Path,
    sample: dict[str, Any],
) -> tuple[str, str]:
    path = h3_condition_cache_path(
        cache_dir,
        sample["video"][:, 0],
        str(sample["prompt"]),
    )
    if not path.is_file():
        error = FileNotFoundError(f"missing schema-5 condition cache: {path}")
        error.filename = str(path)
        raise error
    cache_key = path.name.removesuffix(H3_REFINED_CACHE_SUFFIX)
    if len(cache_key) != 64:
        raise ValueError(f"invalid schema-5 cache filename: {path.name}")
    return cache_key, sha256_file(path)


@hydra.main(config_path="../configs", config_name="train", version_base="1.3")
def main(cfg: DictConfig) -> None:
    setup_logging()
    builder_cfg = cfg.get("action_eval_manifest", {})
    mode = str(builder_cfg.get("mode", "smoke"))
    if mode not in {"smoke", "formal"}:
        raise ValueError("action_eval_manifest.mode must be smoke or formal")
    output_path = Path(
        str(builder_cfg.get("output_path", "artifacts/h3_action_eval_manifest.json"))
    ).expanduser()
    stats_value = cfg.data.train.get("pretrained_norm_stats")
    cache_value = cfg.data.train.get("h3_condition_cache_dir")
    if stats_value in (None, "") or cache_value in (None, ""):
        raise ValueError(
            "manifest generation requires data.train.pretrained_norm_stats and "
            "data.train.h3_condition_cache_dir"
        )
    stats_path = Path(str(stats_value)).expanduser().resolve()
    cache_dir = Path(str(cache_value)).expanduser().resolve()
    if not stats_path.is_file():
        raise FileNotFoundError(f"dataset stats not found: {stats_path}")
    condition_manifest = _load_cache_manifest(cache_dir)
    if condition_manifest.get("schema_version") != H3_REFINED_CACHE_SCHEMA_VERSION:
        raise ValueError("action evaluation requires a schema-5 condition cache")

    dataset_config = OmegaConf.to_container(cfg.data.train, resolve=True)
    if not isinstance(dataset_config, dict):
        raise ValueError("data.train must resolve to a dataset config")
    dataset_config["pretrained_norm_stats"] = str(stats_path)
    dataset_config["h3_vae_cache_dir"] = None
    dataset_config["skip_padding_as_possible"] = False
    dataset = instantiate(dataset_config)
    strict_getter = getattr(dataset, "get_strict", None)
    if not callable(strict_getter):
        raise TypeError("manifest generation requires dataset.get_strict(index)")

    multi_dataset = dataset.lerobot_dataset.multi_dataset
    dataset_names = [str(name) for name in multi_dataset.ds_names]
    dataset_lengths = [int(value.num_frames) for value in multi_dataset._datasets]
    if sum(dataset_lengths) != len(dataset):
        raise ValueError("underlying dataset lengths do not match concatenated dataset")
    dataset_identity = build_dataset_identity(dataset_names, dataset_lengths)

    indices = range(8) if mode == "smoke" else range(len(dataset))
    candidates = []
    for position, dataset_index in enumerate(
        tqdm(indices, desc=f"H3 action {mode} manifest")
    ):
        dataset_name, _ = locate_dataset_index(
            dataset_index,
            dataset_names=dataset_names,
            dataset_lengths=dataset_lengths,
        )
        sample = strict_getter(dataset_index)
        cache_key, cache_payload_sha256 = _cache_identity_for_sample(
            cache_dir,
            sample,
        )
        candidate = {
            "dataset_index": int(dataset_index),
            "suite": suite_name_from_dataset_dir(dataset_name),
            "task": str(sample["prompt"]),
            "condition_cache_key": cache_key,
            "condition_cache_payload_sha256": cache_payload_sha256,
            "sample_fingerprint": sample_data_fingerprint(sample),
            "has_padding": sample_has_padding(sample),
            "cache_valid": True,
        }
        if mode == "smoke":
            if candidate["has_padding"]:
                raise ValueError(
                    f"smoke sample {dataset_index} contains temporal padding"
                )
            candidate = {
                key: value
                for key, value in candidate.items()
                if key not in {"has_padding", "cache_valid"}
            }
            candidate["flow_seed"] = 3600 + position * 100
        candidates.append(candidate)

    samples = (
        candidates
        if mode == "smoke"
        else select_formal_samples(candidates, samples_per_task=10)
    )
    if mode == "formal":
        validate_formal_manifest_layout(samples)
    payload = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "selection_protocol": SELECTION_PROTOCOL,
        "dataset_stats_sha256": sha256_file(stats_path),
        "condition_manifest_fingerprint": condition_manifest[
            "manifest_fingerprint"
        ],
        "dataset_fingerprint": dataset_identity["fingerprint"],
        "samples": samples,
    }
    write_sample_manifest(output_path, payload)
    print(json.dumps({"output": str(output_path.resolve()), "samples": len(samples)}))


if __name__ == "__main__":
    main()
