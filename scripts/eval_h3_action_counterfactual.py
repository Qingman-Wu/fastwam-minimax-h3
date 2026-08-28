"""Evaluate H3 video denoising under real and counterfactual actions."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import statistics
import subprocess
import uuid
from pathlib import Path
from typing import Any, Sequence

import torch
import hydra
from hydra.utils import instantiate
from omegaconf import DictConfig

from fastwam.datasets.h3_condition_cache import (
    H3_REFINED_CACHE_SCHEMA_VERSION,
    _load_cache_manifest,
)
from fastwam.runtime import (
    _mixed_precision_to_model_dtype,
    _normalize_mixed_precision,
)
from fastwam.utils.config_resolvers import register_default_resolvers
from fastwam.utils.logging_config import setup_logging


TRAINING_SOURCE_COMMIT = "2a2a90bcbf7b9f7c9262be9b44948618f2c68005"


register_default_resolvers()


def _validate_request(
    num_samples,
    progress_values,
    checkpoint_path: Path | None,
    allow_untrained_initialization,
) -> bool:
    if int(num_samples) < 2:
        raise ValueError("counterfactual evaluation requires at least 2 samples")
    values = [float(value) for value in progress_values]
    if not values or any(
        not math.isfinite(value) or value < 0.0 or value > 1.0
        for value in values
    ):
        raise ValueError("every progress value must be inside [0, 1]")
    if checkpoint_path is None:
        if not allow_untrained_initialization:
            raise ValueError(
                "formal evaluation requires a trained Scheme-A checkpoint"
            )
        return True
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Counterfactual checkpoint not found: {checkpoint_path}"
        )
    return False


def _validate_formal_checkpoint_payload(payload: dict[str, Any]) -> None:
    step = payload.get("step")
    valid = (
        payload.get("schema_version") == 3
        and payload.get("backbone") == "MiniMax-H3-FL2VA-Scheme-A"
        and isinstance(step, int)
        and not isinstance(step, bool)
        and step > 0
    )
    if not valid:
        raise ValueError(
            "formal evaluation requires a trained Scheme-A checkpoint with "
            "schema_version=3, backbone=MiniMax-H3-FL2VA-Scheme-A, and a "
            "positive integer training step"
        )


def _validate_schema5_condition_cache(
    cache_dir: str | Path,
) -> dict[str, Any]:
    manifest = _load_cache_manifest(cache_dir)
    if manifest.get("schema_version") != H3_REFINED_CACHE_SCHEMA_VERSION:
        raise ValueError(
            "counterfactual evaluation requires a validated schema-5 "
            f"condition cache, got schema_version={manifest.get('schema_version')}"
        )
    return manifest


def _shuffled_partner_positions(num_samples) -> list[int]:
    if int(num_samples) < 2:
        raise ValueError("shuffled pairing requires at least 2 samples")
    shift = int(num_samples) // 2
    return [
        (position + shift) % int(num_samples)
        for position in range(int(num_samples))
    ]


def _build_action_variants(
    real_action: torch.Tensor,
    shuffled_action: torch.Tensor,
    *,
    sample_index=None,
    shuffled_index=None,
) -> dict[str, torch.Tensor]:
    if real_action.shape != shuffled_action.shape:
        raise ValueError(
            f"shuffled action shape {tuple(shuffled_action.shape)} does not match "
            f"real action shape {tuple(real_action.shape)}; "
            f"sample_index={sample_index}, shuffled_index={shuffled_index}, "
            "variant=shuffled"
        )
    return {
        "real": real_action.clone(),
        "zero": torch.zeros_like(real_action),
        "shuffled": shuffled_action.clone(),
    }


def _seed_cpu_and_device(seed: int, device: torch.device) -> None:
    torch.default_generator.manual_seed(int(seed))
    if device.type == "cuda":
        with torch.cuda.device(device):
            torch.cuda.manual_seed(int(seed))


@torch.no_grad()
def _evaluate_variant_losses(
    model,
    sample,
    variants,
    *,
    base_progress,
    video_noise,
    action_noise,
    keyframe_noise,
    rng_seed,
    sample_index=None,
    shuffled_index=None,
    progress=None,
) -> dict[str, float]:
    device = torch.device(model.device)
    cuda_devices = []
    if device.type == "cuda":
        cuda_devices = [
            device.index
            if device.index is not None
            else torch.cuda.current_device()
        ]
    losses = {}
    for variant_name in ("real", "zero", "shuffled"):
        variant_sample = dict(sample)
        variant_sample["action"] = variants[variant_name]
        try:
            with torch.random.fork_rng(devices=cuda_devices):
                _seed_cpu_and_device(int(rng_seed), device)
                _, metrics = model.training_loss(
                    variant_sample,
                    base_progress=base_progress,
                    video_noise=video_noise,
                    action_noise=action_noise,
                    keyframe_noise=keyframe_noise,
                )
            value = float(metrics["loss_video"])
            if not math.isfinite(value):
                raise ValueError("video loss is non-finite")
            losses[variant_name] = value
        except Exception as error:
            raise RuntimeError(
                "counterfactual variant failed: "
                f"sample_index={sample_index}, "
                f"shuffled_index={shuffled_index}, "
                f"progress={progress}, variant={variant_name}"
            ) from error
    return losses


def _build_result_row(
    sample_index: int,
    shuffled_index: int,
    progress: float,
    losses: dict[str, float],
) -> dict[str, object]:
    real_loss = float(losses["real"])
    zero_loss = float(losses["zero"])
    shuffled_loss = float(losses["shuffled"])
    values = (real_loss, zero_loss, shuffled_loss, float(progress))
    if not all(math.isfinite(value) for value in values):
        raise ValueError("counterfactual result contains a non-finite value")
    zero_margin = zero_loss - real_loss
    shuffled_margin = shuffled_loss - real_loss
    denominator = max(real_loss, 1e-12)
    return {
        "sample_index": int(sample_index),
        "shuffled_index": int(shuffled_index),
        "progress": float(progress),
        "loss_video_real": real_loss,
        "loss_video_zero": zero_loss,
        "loss_video_shuffled": shuffled_loss,
        "zero_margin": zero_margin,
        "shuffled_margin": shuffled_margin,
        "zero_relative_margin": zero_margin / denominator,
        "shuffled_relative_margin": shuffled_margin / denominator,
        "real_beats_zero": real_loss < zero_loss,
        "real_beats_shuffled": real_loss < shuffled_loss,
    }


def _summarize_group(
    rows: Sequence[dict[str, object]],
) -> dict[str, object]:
    if not rows:
        raise ValueError("cannot summarize an empty counterfactual result group")

    def values(key: str) -> list[float]:
        result = [float(row[key]) for row in rows]
        if not all(math.isfinite(value) for value in result):
            raise ValueError(
                f"counterfactual summary input {key} is non-finite"
            )
        return result

    summary: dict[str, object] = {"row_count": len(rows)}
    for key in (
        "zero_margin",
        "shuffled_margin",
        "zero_relative_margin",
        "shuffled_relative_margin",
    ):
        metric_values = values(key)
        summary[f"{key}_mean"] = statistics.mean(metric_values)
        summary[f"{key}_median"] = statistics.median(metric_values)
    summary["real_beats_zero_rate"] = statistics.mean(
        float(bool(row["real_beats_zero"])) for row in rows
    )
    summary["real_beats_shuffled_rate"] = statistics.mean(
        float(bool(row["real_beats_shuffled"])) for row in rows
    )
    return summary


def _summarize_rows(
    rows: Sequence[dict[str, object]],
) -> dict[str, object]:
    if not rows:
        raise ValueError("cannot summarize empty counterfactual results")
    progress_values = sorted({float(row["progress"]) for row in rows})
    return {
        "overall": _summarize_group(rows),
        "by_progress": {
            f"{progress:g}": _summarize_group(
                [
                    row
                    for row in rows
                    if float(row["progress"]) == progress
                ]
            )
            for progress in progress_values
        },
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _checkpoint_metadata(
    path: Path,
    payload: dict[str, Any],
) -> dict[str, object]:
    return {
        "path": str(path.resolve()),
        "size_bytes": int(path.stat().st_size),
        "sha256": _sha256_file(path),
        "schema_version": payload.get("schema_version"),
        "step": payload.get("step"),
        "backbone": payload.get("backbone"),
        "base_h3_fingerprint": payload.get("h3_lora_config", {}).get(
            "base_h3_fingerprint"
        ),
    }


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{uuid.uuid4().hex}")
    try:
        temporary.write_text(text, encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_reports(
    json_path: Path,
    csv_path: Path,
    report: dict[str, object],
    rows: Sequence[dict[str, object]],
) -> None:
    if not rows:
        raise ValueError("cannot write an empty counterfactual report")
    _atomic_write_text(
        json_path,
        json.dumps(report, indent=2, sort_keys=True) + "\n",
    )
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    _atomic_write_text(csv_path, stream.getvalue())


def _load_selected_samples(dataset, num_samples: int) -> list[dict[str, Any]]:
    if int(num_samples) > len(dataset):
        raise ValueError(
            f"requested {num_samples} counterfactual samples from dataset of "
            f"length {len(dataset)}"
        )
    getter = getattr(dataset, "get_strict", None)
    if not callable(getter):
        getter = dataset.__getitem__
    samples = []
    for index in range(int(num_samples)):
        try:
            samples.append(dataset.collate_fn([getter(index)]))
        except Exception as error:
            raise RuntimeError(
                f"failed to load counterfactual sample index={index}"
            ) from error
    return samples


def _git_provenance() -> dict[str, object]:
    repo_root = Path(__file__).resolve().parents[1]
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
        cwd=repo_root,
    )
    status = subprocess.run(
        ["git", "status", "--porcelain"],
        check=False,
        capture_output=True,
        text=True,
        cwd=repo_root,
    )
    return {
        "commit": head.stdout.strip() if head.returncode == 0 else None,
        "dirty": bool(status.stdout.strip()) if status.returncode == 0 else None,
        "evaluator_sha256": _sha256_file(Path(__file__).resolve()),
    }


def _require_cache_only_sample(
    sample: dict[str, Any],
    sample_index: int,
) -> None:
    required = {
        "video",
        "action",
        "proprio",
        "prompt_embeds",
        "prompt_token_tags",
        "prompt_attention_mask",
        "video_posterior_mean",
        "video_posterior_logvar",
        "clean_keyframe_latents",
    }
    missing = sorted(required - set(sample))
    if missing:
        raise KeyError(
            f"counterfactual sample {sample_index} is missing cached keys: "
            f"{missing}"
        )


@hydra.main(config_path="../configs", config_name="train", version_base="1.3")
def main(cfg: DictConfig) -> None:
    setup_logging()
    eval_cfg = cfg.get("counterfactual_eval", {})
    num_samples = int(eval_cfg.get("num_samples", 8))
    progress_values = [
        float(value)
        for value in eval_cfg.get("progress_values", [0.25, 0.5, 0.75])
    ]
    seed = int(eval_cfg.get("seed", 42))
    checkpoint_value = eval_cfg.get("checkpoint_path")
    checkpoint_path = (
        None
        if checkpoint_value in (None, "")
        else Path(str(checkpoint_value)).expanduser().resolve()
    )
    initialization_only = _validate_request(
        num_samples,
        progress_values,
        checkpoint_path,
        bool(eval_cfg.get("allow_untrained_initialization", False)),
    )
    output_json = Path(
        str(
            eval_cfg.get(
                "output_json",
                "artifacts/h3_action_counterfactual_report.json",
            )
        )
    ).expanduser()
    output_csv = Path(
        str(
            eval_cfg.get(
                "output_csv",
                "artifacts/h3_action_counterfactual_rows.csv",
            )
        )
    ).expanduser()

    if not torch.cuda.is_available():
        raise RuntimeError("H3 action counterfactual evaluation requires CUDA")
    if bool(cfg.model.get("load_text_encoder", True)):
        raise ValueError(
            "counterfactual evaluation requires model.load_text_encoder=false"
        )
    if bool(cfg.model.get("load_vae", True)):
        raise ValueError(
            "counterfactual evaluation requires model.load_vae=false"
        )
    condition_cache_value = cfg.data.train.get("h3_condition_cache_dir")
    vae_cache_value = cfg.data.train.get("h3_vae_cache_dir")
    if condition_cache_value in (None, "") or vae_cache_value in (None, ""):
        raise ValueError(
            "counterfactual evaluation requires schema-5 condition and VAE "
            "cache directories"
        )
    condition_cache_path = Path(str(condition_cache_value)).expanduser().resolve()
    condition_cache_manifest = _validate_schema5_condition_cache(
        condition_cache_path
    )

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    model_dtype = _mixed_precision_to_model_dtype(
        _normalize_mixed_precision(cfg.mixed_precision)
    )
    dataset = instantiate(cfg.data.train)
    samples = _load_selected_samples(dataset, num_samples)
    for sample_index, sample in enumerate(samples):
        _require_cache_only_sample(sample, sample_index)

    model = instantiate(cfg.model, model_dtype=model_dtype, device=str(device))
    if model.vae is not None or model.text_conditioner is not None:
        raise RuntimeError(
            "counterfactual model must use cache-only VAE/text conditions"
        )
    checkpoint_report = None
    if checkpoint_path is not None:
        payload = model.load_checkpoint(checkpoint_path)
        _validate_formal_checkpoint_payload(payload)
        checkpoint_report = _checkpoint_metadata(checkpoint_path, payload)
        del payload
    model.eval()

    _seed_cpu_and_device(seed, device)
    torch.cuda.reset_peak_memory_stats(device)
    partner_positions = _shuffled_partner_positions(num_samples)
    rows: list[dict[str, object]] = []
    autocast_enabled = model_dtype in {torch.float16, torch.bfloat16}
    for sample_index, sample in enumerate(samples):
        shuffled_index = partner_positions[sample_index]
        variants = _build_action_variants(
            sample["action"],
            samples[shuffled_index]["action"],
            sample_index=sample_index,
            shuffled_index=shuffled_index,
        )
        for progress_position, progress in enumerate(progress_values):
            comparison_seed = (
                seed + sample_index * 1009 + progress_position * 9176
            )
            generator = torch.Generator(device="cpu").manual_seed(
                comparison_seed
            )
            video_noise = torch.randn(
                tuple(sample["video_posterior_mean"].shape),
                generator=generator,
                dtype=torch.float32,
            ).to(device=device)
            action_noise = torch.randn(
                tuple(sample["action"].shape),
                generator=generator,
                dtype=torch.float32,
            ).to(device=device, dtype=model_dtype)
            keyframe_noise = torch.randn(
                tuple(sample["clean_keyframe_latents"].shape),
                generator=generator,
                dtype=torch.float32,
            ).to(device=device)
            base_progress = torch.full(
                (sample["action"].shape[0],),
                progress,
                device=device,
                dtype=torch.float32,
            )
            with torch.autocast(
                device_type="cuda",
                dtype=model_dtype,
                enabled=autocast_enabled,
            ):
                losses = _evaluate_variant_losses(
                    model,
                    sample,
                    variants,
                    base_progress=base_progress,
                    video_noise=video_noise,
                    action_noise=action_noise,
                    keyframe_noise=keyframe_noise,
                    rng_seed=comparison_seed,
                    sample_index=sample_index,
                    shuffled_index=shuffled_index,
                    progress=progress,
                )
            rows.append(
                _build_result_row(
                    sample_index,
                    shuffled_index,
                    progress,
                    losses,
                )
            )

    git_provenance = _git_provenance()
    metadata = {
        "training_source_commit": TRAINING_SOURCE_COMMIT,
        "evaluator_git_head": git_provenance["commit"],
        "evaluator_git_dirty": git_provenance["dirty"],
        "evaluator_sha256": git_provenance["evaluator_sha256"],
        "checkpoint": checkpoint_report,
        "initialization_only": initialization_only,
        "base_h3_fingerprint": model.base_h3_fingerprint,
        "seed": seed,
        "progress_values": progress_values,
        "selected_indices": list(range(num_samples)),
        "condition_cache_dir": str(condition_cache_path),
        "condition_cache_schema_version": condition_cache_manifest.get(
            "schema_version"
        ),
        "condition_cache_manifest_fingerprint": condition_cache_manifest.get(
            "manifest_fingerprint"
        ),
        "vae_cache_dir": str(
            Path(str(vae_cache_value)).expanduser().resolve()
        ),
        "peak_allocated_gib": (
            torch.cuda.max_memory_allocated(device) / (1024**3)
        ),
        "peak_reserved_gib": (
            torch.cuda.max_memory_reserved(device) / (1024**3)
        ),
    }
    report: dict[str, object] = {
        "schema_version": 1,
        "metadata": metadata,
        "summary": _summarize_rows(rows),
        "rows": rows,
    }
    _write_reports(output_json, output_csv, report, rows)
    print(json.dumps(report["summary"], indent=2, sort_keys=True))
    print(f"Wrote counterfactual JSON to {output_json}")
    print(f"Wrote counterfactual CSV to {output_csv}")


if __name__ == "__main__":
    main()
