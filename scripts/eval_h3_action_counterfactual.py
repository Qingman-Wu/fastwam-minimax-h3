"""Evaluate H3 video denoising under real and counterfactual actions."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import statistics
import uuid
from pathlib import Path
from typing import Any, Sequence

import torch


TRAINING_SOURCE_COMMIT = "2a2a90bcbf7b9f7c9262be9b44948618f2c68005"


def _validate_request(
    num_samples,
    progress_values,
    checkpoint_path: Path | None,
    allow_untrained_initialization,
) -> bool:
    if int(num_samples) < 2:
        raise ValueError("counterfactual evaluation requires at least 2 samples")
    values = [float(value) for value in progress_values]
    if not values or any(value < 0.0 or value > 1.0 for value in values):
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
) -> dict[str, torch.Tensor]:
    if real_action.shape != shuffled_action.shape:
        raise ValueError(
            f"shuffled action shape {tuple(shuffled_action.shape)} does not match "
            f"real action shape {tuple(real_action.shape)}"
        )
    return {
        "real": real_action.clone(),
        "zero": torch.zeros_like(real_action),
        "shuffled": shuffled_action.clone(),
    }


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
        with torch.random.fork_rng(devices=cuda_devices):
            torch.manual_seed(int(rng_seed))
            if device.type == "cuda":
                torch.cuda.manual_seed_all(int(rng_seed))
            _, metrics = model.training_loss(
                variant_sample,
                base_progress=base_progress,
                video_noise=video_noise,
                action_noise=action_noise,
                keyframe_noise=keyframe_noise,
            )
        value = float(metrics["loss_video"])
        if not math.isfinite(value):
            raise ValueError(
                f"non-finite video loss for variant {variant_name}"
            )
        losses[variant_name] = value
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
