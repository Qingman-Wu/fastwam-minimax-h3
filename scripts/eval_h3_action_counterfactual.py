"""Evaluate H3 video denoising under real and counterfactual actions."""

from __future__ import annotations

import math
from pathlib import Path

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
