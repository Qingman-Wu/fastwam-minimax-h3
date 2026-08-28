"""Evaluate H3 video denoising under real and counterfactual actions."""

from __future__ import annotations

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
