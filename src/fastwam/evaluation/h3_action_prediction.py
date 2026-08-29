"""Pure helpers for H3 offline action-chunk evaluation."""

from __future__ import annotations

import math
from typing import Any, Sequence

import torch


ACTION_DIM = 7
ACTION_GROUPS = {
    "translation": (0, 1, 2),
    "rotation": (3, 4, 5),
    "gripper": (6,),
}


def build_action_mask(
    action: torch.Tensor,
    *,
    action_is_pad: torch.Tensor | None,
    action_dim_is_pad: torch.Tensor | None,
) -> torch.Tensor:
    """Return the valid `[T,D]` mask for one action chunk."""

    if action.ndim != 2:
        raise ValueError(f"action must be [T,D], got {tuple(action.shape)}")
    time_steps, dimensions = action.shape
    mask = torch.ones_like(action, dtype=torch.bool)
    if action_is_pad is not None:
        if action_is_pad.ndim != 1 or action_is_pad.shape[0] != time_steps:
            raise ValueError(
                "action_is_pad must be [T] matching action, got "
                f"{tuple(action_is_pad.shape)}"
            )
        mask &= ~action_is_pad.to(device=mask.device, dtype=torch.bool).view(-1, 1)
    if action_dim_is_pad is not None:
        if action_dim_is_pad.ndim != 1 or action_dim_is_pad.shape[0] != dimensions:
            raise ValueError(
                "action_dim_is_pad must be [D] matching action, got "
                f"{tuple(action_dim_is_pad.shape)}"
            )
        mask &= ~action_dim_is_pad.to(
            device=mask.device, dtype=torch.bool
        ).view(1, -1)
    if not bool(mask.any().item()):
        raise ValueError("no valid action elements")
    return mask


def _error_sums(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> dict[str, float | int]:
    diff = (pred - target)[mask].float()
    return {
        "absolute_error_sum": float(diff.abs().sum().item()),
        "squared_error_sum": float(diff.square().sum().item()),
        "support": int(diff.numel()),
    }


def _select_dimensions(mask: torch.Tensor, dimensions: Sequence[int]) -> torch.Tensor:
    selected = torch.zeros_like(mask)
    selected[:, list(dimensions)] = mask[:, list(dimensions)]
    return selected


def _direction_counts(
    pred_raw: torch.Tensor,
    target_raw: torch.Tensor,
    valid_mask: torch.Tensor,
    dimensions: Sequence[int],
) -> dict[str, int]:
    mask = _select_dimensions(valid_mask, dimensions)
    mask &= target_raw.abs() > 1e-6
    correct = (torch.sign(pred_raw) == torch.sign(target_raw)) & mask
    return {
        "correct": int(correct.sum().item()),
        "support": int(mask.sum().item()),
    }


def compute_sample_statistics(
    *,
    pred_normalized: torch.Tensor,
    target_normalized: torch.Tensor,
    pred_raw: torch.Tensor,
    target_raw: torch.Tensor,
    valid_mask: torch.Tensor,
) -> dict[str, Any]:
    """Compute additive statistics for one predicted action chunk."""

    tensors = (pred_normalized, target_normalized, pred_raw, target_raw)
    if (
        any(tensor.ndim != 2 or tensor.shape[1] != ACTION_DIM for tensor in tensors)
        or any(tensor.shape != pred_normalized.shape for tensor in tensors[1:])
        or valid_mask.shape != pred_normalized.shape
    ):
        raise ValueError("all action tensors must be [T,7] with a matching mask")
    if not all(bool(torch.isfinite(tensor).all().item()) for tensor in tensors):
        raise ValueError("action statistics received a non-finite tensor")
    valid_mask = valid_mask.to(device=pred_normalized.device, dtype=torch.bool)
    if not bool(valid_mask.any().item()):
        raise ValueError("no valid action elements")

    raw_groups = {
        name: _error_sums(
            pred_raw,
            target_raw,
            _select_dimensions(valid_mask, dimensions),
        )
        for name, dimensions in ACTION_GROUPS.items()
    }
    direction = {
        "translation": _direction_counts(
            pred_raw,
            target_raw,
            valid_mask,
            ACTION_GROUPS["translation"],
        ),
        "rotation": _direction_counts(
            pred_raw,
            target_raw,
            valid_mask,
            ACTION_GROUPS["rotation"],
        ),
    }
    direction["overall"] = {
        "correct": direction["translation"]["correct"]
        + direction["rotation"]["correct"],
        "support": direction["translation"]["support"]
        + direction["rotation"]["support"],
    }

    gripper_valid = valid_mask[:, 6]
    target_close = target_raw[:, 6] >= 0.5
    pred_close = pred_raw[:, 6] >= 0.5
    gripper_correct = (target_close == pred_close) & gripper_valid
    open_mask = (~target_close) & gripper_valid
    close_mask = target_close & gripper_valid
    gripper = {
        "correct": int(gripper_correct.sum().item()),
        "support": int(gripper_valid.sum().item()),
        "open_correct": int((gripper_correct & open_mask).sum().item()),
        "open_support": int(open_mask.sum().item()),
        "close_correct": int((gripper_correct & close_mask).sum().item()),
        "close_support": int(close_mask.sum().item()),
    }

    by_horizon = [
        {
            "normalized": _error_sums(
                pred_normalized,
                target_normalized,
                valid_mask & (
                    torch.arange(valid_mask.shape[0], device=valid_mask.device)
                    .eq(index)
                    .view(-1, 1)
                ),
            ),
            "raw": _error_sums(
                pred_raw,
                target_raw,
                valid_mask & (
                    torch.arange(valid_mask.shape[0], device=valid_mask.device)
                    .eq(index)
                    .view(-1, 1)
                ),
            ),
        }
        for index in range(valid_mask.shape[0])
    ]
    by_dimension = [
        {
            "normalized": _error_sums(
                pred_normalized,
                target_normalized,
                _select_dimensions(valid_mask, (index,)),
            ),
            "raw": _error_sums(
                pred_raw,
                target_raw,
                _select_dimensions(valid_mask, (index,)),
            ),
        }
        for index in range(ACTION_DIM)
    ]
    range_mask = valid_mask & (pred_normalized.abs() > 1.0001)
    return {
        "normalized": _error_sums(
            pred_normalized,
            target_normalized,
            valid_mask,
        ),
        "raw": {
            "overall": _error_sums(pred_raw, target_raw, valid_mask),
            **raw_groups,
        },
        "direction": direction,
        "gripper": gripper,
        "range": {
            "violations": int(range_mask.sum().item()),
            "support": int(valid_mask.sum().item()),
        },
        "by_horizon": by_horizon,
        "by_dimension": by_dimension,
    }


def _merge_counts(
    statistics: Sequence[dict[str, float | int]],
    keys: Sequence[str],
) -> dict[str, float | int]:
    return {
        key: sum(value[key] for value in statistics)
        for key in keys
    }


def _summarize_errors(value: dict[str, float | int]) -> dict[str, float | int | None]:
    support = int(value["support"])
    if support == 0:
        return {"mae": None, "mse": None, "rmse": None, "support": 0}
    mae = float(value["absolute_error_sum"]) / support
    mse = float(value["squared_error_sum"]) / support
    return {
        "mae": mae,
        "mse": mse,
        "rmse": math.sqrt(mse),
        "support": support,
    }


def _summarize_accuracy(value: dict[str, int]) -> dict[str, float | int | None]:
    support = int(value["support"])
    return {
        "accuracy": None if support == 0 else int(value["correct"]) / support,
        "correct": int(value["correct"]),
        "support": support,
    }


def summarize_statistics(statistics: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Pool additive sample statistics without averaging sample means."""

    if not statistics:
        raise ValueError("cannot summarize empty action statistics")
    error_keys = ("absolute_error_sum", "squared_error_sum", "support")
    count_keys = ("correct", "support")
    normalized = _merge_counts(
        [value["normalized"] for value in statistics],
        error_keys,
    )
    raw = {
        name: _summarize_errors(
            _merge_counts(
                [value["raw"][name] for value in statistics],
                error_keys,
            )
        )
        for name in ("overall", "translation", "rotation", "gripper")
    }
    direction = {
        name: _summarize_accuracy(
            _merge_counts(
                [value["direction"][name] for value in statistics],
                count_keys,
            )
        )
        for name in ("overall", "translation", "rotation")
    }
    gripper_counts = _merge_counts(
        [value["gripper"] for value in statistics],
        (
            "correct",
            "support",
            "open_correct",
            "open_support",
            "close_correct",
            "close_support",
        ),
    )
    gripper = {
        **_summarize_accuracy(
            {"correct": gripper_counts["correct"], "support": gripper_counts["support"]}
        ),
        "open_accuracy": (
            None
            if gripper_counts["open_support"] == 0
            else gripper_counts["open_correct"] / gripper_counts["open_support"]
        ),
        "open_correct": int(gripper_counts["open_correct"]),
        "open_support": int(gripper_counts["open_support"]),
        "close_accuracy": (
            None
            if gripper_counts["close_support"] == 0
            else gripper_counts["close_correct"] / gripper_counts["close_support"]
        ),
        "close_correct": int(gripper_counts["close_correct"]),
        "close_support": int(gripper_counts["close_support"]),
    }
    range_counts = _merge_counts(
        [value["range"] for value in statistics],
        ("violations", "support"),
    )
    range_summary = {
        **range_counts,
        "rate": (
            None
            if range_counts["support"] == 0
            else range_counts["violations"] / range_counts["support"]
        ),
    }

    horizon_count = len(statistics[0]["by_horizon"])
    dimension_count = len(statistics[0]["by_dimension"])
    if any(
        len(value["by_horizon"]) != horizon_count
        or len(value["by_dimension"]) != dimension_count
        for value in statistics
    ):
        raise ValueError("action statistics have incompatible horizons or dimensions")
    by_horizon = [
        {
            space: _summarize_errors(
                _merge_counts(
                    [value["by_horizon"][index][space] for value in statistics],
                    error_keys,
                )
            )
            for space in ("normalized", "raw")
        }
        for index in range(horizon_count)
    ]
    by_dimension = [
        {
            space: _summarize_errors(
                _merge_counts(
                    [value["by_dimension"][index][space] for value in statistics],
                    error_keys,
                )
            )
            for space in ("normalized", "raw")
        }
        for index in range(dimension_count)
    ]
    return {
        "normalized": _summarize_errors(normalized),
        "raw": raw,
        "direction": direction,
        "gripper": gripper,
        "range": range_summary,
        "by_horizon": by_horizon,
        "by_dimension": by_dimension,
    }


def denormalize_action_pair(
    *,
    processor: Any,
    pred_normalized: torch.Tensor,
    target_normalized: torch.Tensor,
    proprio_normalized: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Invert the dataset processor for one prediction/target action pair."""

    if (
        pred_normalized.ndim != 2
        or pred_normalized.shape[1] != ACTION_DIM
        or target_normalized.shape != pred_normalized.shape
    ):
        raise ValueError("pred/target normalized actions must both be [T,7]")
    if (
        proprio_normalized.ndim != 2
        or proprio_normalized.shape != (pred_normalized.shape[0], 8)
    ):
        raise ValueError(
            "proprio_normalized must be [T,8] aligned with the action horizon"
        )
    if not all(
        bool(torch.isfinite(value).all().item())
        for value in (pred_normalized, target_normalized, proprio_normalized)
    ):
        raise ValueError("denormalization received a non-finite tensor")

    action_meta = processor.shape_meta["action"]
    state_meta = processor.shape_meta["state"]

    def invert(action: torch.Tensor) -> torch.Tensor:
        batch = {
            "action": action.detach().cpu().float().unsqueeze(0),
            "state": proprio_normalized.detach().cpu().float().unsqueeze(0),
        }
        batch = processor.action_state_merger.backward(batch)
        batch = processor.normalizer.backward(batch)
        merged = {
            "action": {
                meta["key"]: batch["action"][meta["key"]].squeeze(0)
                for meta in action_meta
            },
            "state": {
                meta["key"]: batch["state"][meta["key"]].squeeze(0)
                for meta in state_meta
            },
        }
        value = processor.action_state_merger.forward(merged)["action"]
        if value.shape != action.shape or not bool(torch.isfinite(value).all().item()):
            raise ValueError(
                "denormalized action must be finite and preserve [T,7] shape"
            )
        return value

    return invert(pred_normalized), invert(target_normalized)
