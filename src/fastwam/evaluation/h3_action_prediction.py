"""Pure helpers for H3 offline action-chunk evaluation."""

from __future__ import annotations

import math
import hashlib
import json
import os
import subprocess
import uuid
from pathlib import Path
from typing import Any, Sequence

import torch


ACTION_DIM = 7
ACTION_GROUPS = {
    "translation": (0, 1, 2),
    "rotation": (3, 4, 5),
    "gripper": (6,),
}
SELECTION_PROTOCOL = "fastwam-h3-action-eval-v1"
MANIFEST_SCHEMA_VERSION = 1
KNOWN_LIBERO_SUITES = (
    "libero_spatial",
    "libero_object",
    "libero_goal",
    "libero_10",
)
TRAINING_SOURCE_COMMIT = "2a2a90bcbf7b9f7c9262be9b44948618f2c68005"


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


def flow_seed_for_position(
    suite_id: int,
    task_id: int,
    sample_id: int,
) -> int:
    """Derive the rank-independent flow seed for a manifest position."""

    positions = (suite_id, task_id, sample_id)
    if any(
        not isinstance(value, int) or isinstance(value, bool) or value < 0
        for value in positions
    ):
        raise ValueError("flow seed positions must be non-negative integers")
    return 3600 + suite_id * 1_000_000 + task_id * 10_000 + sample_id * 100


def _selection_digest(row: dict[str, Any]) -> str:
    value = (
        f"{SELECTION_PROTOCOL}\0{row['suite']}\0{row['task']}\0"
        f"{row['dataset_index']}"
    )
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def select_formal_samples(
    candidates: Sequence[dict[str, Any]],
    *,
    samples_per_task: int,
) -> list[dict[str, Any]]:
    """Select a deterministic equal-size subset for every observed task."""

    if (
        not isinstance(samples_per_task, int)
        or isinstance(samples_per_task, bool)
        or samples_per_task <= 0
    ):
        raise ValueError("samples_per_task must be a positive integer")
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for candidate in candidates:
        suite = candidate.get("suite")
        task = candidate.get("task")
        dataset_index = candidate.get("dataset_index")
        if (
            not isinstance(suite, str)
            or not suite
            or not isinstance(task, str)
            or not task
            or not isinstance(dataset_index, int)
            or isinstance(dataset_index, bool)
            or dataset_index < 0
        ):
            raise ValueError("candidate suite/task/dataset_index is invalid")
        grouped.setdefault((suite, task), []).append(dict(candidate))
    if not grouped:
        raise ValueError("formal selection requires candidate samples")

    selected: list[dict[str, Any]] = []
    suites = sorted({suite for suite, _ in grouped})
    for suite_id, suite in enumerate(suites):
        tasks = sorted(task for row_suite, task in grouped if row_suite == suite)
        for task_id, task in enumerate(tasks):
            eligible = [
                row
                for row in grouped[(suite, task)]
                if row.get("has_padding") is False
                and row.get("cache_valid") is True
            ]
            eligible.sort(key=_selection_digest)
            if len(eligible) < samples_per_task:
                raise ValueError(
                    f"{suite}/{task} requires {samples_per_task} eligible samples, "
                    f"got {len(eligible)}"
                )
            for sample_id, row in enumerate(eligible[:samples_per_task]):
                cache_key = row.get("condition_cache_key")
                if (
                    not isinstance(cache_key, str)
                    or len(cache_key) != 64
                    or any(character not in "0123456789abcdef" for character in cache_key)
                ):
                    raise ValueError("candidate condition_cache_key is invalid")
                selected.append(
                    {
                        "dataset_index": int(row["dataset_index"]),
                        "suite": suite,
                        "task": task,
                        "condition_cache_key": cache_key,
                        "selection_digest": _selection_digest(row),
                        "flow_seed": flow_seed_for_position(
                            suite_id,
                            task_id,
                            sample_id,
                        ),
                    }
                )
    return selected


def sha256_file(path: str | Path) -> str:
    path = Path(path).expanduser()
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return f"sha256:{digest.hexdigest()}"


def _validate_sha256(value: Any, *, field: str) -> str:
    if (
        not isinstance(value, str)
        or not value.startswith("sha256:")
        or len(value) != 71
        or any(character not in "0123456789abcdef" for character in value[7:])
    ):
        raise ValueError(f"{field} must be sha256:<64 lowercase hex>")
    return value


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant is forbidden: {value}")


def write_sample_manifest(path: str | Path, payload: dict[str, Any]) -> None:
    """Atomically write a strict JSON sample manifest."""

    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    temporary = path.with_name(f".{path.name}.tmp.{uuid.uuid4().hex}")
    try:
        temporary.write_text(text, encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load_sample_manifest(
    path: str | Path,
    *,
    expected_dataset_stats_sha256: str,
    expected_condition_manifest_fingerprint: str,
    expected_sample_count: int,
) -> tuple[dict[str, Any], str]:
    """Load and strictly validate an H3 action-evaluation manifest."""

    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"sample manifest not found: {path}")
    payload = json.loads(
        path.read_text(encoding="utf-8"),
        parse_constant=_reject_json_constant,
    )
    if not isinstance(payload, dict):
        raise ValueError("sample manifest must be a JSON object")
    if payload.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        raise ValueError("sample manifest schema_version must be 1")
    if payload.get("selection_protocol") != SELECTION_PROTOCOL:
        raise ValueError(
            f"sample manifest selection_protocol must be {SELECTION_PROTOCOL}"
        )
    stats_sha = _validate_sha256(
        payload.get("dataset_stats_sha256"),
        field="dataset_stats_sha256",
    )
    condition_fingerprint = _validate_sha256(
        payload.get("condition_manifest_fingerprint"),
        field="condition_manifest_fingerprint",
    )
    if stats_sha != expected_dataset_stats_sha256:
        raise ValueError("sample manifest dataset stats identity does not match")
    if condition_fingerprint != expected_condition_manifest_fingerprint:
        raise ValueError("sample manifest condition manifest identity does not match")
    samples = payload.get("samples")
    if not isinstance(samples, list) or len(samples) != int(expected_sample_count):
        raise ValueError(
            f"sample manifest must contain {expected_sample_count} samples"
        )

    indices: set[int] = set()
    for position, row in enumerate(samples):
        if not isinstance(row, dict):
            raise ValueError(f"sample manifest row {position} must be an object")
        dataset_index = row.get("dataset_index")
        flow_seed = row.get("flow_seed")
        if (
            not isinstance(dataset_index, int)
            or isinstance(dataset_index, bool)
            or dataset_index < 0
        ):
            raise ValueError(f"sample manifest row {position} dataset_index is invalid")
        if dataset_index in indices:
            raise ValueError(f"duplicate dataset_index in sample manifest: {dataset_index}")
        indices.add(dataset_index)
        if row.get("suite") not in KNOWN_LIBERO_SUITES:
            raise ValueError(f"sample manifest row {position} suite is invalid")
        if not isinstance(row.get("task"), str) or not row["task"]:
            raise ValueError(f"sample manifest row {position} task is invalid")
        cache_key = row.get("condition_cache_key")
        if (
            not isinstance(cache_key, str)
            or len(cache_key) != 64
            or any(character not in "0123456789abcdef" for character in cache_key)
        ):
            raise ValueError(
                f"sample manifest row {position} condition_cache_key is invalid"
            )
        if (
            not isinstance(flow_seed, int)
            or isinstance(flow_seed, bool)
            or flow_seed < 0
        ):
            raise ValueError(f"sample manifest row {position} flow_seed is invalid")
    return payload, sha256_file(path)


def validate_formal_checkpoint_payload(payload: dict[str, Any]) -> None:
    """Require the checkpoint contract emitted by Scheme-A training."""

    step = payload.get("step")
    if not (
        payload.get("schema_version") == 3
        and payload.get("backbone") == "MiniMax-H3-FL2VA-Scheme-A"
        and isinstance(step, int)
        and not isinstance(step, bool)
        and step > 0
    ):
        raise ValueError(
            "formal evaluation requires a trained Scheme-A checkpoint with "
            "schema_version=3, backbone=MiniMax-H3-FL2VA-Scheme-A, and a "
            "positive integer training step"
        )


def _formal_audit_passed(audit: dict[str, Any] | None) -> bool:
    if not isinstance(audit, dict):
        return False
    return (
        audit.get("formal_cache_gate_passed") is True
        and audit.get("complete_file_audit") is True
        and audit.get("complete_reference_audit") is True
        and audit.get("dataset_length") == 277713
        and audit.get("expected_sample_count") == 277713
        and audit.get("replacement_count") == 0
        and audit.get("strict_lower_fetch_error_count") == 0
        and audit.get("file_errors") == []
        and audit.get("reference_errors") == []
        and audit.get("missing_referenced_files") == []
        and audit.get("foreign_cache_files") == []
    )


def validate_eval_mode(
    *,
    mode: str,
    checkpoint_path: Path | None,
    sample_count: int,
    git_dirty: bool,
    condition_audit: dict[str, Any] | None,
) -> tuple[bool, list[str]]:
    """Validate smoke/formal mode and return initialization status/blockers."""

    if mode not in {"initialization-smoke", "checkpoint-smoke", "formal"}:
        raise ValueError(f"unsupported action evaluation mode: {mode}")
    if mode == "initialization-smoke":
        if checkpoint_path is not None:
            raise ValueError("initialization-smoke must not load a checkpoint")
        if sample_count != 8:
            raise ValueError("initialization-smoke requires exactly 8 samples")
        return True, [
            "initialization_only",
            "partial_condition_cache",
            "smoke_sample_manifest",
        ]

    if checkpoint_path is None or not Path(checkpoint_path).is_file():
        raise FileNotFoundError(f"{mode} requires an existing Scheme-A checkpoint")
    if mode == "checkpoint-smoke":
        if sample_count != 8:
            raise ValueError("checkpoint-smoke requires exactly 8 samples")
        return False, ["partial_condition_cache", "smoke_sample_manifest"]

    if sample_count != 400:
        raise ValueError("formal evaluation requires exactly 400 samples")
    if bool(git_dirty):
        raise ValueError("formal evaluation requires a clean Git worktree")
    if not _formal_audit_passed(condition_audit):
        raise ValueError("formal evaluation requires a full schema-5 cache audit")
    return False, []


def checkpoint_metadata(
    path: str | Path,
    payload: dict[str, Any],
) -> dict[str, Any]:
    """Describe the exact checkpoint bytes and Scheme-A identity."""

    path = Path(path).expanduser().resolve()
    return {
        "path": str(path),
        "size_bytes": int(path.stat().st_size),
        "sha256": sha256_file(path),
        "schema_version": payload.get("schema_version"),
        "backbone": payload.get("backbone"),
        "step": payload.get("step"),
        "base_h3_fingerprint": payload.get("h3_lora_config", {}).get(
            "base_h3_fingerprint"
        ),
    }


def git_provenance() -> dict[str, Any]:
    """Return repository-scoped code identity for the evaluator."""

    evaluator_path = Path(__file__).resolve()
    repo_root = evaluator_path.parents[3]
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
    if head.returncode != 0 or status.returncode != 0:
        raise RuntimeError("cannot resolve evaluator Git provenance")
    return {
        "training_source_commit": TRAINING_SOURCE_COMMIT,
        "commit": head.stdout.strip(),
        "dirty": bool(status.stdout.strip()),
        "evaluator_sha256": sha256_file(evaluator_path),
    }


def suite_name_from_dataset_dir(path: str | Path) -> str:
    """Map one configured LeRobot directory to its stable LIBERO suite name."""

    names = {
        "libero_spatial_no_noops_lerobot": "libero_spatial",
        "libero_object_no_noops_lerobot": "libero_object",
        "libero_goal_no_noops_lerobot": "libero_goal",
        "libero_10_no_noops_lerobot": "libero_10",
    }
    directory_name = Path(path).name
    if directory_name not in names:
        raise ValueError(f"unrecognized LIBERO dataset directory: {path}")
    return names[directory_name]


def locate_dataset_index(
    dataset_index: int,
    *,
    dataset_names: Sequence[str],
    dataset_lengths: Sequence[int],
) -> tuple[str, int]:
    """Locate a global concatenated index in one underlying dataset."""

    if (
        not isinstance(dataset_index, int)
        or isinstance(dataset_index, bool)
        or dataset_index < 0
    ):
        raise IndexError(f"dataset index outside concatenated dataset: {dataset_index}")
    if len(dataset_names) != len(dataset_lengths) or any(
        not isinstance(length, int) or isinstance(length, bool) or length < 0
        for length in dataset_lengths
    ):
        raise ValueError("dataset names and lengths must be aligned")
    offset = 0
    for name, length in zip(dataset_names, dataset_lengths, strict=True):
        if dataset_index < offset + length:
            return str(name), dataset_index - offset
        offset += length
    raise IndexError(f"dataset index outside concatenated dataset: {dataset_index}")


def validate_formal_manifest_layout(rows: Sequence[dict[str, Any]]) -> None:
    """Require the v1 4-suite x 10-task x 10-sample formal layout."""

    if len(rows) != 400:
        raise ValueError(f"formal manifest must contain 400 rows, got {len(rows)}")
    suites = {row.get("suite") for row in rows}
    if suites != set(KNOWN_LIBERO_SUITES):
        raise ValueError("formal manifest must contain all four LIBERO suites")
    indices = [row.get("dataset_index") for row in rows]
    if len(indices) != len(set(indices)):
        raise ValueError("formal manifest dataset indices must be unique")
    for suite in KNOWN_LIBERO_SUITES:
        suite_rows = [row for row in rows if row.get("suite") == suite]
        tasks = {row.get("task") for row in suite_rows}
        if len(tasks) != 10 or any(
            sum(row.get("task") == task for row in suite_rows) != 10
            for task in tasks
        ):
            raise ValueError(
                f"formal manifest suite {suite} must have 10 tasks x 10 samples"
            )
