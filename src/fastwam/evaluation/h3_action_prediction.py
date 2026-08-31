"""Pure helpers for H3 offline action-chunk evaluation."""

from __future__ import annotations

import math
import hashlib
import csv
import io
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
FORMAL_SUITE_ORDER = tuple(sorted(KNOWN_LIBERO_SUITES))
PINNED_FORMAL_MANIFEST_SHA256: str | None = None
TRAINING_SOURCE_COMMIT = "2a2a90bcbf7b9f7c9262be9b44948618f2c68005"


def seed_cpu_and_device(seed: int, device: torch.device) -> None:
    """Seed CPU and only the process-owned CUDA device."""

    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("RNG seed must be a non-negative integer")
    device = torch.device(device)
    torch.default_generator.manual_seed(seed)
    if device.type == "cuda":
        with torch.cuda.device(device):
            torch.cuda.manual_seed(seed)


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


def sample_has_padding(sample: dict[str, Any]) -> bool:
    """Return whether any runtime action/image/proprio padding mask is set."""

    for key in (
        "action_is_pad",
        "action_dim_is_pad",
        "image_is_pad",
        "proprio_is_pad",
        "proprio_dim_is_pad",
    ):
        value = sample.get(key)
        if value is not None and bool(torch.as_tensor(value).bool().any().item()):
            return True
    return False


def sample_data_fingerprint(sample: dict[str, Any]) -> str:
    """Bind the selected normalized target, proprio, and all padding masks."""

    digest = hashlib.sha256(b"fastwam-h3-action-sample-v1\0")
    for key in (
        "action",
        "proprio",
        "action_is_pad",
        "action_dim_is_pad",
        "image_is_pad",
        "proprio_is_pad",
        "proprio_dim_is_pad",
    ):
        value = sample.get(key)
        digest.update(key.encode("utf-8"))
        digest.update(b"\0")
        if value is None:
            digest.update(b"none\0")
            continue
        tensor = torch.as_tensor(value).detach().cpu().contiguous()
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(b"\0")
        digest.update(json.dumps(list(tensor.shape)).encode("ascii"))
        digest.update(b"\0")
        digest.update(tensor.view(torch.uint8).numpy().tobytes())
        digest.update(b"\0")
    return f"sha256:{digest.hexdigest()}"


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
        "non_finite_count": 0,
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
        "non_finite_count": sum(
            int(value["non_finite_count"]) for value in statistics
        ),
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


def validate_gripper_raw_range(processor: Any) -> tuple[float, float]:
    """Require the raw gripper normalization endpoints used by v1 metrics."""

    low, high = denormalize_action_pair(
        processor=processor,
        pred_normalized=torch.full((1, ACTION_DIM), -1.0),
        target_normalized=torch.full((1, ACTION_DIM), 1.0),
        proprio_normalized=torch.zeros(1, 8),
    )
    lower = float(low[0, 6].item())
    upper = float(high[0, 6].item())
    if not (
        math.isclose(lower, 0.0, rel_tol=0.0, abs_tol=1e-6)
        and math.isclose(upper, 1.0, rel_tol=0.0, abs_tol=1e-6)
    ):
        raise ValueError(
            "gripper raw range must be [0,1] for the v1 threshold, "
            f"got [{lower},{upper}]"
        )
    return lower, upper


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


def partition_manifest_rows(
    rows: Sequence[dict[str, Any]],
    *,
    rank: int,
    world_size: int,
) -> list[dict[str, Any]]:
    """Assign manifest rows by stable strided rank partitioning."""

    if (
        not isinstance(world_size, int)
        or isinstance(world_size, bool)
        or world_size <= 0
    ):
        raise ValueError("world_size must be a positive integer")
    if (
        not isinstance(rank, int)
        or isinstance(rank, bool)
        or rank < 0
        or rank >= world_size
    ):
        raise ValueError("rank must satisfy 0 <= rank < world_size")
    return [dict(row) for row in rows[rank::world_size]]


def build_infer_kwargs(
    sample: dict[str, Any],
    *,
    flow_seed: int,
) -> dict[str, Any]:
    """Build the fixed P1 H3 inference contract without target action input."""

    video = sample.get("video")
    action = sample.get("action")
    proprio = sample.get("proprio")
    prompt_embeds = sample.get("prompt_embeds")
    prompt_token_tags = sample.get("prompt_token_tags")
    prompt_attention_mask = sample.get("prompt_attention_mask")
    if not isinstance(video, torch.Tensor) or tuple(video.shape) != (
        3,
        5,
        224,
        448,
    ):
        raise ValueError("video must be [3,5,224,448]")
    if not isinstance(action, torch.Tensor) or tuple(action.shape) != (32, 7):
        raise ValueError("action must be [32,7]")
    if not isinstance(proprio, torch.Tensor) or tuple(proprio.shape) != (32, 8):
        raise ValueError("proprio must be [32,8]")
    if (
        not isinstance(prompt_embeds, torch.Tensor)
        or prompt_embeds.ndim != 2
        or prompt_embeds.shape[1] != 5376
        or prompt_embeds.shape[0] <= 0
    ):
        raise ValueError("schema-5 prompt_embeds must be [L,5376]")
    token_count = int(prompt_embeds.shape[0])
    if (
        not isinstance(prompt_token_tags, torch.Tensor)
        or tuple(prompt_token_tags.shape) != (token_count,)
    ):
        raise ValueError("prompt_token_tags must be [L] matching prompt_embeds")
    if (
        not isinstance(prompt_attention_mask, torch.Tensor)
        or tuple(prompt_attention_mask.shape) != (token_count,)
    ):
        raise ValueError(
            "prompt_attention_mask must be [L] matching prompt_embeds"
        )
    proprio_dim_is_pad = sample.get("proprio_dim_is_pad")
    if proprio_dim_is_pad is not None and (
        not isinstance(proprio_dim_is_pad, torch.Tensor)
        or tuple(proprio_dim_is_pad.shape) != (8,)
    ):
        raise ValueError("proprio_dim_is_pad must be [8] when provided")
    if (
        not isinstance(flow_seed, int)
        or isinstance(flow_seed, bool)
        or flow_seed < 0
    ):
        raise ValueError("flow_seed must be a non-negative integer")

    return {
        "prompt": None,
        "input_image": video[:, 0],
        "num_video_frames": 5,
        "action_horizon": 32,
        "proprio": proprio[0],
        "proprio_dim_is_pad": proprio_dim_is_pad,
        "prompt_embeds": prompt_embeds,
        "prompt_token_tags": prompt_token_tags,
        "prompt_attention_mask": prompt_attention_mask,
        "num_inference_steps": 10,
        "seed": flow_seed,
        "rand_device": "cpu",
        "decode_video": False,
    }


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
                payload_sha256 = _validate_sha256(
                    row.get("condition_cache_payload_sha256"),
                    field="candidate condition_cache_payload_sha256",
                )
                sample_fingerprint = _validate_sha256(
                    row.get("sample_fingerprint"),
                    field="candidate sample_fingerprint",
                )
                selected.append(
                    {
                        "dataset_index": int(row["dataset_index"]),
                        "suite": suite,
                        "task": task,
                        "condition_cache_key": cache_key,
                        "condition_cache_payload_sha256": payload_sha256,
                        "sample_fingerprint": sample_fingerprint,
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


def cache_inventory_fingerprint(cache_dir: str | Path) -> str:
    """Fingerprint the current cache directory inventory without reading payloads."""

    cache_dir = Path(cache_dir).expanduser().resolve()
    if not cache_dir.is_dir():
        raise FileNotFoundError(f"cache inventory directory not found: {cache_dir}")
    records = []
    with os.scandir(cache_dir) as iterator:
        for entry in iterator:
            stat = entry.stat(follow_symlinks=False)
            if entry.is_file(follow_symlinks=False):
                kind = "file"
            elif entry.is_symlink():
                kind = f"symlink:{os.readlink(entry.path)}"
            elif entry.is_dir(follow_symlinks=False):
                kind = "directory"
            else:
                kind = "other"
            records.append(
                (entry.name, kind, int(stat.st_size), int(stat.st_mtime_ns))
            )
    digest = hashlib.sha256(b"fastwam-h3-cache-inventory-v1\0")
    for record in sorted(records):
        digest.update(
            json.dumps(record, separators=(",", ":"), ensure_ascii=False).encode(
                "utf-8"
            )
        )
        digest.update(b"\0")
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
    expected_dataset_fingerprint: str,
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
    dataset_fingerprint = _validate_sha256(
        payload.get("dataset_fingerprint"),
        field="dataset_fingerprint",
    )
    if stats_sha != expected_dataset_stats_sha256:
        raise ValueError("sample manifest dataset stats identity does not match")
    if condition_fingerprint != expected_condition_manifest_fingerprint:
        raise ValueError("sample manifest condition manifest identity does not match")
    if dataset_fingerprint != expected_dataset_fingerprint:
        raise ValueError("sample manifest dataset identity does not match")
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
        _validate_sha256(
            row.get("condition_cache_payload_sha256"),
            field=f"sample manifest row {position} condition_cache_payload_sha256",
        )
        _validate_sha256(
            row.get("sample_fingerprint"),
            field=f"sample manifest row {position} sample_fingerprint",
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


def _formal_audit_passed(
    audit: dict[str, Any] | None,
    *,
    condition_cache_dir: Path | None,
    condition_manifest_fingerprint: str | None,
    condition_inventory_fingerprint: str | None,
) -> bool:
    if not isinstance(audit, dict):
        return False
    if (
        condition_cache_dir is None
        or condition_manifest_fingerprint is None
        or condition_inventory_fingerprint is None
    ):
        return False
    try:
        audited_cache_dir = Path(str(audit.get("cache_dir"))).expanduser().resolve()
    except (TypeError, ValueError):
        return False
    manifest = audit.get("manifest")
    return (
        audit.get("schema_version") == 3
        and audit.get("passed") is True
        and audit.get("formal_cache_gate_passed") is True
        and audit.get("formal_gate_passed") is True
        and audit.get("complete_file_audit") is True
        and audit.get("complete_reference_audit") is True
        and audit.get("dataset_reference_audit_enabled") is True
        and audit.get("strict_getter_used") is True
        and audit.get("dataset_length") == 277713
        and audit.get("expected_sample_count") == 277713
        and audit.get("audited_sample_count") == 277713
        and audit.get("replacement_count") == 0
        and audit.get("strict_lower_fetch_error_count") == 0
        and audit.get("orphan_cache_file_count") == 0
        and audit.get("file_errors") == []
        and audit.get("reference_errors") == []
        and audit.get("missing_referenced_files") == []
        and audit.get("foreign_cache_files") == []
        and audited_cache_dir == Path(condition_cache_dir).expanduser().resolve()
        and isinstance(manifest, dict)
        and manifest.get("manifest_fingerprint")
        == condition_manifest_fingerprint
        and audit.get("cache_inventory_fingerprint")
        == condition_inventory_fingerprint
    )


def validate_eval_mode(
    *,
    mode: str,
    checkpoint_path: Path | None,
    sample_count: int,
    git_dirty: bool,
    condition_audit: dict[str, Any] | None,
    condition_cache_dir: Path | None = None,
    condition_manifest_fingerprint: str | None = None,
    condition_inventory_fingerprint: str | None = None,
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
    if not _formal_audit_passed(
        condition_audit,
        condition_cache_dir=condition_cache_dir,
        condition_manifest_fingerprint=condition_manifest_fingerprint,
        condition_inventory_fingerprint=condition_inventory_fingerprint,
    ):
        raise ValueError("formal evaluation requires a full schema-5 cache audit")
    return False, []


def checkpoint_metadata(
    path: str | Path,
    payload: dict[str, Any],
    *,
    file_sha256: str | None = None,
) -> dict[str, Any]:
    """Describe the exact checkpoint bytes and Scheme-A identity."""

    path = Path(path).expanduser().resolve()
    return {
        "path": str(path),
        "size_bytes": int(path.stat().st_size),
        "sha256": sha256_file(path) if file_sha256 is None else file_sha256,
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


def build_dataset_identity(
    dataset_names: Sequence[str],
    dataset_lengths: Sequence[int],
) -> dict[str, Any]:
    """Fingerprint LIBERO metadata and concatenated lengths without path coupling."""

    if len(dataset_names) != len(dataset_lengths) or not dataset_names:
        raise ValueError("dataset names and lengths must be non-empty and aligned")
    metadata_names = (
        "info.json",
        "tasks.jsonl",
        "episodes.jsonl",
        "episodes_stats.jsonl",
    )
    datasets = []
    stable_records = []
    for name, length in zip(dataset_names, dataset_lengths, strict=True):
        if not isinstance(length, int) or isinstance(length, bool) or length <= 0:
            raise ValueError("dataset lengths must be positive integers")
        directory = Path(name).expanduser().resolve()
        suite = suite_name_from_dataset_dir(directory)
        metadata = {}
        for metadata_name in metadata_names:
            path = directory / "meta" / metadata_name
            if not path.is_file():
                raise FileNotFoundError(f"LIBERO metadata file not found: {path}")
            metadata[f"meta/{metadata_name}"] = sha256_file(path)
        stable = {
            "suite": suite,
            "directory_name": directory.name,
            "length": length,
            "metadata_sha256": metadata,
        }
        stable_records.append(stable)
        datasets.append({"path": str(directory), **stable})
    encoded = json.dumps(
        stable_records,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return {
        "fingerprint": f"sha256:{hashlib.sha256(encoded).hexdigest()}",
        "datasets": datasets,
    }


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
    """Require the ordered v1 4-suite x 10-task x 10-sample protocol."""

    if len(rows) != 400:
        raise ValueError(f"formal manifest must contain 400 rows, got {len(rows)}")
    indices = [row.get("dataset_index") for row in rows]
    if len(indices) != len(set(indices)):
        raise ValueError("formal manifest dataset indices must be unique")

    position = 0
    for suite_id, suite in enumerate(FORMAL_SUITE_ORDER):
        suite_rows = list(rows[position : position + 100])
        if len(suite_rows) != 100 or any(
            row.get("suite") != suite for row in suite_rows
        ):
            raise ValueError(
                "formal manifest protocol requires contiguous suites in stable order"
            )
        tasks = sorted({row.get("task") for row in suite_rows})
        if len(tasks) != 10 or any(
            not isinstance(task, str) or not task for task in tasks
        ):
            raise ValueError(
                "formal manifest protocol requires 10 named tasks per suite"
            )
        for task_id, task in enumerate(tasks):
            task_rows = suite_rows[task_id * 10 : (task_id + 1) * 10]
            if any(row.get("task") != task for row in task_rows):
                raise ValueError(
                    "formal manifest protocol requires contiguous tasks in stable order"
                )
            observed_digests = []
            for sample_id, row in enumerate(task_rows):
                expected_digest = _selection_digest(row)
                if row.get("selection_digest") != expected_digest:
                    raise ValueError(
                        "formal manifest protocol selection digest does not match"
                    )
                expected_seed = flow_seed_for_position(
                    suite_id,
                    task_id,
                    sample_id,
                )
                if row.get("flow_seed") != expected_seed:
                    raise ValueError(
                        "formal manifest protocol flow seed does not match position"
                    )
                observed_digests.append(expected_digest)
            if observed_digests != sorted(observed_digests):
                raise ValueError(
                    "formal manifest protocol requires digest-sorted task samples"
                )
        position += 100


def validate_formal_manifest_protocol(
    rows: Sequence[dict[str, Any]],
    *,
    manifest_sha256: str,
    pinned_manifest_sha256: str | None,
) -> None:
    """Require the exact code-pinned formal manifest and its v1 layout."""

    manifest_sha256 = _validate_sha256(
        manifest_sha256,
        field="formal manifest sha256",
    )
    if pinned_manifest_sha256 is None:
        raise ValueError(
            "formal manifest is not pinned in evaluator code; generate, review, "
            "commit, and pin the 400-row manifest first"
        )
    pinned_manifest_sha256 = _validate_sha256(
        pinned_manifest_sha256,
        field="pinned formal manifest sha256",
    )
    if manifest_sha256 != pinned_manifest_sha256:
        raise ValueError("formal evaluation requires the committed formal manifest")
    validate_formal_manifest_layout(rows)


def ensure_fresh_output_directory(path: str | Path) -> Path:
    """Create an output directory and reject any pre-existing contents."""

    path = Path(path).expanduser().resolve()
    path.mkdir(parents=True, exist_ok=True)
    existing = sorted(entry.name for entry in path.iterdir())
    if existing:
        raise FileExistsError(
            f"output directory is not empty: {path}; existing={existing[:10]}"
        )
    return path


def _summary_scalars(summary: dict[str, Any]) -> dict[str, float | int | None]:
    return {
        "non_finite_count": summary["non_finite_count"],
        "action_mae_normalized": summary["normalized"]["mae"],
        "action_mse_normalized": summary["normalized"]["mse"],
        "action_rmse_normalized": summary["normalized"]["rmse"],
        "action_mae_raw": summary["raw"]["overall"]["mae"],
        "action_mse_raw": summary["raw"]["overall"]["mse"],
        "action_rmse_raw": summary["raw"]["overall"]["rmse"],
        "translation_mae_raw": summary["raw"]["translation"]["mae"],
        "translation_mse_raw": summary["raw"]["translation"]["mse"],
        "translation_rmse_raw": summary["raw"]["translation"]["rmse"],
        "rotation_mae_raw": summary["raw"]["rotation"]["mae"],
        "rotation_mse_raw": summary["raw"]["rotation"]["mse"],
        "rotation_rmse_raw": summary["raw"]["rotation"]["rmse"],
        "gripper_mae_raw": summary["raw"]["gripper"]["mae"],
        "gripper_mse_raw": summary["raw"]["gripper"]["mse"],
        "gripper_rmse_raw": summary["raw"]["gripper"]["rmse"],
        "direction_accuracy": summary["direction"]["overall"]["accuracy"],
        "direction_support": summary["direction"]["overall"]["support"],
        "translation_direction_accuracy": summary["direction"]["translation"][
            "accuracy"
        ],
        "translation_direction_support": summary["direction"]["translation"][
            "support"
        ],
        "rotation_direction_accuracy": summary["direction"]["rotation"][
            "accuracy"
        ],
        "rotation_direction_support": summary["direction"]["rotation"]["support"],
        "gripper_accuracy": summary["gripper"]["accuracy"],
        "gripper_support": summary["gripper"]["support"],
        "gripper_open_accuracy": summary["gripper"]["open_accuracy"],
        "gripper_open_support": summary["gripper"]["open_support"],
        "gripper_close_accuracy": summary["gripper"]["close_accuracy"],
        "gripper_close_support": summary["gripper"]["close_support"],
        "normalized_out_of_range_rate": summary["range"]["rate"],
    }


def _macro_task_scalars(
    task_summaries: Sequence[dict[str, Any]],
) -> dict[str, float | int | None]:
    scalars = [_summary_scalars(summary) for summary in task_summaries]
    result: dict[str, float | int | None] = {
        "task_count": len(scalars),
        "non_finite_count": sum(
            int(value["non_finite_count"]) for value in scalars
        ),
    }
    for key in scalars[0]:
        if key == "non_finite_count" or key.endswith("_support"):
            continue
        values = [value[key] for value in scalars if value[key] is not None]
        result[key] = (
            None
            if not values
            else sum(float(value) for value in values) / len(values)
        )
    return result


def merge_worker_payloads(
    worker_payloads: Sequence[dict[str, Any]],
    *,
    manifest_rows: Sequence[dict[str, Any]],
    expected_world_size: int,
    expected_contract_fingerprint: str,
) -> dict[str, Any]:
    """Validate rank shards and recompute all aggregates in manifest order."""

    if len(worker_payloads) != expected_world_size:
        raise ValueError(
            f"expected {expected_world_size} worker payloads, got {len(worker_payloads)}"
        )
    ranks: set[int] = set()
    samples_by_index: dict[int, dict[str, Any]] = {}
    for payload in worker_payloads:
        rank = payload.get("rank")
        if (
            payload.get("schema_version") != 1
            or payload.get("world_size") != expected_world_size
            or not isinstance(rank, int)
            or isinstance(rank, bool)
            or rank < 0
            or rank >= expected_world_size
        ):
            raise ValueError("worker shard metadata is incompatible")
        if payload.get("contract_fingerprint") != expected_contract_fingerprint:
            raise ValueError("worker contract fingerprint does not match")
        if rank in ranks:
            raise ValueError(f"duplicate worker rank: {rank}")
        ranks.add(rank)
        samples = payload.get("samples")
        if not isinstance(samples, list):
            raise ValueError("worker samples must be a list")
        for sample in samples:
            if not isinstance(sample, dict):
                raise ValueError("worker sample must be an object")
            dataset_index = sample.get("dataset_index")
            if dataset_index in samples_by_index:
                raise ValueError(f"duplicate dataset index: {dataset_index}")
            samples_by_index[dataset_index] = dict(sample)
    if ranks != set(range(expected_world_size)):
        raise ValueError("worker rank set is incomplete")

    manifest_indices = [row.get("dataset_index") for row in manifest_rows]
    missing = set(manifest_indices) - set(samples_by_index)
    extra = set(samples_by_index) - set(manifest_indices)
    if missing:
        raise ValueError(f"missing dataset indices: {sorted(missing)}")
    if extra:
        raise ValueError(f"unexpected dataset indices: {sorted(extra)}")

    ordered_samples: list[dict[str, Any]] = []
    statistics: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    for manifest_row in manifest_rows:
        dataset_index = int(manifest_row["dataset_index"])
        sample = samples_by_index[dataset_index]
        for field in (
            "suite",
            "task",
            "flow_seed",
            "condition_cache_key",
            "condition_cache_payload_sha256",
            "sample_fingerprint",
        ):
            if sample.get(field) != manifest_row.get(field):
                raise ValueError(
                    f"worker sample {dataset_index} {field} does not match manifest"
                )
        tensors = {
            field: sample.get(field)
            for field in (
                "pred_normalized",
                "target_normalized",
                "pred_raw",
                "target_raw",
                "valid_mask",
            )
        }
        if any(
            not isinstance(value, torch.Tensor) or tuple(value.shape) != (32, 7)
            for value in tensors.values()
        ):
            raise ValueError(
                f"worker sample {dataset_index} action tensors must be [32,7]"
            )
        sample_statistics = compute_sample_statistics(**tensors)
        statistics.append(sample_statistics)
        sample["statistics"] = sample_statistics
        ordered_samples.append(sample)
        sample_summary = summarize_statistics([sample_statistics])
        row = {
            "dataset_index": dataset_index,
            "requested_dataset_index": sample.get(
                "requested_dataset_index", dataset_index
            ),
            "resolved_dataset_index": sample.get(
                "resolved_dataset_index", dataset_index
            ),
            "suite": sample["suite"],
            "task": sample["task"],
            "flow_seed": sample["flow_seed"],
            "condition_cache_key": sample["condition_cache_key"],
            "condition_cache_payload_sha256": sample[
                "condition_cache_payload_sha256"
            ],
            "sample_fingerprint": sample["sample_fingerprint"],
            **_summary_scalars(sample_summary),
        }
        for field in (
            "inference_wall_seconds",
            "peak_allocated_gib",
            "peak_reserved_gib",
        ):
            value = sample.get(field)
            if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(f"worker sample {dataset_index} {field} is invalid")
            row[field] = float(value)
        rows.append(row)

    grouped_tasks: dict[tuple[str, str], list[dict[str, Any]]] = {}
    grouped_suites: dict[str, list[dict[str, Any]]] = {}
    for sample, sample_statistics in zip(
        ordered_samples,
        statistics,
        strict=True,
    ):
        grouped_tasks.setdefault(
            (str(sample["suite"]), str(sample["task"])), []
        ).append(sample_statistics)
        grouped_suites.setdefault(str(sample["suite"]), []).append(sample_statistics)
    task_summaries = {
        f"{suite}/{task}": summarize_statistics(values)
        for (suite, task), values in grouped_tasks.items()
    }
    suite_summaries = {
        suite: summarize_statistics(values)
        for suite, values in grouped_suites.items()
    }
    pooled = summarize_statistics(statistics)
    summary = {
        "non_finite_count": pooled["non_finite_count"],
        "pooled_overall": pooled,
        "macro_task": _macro_task_scalars(list(task_summaries.values())),
        "by_suite": suite_summaries,
        "by_task": task_summaries,
        "by_horizon": pooled["by_horizon"],
        "by_dimension": pooled["by_dimension"],
    }
    return {
        "samples": ordered_samples,
        "rows": rows,
        "summary": summary,
    }


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{uuid.uuid4().hex}")
    try:
        temporary.write_text(text, encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _contract_text(contract: dict[str, Any]) -> str:
    lines = []
    for key, value in contract.items():
        if "\n" in str(key) or "\n" in str(value):
            raise ValueError("evaluation contract keys and values must be one line")
        if isinstance(value, bool):
            value = str(value).lower()
        lines.append(f"{key}={value}")
    return "\n".join(lines) + "\n"


def write_evaluation_outputs(
    output_dir: str | Path,
    *,
    merged: dict[str, Any],
    report_metadata: dict[str, Any],
    contract: dict[str, Any],
) -> None:
    """Atomically write the final strict report, sample CSV, and contract."""

    required_metadata = (
        "formal",
        "formal_blockers",
        "provenance",
        "contract",
        "checkpoint",
        "dataset",
        "condition_cache",
        "runtime",
    )
    if any(key not in report_metadata for key in required_metadata):
        raise ValueError("report metadata is incomplete")
    if report_metadata["contract"] != contract:
        raise ValueError("report contract does not match EVAL_CONTRACT")
    report = {
        "schema_version": 1,
        "evaluation": "h3-offline-action-chunk-v1",
        **report_metadata,
        "summary": merged["summary"],
    }
    try:
        report_text = json.dumps(
            report,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        ) + "\n"
    except (TypeError, ValueError) as error:
        raise ValueError("evaluation report is not strict JSON") from error

    rows = []
    mode = report_metadata["contract"].get("mode")
    checkpoint_step = report_metadata["checkpoint"].get("step")
    for value in merged["rows"]:
        rows.append(
            {
                "mode": mode,
                "checkpoint_step": checkpoint_step,
                **value,
            }
        )
    fieldnames = (
        list(rows[0])
        if rows
        else ["mode", "checkpoint_step", "dataset_index", "suite", "task"]
    )
    csv_buffer = io.StringIO(newline="")
    writer = csv.DictWriter(csv_buffer, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)
    contract_text = _contract_text(contract)

    output_dir = Path(output_dir).expanduser()
    _atomic_write_text(output_dir / "EVAL_CONTRACT.txt", contract_text)
    _atomic_write_text(output_dir / "rows.csv", csv_buffer.getvalue())
    _atomic_write_text(output_dir / "report.json", report_text)
