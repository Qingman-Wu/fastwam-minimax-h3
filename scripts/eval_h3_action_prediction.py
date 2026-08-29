"""Run deterministic cache-backed H3 offline action-chunk evaluation."""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import time
import uuid
from pathlib import Path
from typing import Any

import hydra
import torch
import torch.distributed as dist
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from fastwam.datasets.h3_condition_cache import (
    H3_REFINED_CACHE_SCHEMA_VERSION,
    H3_REFINED_CACHE_SUFFIX,
    _load_cache_manifest,
    h3_condition_cache_path,
)
from fastwam.evaluation.h3_action_prediction import (
    PINNED_FORMAL_MANIFEST_SHA256,
    SELECTION_PROTOCOL,
    TRAINING_SOURCE_COMMIT,
    build_action_mask,
    build_dataset_identity,
    build_infer_kwargs,
    cache_inventory_fingerprint,
    checkpoint_metadata,
    denormalize_action_pair,
    ensure_fresh_output_directory,
    git_provenance,
    load_sample_manifest,
    merge_worker_payloads,
    partition_manifest_rows,
    sample_has_padding,
    sample_data_fingerprint,
    seed_cpu_and_device,
    sha256_file,
    validate_eval_mode,
    validate_formal_checkpoint_payload,
    validate_formal_manifest_protocol,
    validate_gripper_raw_range,
    write_evaluation_outputs,
)
from fastwam.runtime import (
    _mixed_precision_to_model_dtype,
    _normalize_mixed_precision,
)
from fastwam.utils.config_resolvers import register_default_resolvers
from fastwam.utils.logging_config import setup_logging


register_default_resolvers()


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{uuid.uuid4().hex}")
    try:
        temporary.write_text(text, encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_torch_save(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{uuid.uuid4().hex}")
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _json_load(path: Path) -> dict[str, Any]:
    def reject_constant(value: str) -> None:
        raise ValueError(f"non-finite JSON constant is forbidden: {value}")

    payload = json.loads(
        path.read_text(encoding="utf-8"),
        parse_constant=reject_constant,
    )
    if not isinstance(payload, dict):
        raise ValueError(f"JSON payload must be an object: {path}")
    return payload


def _contract_fingerprint(contract: dict[str, Any]) -> str:
    encoded = json.dumps(
        contract,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return f"sha256:{hashlib.sha256(encoded).hexdigest()}"


def _contract_text(contract: dict[str, Any]) -> str:
    lines = []
    for key, value in contract.items():
        if isinstance(value, bool):
            value = str(value).lower()
        if "\n" in str(key) or "\n" in str(value):
            raise ValueError("evaluation contract values must be one line")
        lines.append(f"{key}={value}")
    return "\n".join(lines) + "\n"


def _validate_protocol(cfg: DictConfig) -> None:
    if _normalize_mixed_precision(str(cfg.mixed_precision)) != "bf16":
        raise ValueError("H3 action evaluation requires mixed_precision=bf16")
    if bool(cfg.model.get("load_text_encoder", True)):
        raise ValueError("H3 action evaluation requires model.load_text_encoder=false")
    if not bool(cfg.model.get("load_vae", True)):
        raise ValueError("H3 action evaluation requires model.load_vae=true")
    if not math.isclose(float(cfg.model.get("video_fps", 0.0)), 24.0):
        raise ValueError("H3 action evaluation requires model.video_fps=24.0")
    if not math.isclose(float(cfg.model.get("action_fps", 0.0)), 192.0):
        raise ValueError("H3 action evaluation requires model.action_fps=192.0")
    if not math.isclose(
        float(cfg.model.get("keyframe_condition_strength", 0.0)), 0.999
    ):
        raise ValueError(
            "H3 action evaluation requires keyframe_condition_strength=0.999"
        )
    if not math.isclose(float(cfg.model.video_scheduler.infer_shift), 12.0):
        raise ValueError("H3 action evaluation requires video infer shift 12.0")
    if not math.isclose(float(cfg.model.action_scheduler.infer_shift), 5.0):
        raise ValueError("H3 action evaluation requires action infer shift 5.0")
    if cfg.data.train.get("h3_vae_cache_dir") not in (None, ""):
        raise ValueError("H3 action evaluation must not use the H3 VAE cache")


def _dataset_config(
    cfg: DictConfig,
    *,
    stats_path: Path,
    condition_cache_dir: Path,
) -> dict[str, Any]:
    value = OmegaConf.to_container(cfg.data.train, resolve=True)
    if not isinstance(value, dict):
        raise ValueError("data.train must resolve to a dataset config")
    value["pretrained_norm_stats"] = str(stats_path)
    value["h3_condition_cache_dir"] = str(condition_cache_dir)
    value["h3_vae_cache_dir"] = None
    value["skip_padding_as_possible"] = False
    return value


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
        raise FileNotFoundError(f"missing schema-5 condition cache: {path}")
    return path.name.removesuffix(H3_REFINED_CACHE_SUFFIX), sha256_file(path)


def _stack_samples(
    samples: list[dict[str, Any]],
    *,
    rank: int,
    world_size: int,
    contract_fingerprint: str,
) -> dict[str, Any]:
    tensor_fields = (
        "pred_normalized",
        "target_normalized",
        "pred_raw",
        "target_raw",
        "valid_mask",
    )
    payload: dict[str, Any] = {
        "schema_version": 1,
        "rank": rank,
        "world_size": world_size,
        "contract_fingerprint": contract_fingerprint,
        "dataset_indices": torch.tensor(
            [sample["dataset_index"] for sample in samples], dtype=torch.int64
        ),
        "requested_dataset_indices": torch.tensor(
            [sample["requested_dataset_index"] for sample in samples],
            dtype=torch.int64,
        ),
        "resolved_dataset_indices": torch.tensor(
            [sample["resolved_dataset_index"] for sample in samples],
            dtype=torch.int64,
        ),
        "flow_seeds": torch.tensor(
            [sample["flow_seed"] for sample in samples], dtype=torch.int64
        ),
        "suites": [sample["suite"] for sample in samples],
        "tasks": [sample["task"] for sample in samples],
        "condition_cache_keys": [
            sample["condition_cache_key"] for sample in samples
        ],
        "condition_cache_payload_sha256": [
            sample["condition_cache_payload_sha256"] for sample in samples
        ],
        "sample_fingerprints": [
            sample["sample_fingerprint"] for sample in samples
        ],
        "inference_wall_seconds": [
            sample["inference_wall_seconds"] for sample in samples
        ],
        "peak_allocated_gib": [
            sample["peak_allocated_gib"] for sample in samples
        ],
        "peak_reserved_gib": [sample["peak_reserved_gib"] for sample in samples],
    }
    for field in tensor_fields:
        if samples:
            payload[field] = torch.stack([sample[field] for sample in samples])
        else:
            dtype = torch.bool if field == "valid_mask" else torch.float32
            payload[field] = torch.empty((0, 32, 7), dtype=dtype)
    return payload


def _unstack_worker_payload(payload: dict[str, Any]) -> dict[str, Any]:
    count = int(payload["dataset_indices"].numel())
    index_fields = (
        "dataset_indices",
        "requested_dataset_indices",
        "resolved_dataset_indices",
        "flow_seeds",
    )
    if any(int(payload[field].numel()) != count for field in index_fields):
        raise ValueError("prediction shard index metadata lengths are incompatible")
    fields = (
        "suites",
        "tasks",
        "condition_cache_keys",
        "condition_cache_payload_sha256",
        "sample_fingerprints",
        "inference_wall_seconds",
        "peak_allocated_gib",
        "peak_reserved_gib",
    )
    if any(len(payload[field]) != count for field in fields):
        raise ValueError("prediction shard metadata lengths are incompatible")
    tensor_fields = (
        "pred_normalized",
        "target_normalized",
        "pred_raw",
        "target_raw",
        "valid_mask",
    )
    if any(tuple(payload[field].shape) != (count, 32, 7) for field in tensor_fields):
        raise ValueError("prediction shard action tensors must be [N,32,7]")
    samples = []
    for index in range(count):
        samples.append(
            {
                "dataset_index": int(payload["dataset_indices"][index].item()),
                "requested_dataset_index": int(
                    payload["requested_dataset_indices"][index].item()
                ),
                "resolved_dataset_index": int(
                    payload["resolved_dataset_indices"][index].item()
                ),
                "flow_seed": int(payload["flow_seeds"][index].item()),
                "suite": payload["suites"][index],
                "task": payload["tasks"][index],
                "condition_cache_key": payload["condition_cache_keys"][index],
                "condition_cache_payload_sha256": payload[
                    "condition_cache_payload_sha256"
                ][index],
                "sample_fingerprint": payload["sample_fingerprints"][index],
                "inference_wall_seconds": payload["inference_wall_seconds"][index],
                "peak_allocated_gib": payload["peak_allocated_gib"][index],
                "peak_reserved_gib": payload["peak_reserved_gib"][index],
                **{field: payload[field][index] for field in tensor_fields},
            }
        )
    return {
        "schema_version": payload.get("schema_version"),
        "rank": payload.get("rank"),
        "world_size": payload.get("world_size"),
        "contract_fingerprint": payload.get("contract_fingerprint"),
        "samples": samples,
    }


def _distributed_coordinates() -> tuple[int, int, int]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    return rank, world_size, local_rank


def _barrier(world_size: int) -> None:
    if world_size > 1:
        dist.barrier()


@hydra.main(config_path="../configs", config_name="train", version_base="1.3")
def main(cfg: DictConfig) -> None:
    setup_logging()
    rank, world_size, local_rank = _distributed_coordinates()
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("H3 action evaluation requires CUDA")
        device = torch.device(f"cuda:{local_rank}")
        torch.cuda.set_device(device)
        if world_size > 1:
            dist.init_process_group(backend="nccl")
            rank = dist.get_rank()
            world_size = dist.get_world_size()
        _validate_protocol(cfg)

        eval_cfg = cfg.get("action_prediction_eval", {})
        mode = str(eval_cfg.get("mode", "initialization-smoke"))
        expected_sample_count = 400 if mode == "formal" else 8
        output_dir = Path(
            str(
                eval_cfg.get(
                    "output_dir",
                    "artifacts/h3_action_prediction/initialization/run",
                )
            )
        ).expanduser().resolve()
        manifest_path = Path(str(eval_cfg.get("sample_manifest", ""))).expanduser()
        stats_path = Path(
            str(cfg.data.train.get("pretrained_norm_stats", ""))
        ).expanduser().resolve()
        cache_dir = Path(
            str(cfg.data.train.get("h3_condition_cache_dir", ""))
        ).expanduser().resolve()
        if not stats_path.is_file():
            raise FileNotFoundError(f"dataset stats not found: {stats_path}")
        if not cache_dir.is_dir():
            raise FileNotFoundError(f"schema-5 condition cache not found: {cache_dir}")
        condition_manifest = _load_cache_manifest(cache_dir)
        if condition_manifest.get("schema_version") != H3_REFINED_CACHE_SCHEMA_VERSION:
            raise ValueError("H3 action evaluation requires schema-5 condition cache")
        condition_fingerprint = condition_manifest.get("manifest_fingerprint")
        if not isinstance(condition_fingerprint, str):
            raise ValueError("condition cache manifest is missing its fingerprint")
        stats_sha = sha256_file(stats_path)
        condition_inventory_fingerprint = cache_inventory_fingerprint(cache_dir)

        dataset = instantiate(
            _dataset_config(
                cfg,
                stats_path=stats_path,
                condition_cache_dir=cache_dir,
            )
        )
        strict_getter = getattr(dataset, "get_strict", None)
        if not callable(strict_getter):
            raise TypeError("H3 action evaluation requires dataset.get_strict(index)")
        multi_dataset = dataset.lerobot_dataset.multi_dataset
        dataset_names = [str(name) for name in multi_dataset.ds_names]
        dataset_lengths = [
            int(value.num_frames) for value in multi_dataset._datasets
        ]
        if sum(dataset_lengths) != len(dataset):
            raise ValueError(
                "underlying dataset lengths do not match concatenated dataset"
            )
        dataset_identity = build_dataset_identity(dataset_names, dataset_lengths)
        processor = dataset.lerobot_dataset.processor
        gripper_raw_range = validate_gripper_raw_range(processor)

        manifest, manifest_sha = load_sample_manifest(
            manifest_path,
            expected_dataset_stats_sha256=stats_sha,
            expected_condition_manifest_fingerprint=condition_fingerprint,
            expected_dataset_fingerprint=dataset_identity["fingerprint"],
            expected_sample_count=expected_sample_count,
        )
        if mode == "formal":
            validate_formal_manifest_protocol(
                manifest["samples"],
                manifest_sha256=manifest_sha,
                pinned_manifest_sha256=PINNED_FORMAL_MANIFEST_SHA256,
            )
        provenance = git_provenance()

        checkpoint_value = eval_cfg.get("checkpoint_path")
        checkpoint_path = (
            None
            if checkpoint_value in (None, "")
            else Path(str(checkpoint_value)).expanduser().resolve()
        )
        audit_value = eval_cfg.get("condition_audit")
        audit_path = (
            None
            if audit_value in (None, "")
            else Path(str(audit_value)).expanduser().resolve()
        )
        condition_audit = None
        audit_sha = None
        if audit_path is not None:
            if not audit_path.is_file():
                raise FileNotFoundError(f"condition audit not found: {audit_path}")
            condition_audit = _json_load(audit_path)
            audit_sha = sha256_file(audit_path)
        initialization_only, formal_blockers = validate_eval_mode(
            mode=mode,
            checkpoint_path=checkpoint_path,
            sample_count=len(manifest["samples"]),
            git_dirty=bool(provenance["dirty"]),
            condition_audit=condition_audit,
            condition_cache_dir=cache_dir,
            condition_manifest_fingerprint=condition_fingerprint,
            condition_inventory_fingerprint=condition_inventory_fingerprint,
        )
        if mode == "formal":
            training_stats_sha = eval_cfg.get("training_dataset_stats_sha256")
            if training_stats_sha != stats_sha:
                raise ValueError(
                    "formal evaluation requires the exact training dataset stats SHA256"
                )

        model_dtype = _mixed_precision_to_model_dtype("bf16")
        seed_cpu_and_device(int(cfg.seed), device)
        model = instantiate(cfg.model, model_dtype=model_dtype, device=str(device))
        if model.text_conditioner is not None or model.vae is None:
            raise RuntimeError(
                "H3 evaluator model must have text encoder disabled and VAE loaded"
            )
        checkpoint_report: dict[str, Any]
        if checkpoint_path is None:
            action_init = Path(
                str(cfg.model.action_dit_pretrained_path)
            ).expanduser().resolve()
            action_init_sha = sha256_file(action_init)
            checkpoint_report = {
                "initialization_only": True,
                "action_initialization": {
                    "path": str(action_init),
                    "size_bytes": action_init.stat().st_size,
                    "sha256": action_init_sha,
                },
            }
        else:
            checkpoint_payload = model.load_checkpoint(checkpoint_path)
            validate_formal_checkpoint_payload(checkpoint_payload)
            checkpoint_sha = sha256_file(checkpoint_path)
            checkpoint_report = checkpoint_metadata(
                checkpoint_path,
                checkpoint_payload,
                file_sha256=checkpoint_sha,
            )
            del checkpoint_payload
        checkpoint_report["base_h3_fingerprint"] = model.base_h3_fingerprint
        model.eval()

        if checkpoint_path is None:
            evaluated_weights = checkpoint_report["action_initialization"]
            evaluated_weights_kind = "action-initialization"
        else:
            evaluated_weights = checkpoint_report
            evaluated_weights_kind = "scheme-a-checkpoint"
        contract = {
            "evaluation": "h3-offline-action-chunk-v1",
            "mode": mode,
            "training_source_commit": TRAINING_SOURCE_COMMIT,
            "evaluator_commit": provenance["commit"],
            "evaluator_dirty": provenance["dirty"],
            "evaluator_sha256": provenance["evaluator_sha256"],
            "sample_manifest_sha256": manifest_sha,
            "dataset_fingerprint": dataset_identity["fingerprint"],
            "dataset_stats_sha256": stats_sha,
            "condition_manifest_fingerprint": condition_fingerprint,
            "condition_inventory_fingerprint": condition_inventory_fingerprint,
            "condition_audit_sha256": audit_sha,
            "evaluated_weights_kind": evaluated_weights_kind,
            "evaluated_weights_sha256": evaluated_weights["sha256"],
            "evaluated_weights_size_bytes": evaluated_weights["size_bytes"],
            "base_h3_fingerprint": model.base_h3_fingerprint,
            "num_samples": len(manifest["samples"]),
            "num_video_frames": 5,
            "action_horizon": 32,
            "num_inference_steps": 10,
            "flow_seed_protocol": SELECTION_PROTOCOL,
            "mixed_precision": "bf16",
            "load_text_encoder": False,
            "load_vae": True,
            "decode_video": False,
            "rand_device": "cpu",
            "model_initialization_seed": int(cfg.seed),
            "normalization": "min/max-global",
        }
        fingerprint = _contract_fingerprint(contract)
        if rank == 0:
            ensure_fresh_output_directory(output_dir)
            _atomic_write_text(
                output_dir / "EVAL_CONTRACT.txt",
                _contract_text(contract),
            )
        _barrier(world_size)

        local_rows = partition_manifest_rows(
            manifest["samples"],
            rank=rank,
            world_size=world_size,
        )
        local_samples: list[dict[str, Any]] = []
        for manifest_row in local_rows:
            dataset_index = int(manifest_row["dataset_index"])
            try:
                sample = strict_getter(dataset_index)
                if mode == "formal" and sample_has_padding(sample):
                    raise ValueError("formal evaluation sample contains padding")
                if str(sample.get("prompt")) != manifest_row["task"]:
                    raise ValueError("dataset task does not match sample manifest")
                cache_key, cache_payload_sha256 = _cache_identity_for_sample(
                    cache_dir,
                    sample,
                )
                if cache_key != manifest_row["condition_cache_key"]:
                    raise ValueError("condition cache key does not match sample manifest")
                if (
                    cache_payload_sha256
                    != manifest_row["condition_cache_payload_sha256"]
                ):
                    raise ValueError(
                        "condition cache payload does not match sample manifest"
                    )
                runtime_sample_fingerprint = sample_data_fingerprint(sample)
                if runtime_sample_fingerprint != manifest_row["sample_fingerprint"]:
                    raise ValueError("dataset sample does not match sample manifest")
                infer_kwargs = build_infer_kwargs(
                    sample,
                    flow_seed=int(manifest_row["flow_seed"]),
                )
                valid_mask = build_action_mask(
                    sample["action"],
                    action_is_pad=sample.get("action_is_pad"),
                    action_dim_is_pad=sample.get("action_dim_is_pad"),
                ).cpu()
                torch.cuda.reset_peak_memory_stats(device)
                torch.cuda.synchronize(device)
                started = time.perf_counter()
                with torch.random.fork_rng(devices=[device.index]):
                    seed_cpu_and_device(
                        int(manifest_row["flow_seed"]),
                        device,
                    )
                    with torch.autocast(
                        device_type="cuda",
                        dtype=torch.bfloat16,
                        enabled=True,
                    ):
                        output = model.infer_action(**infer_kwargs)
                torch.cuda.synchronize(device)
                wall_seconds = time.perf_counter() - started
                pred_normalized = output.get("action")
                if (
                    not isinstance(pred_normalized, torch.Tensor)
                    or tuple(pred_normalized.shape) != (32, 7)
                    or not bool(torch.isfinite(pred_normalized).all().item())
                ):
                    raise ValueError("H3 action prediction must be finite [32,7]")
                pred_normalized = pred_normalized.detach().cpu().float()
                target_normalized = sample["action"].detach().cpu().float()
                pred_raw, target_raw = denormalize_action_pair(
                    processor=processor,
                    pred_normalized=pred_normalized,
                    target_normalized=target_normalized,
                    proprio_normalized=sample["proprio"].detach().cpu().float(),
                )
                local_samples.append(
                    {
                        **manifest_row,
                        "requested_dataset_index": dataset_index,
                        "resolved_dataset_index": dataset_index,
                        "pred_normalized": pred_normalized,
                        "target_normalized": target_normalized,
                        "pred_raw": pred_raw,
                        "target_raw": target_raw,
                        "valid_mask": valid_mask,
                        "inference_wall_seconds": wall_seconds,
                        "peak_allocated_gib": torch.cuda.max_memory_allocated(device)
                        / (1024**3),
                        "peak_reserved_gib": torch.cuda.max_memory_reserved(device)
                        / (1024**3),
                    }
                )
            except Exception as error:
                raise RuntimeError(
                    f"H3 action evaluation failed at dataset_index={dataset_index}, "
                    f"rank={rank}"
                ) from error

        shard = _stack_samples(
            local_samples,
            rank=rank,
            world_size=world_size,
            contract_fingerprint=fingerprint,
        )
        shard_path = output_dir / f"predictions_rank{rank:02d}.pt"
        _atomic_torch_save(shard_path, shard)
        worker_metadata = {
            "schema_version": 1,
            "rank": rank,
            "world_size": world_size,
            "contract_fingerprint": fingerprint,
            "sample_count": len(local_samples),
            "dataset_indices": [row["dataset_index"] for row in local_samples],
            "requested_dataset_indices": [
                row["requested_dataset_index"] for row in local_samples
            ],
            "resolved_dataset_indices": [
                row["resolved_dataset_index"] for row in local_samples
            ],
            "cuda_device": str(device),
            "cuda_name": torch.cuda.get_device_name(device),
        }
        _atomic_write_text(
            output_dir / f"worker_rank{rank:02d}.json",
            json.dumps(worker_metadata, indent=2, sort_keys=True, allow_nan=False)
            + "\n",
        )
        del model
        torch.cuda.empty_cache()
        _barrier(world_size)

        if rank == 0:
            worker_payloads = []
            worker_reports = []
            for worker_rank in range(world_size):
                loaded = torch.load(
                    output_dir / f"predictions_rank{worker_rank:02d}.pt",
                    map_location="cpu",
                    weights_only=False,
                )
                worker_payloads.append(_unstack_worker_payload(loaded))
                worker_reports.append(
                    _json_load(output_dir / f"worker_rank{worker_rank:02d}.json")
                )
            merged = merge_worker_payloads(
                worker_payloads,
                manifest_rows=manifest["samples"],
                expected_world_size=world_size,
                expected_contract_fingerprint=fingerprint,
            )
            report_metadata = {
                "formal": mode == "formal",
                "formal_blockers": formal_blockers,
                "provenance": provenance,
                "contract": contract,
                "checkpoint": checkpoint_report,
                "dataset": {
                    "stats_path": str(stats_path),
                    "stats_sha256": stats_sha,
                    "sample_manifest_path": str(manifest_path.resolve()),
                    "sample_manifest_sha256": manifest_sha,
                    "sample_count": len(manifest["samples"]),
                    "identity": dataset_identity,
                    "initialization_only": initialization_only,
                    "gripper_raw_range": list(gripper_raw_range),
                },
                "condition_cache": {
                    "path": str(cache_dir),
                    "schema_version": condition_manifest.get("schema_version"),
                    "manifest_fingerprint": condition_fingerprint,
                    "inventory_fingerprint": condition_inventory_fingerprint,
                    "audit_path": None if audit_path is None else str(audit_path),
                    "audit_sha256": audit_sha,
                },
                "runtime": {
                    "world_size": world_size,
                    "workers": worker_reports,
                    "python": platform.python_version(),
                    "torch": torch.__version__,
                    "output_dir": str(output_dir),
                },
            }
            write_evaluation_outputs(
                output_dir,
                merged=merged,
                report_metadata=report_metadata,
                contract=contract,
            )
            print(json.dumps(merged["summary"]["macro_task"], indent=2))
            print(f"Wrote H3 action evaluation to {output_dir}")
        _barrier(world_size)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
