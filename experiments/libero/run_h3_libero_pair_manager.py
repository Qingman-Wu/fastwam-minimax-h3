"""Fail-closed pair launcher and aggregator for Scheme B LIBERO evaluation."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import hydra
from omegaconf import DictConfig, OmegaConf

project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from experiments.libero.eval_runtime_utils import atomic_write_json
from experiments.libero.h3_eval_contract import (
    build_formal_summary,
    contract_sha256,
    inspect_scheme_b_checkpoint,
    sha256_file,
    validate_task_result,
    verify_artifact,
)


FORMAL_SUITES = (
    "libero_spatial",
    "libero_object",
    "libero_goal",
    "libero_10",
)


def build_task_list(
    suites: Sequence[str], tasks_per_suite: int
) -> list[tuple[str, int]]:
    suite_names = tuple(str(suite) for suite in suites)
    if not suite_names or len(set(suite_names)) != len(suite_names):
        raise ValueError("suite names must be non-empty and unique")
    tasks_per_suite = int(tasks_per_suite)
    if tasks_per_suite <= 0:
        raise ValueError("tasks_per_suite must be positive")
    return [
        (suite, task_id)
        for suite in suite_names
        for task_id in range(tasks_per_suite)
    ]


def distribute_tasks(
    tasks: Sequence[tuple[str, int]], pair_count: int
) -> list[list[tuple[str, int]]]:
    pair_count = int(pair_count)
    if pair_count <= 0:
        raise ValueError("pair_count must be positive")
    assignments: list[list[tuple[str, int]]] = [[] for _ in range(pair_count)]
    for index, task in enumerate(tasks):
        assignments[index % pair_count].append(task)
    return assignments


def _task_result_path(output_dir: Path, suite: str, task_id: int) -> Path:
    return Path(output_dir) / suite / f"task{int(task_id)}_results.json"


def filter_pending_tasks(
    tasks: Sequence[tuple[str, int]],
    *,
    output_dir: Path,
    expected_trials: int,
    expected_contract_sha256: str | None = None,
) -> tuple[list[tuple[str, int]], list[Path]]:
    pending: list[tuple[str, int]] = []
    complete: list[Path] = []
    for suite, task_id in tasks:
        path = _task_result_path(output_dir, suite, task_id)
        if not path.is_file():
            pending.append((suite, task_id))
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            validate_task_result(
                payload,
                suite=suite,
                task_id=task_id,
                expected_trials=int(expected_trials),
                expected_contract_sha256=expected_contract_sha256,
            )
        except (OSError, json.JSONDecodeError, ValueError) as error:
            print(f"Invalid result will be rerun: {path}: {error}")
            pending.append((suite, task_id))
            continue
        complete.append(path)
    return pending, complete


def build_worker_command(
    *,
    python_executable: str,
    assignment_path: Path,
    physical_pair: tuple[int, int],
    checkpoint_path: Path,
    dataset_stats_path: Path,
    output_dir: Path,
    manager_config_path: Path,
    run_contract_sha256: str,
    extra_overrides: Sequence[str] = (),
) -> tuple[list[str], dict[str, str]]:
    qwen_gpu, h3_gpu = (int(physical_pair[0]), int(physical_pair[1]))
    command = [
        str(python_executable),
        "experiments/libero/eval_h3_libero_pair_worker.py",
        f"ckpt={checkpoint_path}",
        f"EVALUATION.dataset_stats_path={dataset_stats_path}",
        f"EVALUATION.output_dir={output_dir}",
        "model.text_encoder_device=cuda:0",
        "EVALUATION.device=cuda:1",
        f"WORKER.assignment_path={assignment_path}",
        f"WORKER.physical_qwen_gpu={qwen_gpu}",
        f"WORKER.physical_h3_gpu={h3_gpu}",
        f"WORKER.manager_config_path={manager_config_path}",
        f"WORKER.run_contract_sha256={run_contract_sha256}",
        *[str(value) for value in extra_overrides],
    ]
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = f"{qwen_gpu},{h3_gpu}"
    # robosuite 1.4.1 validates this against the physical ids listed in
    # CUDA_VISIBLE_DEVICES before creating the EGL context.
    environment["MUJOCO_EGL_DEVICE_ID"] = str(qwen_gpu)
    return command, environment


def _resolve_dataset_stats_path(cfg: DictConfig, checkpoint_path: Path) -> Path:
    explicit = cfg.EVALUATION.get("dataset_stats_path")
    candidates: list[Path] = []
    if explicit:
        candidates.append(
            Path(os.path.expanduser(os.path.expandvars(str(explicit))))
        )
    candidates.extend(
        parent / "dataset_stats.json"
        for parent in list(checkpoint_path.parents)[:4]
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        "dataset_stats.json was not found; pass "
        "EVALUATION.dataset_stats_path=/path/to/dataset_stats.json"
    )


def _git_commit() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def _normalise_pairs(
    raw_pairs: Sequence[Sequence[int]],
) -> tuple[tuple[int, int], ...]:
    if raw_pairs is None or len(raw_pairs) == 0:
        raise ValueError("at least one GPU pair is required")
    pairs: list[tuple[int, int]] = []
    used: set[int] = set()
    for index, raw_pair in enumerate(raw_pairs):
        if len(raw_pair) != 2:
            raise ValueError(
                f"GPU pair {index} must contain exactly two integer ids"
            )
        if any(isinstance(value, bool) or not isinstance(value, int) for value in raw_pair):
            raise ValueError(f"GPU pair {index} must contain integer ids")
        pair = (int(raw_pair[0]), int(raw_pair[1]))
        if pair[0] < 0 or pair[1] < 0:
            raise ValueError(f"GPU pair ids must be non-negative: {pair}")
        if pair[0] == pair[1] or pair[0] in used or pair[1] in used:
            raise ValueError(
                f"GPU pairs must contain unique, distinct, disjoint ids: {pair}"
            )
        used.update(pair)
        pairs.append(pair)
    return tuple(pairs)


def _require_sha256(value: Any, label: str) -> str:
    digest = "" if value is None else str(value).strip().lower()
    if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
        raise ValueError(f"{label} SHA256 must contain 64 hexadecimal characters")
    return digest


def _validate_protocol(
    cfg: DictConfig,
    suites: tuple[str, ...],
    pairs: tuple[tuple[int, int], ...],
) -> None:
    mode = str(cfg.EVALUATION.get("mode", "formal"))
    if mode not in {"formal", "smoke"}:
        raise ValueError("EVALUATION.mode must be formal or smoke")
    if not pairs:
        raise ValueError("at least one GPU pair is required")

    observed_policy = {
        "wait": int(cfg.EVALUATION.num_steps_wait),
        "replan": int(cfg.EVALUATION.replan_steps),
        "action_horizon": int(cfg.EVALUATION.action_horizon),
        "binarize_gripper": bool(cfg.EVALUATION.binarize_gripper),
        "use_action_ensembler": bool(cfg.EVALUATION.use_action_ensembler),
        "visualize_future_video": bool(cfg.EVALUATION.visualize_future_video),
        "num_inference_steps": int(cfg.EVALUATION.num_inference_steps),
        "sigma_shift": cfg.EVALUATION.get("sigma_shift"),
        "text_cfg_scale": float(cfg.EVALUATION.text_cfg_scale),
        "negative_prompt": str(cfg.EVALUATION.negative_prompt),
        "rand_device": str(cfg.EVALUATION.rand_device),
        "tiled": bool(cfg.EVALUATION.tiled),
        "num_frames": int(cfg.data.train.num_frames),
        "num_video_frames": int(cfg.data.train.num_video_frames),
        "action_video_freq_ratio": cfg.data.train.get("action_video_freq_ratio"),
        "load_text_encoder": bool(cfg.model.load_text_encoder),
        "load_vae": bool(cfg.model.load_vae),
        "text_encoder_device": str(cfg.model.text_encoder_device),
        "model_device": str(cfg.EVALUATION.device),
    }
    expected_policy = {
        "wait": 30,
        "replan": 10,
        "action_horizon": 32,
        "binarize_gripper": True,
        "use_action_ensembler": False,
        "visualize_future_video": False,
        "num_inference_steps": 10,
        "sigma_shift": None,
        "text_cfg_scale": 1.0,
        "negative_prompt": "",
        "rand_device": "cpu",
        "tiled": False,
        "num_frames": 33,
        "num_video_frames": 22,
        "action_video_freq_ratio": None,
        "load_text_encoder": True,
        "load_vae": True,
        "text_encoder_device": "cuda:0",
        "model_device": "cuda:1",
    }
    if observed_policy != expected_policy:
        raise ValueError(
            f"formal protocol mismatch: expected {expected_policy}, "
            f"got {observed_policy}"
        )

    if mode == "formal":
        if suites != FORMAL_SUITES:
            raise ValueError(
                f"formal protocol mismatch: suites must be {FORMAL_SUITES}, got {suites}"
            )
        if int(cfg.MULTIRUN.tasks_per_suite) != 10 or int(cfg.EVALUATION.num_trials) != 50:
            raise ValueError(
                "formal protocol mismatch: formal evaluation requires "
                "10 tasks per suite and 50 trials per task"
            )
        _require_sha256(
            cfg.EVALUATION.get("expected_checkpoint_sha256"), "checkpoint"
        )
        _require_sha256(
            cfg.EVALUATION.get("expected_dataset_stats_sha256"), "dataset stats"
        )


def _run_workers(
    *,
    assignments: Sequence[Sequence[tuple[str, int]]],
    pairs: Sequence[tuple[int, int]],
    output_dir: Path,
    checkpoint_path: Path,
    dataset_stats_path: Path,
    extra_overrides: Sequence[str],
    manager_config_path: Path,
    run_contract_sha256: str,
) -> None:
    assignment_dir = output_dir / "assignments"
    log_dir = output_dir / "worker_logs"
    assignment_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    running: list[tuple[tuple[int, int], subprocess.Popen, Any]] = []
    for index, (pair, assignment) in enumerate(zip(pairs, assignments)):
        if not assignment:
            continue
        assignment_path = assignment_dir / f"pair{index}.json"
        atomic_write_json(
            assignment_path,
            [
                {"suite": suite, "task_id": task_id}
                for suite, task_id in assignment
            ],
        )
        command, environment = build_worker_command(
            python_executable=sys.executable,
            assignment_path=assignment_path,
            physical_pair=pair,
            checkpoint_path=checkpoint_path,
            dataset_stats_path=dataset_stats_path,
            output_dir=output_dir,
            manager_config_path=manager_config_path,
            run_contract_sha256=run_contract_sha256,
            extra_overrides=extra_overrides,
        )
        log_handle = (log_dir / f"pair{index}.log").open("a", encoding="utf-8")
        process = subprocess.Popen(
            command,
            env=environment,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            text=True,
        )
        running.append((pair, process, log_handle))

    failures = []
    for pair, process, log_handle in running:
        return_code = process.wait()
        log_handle.close()
        if return_code != 0:
            failures.append((pair, return_code))
    if failures:
        raise RuntimeError(f"H3 LIBERO pair workers failed: {failures}")


def _write_or_validate_contract(path: Path, contract: dict[str, Any]) -> None:
    if path.is_file():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing != contract:
            raise ValueError(
                f"output directory contains a mismatched run contract: {path}"
            )
        return
    existing_entries = list(path.parent.iterdir()) if path.parent.is_dir() else []
    if existing_entries:
        raise ValueError(
            "refusing to create a run contract in non-empty output directory: "
            f"{path.parent}"
        )
    atomic_write_json(path, contract)


def _artifact_digest(path: Path, configured: Any, label: str, *, formal: bool) -> str:
    if configured is None and not formal:
        return sha256_file(path)
    expected = _require_sha256(configured, label)
    return verify_artifact(path, expected, label)


@hydra.main(
    version_base="1.3",
    config_path="../../configs",
    config_name="sim_libero_h3_scheme_b_closed_loop.yaml",
)
def main(cfg: DictConfig) -> None:
    if cfg.ckpt is None:
        raise ValueError("ckpt is required for Scheme B LIBERO evaluation")
    checkpoint_path = Path(
        os.path.expanduser(os.path.expandvars(str(cfg.ckpt)))
    ).resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"checkpoint is not a file: {checkpoint_path}")
    dataset_stats_path = _resolve_dataset_stats_path(cfg, checkpoint_path)

    suites = tuple(str(value) for value in cfg.MULTIRUN.task_suite_names)
    pairs = _normalise_pairs(cfg.MULTIRUN.gpu_pairs)
    _validate_protocol(cfg, suites, pairs)
    mode = str(cfg.EVALUATION.mode)
    checkpoint_sha = _artifact_digest(
        checkpoint_path,
        cfg.EVALUATION.get("expected_checkpoint_sha256"),
        "checkpoint",
        formal=mode == "formal",
    )
    stats_sha = _artifact_digest(
        dataset_stats_path,
        cfg.EVALUATION.get("expected_dataset_stats_sha256"),
        "dataset stats",
        formal=mode == "formal",
    )
    checkpoint_metadata = inspect_scheme_b_checkpoint(checkpoint_path)

    git_status = subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=all"], text=True
    ).strip()
    if git_status:
        raise ValueError(
            "Scheme B evaluation requires a clean git worktree; "
            f"found:\n{git_status}"
        )

    output_dir = Path(str(cfg.EVALUATION.output_dir)).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    resolved_config = OmegaConf.to_container(cfg, resolve=True)
    if not isinstance(resolved_config, dict):
        raise ValueError("resolved Hydra configuration must be a mapping")
    contract = {
        "mode": mode,
        "code_commit": _git_commit(),
        "git_dirty": False,
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": checkpoint_sha,
        "dataset_stats_path": str(dataset_stats_path),
        "dataset_stats_sha256": stats_sha,
        "checkpoint_metadata": checkpoint_metadata,
        "suites": list(suites),
        "tasks_per_suite": int(cfg.MULTIRUN.tasks_per_suite),
        "trials_per_task": int(cfg.EVALUATION.num_trials),
        "gpu_pairs": [list(pair) for pair in pairs],
        "seed": None if cfg.get("seed") is None else int(cfg.seed),
        "num_steps_wait": int(cfg.EVALUATION.num_steps_wait),
        "replan_steps": int(cfg.EVALUATION.replan_steps),
        "action_horizon": int(cfg.EVALUATION.action_horizon),
        "num_video_frames": int(cfg.data.train.num_video_frames),
        "max_steps": {"default": 400, "libero_10": 700},
        "binarize_gripper": bool(cfg.EVALUATION.binarize_gripper),
        "num_inference_steps": int(cfg.EVALUATION.num_inference_steps),
        "sigma_shift": cfg.EVALUATION.get("sigma_shift"),
        "text_cfg_scale": float(cfg.EVALUATION.text_cfg_scale),
        "negative_prompt": str(cfg.EVALUATION.negative_prompt),
        "rand_device": str(cfg.EVALUATION.rand_device),
        "tiled": bool(cfg.EVALUATION.tiled),
        "use_action_ensembler": bool(cfg.EVALUATION.use_action_ensembler),
        "visualize_future_video": bool(cfg.EVALUATION.visualize_future_video),
        "model_path": str(cfg.model.model_path),
        "text_encoder_device": str(cfg.model.text_encoder_device),
        "model_device": str(cfg.EVALUATION.device),
        "mixed_precision": str(cfg.mixed_precision),
        "data_num_frames": int(cfg.data.train.num_frames),
        "video_size": [int(value) for value in cfg.data.train.video_size],
        "resolved_config_sha256": contract_sha256(resolved_config),
    }
    run_contract_sha256 = contract_sha256(contract)
    _write_or_validate_contract(output_dir / "run_contract.json", contract)
    resolved_config_path = output_dir / "resolved_config.yaml"
    OmegaConf.save(cfg, resolved_config_path, resolve=True)

    tasks = build_task_list(suites, int(cfg.MULTIRUN.tasks_per_suite))
    pending, complete = filter_pending_tasks(
        tasks,
        output_dir=output_dir,
        expected_trials=int(cfg.EVALUATION.num_trials),
        expected_contract_sha256=run_contract_sha256,
    )
    print(f"Resume preflight: {len(complete)} complete, {len(pending)} pending")
    assignments = distribute_tasks(pending, len(pairs))
    _run_workers(
        assignments=assignments,
        pairs=pairs,
        output_dir=output_dir,
        checkpoint_path=checkpoint_path,
        dataset_stats_path=dataset_stats_path,
        extra_overrides=(),
        manager_config_path=resolved_config_path,
        run_contract_sha256=run_contract_sha256,
    )

    result_paths = [
        _task_result_path(output_dir, suite, task_id) for suite, task_id in tasks
    ]
    summary = build_formal_summary(
        result_paths,
        contract=contract,
        suites=suites,
        tasks_per_suite=int(cfg.MULTIRUN.tasks_per_suite),
        trials_per_task=int(cfg.EVALUATION.num_trials),
        expected_contract_sha256=run_contract_sha256,
    )
    if summary["completeness"].get("complete") is not True:
        raise RuntimeError("evaluation summary is incomplete; refusing publication")
    atomic_write_json(output_dir / "summary.json", summary)
    for suite in suites:
        value = summary["suites"][suite]
        print(
            f"{suite}: {value['successes']}/{value['episodes']} "
            f"({value['success_rate']:.2%})"
        )
    overall = summary["overall"]
    print(
        f"overall: {overall['successes']}/{overall['episodes']} "
        f"({overall['success_rate']:.2%})"
    )


if __name__ == "__main__":
    main()
