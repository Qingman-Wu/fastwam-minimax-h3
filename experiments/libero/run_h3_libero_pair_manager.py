"""Four-pair launcher and formal aggregator for H3 LIBERO evaluation."""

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

from experiments.libero.eval_runtime_utils import atomic_write_json
from experiments.libero.h3_eval_contract import (
    build_formal_summary,
    validate_task_result,
    verify_artifact,
)


FORMAL_SUITES = (
    "libero_spatial",
    "libero_object",
    "libero_goal",
    "libero_10",
)
FORMAL_GPU_PAIRS = ((0, 1), (2, 3), (4, 5), (6, 7))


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
        *[str(value) for value in extra_overrides],
    ]
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = f"{qwen_gpu},{h3_gpu}"
    return command, environment


def _resolve_dataset_stats_path(cfg: DictConfig, checkpoint_path: Path) -> Path:
    explicit = cfg.EVALUATION.get("dataset_stats_path")
    candidates = []
    if explicit:
        candidates.append(
            Path(os.path.expanduser(os.path.expandvars(str(explicit))))
        )
    candidates.extend(parent / "dataset_stats.json" for parent in list(checkpoint_path.parents)[:4])
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        "dataset_stats.json was not found; pass EVALUATION.dataset_stats_path=/path/to/dataset_stats.json"
    )


def _git_commit() -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True
    ).strip()


def _normalise_pairs(raw_pairs: Sequence[Sequence[int]]) -> tuple[tuple[int, int], ...]:
    pairs: list[tuple[int, int]] = []
    used: set[int] = set()
    for index, raw_pair in enumerate(raw_pairs):
        if len(raw_pair) != 2:
            raise ValueError(f"gpu_pairs[{index}] must contain exactly two GPU ids")
        pair = (int(raw_pair[0]), int(raw_pair[1]))
        if pair[0] == pair[1] or pair[0] in used or pair[1] in used:
            raise ValueError(f"gpu_pairs must contain distinct, non-overlapping ids: {pair}")
        used.update(pair)
        pairs.append(pair)
    if not pairs:
        raise ValueError("at least one GPU pair is required")
    return tuple(pairs)


def _validate_protocol(cfg: DictConfig, suites: tuple[str, ...], pairs: tuple[tuple[int, int], ...]) -> None:
    mode = str(cfg.EVALUATION.get("mode", "formal"))
    if mode not in {"formal", "smoke"}:
        raise ValueError("EVALUATION.mode must be formal or smoke")
    if mode == "formal":
        observed = {
            "suites": suites,
            "tasks_per_suite": int(cfg.MULTIRUN.tasks_per_suite),
            "trials": int(cfg.EVALUATION.num_trials),
            "pairs": pairs,
            "wait": int(cfg.EVALUATION.num_steps_wait),
            "replan": int(cfg.EVALUATION.replan_steps),
            "action_horizon": int(cfg.EVALUATION.action_horizon),
            "binarize_gripper": bool(cfg.EVALUATION.binarize_gripper),
        }
        expected = {
            "suites": FORMAL_SUITES,
            "tasks_per_suite": 10,
            "trials": 50,
            "pairs": FORMAL_GPU_PAIRS,
            "wait": 30,
            "replan": 10,
            "action_horizon": 32,
            "binarize_gripper": True,
        }
        if observed != expected:
            raise ValueError(f"formal protocol mismatch: expected {expected}, got {observed}")


def _worker_overrides(cfg: DictConfig) -> list[str]:
    return [
        f"EVALUATION.mode={cfg.EVALUATION.mode}",
        f"EVALUATION.num_trials={int(cfg.EVALUATION.num_trials)}",
        f"EVALUATION.num_steps_wait={int(cfg.EVALUATION.num_steps_wait)}",
        f"EVALUATION.replan_steps={int(cfg.EVALUATION.replan_steps)}",
        f"EVALUATION.action_horizon={int(cfg.EVALUATION.action_horizon)}",
        f"EVALUATION.binarize_gripper={str(bool(cfg.EVALUATION.binarize_gripper)).lower()}",
        f"EVALUATION.expected_checkpoint_sha256={cfg.EVALUATION.expected_checkpoint_sha256}",
        f"EVALUATION.expected_dataset_stats_sha256={cfg.EVALUATION.expected_dataset_stats_sha256}",
        f"model.model_path={cfg.model.model_path}",
        f"mixed_precision={cfg.mixed_precision}",
        f"seed={cfg.seed}",
    ]


def _run_workers(
    *,
    assignments: Sequence[Sequence[tuple[str, int]]],
    pairs: Sequence[tuple[int, int]],
    output_dir: Path,
    checkpoint_path: Path,
    dataset_stats_path: Path,
    extra_overrides: Sequence[str],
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
            [{"suite": suite, "task_id": task_id} for suite, task_id in assignment],
        )
        command, environment = build_worker_command(
            python_executable=sys.executable,
            assignment_path=assignment_path,
            physical_pair=pair,
            checkpoint_path=checkpoint_path,
            dataset_stats_path=dataset_stats_path,
            output_dir=output_dir,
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
    atomic_write_json(path, contract)


@hydra.main(
    version_base="1.3",
    config_path="../../configs",
    config_name="sim_libero_h3_closed_loop.yaml",
)
def main(cfg: DictConfig) -> None:
    checkpoint_path = Path(
        os.path.expanduser(os.path.expandvars(str(cfg.ckpt)))
    ).resolve()
    dataset_stats_path = _resolve_dataset_stats_path(cfg, checkpoint_path)
    checkpoint_sha = verify_artifact(
        checkpoint_path,
        str(cfg.EVALUATION.expected_checkpoint_sha256),
        "checkpoint",
    )
    stats_sha = verify_artifact(
        dataset_stats_path,
        str(cfg.EVALUATION.expected_dataset_stats_sha256),
        "dataset stats",
    )
    suites = tuple(str(value) for value in cfg.MULTIRUN.task_suite_names)
    pairs = _normalise_pairs(cfg.MULTIRUN.gpu_pairs)
    _validate_protocol(cfg, suites, pairs)
    output_dir = Path(str(cfg.EVALUATION.output_dir)).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    contract = {
        "mode": str(cfg.EVALUATION.mode),
        "code_commit": _git_commit(),
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": checkpoint_sha,
        "dataset_stats_path": str(dataset_stats_path),
        "dataset_stats_sha256": stats_sha,
        "suites": list(suites),
        "tasks_per_suite": int(cfg.MULTIRUN.tasks_per_suite),
        "trials_per_task": int(cfg.EVALUATION.num_trials),
        "gpu_pairs": [list(pair) for pair in pairs],
        "seed": None if cfg.get("seed") is None else int(cfg.seed),
        "num_steps_wait": int(cfg.EVALUATION.num_steps_wait),
        "replan_steps": int(cfg.EVALUATION.replan_steps),
        "action_horizon": int(cfg.EVALUATION.action_horizon),
        "max_steps": {"default": 400, "libero_10": 700},
        "binarize_gripper": bool(cfg.EVALUATION.binarize_gripper),
    }
    _write_or_validate_contract(output_dir / "run_contract.json", contract)
    OmegaConf.save(cfg, output_dir / "resolved_config.yaml", resolve=True)

    tasks = build_task_list(suites, int(cfg.MULTIRUN.tasks_per_suite))
    pending, complete = filter_pending_tasks(
        tasks,
        output_dir=output_dir,
        expected_trials=int(cfg.EVALUATION.num_trials),
    )
    print(f"Resume preflight: {len(complete)} complete, {len(pending)} pending")
    assignments = distribute_tasks(pending, len(pairs))
    _run_workers(
        assignments=assignments,
        pairs=pairs,
        output_dir=output_dir,
        checkpoint_path=checkpoint_path,
        dataset_stats_path=dataset_stats_path,
        extra_overrides=_worker_overrides(cfg),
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
    )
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
