"""Long-lived two-GPU worker for Scheme B closed-loop LIBERO evaluation."""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import hydra
from omegaconf import DictConfig, OmegaConf

project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from experiments.libero.eval_runtime_utils import validate_h3_local_device_mapping
from experiments.libero.h3_eval_contract import validate_task_result


def load_manager_config_for_worker(cli_cfg: DictConfig) -> DictConfig:
    manager_config_path = Path(str(cli_cfg.WORKER.manager_config_path)).expanduser()
    if not manager_config_path.is_file():
        raise FileNotFoundError(
            f"worker manager config does not exist: {manager_config_path}"
        )
    manager_cfg = OmegaConf.load(manager_config_path)
    worker_values = OmegaConf.to_container(cli_cfg.WORKER, resolve=True)
    OmegaConf.update(manager_cfg, "WORKER", worker_values, merge=False, force_add=True)
    return manager_cfg


def validate_visible_pair(
    raw_visible_devices: str | None,
    physical_pair: tuple[int, int],
) -> tuple[int, int]:
    try:
        visible = tuple(
            int(value.strip())
            for value in str(raw_visible_devices).split(",")
            if value.strip()
        )
    except ValueError as error:
        raise ValueError(
            "CUDA_VISIBLE_DEVICES must contain the assigned physical pair, "
            f"got {raw_visible_devices}"
        ) from error
    expected = (int(physical_pair[0]), int(physical_pair[1]))
    if visible != expected:
        raise ValueError(
            f"CUDA_VISIBLE_DEVICES must be {expected[0]},{expected[1]}, "
            f"got {raw_visible_devices}"
        )
    return expected


def load_assignment(path: Path) -> list[tuple[str, int]]:
    path = Path(path)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Cannot read worker assignment {path}: {error}") from error
    if not isinstance(payload, list):
        raise ValueError("worker assignment must be a JSON list")

    tasks: list[tuple[str, int]] = []
    seen: set[tuple[str, int]] = set()
    for index, item in enumerate(payload):
        if not isinstance(item, dict):
            raise ValueError(f"assignment item {index} must be an object")
        suite = item.get("suite")
        task_id = item.get("task_id")
        if not isinstance(suite, str) or not suite:
            raise ValueError(
                f"assignment item {index} suite must be a non-empty string"
            )
        if isinstance(task_id, bool) or not isinstance(task_id, int) or task_id < 0:
            raise ValueError(
                f"assignment item {index} task_id must be a non-negative integer"
            )
        task = (suite, task_id)
        if task in seen:
            raise ValueError(f"duplicate assignment task: {suite} task {task_id}")
        seen.add(task)
        tasks.append(task)
    return tasks


def result_path_for_task(output_dir: Path, suite: str, task_id: int) -> Path:
    return Path(output_dir) / suite / f"task{int(task_id)}_results.json"


def _is_complete_result(
    path: Path,
    suite: str,
    task_id: int,
    trials: int,
    expected_contract_sha256: str,
) -> bool:
    if not path.is_file():
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        validate_task_result(
            payload,
            suite=suite,
            task_id=task_id,
            expected_trials=trials,
            expected_contract_sha256=expected_contract_sha256,
        )
    except (OSError, json.JSONDecodeError, ValueError) as error:
        print(f"Incomplete result will be rerun: {path}: {error}")
        return False
    return True


def run_assignment(
    cfg: DictConfig,
    assignment_path: Path,
    *,
    physical_pair: tuple[int, int],
    runtime_loader: Callable[[DictConfig], Any] | None = None,
    task_evaluator: Callable[
        [Any, DictConfig, str, int, tuple[int, int]], Path
    ]
    | None = None,
) -> list[Path]:
    validate_h3_local_device_mapping(
        str(cfg.model.text_encoder_device), str(cfg.EVALUATION.device)
    )
    tasks = load_assignment(Path(assignment_path))
    output_dir = Path(str(cfg.EVALUATION.output_dir)).expanduser()
    trials = int(cfg.EVALUATION.num_trials)
    expected_contract_sha256 = str(cfg.WORKER.run_contract_sha256)
    completed: list[Path] = []
    pending: list[tuple[str, int]] = []
    for suite, task_id in tasks:
        result_path = result_path_for_task(output_dir, suite, task_id)
        if _is_complete_result(
            result_path,
            suite,
            task_id,
            trials,
            expected_contract_sha256,
        ):
            completed.append(result_path)
        else:
            pending.append((suite, task_id))

    if not pending:
        return completed

    if runtime_loader is None or task_evaluator is None:
        from experiments.libero.eval_libero_single import (
            evaluate_libero_task,
            load_eval_runtime,
        )

        runtime_loader = load_eval_runtime
        task_evaluator = evaluate_libero_task

    runtime = runtime_loader(cfg)
    for suite, task_id in pending:
        result_path = Path(
            task_evaluator(runtime, cfg, suite, task_id, physical_pair)
        )
        payload = json.loads(result_path.read_text(encoding="utf-8"))
        validate_task_result(
            payload,
            suite=suite,
            task_id=task_id,
            expected_trials=trials,
            expected_contract_sha256=expected_contract_sha256,
        )
        completed.append(result_path)
    return completed


@hydra.main(
    version_base="1.3",
    config_path="../../configs",
    config_name="sim_libero_h3_scheme_b_closed_loop.yaml",
)
def main(cfg: DictConfig) -> None:
    cfg = load_manager_config_for_worker(cfg)
    assignment_path = Path(str(cfg.WORKER.assignment_path)).expanduser()
    physical_pair = (
        int(cfg.WORKER.physical_qwen_gpu),
        int(cfg.WORKER.physical_h3_gpu),
    )
    validate_visible_pair(os.environ.get("CUDA_VISIBLE_DEVICES"), physical_pair)
    paths = run_assignment(cfg, assignment_path, physical_pair=physical_pair)
    print(f"Worker {physical_pair} completed {len(paths)} task(s).")


if __name__ == "__main__":
    main()
