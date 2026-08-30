import json
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from experiments.libero.eval_h3_libero_pair_worker import (
    load_assignment,
    result_path_for_task,
    run_assignment,
    validate_visible_pair,
)


def _config(output_dir: Path):
    return OmegaConf.create(
        {
            "EVALUATION": {
                "output_dir": str(output_dir),
                "num_trials": 3,
                "device": "cuda:1",
            },
            "model": {"text_encoder_device": "cuda:0"},
        }
    )


def _result_payload(suite: str, task_id: int) -> dict:
    return {
        "task_suite": suite,
        "task_id": task_id,
        "total_episodes": 3,
        "successes": 1,
        "success_episodes": [0],
        "failure_episodes": [1, 2],
    }


def test_load_assignment_rejects_duplicate_and_malformed_tasks(tmp_path: Path):
    assignment = tmp_path / "assignment.json"
    assignment.write_text(
        json.dumps(
            [
                {"suite": "libero_spatial", "task_id": 0},
                {"suite": "libero_spatial", "task_id": 0},
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate"):
        load_assignment(assignment)

    assignment.write_text(json.dumps([{"suite": "libero_spatial"}]), encoding="utf-8")
    with pytest.raises(ValueError, match="task_id"):
        load_assignment(assignment)


def test_validate_visible_pair_requires_exactly_the_assigned_two_devices():
    assert validate_visible_pair("2,3", (2, 3)) == (2, 3)

    for visible in (None, "2", "2,3,4", "0,1"):
        with pytest.raises(ValueError, match="CUDA_VISIBLE_DEVICES"):
            validate_visible_pair(visible, (2, 3))

def test_run_assignment_loads_runtime_once_for_multiple_tasks(tmp_path: Path):
    assignment = tmp_path / "assignment.json"
    assignment.write_text(
        json.dumps(
            [
                {"suite": "libero_spatial", "task_id": 0},
                {"suite": "libero_object", "task_id": 1},
            ]
        ),
        encoding="utf-8",
    )
    cfg = _config(tmp_path / "results")
    runtime_loads = []
    evaluated = []
    runtime = object()

    def runtime_loader(received_cfg):
        runtime_loads.append(received_cfg)
        return runtime

    def task_evaluator(received_runtime, received_cfg, suite, task_id, physical_pair):
        assert received_runtime is runtime
        assert received_cfg is cfg
        evaluated.append((suite, task_id, physical_pair))
        path = result_path_for_task(Path(cfg.EVALUATION.output_dir), suite, task_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(_result_payload(suite, task_id)), encoding="utf-8")
        return path

    paths = run_assignment(
        cfg,
        assignment,
        physical_pair=(2, 3),
        runtime_loader=runtime_loader,
        task_evaluator=task_evaluator,
    )

    assert runtime_loads == [cfg]
    assert evaluated == [
        ("libero_spatial", 0, (2, 3)),
        ("libero_object", 1, (2, 3)),
    ]
    assert paths == [
        tmp_path / "results" / "libero_spatial" / "task0_results.json",
        tmp_path / "results" / "libero_object" / "task1_results.json",
    ]


def test_run_assignment_skips_a_complete_result_without_loading_models(tmp_path: Path):
    assignment = tmp_path / "assignment.json"
    assignment.write_text(
        json.dumps([{"suite": "libero_goal", "task_id": 4}]),
        encoding="utf-8",
    )
    cfg = _config(tmp_path / "results")
    result_path = result_path_for_task(
        Path(cfg.EVALUATION.output_dir), "libero_goal", 4
    )
    result_path.parent.mkdir(parents=True)
    result_path.write_text(
        json.dumps(_result_payload("libero_goal", 4)), encoding="utf-8"
    )

    def forbidden_runtime_loader(_cfg):
        raise AssertionError("a complete assignment must not load Qwen or H3")

    paths = run_assignment(
        cfg,
        assignment,
        physical_pair=(0, 1),
        runtime_loader=forbidden_runtime_loader,
        task_evaluator=lambda *_args: None,
    )

    assert paths == [result_path]
