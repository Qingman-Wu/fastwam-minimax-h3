import json
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from experiments.libero.eval_h3_libero_pair_worker import (
    load_assignment,
    load_manager_config_for_worker,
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
            "WORKER": {"run_contract_sha256": "contract-a"},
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
        "run_contract_sha256": "contract-a",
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


def test_worker_uses_the_managers_exact_resolved_inference_config(tmp_path: Path):
    manager_config = OmegaConf.create(
        {
            "EVALUATION": {"num_inference_steps": 2, "device": "cuda:1"},
            "model": {"text_encoder_device": "cuda:0"},
            "WORKER": {
                "manager_config_path": None,
                "assignment_path": None,
                "physical_qwen_gpu": None,
                "physical_h3_gpu": None,
                "run_contract_sha256": None,
            },
        }
    )
    manager_path = tmp_path / "resolved_config.yaml"
    OmegaConf.save(manager_config, manager_path)
    cli_config = OmegaConf.create(
        {
            "EVALUATION": {"num_inference_steps": 10},
            "WORKER": {
                "manager_config_path": str(manager_path),
                "assignment_path": "/tmp/pair.json",
                "physical_qwen_gpu": 2,
                "physical_h3_gpu": 3,
                "run_contract_sha256": "contract-a",
            },
        }
    )

    loaded = load_manager_config_for_worker(cli_config)

    assert loaded.EVALUATION.num_inference_steps == 2
    assert loaded.WORKER.assignment_path == "/tmp/pair.json"
    assert loaded.WORKER.physical_qwen_gpu == 2
    assert loaded.WORKER.physical_h3_gpu == 3
    assert loaded.WORKER.run_contract_sha256 == "contract-a"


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


def test_run_assignment_reruns_a_result_from_another_contract(tmp_path: Path):
    assignment = tmp_path / "assignment.json"
    assignment.write_text(
        json.dumps([{"suite": "libero_goal", "task_id": 4}]), encoding="utf-8"
    )
    cfg = _config(tmp_path / "results")
    result_path = result_path_for_task(Path(cfg.EVALUATION.output_dir), "libero_goal", 4)
    result_path.parent.mkdir(parents=True)
    stale = _result_payload("libero_goal", 4)
    stale["run_contract_sha256"] = "contract-old"
    result_path.write_text(json.dumps(stale), encoding="utf-8")
    runtime = object()
    evaluated = []

    def task_evaluator(_runtime, _cfg, suite, task_id, _pair):
        evaluated.append((suite, task_id))
        result_path.write_text(
            json.dumps(_result_payload(suite, task_id)), encoding="utf-8"
        )
        return result_path

    run_assignment(
        cfg,
        assignment,
        physical_pair=(0, 1),
        runtime_loader=lambda _cfg: runtime,
        task_evaluator=task_evaluator,
    )

    assert evaluated == [("libero_goal", 4)]
