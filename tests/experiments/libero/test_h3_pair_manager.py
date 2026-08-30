import json
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from experiments.libero.run_h3_libero_pair_manager import (
    _write_or_validate_contract,
    _validate_protocol,
    build_task_list,
    build_worker_command,
    distribute_tasks,
    filter_pending_tasks,
)


SUITES = (
    "libero_spatial",
    "libero_object",
    "libero_goal",
    "libero_10",
)


def _complete_payload(suite: str, task_id: int) -> dict:
    return {
        "task_suite": suite,
        "task_id": task_id,
        "total_episodes": 3,
        "successes": 1,
        "success_episodes": [0],
        "failure_episodes": [1, 2],
        "run_contract_sha256": "contract-a",
    }


def test_formal_tasks_are_unique_and_balanced_across_four_pairs():
    tasks = build_task_list(SUITES, tasks_per_suite=10)
    assignments = distribute_tasks(tasks, pair_count=4)

    assert len(tasks) == 40
    assert len(set(tasks)) == 40
    assert [len(assignment) for assignment in assignments] == [10, 10, 10, 10]
    assert all(
        any(suite == "libero_10" for suite, _task_id in assignment)
        for assignment in assignments
    )


def test_worker_command_maps_physical_pair_to_local_qwen_zero_h3_one(tmp_path: Path):
    command, env = build_worker_command(
        python_executable="/root/wuqingman/.venv-fastwam/bin/python",
        assignment_path=tmp_path / "pair1.json",
        physical_pair=(2, 3),
        checkpoint_path=Path("/checkpoints/step_010000.pt"),
        dataset_stats_path=Path("/checkpoints/dataset_stats.json"),
        output_dir=tmp_path / "results",
        manager_config_path=tmp_path / "results" / "resolved_config.yaml",
        run_contract_sha256="contract-a",
    )

    assert env["CUDA_VISIBLE_DEVICES"] == "2,3"
    assert command[:2] == [
        "/root/wuqingman/.venv-fastwam/bin/python",
        "experiments/libero/eval_h3_libero_pair_worker.py",
    ]
    assert "model.text_encoder_device=cuda:0" in command
    assert "EVALUATION.device=cuda:1" in command
    assert "WORKER.physical_qwen_gpu=2" in command
    assert "WORKER.physical_h3_gpu=3" in command
    assert (
        f"WORKER.manager_config_path={tmp_path / 'results' / 'resolved_config.yaml'}"
        in command
    )
    assert "WORKER.run_contract_sha256=contract-a" in command


def test_filter_pending_tasks_skips_only_valid_complete_results(tmp_path: Path):
    tasks = [("libero_spatial", 0), ("libero_spatial", 1)]
    suite_dir = tmp_path / "libero_spatial"
    suite_dir.mkdir(parents=True)
    (suite_dir / "task0_results.json").write_text(
        json.dumps(_complete_payload("libero_spatial", 0)), encoding="utf-8"
    )
    (suite_dir / "task1_results.json").write_text("{broken", encoding="utf-8")

    pending, complete = filter_pending_tasks(
        tasks,
        output_dir=tmp_path,
        expected_trials=3,
        expected_contract_sha256="contract-a",
    )

    assert pending == [("libero_spatial", 1)]
    assert complete == [suite_dir / "task0_results.json"]


def test_new_run_contract_refuses_to_claim_a_nonempty_output_directory(tmp_path: Path):
    (tmp_path / "old-result.json").write_text("{}", encoding="utf-8")

    try:
        _write_or_validate_contract(tmp_path / "run_contract.json", {"seed": 42})
    except ValueError as error:
        assert "non-empty" in str(error)
    else:
        raise AssertionError("a new contract claimed an existing output directory")


def test_formal_protocol_rejects_policy_changing_inference_overrides():
    base = {
        "EVALUATION": {
            "mode": "formal",
            "num_trials": 50,
            "num_steps_wait": 30,
            "replan_steps": 10,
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
            "device": "cuda:1",
            "expected_checkpoint_sha256": "74e7a44d09c70837e7bbafb331640a13d5864d75b76c92cb007fe969a27f92d5",
            "expected_dataset_stats_sha256": "d0f5f91129133c49e1fc3bcf3dc4edbf72e34af6704cb6cb152bc04de8362286",
        },
        "MULTIRUN": {"tasks_per_suite": 10},
        "data": {"train": {"num_frames": 33, "action_video_freq_ratio": 8}},
        "model": {
            "load_text_encoder": True,
            "load_vae": True,
            "text_encoder_device": "cuda:0",
        },
    }
    _validate_protocol(OmegaConf.create(base), SUITES, ((0, 1), (2, 3), (4, 5), (6, 7)))

    for dotted_key, changed_value in (
        ("EVALUATION.use_action_ensembler", True),
        ("EVALUATION.num_inference_steps", 2),
        ("EVALUATION.text_cfg_scale", 2.0),
        ("EVALUATION.expected_checkpoint_sha256", "0" * 64),
        ("EVALUATION.expected_dataset_stats_sha256", "1" * 64),
        ("EVALUATION.device", "cuda:0"),
        ("model.load_text_encoder", False),
        ("model.load_vae", False),
        ("model.text_encoder_device", "cuda:1"),
        ("data.train.num_frames", 50),
    ):
        changed = OmegaConf.create(base)
        OmegaConf.update(changed, dotted_key, changed_value)
        with pytest.raises(ValueError, match="formal protocol mismatch"):
            _validate_protocol(
                changed,
                SUITES,
                ((0, 1), (2, 3), (4, 5), (6, 7)),
            )
