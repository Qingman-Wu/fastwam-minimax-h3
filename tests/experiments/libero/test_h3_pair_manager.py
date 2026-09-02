import json
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from experiments.libero.run_h3_libero_pair_manager import (
    FORMAL_SUITES,
    _normalise_pairs,
    _validate_protocol,
    _write_or_validate_contract,
    build_task_list,
    build_worker_command,
    distribute_tasks,
    filter_pending_tasks,
)


def _formal_cfg():
    return OmegaConf.create(
        {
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
                "expected_checkpoint_sha256": "0" * 64,
                "expected_dataset_stats_sha256": "1" * 64,
            },
            "MULTIRUN": {"tasks_per_suite": 10},
            "data": {
                "train": {
                    "num_frames": 33,
                    "num_video_frames": 22,
                    "action_video_freq_ratio": None,
                }
            },
            "model": {
                "load_text_encoder": True,
                "load_vae": True,
                "text_encoder_device": "cuda:0",
            },
        }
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


def test_formal_tasks_remain_40_for_one_gpu_pair():
    tasks = build_task_list(FORMAL_SUITES, tasks_per_suite=10)
    assignments = distribute_tasks(tasks, pair_count=1)
    assert len(tasks) == 40
    assert len(set(tasks)) == 40
    assert assignments == [tasks]


def test_gpu_pairs_must_be_unique_disjoint_pairs():
    assert _normalise_pairs([[0, 1]]) == ((0, 1),)
    assert _normalise_pairs([[0, 1], [2, 3]]) == ((0, 1), (2, 3))
    for bad in (
        [],
        [[0]],
        [[0, 0]],
        [[0, 1], [1, 2]],
        [[0, 1], [0, 1]],
        [[-1, 0]],
    ):
        with pytest.raises(ValueError, match="GPU pair"):
            _normalise_pairs(bad)


def test_formal_protocol_accepts_one_or_more_disjoint_pairs():
    cfg = _formal_cfg()
    _validate_protocol(cfg, FORMAL_SUITES, ((0, 1),))
    _validate_protocol(cfg, FORMAL_SUITES, ((0, 1), (2, 3)))


@pytest.mark.parametrize(
    ("dotted_key", "changed"),
    [
        ("data.train.num_video_frames", 5),
        ("EVALUATION.action_horizon", 31),
        ("EVALUATION.num_inference_steps", 2),
        ("EVALUATION.text_cfg_scale", 2.0),
        ("EVALUATION.negative_prompt", "bad"),
        ("model.load_text_encoder", False),
        ("model.load_vae", False),
        ("model.text_encoder_device", "cuda:1"),
        ("EVALUATION.device", "cuda:0"),
    ],
)
def test_formal_protocol_rejects_policy_changes(dotted_key: str, changed):
    cfg = _formal_cfg()
    OmegaConf.update(cfg, dotted_key, changed)
    with pytest.raises(ValueError, match="formal protocol mismatch"):
        _validate_protocol(cfg, FORMAL_SUITES, ((0, 1),))


@pytest.mark.parametrize(
    ("dotted_key", "value", "match"),
    [
        ("EVALUATION.expected_checkpoint_sha256", None, "checkpoint SHA256"),
        ("EVALUATION.expected_checkpoint_sha256", "bad", "checkpoint SHA256"),
        ("EVALUATION.expected_dataset_stats_sha256", None, "dataset stats SHA256"),
        ("EVALUATION.expected_dataset_stats_sha256", "bad", "dataset stats SHA256"),
    ],
)
def test_formal_protocol_requires_valid_artifact_digests(dotted_key, value, match):
    cfg = _formal_cfg()
    OmegaConf.update(cfg, dotted_key, value)
    with pytest.raises(ValueError, match=match):
        _validate_protocol(cfg, FORMAL_SUITES, ((0, 1),))


def test_worker_command_maps_physical_pair_to_local_devices(tmp_path: Path):
    command, env = build_worker_command(
        python_executable="/root/wuqingman/.venv-fastwam/bin/python",
        assignment_path=tmp_path / "pair1.json",
        physical_pair=(2, 3),
        checkpoint_path=Path("/checkpoints/step_005000.pt"),
        dataset_stats_path=Path("/checkpoints/dataset_stats.json"),
        output_dir=tmp_path / "results",
        manager_config_path=tmp_path / "results" / "resolved_config.yaml",
        run_contract_sha256="contract-a",
    )
    assert env["CUDA_VISIBLE_DEVICES"] == "2,3"
    assert env["MUJOCO_EGL_DEVICE_ID"] == "0"
    assert command[:2] == [
        "/root/wuqingman/.venv-fastwam/bin/python",
        "experiments/libero/eval_h3_libero_pair_worker.py",
    ]
    for override in (
        "model.text_encoder_device=cuda:0",
        "EVALUATION.device=cuda:1",
        "WORKER.physical_qwen_gpu=2",
        "WORKER.physical_h3_gpu=3",
        "WORKER.run_contract_sha256=contract-a",
    ):
        assert override in command


def test_filter_pending_tasks_skips_only_same_contract_complete_results(tmp_path: Path):
    tasks = [("libero_spatial", 0), ("libero_spatial", 1)]
    suite_dir = tmp_path / "libero_spatial"
    suite_dir.mkdir(parents=True)
    (suite_dir / "task0_results.json").write_text(
        json.dumps(_complete_payload("libero_spatial", 0)), encoding="utf-8"
    )
    stale = _complete_payload("libero_spatial", 1)
    stale["run_contract_sha256"] = "contract-old"
    (suite_dir / "task1_results.json").write_text(
        json.dumps(stale), encoding="utf-8"
    )
    pending, complete = filter_pending_tasks(
        tasks,
        output_dir=tmp_path,
        expected_trials=3,
        expected_contract_sha256="contract-a",
    )
    assert pending == [("libero_spatial", 1)]
    assert complete == [suite_dir / "task0_results.json"]


def test_new_run_contract_refuses_nonempty_output_directory(tmp_path: Path):
    (tmp_path / "old-result.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="non-empty"):
        _write_or_validate_contract(tmp_path / "run_contract.json", {"seed": 42})


def test_existing_run_contract_must_match_exactly(tmp_path: Path):
    path = tmp_path / "run_contract.json"
    path.write_text(json.dumps({"seed": 42}), encoding="utf-8")
    _write_or_validate_contract(path, {"seed": 42})
    with pytest.raises(ValueError, match="mismatched"):
        _write_or_validate_contract(path, {"seed": 43})
