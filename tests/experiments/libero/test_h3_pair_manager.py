import json
from pathlib import Path

from experiments.libero.run_h3_libero_pair_manager import (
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
    )

    assert pending == [("libero_spatial", 1)]
    assert complete == [suite_dir / "task0_results.json"]
