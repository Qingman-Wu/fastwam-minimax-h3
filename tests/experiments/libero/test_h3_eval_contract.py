import json
from pathlib import Path

import pytest
import torch

from experiments.libero.h3_eval_contract import (
    build_formal_summary,
    contract_sha256,
    inspect_scheme_b_checkpoint,
    sha256_file,
    validate_task_result,
    verify_artifact,
)


def _task_payload(suite: str, task_id: int, successes: int, trials: int = 3) -> dict:
    return {
        "task_suite": suite,
        "task_id": task_id,
        "total_episodes": trials,
        "successes": successes,
        "success_episodes": list(range(successes)),
        "failure_episodes": list(range(successes, trials)),
        "run_contract_sha256": "contract-a",
    }


def _write_result(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _schema4_payload() -> dict:
    return {
        "schema_version": 4,
        "backbone": "MiniMax-H3-FL2VA-Scheme-B-v1",
        "base_h3_fingerprint": "sha256:test-h3",
        "scheme_b_config": {"action_horizon": 32},
        "h3_lora_config": {"rank": 32},
        "scheme_b_new_modules": {"state_embed.weight": torch.zeros(1)},
        "h3_lora": {"video_expert.blocks.0.to_q": {"A": torch.zeros(1)}},
    }


def test_verify_artifact_accepts_the_exact_digest_and_rejects_a_mismatch(tmp_path: Path):
    artifact = tmp_path / "artifact.bin"
    artifact.write_bytes(b"abc")
    expected = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"

    assert sha256_file(artifact) == expected
    assert verify_artifact(artifact, expected, "checkpoint") == expected

    with pytest.raises(ValueError, match="checkpoint SHA256 mismatch"):
        verify_artifact(artifact, "0" * 64, "checkpoint")


def test_contract_sha256_is_canonical_across_mapping_order():
    expected = "d3626ac30a87e6f7a6428233b3c68299976865fa5508e4267c5415c76af7a772"

    assert contract_sha256({"b": 1, "a": 2}) == expected
    assert contract_sha256({"a": 2, "b": 1}) == expected


def test_validate_task_result_rejects_an_incomplete_episode_partition():
    payload = _task_payload("libero_spatial", task_id=2, successes=1)
    payload["failure_episodes"] = [2]

    with pytest.raises(ValueError, match="partition"):
        validate_task_result(
            payload,
            suite="libero_spatial",
            task_id=2,
            expected_trials=3,
        )


def test_validate_task_result_rejects_a_different_run_contract():
    payload = _task_payload("libero_spatial", task_id=2, successes=1)

    with pytest.raises(ValueError, match="run contract"):
        validate_task_result(
            payload,
            suite="libero_spatial",
            task_id=2,
            expected_trials=3,
            expected_contract_sha256="contract-b",
        )


def test_build_formal_summary_uses_exact_task_suite_and_overall_counts(tmp_path: Path):
    suites = ("spatial", "object", "goal", "ten")
    success_counts = {
        ("spatial", 0): 0,
        ("spatial", 1): 1,
        ("object", 0): 2,
        ("object", 1): 3,
        ("goal", 0): 1,
        ("goal", 1): 1,
        ("ten", 0): 3,
        ("ten", 1): 0,
    }
    paths = [
        _write_result(
            tmp_path / suite / f"task{task_id}_results.json",
            _task_payload(suite, task_id, successes),
        )
        for (suite, task_id), successes in success_counts.items()
    ]

    summary = build_formal_summary(
        paths,
        contract={"checkpoint_sha256": "checkpoint-digest"},
        suites=suites,
        tasks_per_suite=2,
        trials_per_task=3,
        expected_contract_sha256="contract-a",
    )

    assert summary["completeness"] == {
        "tasks_completed": 8,
        "tasks_expected": 8,
        "episodes_completed": 24,
        "episodes_expected": 24,
        "complete": True,
    }
    assert summary["suites"]["spatial"] == {
        "successes": 1,
        "episodes": 6,
        "success_rate": 1 / 6,
    }
    assert summary["suites"]["object"] == {
        "successes": 5,
        "episodes": 6,
        "success_rate": 5 / 6,
    }
    assert summary["overall"] == {
        "successes": 11,
        "episodes": 24,
        "success_rate": 11 / 24,
    }
    assert summary["contract"] == {"checkpoint_sha256": "checkpoint-digest"}


@pytest.mark.parametrize("mutation", ["missing", "duplicate"])
def test_build_formal_summary_fails_closed_for_missing_or_duplicate_tasks(
    tmp_path: Path,
    mutation: str,
):
    first = _write_result(
        tmp_path / "spatial" / "task0_results.json",
        _task_payload("spatial", 0, successes=1),
    )
    second = _write_result(
        tmp_path / "spatial" / "task1_results.json",
        _task_payload("spatial", 1, successes=2),
    )
    paths = [first] if mutation == "missing" else [first, first, second]

    with pytest.raises(ValueError, match=mutation):
        build_formal_summary(
            paths,
            contract={},
            suites=("spatial",),
            tasks_per_suite=2,
            trials_per_task=3,
            expected_contract_sha256="contract-a",
        )


def test_checkpoint_preflight_accepts_scheme_b_schema4(tmp_path: Path):
    checkpoint = tmp_path / "step_010000.pt"
    torch.save(_schema4_payload(), checkpoint)

    metadata = inspect_scheme_b_checkpoint(checkpoint)

    assert metadata == {
        "schema_version": 4,
        "backbone": "MiniMax-H3-FL2VA-Scheme-B-v1",
        "base_h3_fingerprint": "sha256:test-h3",
        "scheme_b_config": {"action_horizon": 32},
        "h3_lora_config": {"rank": 32},
    }


@pytest.mark.parametrize(
    ("mutation", "match"),
    [
        ({"schema_version": 3}, "schema-4"),
        ({"backbone": "MiniMax-H3-FL2VA-Scheme-A"}, "backbone"),
        ({"base_h3_fingerprint": ""}, "fingerprint"),
        ({"scheme_b_config": None}, "scheme_b_config"),
        ({"h3_lora_config": None}, "h3_lora_config"),
        ({"scheme_b_new_modules": None}, "scheme_b_new_modules"),
        ({"h3_lora": None}, "h3_lora"),
    ],
)
def test_checkpoint_preflight_rejects_non_scheme_b_payloads(
    tmp_path: Path, mutation: dict, match: str
):
    payload = _schema4_payload()
    payload.update(mutation)
    checkpoint = tmp_path / "bad.pt"
    torch.save(payload, checkpoint)
    with pytest.raises(ValueError, match=match):
        inspect_scheme_b_checkpoint(checkpoint)


def test_build_formal_summary_handles_formal_size_results(tmp_path: Path):
    suites = ("spatial", "object", "goal", "ten")
    paths = [
        _write_result(
            tmp_path / suite / f"task{task_id}_results.json",
            _task_payload(suite, task_id, successes=25, trials=50),
        )
        for suite in suites
        for task_id in range(10)
    ]

    summary = build_formal_summary(
        paths,
        contract={"checkpoint_sha256": "checkpoint-digest"},
        suites=suites,
        tasks_per_suite=10,
        trials_per_task=50,
    )

    assert summary["completeness"]["tasks_completed"] == 40
    assert summary["completeness"]["episodes_completed"] == 2000
    assert summary["completeness"]["complete"] is True
