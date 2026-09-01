"""Fail-closed artifact and result contracts for H3 LIBERO evaluation."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch


def contract_sha256(contract: dict[str, Any]) -> str:
    canonical = json.dumps(
        contract,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def sha256_file(path: Path, *, chunk_size: int = 8 * 1024 * 1024) -> str:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Artifact is not a file: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_artifact(path: Path, expected_sha256: str, label: str) -> str:
    expected = str(expected_sha256).strip().lower()
    if len(expected) != 64 or any(char not in "0123456789abcdef" for char in expected):
        raise ValueError(f"{label} expected SHA256 must contain 64 hexadecimal characters")
    actual = sha256_file(Path(path))
    if actual != expected:
        raise ValueError(
            f"{label} SHA256 mismatch: expected {expected}, got {actual} for {path}"
        )
    return actual


def _required_int(payload: dict[str, Any], key: str) -> int:
    value = payload.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"task result {key} must be an integer")
    return value


def inspect_scheme_b_checkpoint(path: Path) -> dict[str, Any]:
    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint is not a file: {checkpoint_path}")
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or payload.get("schema_version") != 4:
        raise ValueError("Checkpoint is not a Scheme B schema-4 checkpoint")
    if payload.get("backbone") != "MiniMax-H3-FL2VA-Scheme-B-v1":
        raise ValueError("Checkpoint backbone is not Scheme B v1")
    fingerprint = payload.get("base_h3_fingerprint")
    if not isinstance(fingerprint, str) or not fingerprint.strip():
        raise ValueError("Checkpoint base H3 fingerprint must be a non-empty string")
    for key in ("scheme_b_config", "h3_lora_config", "scheme_b_new_modules", "h3_lora"):
        if not isinstance(payload.get(key), dict):
            raise ValueError(f"Checkpoint {key} must be a mapping")
    return {
        "schema_version": 4,
        "backbone": payload["backbone"],
        "base_h3_fingerprint": fingerprint,
        "scheme_b_config": payload["scheme_b_config"],
        "h3_lora_config": payload["h3_lora_config"],
    }


def validate_task_result(
    payload: dict[str, Any],
    *,
    suite: str,
    task_id: int,
    expected_trials: int,
    expected_contract_sha256: str | None = None,
) -> None:
    if not isinstance(payload, dict):
        raise ValueError("task result must be a JSON object")
    if payload.get("task_suite") != suite:
        raise ValueError(
            f"task result suite mismatch: expected {suite}, got {payload.get('task_suite')}"
        )
    if _required_int(payload, "task_id") != int(task_id):
        raise ValueError(
            f"task result id mismatch: expected {task_id}, got {payload.get('task_id')}"
        )
    total = _required_int(payload, "total_episodes")
    successes = _required_int(payload, "successes")
    if total != int(expected_trials):
        raise ValueError(
            f"task result trial count mismatch: expected {expected_trials}, got {total}"
        )
    if expected_contract_sha256 is not None:
        observed_contract = payload.get("run_contract_sha256")
        if observed_contract != expected_contract_sha256:
            raise ValueError(
                "task result run contract mismatch: "
                f"expected {expected_contract_sha256}, got {observed_contract}"
            )
    success_episodes = payload.get("success_episodes")
    failure_episodes = payload.get("failure_episodes")
    if not isinstance(success_episodes, list) or not isinstance(failure_episodes, list):
        raise ValueError("task result episode indices must be lists")
    if successes != len(success_episodes):
        raise ValueError(
            f"task result success count mismatch: {successes} != {len(success_episodes)}"
        )
    episode_indices = success_episodes + failure_episodes
    if any(isinstance(value, bool) or not isinstance(value, int) for value in episode_indices):
        raise ValueError("task result episode indices must be integers")
    if len(set(episode_indices)) != len(episode_indices):
        raise ValueError("task result success/failure partition contains duplicates")
    if set(episode_indices) != set(range(expected_trials)):
        raise ValueError(
            "task result success/failure partition must cover every episode exactly once"
        )


def build_formal_summary(
    result_paths: Sequence[Path],
    *,
    contract: dict[str, Any],
    suites: Sequence[str],
    tasks_per_suite: int,
    trials_per_task: int,
    expected_contract_sha256: str | None = None,
) -> dict[str, Any]:
    suite_names = tuple(str(suite) for suite in suites)
    expected = {
        (suite, task_id)
        for suite in suite_names
        for task_id in range(int(tasks_per_suite))
    }
    results: dict[tuple[str, int], dict[str, Any]] = {}
    for raw_path in result_paths:
        path = Path(raw_path)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"malformed task result {path}: {error}") from error
        if not isinstance(payload, dict):
            raise ValueError(f"malformed task result {path}: expected a JSON object")
        suite = payload.get("task_suite")
        task_id = payload.get("task_id")
        if not isinstance(suite, str) or isinstance(task_id, bool) or not isinstance(task_id, int):
            raise ValueError(f"malformed task identity in {path}")
        key = (suite, task_id)
        if key in results:
            raise ValueError(f"duplicate task result for {suite} task {task_id}")
        if key not in expected:
            raise ValueError(f"unexpected task result for {suite} task {task_id}")
        validate_task_result(
            payload,
            suite=suite,
            task_id=task_id,
            expected_trials=int(trials_per_task),
            expected_contract_sha256=expected_contract_sha256,
        )
        results[key] = payload

    missing = sorted(expected - set(results))
    if missing:
        raise ValueError(f"missing task results: {missing}")

    task_summary: dict[str, dict[str, dict[str, Any]]] = {}
    suite_summary: dict[str, dict[str, Any]] = {}
    overall_successes = 0
    overall_episodes = 0
    for suite in suite_names:
        suite_successes = 0
        suite_episodes = 0
        task_summary[suite] = {}
        for task_id in range(int(tasks_per_suite)):
            payload = results[(suite, task_id)]
            successes = int(payload["successes"])
            episodes = int(payload["total_episodes"])
            task_summary[suite][str(task_id)] = {
                "successes": successes,
                "episodes": episodes,
                "success_rate": successes / episodes,
            }
            suite_successes += successes
            suite_episodes += episodes
        suite_summary[suite] = {
            "successes": suite_successes,
            "episodes": suite_episodes,
            "success_rate": suite_successes / suite_episodes,
        }
        overall_successes += suite_successes
        overall_episodes += suite_episodes

    expected_task_count = len(expected)
    expected_episode_count = expected_task_count * int(trials_per_task)
    return {
        "contract": dict(contract),
        "completeness": {
            "tasks_completed": len(results),
            "tasks_expected": expected_task_count,
            "episodes_completed": overall_episodes,
            "episodes_expected": expected_episode_count,
            "complete": (
                len(results) == expected_task_count
                and overall_episodes == expected_episode_count
            ),
        },
        "tasks": task_summary,
        "suites": suite_summary,
        "overall": {
            "successes": overall_successes,
            "episodes": overall_episodes,
            "success_rate": overall_successes / overall_episodes,
        },
    }
