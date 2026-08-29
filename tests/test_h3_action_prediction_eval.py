import json
from pathlib import Path

import pytest
import torch

from fastwam.evaluation.h3_action_prediction import (
    build_action_mask,
    checkpoint_metadata,
    compute_sample_statistics,
    denormalize_action_pair,
    flow_seed_for_position,
    git_provenance,
    locate_dataset_index,
    load_sample_manifest,
    select_formal_samples,
    suite_name_from_dataset_dir,
    summarize_statistics,
    validate_formal_manifest_layout,
    validate_eval_mode,
    validate_formal_checkpoint_payload,
    write_sample_manifest,
)
from fastwam.datasets.lerobot.processors.fastwam_processor import FastWAMProcessor
from fastwam.datasets.lerobot.transforms.action_state_merger import ConcatLeftAlign


def test_action_mask_excludes_padded_steps_and_dimensions():
    mask = build_action_mask(
        torch.zeros(3, 3),
        action_is_pad=torch.tensor([False, True, False]),
        action_dim_is_pad=torch.tensor([False, False, True]),
    )

    assert torch.equal(
        mask,
        torch.tensor(
            [
                [True, True, False],
                [False, False, False],
                [True, True, False],
            ]
        ),
    )


def test_action_mask_rejects_empty_support():
    with pytest.raises(ValueError, match="no valid action elements"):
        build_action_mask(
            torch.zeros(2, 2),
            action_is_pad=torch.ones(2, dtype=torch.bool),
            action_dim_is_pad=None,
        )


@pytest.mark.parametrize(
    ("action", "time_mask", "dimension_mask", "message"),
    [
        (torch.zeros(1, 2, 3), None, None, r"action must be \[T,D\]"),
        (torch.zeros(2, 3), torch.zeros(3), None, "action_is_pad"),
        (torch.zeros(2, 3), None, torch.zeros(2), "action_dim_is_pad"),
    ],
)
def test_action_mask_rejects_incompatible_shapes(
    action,
    time_mask,
    dimension_mask,
    message,
):
    with pytest.raises(ValueError, match=message):
        build_action_mask(
            action,
            action_is_pad=time_mask,
            action_dim_is_pad=dimension_mask,
        )


def test_sample_statistics_match_hand_calculated_errors():
    target = torch.tensor([[1.0, -2.0, 0.0, 0.0, 0.0, 0.0, 1.0]])
    pred = torch.tensor([[2.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0]])

    stats = compute_sample_statistics(
        pred_normalized=pred,
        target_normalized=target,
        pred_raw=pred,
        target_raw=target,
        valid_mask=torch.ones_like(pred, dtype=torch.bool),
    )

    assert stats["normalized"]["absolute_error_sum"] == pytest.approx(3.0)
    assert stats["normalized"]["squared_error_sum"] == pytest.approx(3.0)
    assert stats["normalized"]["support"] == 7
    assert stats["raw"]["overall"] == stats["normalized"]
    assert stats["direction"]["overall"] == {"correct": 2, "support": 2}
    assert stats["direction"]["translation"] == {
        "correct": 2,
        "support": 2,
    }
    assert stats["direction"]["rotation"] == {"correct": 0, "support": 0}
    assert stats["gripper"] == {
        "correct": 0,
        "support": 1,
        "open_correct": 0,
        "open_support": 0,
        "close_correct": 0,
        "close_support": 1,
    }
    assert stats["range"] == {"violations": 1, "support": 7}


def test_direction_statistics_exclude_zero_targets_and_count_zero_prediction_wrong():
    target = torch.tensor([[0.0, 1.0, -1.0, 0.0, 0.0, 0.0, 0.0]])
    pred = torch.tensor([[1.0, 0.0, -2.0, 0.0, 0.0, 0.0, 0.0]])

    stats = compute_sample_statistics(
        pred_normalized=pred,
        target_normalized=target,
        pred_raw=pred,
        target_raw=target,
        valid_mask=torch.ones_like(pred, dtype=torch.bool),
    )

    assert stats["direction"]["translation"] == {
        "correct": 1,
        "support": 2,
    }
    assert stats["direction"]["overall"] == {"correct": 1, "support": 2}


def test_gripper_statistics_report_open_and_close_support():
    target = torch.zeros(2, 7)
    target[:, 6] = torch.tensor([0.0, 1.0])
    pred = target.clone()
    pred[:, 6] = torch.tensor([0.49, 0.6])

    stats = compute_sample_statistics(
        pred_normalized=pred,
        target_normalized=target,
        pred_raw=pred,
        target_raw=target,
        valid_mask=torch.ones_like(pred, dtype=torch.bool),
    )

    assert stats["gripper"] == {
        "correct": 2,
        "support": 2,
        "open_correct": 1,
        "open_support": 1,
        "close_correct": 1,
        "close_support": 1,
    }


def test_statistics_keep_horizon_and_dimension_sufficient_statistics():
    target = torch.zeros(2, 7)
    pred = torch.zeros(2, 7)
    pred[0, 0] = 1.0
    pred[1, 1] = 2.0
    mask = torch.ones_like(pred, dtype=torch.bool)
    mask[1, 6] = False

    stats = compute_sample_statistics(
        pred_normalized=pred,
        target_normalized=target,
        pred_raw=pred,
        target_raw=target,
        valid_mask=mask,
    )

    assert stats["by_horizon"][0]["normalized"] == {
        "absolute_error_sum": pytest.approx(1.0),
        "squared_error_sum": pytest.approx(1.0),
        "support": 7,
    }
    assert stats["by_horizon"][1]["normalized"] == {
        "absolute_error_sum": pytest.approx(2.0),
        "squared_error_sum": pytest.approx(4.0),
        "support": 6,
    }
    assert stats["by_dimension"][0]["normalized"]["support"] == 2
    assert stats["by_dimension"][6]["normalized"]["support"] == 1


@pytest.mark.parametrize("field", ["pred_normalized", "pred_raw", "target_raw"])
def test_statistics_reject_non_finite_tensors(field):
    values = {
        "pred_normalized": torch.zeros(1, 7),
        "target_normalized": torch.zeros(1, 7),
        "pred_raw": torch.zeros(1, 7),
        "target_raw": torch.zeros(1, 7),
    }
    values[field][0, 0] = float("nan")

    with pytest.raises(ValueError, match="non-finite"):
        compute_sample_statistics(
            **values,
            valid_mask=torch.ones(1, 7, dtype=torch.bool),
        )


def test_statistics_reject_incompatible_action_shapes():
    with pytest.raises(ValueError, match=r"all action tensors must be \[T,7\]"):
        compute_sample_statistics(
            pred_normalized=torch.zeros(1, 6),
            target_normalized=torch.zeros(1, 6),
            pred_raw=torch.zeros(1, 6),
            target_raw=torch.zeros(1, 6),
            valid_mask=torch.ones(1, 6, dtype=torch.bool),
        )


def test_summary_pools_sums_instead_of_averaging_sample_means():
    first_target = torch.zeros(1, 7)
    first_pred = torch.zeros(1, 7)
    first_pred[0, 0] = 1.0
    first_mask = torch.zeros(1, 7, dtype=torch.bool)
    first_mask[0, 0] = True
    second_target = torch.zeros(1, 7)
    second_pred = torch.zeros(1, 7)
    second_pred[0, :3] = 3.0
    second_mask = torch.zeros(1, 7, dtype=torch.bool)
    second_mask[0, :3] = True
    samples = [
        compute_sample_statistics(
            pred_normalized=first_pred,
            target_normalized=first_target,
            pred_raw=first_pred,
            target_raw=first_target,
            valid_mask=first_mask,
        ),
        compute_sample_statistics(
            pred_normalized=second_pred,
            target_normalized=second_target,
            pred_raw=second_pred,
            target_raw=second_target,
            valid_mask=second_mask,
        ),
    ]

    summary = summarize_statistics(samples)

    assert summary["normalized"] == {
        "mae": pytest.approx(2.5),
        "mse": pytest.approx(7.0),
        "rmse": pytest.approx(7.0**0.5),
        "support": 4,
    }


def _real_processor_with_literal_stats():
    shape_meta = {
        "images": [],
        "action": [{"key": "default", "raw_shape": 7, "shape": 7}],
        "state": [{"key": "default", "raw_shape": 8, "shape": 8}],
    }
    processor = FastWAMProcessor(
        shape_meta=shape_meta,
        num_obs_steps=2,
        num_output_cameras=2,
        action_output_dim=7,
        proprio_output_dim=8,
        action_state_transforms=None,
        use_stepwise_action_norm=False,
        norm_default_mode="min/max",
        norm_exception_mode=None,
        action_state_merger=ConcatLeftAlign(),
        train_transforms=None,
        val_transforms=None,
    )
    processor.set_normalizer_from_stats(
        {
            "action": {
                "default": {
                    "global_min": torch.zeros(7),
                    "global_max": torch.tensor([2.0] * 6 + [1.0]),
                }
            },
            "state": {
                "default": {
                    "global_min": torch.zeros(8),
                    "global_max": torch.full((8,), 4.0),
                }
            },
        }
    )
    return processor


def test_denormalize_action_pair_uses_real_processor_inverse():
    processor = _real_processor_with_literal_stats()

    pred_raw, target_raw = denormalize_action_pair(
        processor=processor,
        pred_normalized=torch.zeros(2, 7),
        target_normalized=torch.ones(2, 7),
        proprio_normalized=torch.zeros(2, 8),
    )

    assert pred_raw.shape == (2, 7)
    assert target_raw.shape == (2, 7)
    assert torch.equal(pred_raw[:, :6], torch.ones(2, 6))
    assert torch.equal(pred_raw[:, 6], torch.full((2,), 0.5))
    assert torch.equal(target_raw[:, :6], torch.full((2, 6), 2.0))
    assert torch.equal(target_raw[:, 6], torch.ones(2))


def test_denormalize_action_pair_rejects_incompatible_proprio():
    with pytest.raises(ValueError, match=r"proprio_normalized must be \[T,8\]"):
        denormalize_action_pair(
            processor=_real_processor_with_literal_stats(),
            pred_normalized=torch.zeros(2, 7),
            target_normalized=torch.zeros(2, 7),
            proprio_normalized=torch.zeros(3, 8),
        )


def _candidate(dataset_index, *, has_padding=False, cache_valid=True):
    return {
        "dataset_index": dataset_index,
        "suite": "libero_spatial",
        "task": "task-a",
        "condition_cache_key": f"{dataset_index:064x}",
        "has_padding": has_padding,
        "cache_valid": cache_valid,
    }


def test_flow_seed_uses_only_stable_manifest_position():
    assert flow_seed_for_position(0, 0, 0) == 3600
    assert flow_seed_for_position(2, 3, 4) == 2_034_000


@pytest.mark.parametrize("position", [(-1, 0, 0), (0, True, 0), (0, 0, -1)])
def test_flow_seed_rejects_invalid_positions(position):
    with pytest.raises(ValueError, match="non-negative integers"):
        flow_seed_for_position(*position)


def test_formal_selection_uses_literal_sha256_order_per_task():
    selected = select_formal_samples(
        [_candidate(index) for index in (7, 11, 42, 5)],
        samples_per_task=2,
    )

    assert [row["dataset_index"] for row in selected] == [42, 11]
    assert [row["flow_seed"] for row in selected] == [3600, 3700]


def test_formal_selection_excludes_padding_and_invalid_cache():
    selected = select_formal_samples(
        [
            _candidate(42, has_padding=True),
            _candidate(11, cache_valid=False),
            _candidate(7),
        ],
        samples_per_task=1,
    )

    assert [row["dataset_index"] for row in selected] == [7]


def test_formal_selection_refuses_to_borrow_from_another_task():
    other = _candidate(8)
    other["task"] = "task-b"
    other_second = _candidate(9)
    other_second["task"] = "task-b"

    with pytest.raises(ValueError, match=r"task-a.*requires 2 eligible samples"):
        select_formal_samples(
            [_candidate(7), other, other_second],
            samples_per_task=2,
        )


def _manifest_payload():
    return {
        "schema_version": 1,
        "selection_protocol": "fastwam-h3-action-eval-v1",
        "dataset_stats_sha256": f"sha256:{'a' * 64}",
        "condition_manifest_fingerprint": f"sha256:{'b' * 64}",
        "samples": [
            {
                "dataset_index": 0,
                "suite": "libero_spatial",
                "task": "task-a",
                "condition_cache_key": "c" * 64,
                "flow_seed": 3600,
            }
        ],
    }


def test_manifest_round_trip_validates_identities_and_hashes_bytes(tmp_path: Path):
    path = tmp_path / "manifest.json"
    write_sample_manifest(path, _manifest_payload())

    payload, digest = load_sample_manifest(
        path,
        expected_dataset_stats_sha256=f"sha256:{'a' * 64}",
        expected_condition_manifest_fingerprint=f"sha256:{'b' * 64}",
        expected_sample_count=1,
    )

    assert payload == _manifest_payload()
    assert digest.startswith("sha256:")
    assert len(digest) == 71
    assert not list(tmp_path.glob(".*.tmp.*"))


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda payload: payload.update(schema_version=2), "schema_version"),
        (
            lambda payload: payload.update(
                dataset_stats_sha256=f"sha256:{'d' * 64}"
            ),
            "dataset stats",
        ),
        (
            lambda payload: payload.update(
                condition_manifest_fingerprint=f"sha256:{'e' * 64}"
            ),
            "condition manifest",
        ),
        (
            lambda payload: payload["samples"].append(
                dict(payload["samples"][0])
            ),
            "duplicate dataset_index",
        ),
    ],
)
def test_manifest_rejects_wrong_schema_identity_or_duplicates(
    tmp_path,
    mutate,
    message,
):
    payload = _manifest_payload()
    mutate(payload)
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        load_sample_manifest(
            path,
            expected_dataset_stats_sha256=f"sha256:{'a' * 64}",
            expected_condition_manifest_fingerprint=f"sha256:{'b' * 64}",
            expected_sample_count=len(payload["samples"]),
        )


def test_manifest_rejects_json_nan(tmp_path: Path):
    path = tmp_path / "manifest.json"
    path.write_text('{"schema_version": NaN}', encoding="utf-8")

    with pytest.raises(ValueError, match="non-finite JSON constant"):
        load_sample_manifest(
            path,
            expected_dataset_stats_sha256=f"sha256:{'a' * 64}",
            expected_condition_manifest_fingerprint=f"sha256:{'b' * 64}",
            expected_sample_count=1,
        )


def _passing_formal_audit():
    return {
        "formal_cache_gate_passed": True,
        "complete_file_audit": True,
        "complete_reference_audit": True,
        "dataset_length": 277713,
        "expected_sample_count": 277713,
        "replacement_count": 0,
        "strict_lower_fetch_error_count": 0,
        "file_errors": [],
        "reference_errors": [],
        "missing_referenced_files": [],
        "foreign_cache_files": [],
    }


def test_initialization_smoke_reports_exact_formal_blockers():
    initialization_only, blockers = validate_eval_mode(
        mode="initialization-smoke",
        checkpoint_path=None,
        sample_count=8,
        git_dirty=True,
        condition_audit=None,
    )

    assert initialization_only is True
    assert blockers == [
        "initialization_only",
        "partial_condition_cache",
        "smoke_sample_manifest",
    ]


def test_checkpoint_smoke_requires_checkpoint(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="checkpoint-smoke"):
        validate_eval_mode(
            mode="checkpoint-smoke",
            checkpoint_path=tmp_path / "missing.pt",
            sample_count=8,
            git_dirty=False,
            condition_audit=None,
        )


def test_formal_mode_accepts_only_complete_clean_request(tmp_path: Path):
    checkpoint = tmp_path / "step.pt"
    checkpoint.write_bytes(b"checkpoint")

    initialization_only, blockers = validate_eval_mode(
        mode="formal",
        checkpoint_path=checkpoint,
        sample_count=400,
        git_dirty=False,
        condition_audit=_passing_formal_audit(),
    )

    assert initialization_only is False
    assert blockers == []


@pytest.mark.parametrize(
    ("sample_count", "git_dirty", "audit_update", "message"),
    [
        (399, False, {}, "400 samples"),
        (400, True, {}, "clean Git worktree"),
        (400, False, {"complete_file_audit": False}, "full schema-5 cache audit"),
        (400, False, {"reference_errors": [{"bad": True}]}, "full schema-5 cache audit"),
    ],
)
def test_formal_mode_rejects_incomplete_request(
    tmp_path,
    sample_count,
    git_dirty,
    audit_update,
    message,
):
    checkpoint = tmp_path / "step.pt"
    checkpoint.write_bytes(b"checkpoint")
    audit = _passing_formal_audit()
    audit.update(audit_update)

    with pytest.raises(ValueError, match=message):
        validate_eval_mode(
            mode="formal",
            checkpoint_path=checkpoint,
            sample_count=sample_count,
            git_dirty=git_dirty,
            condition_audit=audit,
        )


@pytest.mark.parametrize(
    "payload",
    [
        {"schema_version": 2, "backbone": "MiniMax-H3-FL2VA-Scheme-A", "step": 1},
        {"schema_version": 3, "backbone": "wrong", "step": 1},
        {
            "schema_version": 3,
            "backbone": "MiniMax-H3-FL2VA-Scheme-A",
            "step": True,
        },
        {"schema_version": 3, "backbone": "MiniMax-H3-FL2VA-Scheme-A", "step": 0},
    ],
)
def test_formal_checkpoint_payload_rejects_untrained_or_wrong_schema(payload):
    with pytest.raises(ValueError, match="trained Scheme-A checkpoint"):
        validate_formal_checkpoint_payload(payload)


def test_formal_checkpoint_payload_accepts_positive_step():
    validate_formal_checkpoint_payload(
        {
            "schema_version": 3,
            "backbone": "MiniMax-H3-FL2VA-Scheme-A",
            "step": 100000,
        }
    )


def test_checkpoint_metadata_hashes_exact_file_bytes(tmp_path: Path):
    path = tmp_path / "step.pt"
    path.write_bytes(b"abc")

    metadata = checkpoint_metadata(
        path,
        {
            "schema_version": 3,
            "backbone": "MiniMax-H3-FL2VA-Scheme-A",
            "step": 100000,
            "h3_lora_config": {"base_h3_fingerprint": "sha256:base"},
        },
    )

    assert metadata == {
        "path": str(path.resolve()),
        "size_bytes": 3,
        "sha256": "sha256:ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        "schema_version": 3,
        "backbone": "MiniMax-H3-FL2VA-Scheme-A",
        "step": 100000,
        "base_h3_fingerprint": "sha256:base",
    }


def test_git_provenance_is_repo_scoped(monkeypatch, tmp_path: Path):
    monkeypatch.chdir(tmp_path)

    provenance = git_provenance()

    assert len(provenance["commit"]) == 40
    assert isinstance(provenance["dirty"], bool)
    assert provenance["training_source_commit"] == (
        "2a2a90bcbf7b9f7c9262be9b44948618f2c68005"
    )
    assert provenance["evaluator_sha256"].startswith("sha256:")


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("/data/libero_spatial_no_noops_lerobot", "libero_spatial"),
        ("/data/libero_object_no_noops_lerobot", "libero_object"),
        ("/data/libero_goal_no_noops_lerobot", "libero_goal"),
        ("/data/libero_10_no_noops_lerobot", "libero_10"),
    ],
)
def test_suite_name_maps_exact_libero_dataset_directory(path, expected):
    assert suite_name_from_dataset_dir(path) == expected


def test_suite_name_rejects_unrecognized_dataset_directory():
    with pytest.raises(ValueError, match="unrecognized LIBERO dataset directory"):
        suite_name_from_dataset_dir("/data/libero_unknown")


@pytest.mark.parametrize(
    ("dataset_index", "expected"),
    [(0, ("first", 0)), (2, ("first", 2)), (3, ("second", 0)), (4, ("second", 1))],
)
def test_locate_dataset_index_handles_dataset_boundaries(dataset_index, expected):
    assert locate_dataset_index(
        dataset_index,
        dataset_names=["first", "second"],
        dataset_lengths=[3, 2],
    ) == expected


def test_locate_dataset_index_rejects_out_of_range_index():
    with pytest.raises(IndexError, match="outside concatenated dataset"):
        locate_dataset_index(
            5,
            dataset_names=["first", "second"],
            dataset_lengths=[3, 2],
        )


def test_formal_manifest_layout_requires_four_suites_ten_tasks_ten_samples():
    rows = []
    for suite in (
        "libero_spatial",
        "libero_object",
        "libero_goal",
        "libero_10",
    ):
        for task_id in range(10):
            for sample_id in range(10):
                rows.append(
                    {
                        "suite": suite,
                        "task": f"task-{task_id}",
                        "dataset_index": len(rows),
                        "sample_id": sample_id,
                    }
                )

    validate_formal_manifest_layout(rows)

    with pytest.raises(ValueError, match="400 rows"):
        validate_formal_manifest_layout(rows[:-1])
