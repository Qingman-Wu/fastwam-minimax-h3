import csv
import hashlib
import json
from pathlib import Path

import pytest
import torch

from fastwam.evaluation.h3_action_prediction import (
    build_infer_kwargs,
    build_action_mask,
    build_dataset_identity,
    cache_inventory_fingerprint,
    checkpoint_metadata,
    compute_sample_statistics,
    denormalize_action_pair,
    ensure_fresh_output_directory,
    flow_seed_for_position,
    git_provenance,
    locate_dataset_index,
    load_sample_manifest,
    merge_worker_payloads,
    partition_manifest_rows,
    sample_has_padding,
    sample_data_fingerprint,
    select_formal_samples,
    seed_cpu_and_device,
    suite_name_from_dataset_dir,
    summarize_statistics,
    validate_formal_manifest_layout,
    validate_formal_manifest_protocol,
    validate_gripper_raw_range,
    validate_eval_mode,
    validate_formal_checkpoint_payload,
    write_evaluation_outputs,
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
    assert stats["non_finite_count"] == 0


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


def _real_processor_with_literal_stats(gripper_max=1.0):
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
                    "global_max": torch.tensor([2.0] * 6 + [gripper_max]),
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


def test_gripper_raw_range_accepts_zero_to_one_training_stats():
    assert validate_gripper_raw_range(_real_processor_with_literal_stats()) == (
        0.0,
        1.0,
    )


def test_gripper_raw_range_rejects_other_training_stats():
    with pytest.raises(ValueError, match=r"gripper raw range must be \[0,1\]"):
        validate_gripper_raw_range(
            _real_processor_with_literal_stats(gripper_max=2.0)
        )


def _candidate(dataset_index, *, has_padding=False, cache_valid=True):
    return {
        "dataset_index": dataset_index,
        "suite": "libero_spatial",
        "task": "task-a",
        "condition_cache_key": f"{dataset_index:064x}",
        "condition_cache_payload_sha256": "sha256:" + "d" * 64,
        "sample_fingerprint": "sha256:" + "e" * 64,
        "has_padding": has_padding,
        "cache_valid": cache_valid,
    }


def test_flow_seed_uses_only_stable_manifest_position():
    assert flow_seed_for_position(0, 0, 0) == 3600
    assert flow_seed_for_position(2, 3, 4) == 2_034_000


def test_seed_cpu_and_device_repeats_cpu_parameter_initialization():
    with torch.random.fork_rng():
        seed_cpu_and_device(42, torch.device("cpu"))
        first = torch.nn.Linear(4, 4).weight.detach().clone()
        seed_cpu_and_device(42, torch.device("cpu"))
        second = torch.nn.Linear(4, 4).weight.detach().clone()

    assert torch.equal(first, second)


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
        "dataset_fingerprint": f"sha256:{'f' * 64}",
        "samples": [
            {
                "dataset_index": 0,
                "suite": "libero_spatial",
                "task": "task-a",
                "condition_cache_key": "c" * 64,
                "condition_cache_payload_sha256": f"sha256:{'d' * 64}",
                "sample_fingerprint": f"sha256:{'e' * 64}",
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
        expected_dataset_fingerprint=f"sha256:{'f' * 64}",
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
            lambda payload: payload.update(
                dataset_fingerprint=f"sha256:{'e' * 64}"
            ),
            "dataset identity",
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
            expected_dataset_fingerprint=f"sha256:{'f' * 64}",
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
            expected_dataset_fingerprint=f"sha256:{'f' * 64}",
            expected_sample_count=1,
        )


def _passing_formal_audit(cache_dir="/cache"):
    return {
        "schema_version": 3,
        "passed": True,
        "formal_cache_gate_passed": True,
        "formal_gate_passed": True,
        "complete_file_audit": True,
        "complete_reference_audit": True,
        "dataset_reference_audit_enabled": True,
        "strict_getter_used": True,
        "dataset_length": 277713,
        "expected_sample_count": 277713,
        "audited_sample_count": 277713,
        "replacement_count": 0,
        "strict_lower_fetch_error_count": 0,
        "orphan_cache_file_count": 0,
        "file_errors": [],
        "reference_errors": [],
        "missing_referenced_files": [],
        "foreign_cache_files": [],
        "cache_dir": str(Path(cache_dir).resolve()),
        "cache_inventory_fingerprint": "sha256:" + "c" * 64,
        "manifest": {"manifest_fingerprint": "sha256:" + "b" * 64},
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
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()

    initialization_only, blockers = validate_eval_mode(
        mode="formal",
        checkpoint_path=checkpoint,
        sample_count=400,
        git_dirty=False,
        condition_audit=_passing_formal_audit(cache_dir),
        condition_cache_dir=cache_dir,
        condition_manifest_fingerprint="sha256:" + "b" * 64,
        condition_inventory_fingerprint="sha256:" + "c" * 64,
    )

    assert initialization_only is False
    assert blockers == []


@pytest.mark.parametrize(
    ("sample_count", "git_dirty", "audit_update", "message"),
    [
        (399, False, {}, "400 samples"),
        (400, True, {}, "clean Git worktree"),
        (400, False, {"complete_file_audit": False}, "full schema-5 cache audit"),
        (400, False, {"formal_gate_passed": False}, "full schema-5 cache audit"),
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
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    audit = _passing_formal_audit(cache_dir)
    audit.update(audit_update)

    with pytest.raises(ValueError, match=message):
        validate_eval_mode(
            mode="formal",
            checkpoint_path=checkpoint,
            sample_count=sample_count,
            git_dirty=git_dirty,
            condition_audit=audit,
            condition_cache_dir=cache_dir,
            condition_manifest_fingerprint="sha256:" + "b" * 64,
            condition_inventory_fingerprint="sha256:" + "c" * 64,
        )


@pytest.mark.parametrize(
    ("audit_update", "argument_update"),
    [
        ({"schema_version": 2}, {}),
        ({"audited_sample_count": 277712}, {}),
        ({"strict_getter_used": False}, {}),
        ({"orphan_cache_file_count": 1}, {}),
        ({"cache_dir": "/different-cache"}, {}),
        (
            {},
            {"condition_manifest_fingerprint": "sha256:" + "d" * 64},
        ),
        (
            {},
            {"condition_inventory_fingerprint": "sha256:" + "d" * 64},
        ),
    ],
)
def test_formal_mode_binds_audit_to_active_cache(
    tmp_path,
    audit_update,
    argument_update,
):
    checkpoint = tmp_path / "step.pt"
    checkpoint.write_bytes(b"checkpoint")
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    audit = _passing_formal_audit(cache_dir)
    audit.update(audit_update)
    arguments = {
        "mode": "formal",
        "checkpoint_path": checkpoint,
        "sample_count": 400,
        "git_dirty": False,
        "condition_audit": audit,
        "condition_cache_dir": cache_dir,
        "condition_manifest_fingerprint": "sha256:" + "b" * 64,
        "condition_inventory_fingerprint": "sha256:" + "c" * 64,
    }
    arguments.update(argument_update)

    with pytest.raises(ValueError, match="full schema-5 cache audit"):
        validate_eval_mode(**arguments)


def test_cache_inventory_fingerprint_changes_with_directory_inventory(tmp_path):
    first = tmp_path / "a.pt"
    first.write_bytes(b"abc")
    initial = cache_inventory_fingerprint(tmp_path)

    (tmp_path / "b.pt").write_bytes(b"def")
    with_added_file = cache_inventory_fingerprint(tmp_path)
    first.write_bytes(b"longer")
    with_changed_file = cache_inventory_fingerprint(tmp_path)

    assert initial.startswith("sha256:")
    assert len({initial, with_added_file, with_changed_file}) == 3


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
    rows = _valid_formal_rows()

    validate_formal_manifest_layout(rows)

    with pytest.raises(ValueError, match="400 rows"):
        validate_formal_manifest_layout(rows[:-1])


def _selection_digest_literal(suite, task, dataset_index):
    value = (
        f"fastwam-h3-action-eval-v1\0{suite}\0{task}\0{dataset_index}"
    )
    return hashlib.sha256(value.encode()).hexdigest()


def _valid_formal_rows():
    rows = []
    next_dataset_index = 0
    for suite_id, suite in enumerate(
        sorted(
            (
                "libero_spatial",
                "libero_object",
                "libero_goal",
                "libero_10",
            )
        )
    ):
        for task_id in range(10):
            task = f"task-{task_id:02d}"
            candidates = []
            for _ in range(10):
                dataset_index = next_dataset_index
                next_dataset_index += 1
                candidates.append(
                    (
                        _selection_digest_literal(
                            suite,
                            task,
                            dataset_index,
                        ),
                        dataset_index,
                    )
                )
            for sample_id, (selection_digest, dataset_index) in enumerate(
                sorted(candidates)
            ):
                rows.append(
                    {
                        "suite": suite,
                        "task": task,
                        "dataset_index": dataset_index,
                        "selection_digest": selection_digest,
                        "flow_seed": (
                            3600
                            + suite_id * 1_000_000
                            + task_id * 10_000
                            + sample_id * 100
                        ),
                    }
                )
    return rows


@pytest.mark.parametrize("mutation", ["seed", "digest", "order"])
def test_formal_manifest_layout_rejects_protocol_mutation(mutation):
    rows = _valid_formal_rows()
    if mutation == "seed":
        rows[0]["flow_seed"] += 1
    elif mutation == "digest":
        rows[0]["selection_digest"] = "f" * 64
    else:
        rows[0], rows[1] = rows[1], rows[0]

    with pytest.raises(ValueError, match="formal manifest protocol"):
        validate_formal_manifest_layout(rows)


def test_formal_manifest_protocol_requires_pinned_committed_sha():
    rows = _valid_formal_rows()
    manifest_sha = "sha256:" + "a" * 64

    validate_formal_manifest_protocol(
        rows,
        manifest_sha256=manifest_sha,
        pinned_manifest_sha256=manifest_sha,
    )

    with pytest.raises(ValueError, match="not pinned"):
        validate_formal_manifest_protocol(
            rows,
            manifest_sha256=manifest_sha,
            pinned_manifest_sha256=None,
        )
    with pytest.raises(ValueError, match="committed formal manifest"):
        validate_formal_manifest_protocol(
            rows,
            manifest_sha256=manifest_sha,
            pinned_manifest_sha256="sha256:" + "b" * 64,
        )


def test_sample_has_padding_checks_every_runtime_padding_mask():
    clean = {
        key: torch.zeros(2, dtype=torch.bool)
        for key in (
            "action_is_pad",
            "action_dim_is_pad",
            "image_is_pad",
            "proprio_is_pad",
            "proprio_dim_is_pad",
        )
    }
    assert sample_has_padding(clean) is False

    for key in clean:
        padded = {name: value.clone() for name, value in clean.items()}
        padded[key][0] = True
        assert sample_has_padding(padded) is True


def test_partition_is_stable_across_world_sizes():
    rows = [{"dataset_index": index} for index in range(8)]

    assert [
        row["dataset_index"]
        for row in partition_manifest_rows(rows, rank=1, world_size=3)
    ] == [1, 4, 7]


@pytest.mark.parametrize(
    ("rank", "world_size", "message"),
    [(-1, 2, "rank"), (2, 2, "rank"), (0, 0, "world_size")],
)
def test_partition_rejects_invalid_distributed_coordinates(
    rank,
    world_size,
    message,
):
    with pytest.raises(ValueError, match=message):
        partition_manifest_rows([], rank=rank, world_size=world_size)


def _infer_sample():
    return {
        "video": torch.zeros(3, 5, 224, 448),
        "action": torch.ones(32, 7),
        "proprio": torch.arange(32 * 8, dtype=torch.float32).view(32, 8),
        "proprio_dim_is_pad": torch.tensor(
            [False, False, False, False, False, False, False, True]
        ),
        "prompt_embeds": torch.zeros(4, 5376),
        "prompt_token_tags": torch.tensor([0, 1, 1, 2]),
        "prompt_attention_mask": torch.tensor([True, True, True, False]),
    }


def test_infer_kwargs_never_include_ground_truth_action():
    sample = _infer_sample()

    kwargs = build_infer_kwargs(sample, flow_seed=3600)

    assert "action" not in kwargs
    assert kwargs["prompt"] is None
    assert kwargs["num_video_frames"] == 5
    assert kwargs["action_horizon"] == 32
    assert kwargs["num_inference_steps"] == 10
    assert kwargs["rand_device"] == "cpu"
    assert kwargs["seed"] == 3600
    assert kwargs["decode_video"] is False
    assert torch.equal(kwargs["input_image"], sample["video"][:, 0])
    assert torch.equal(kwargs["proprio"], sample["proprio"][0])
    assert torch.equal(kwargs["prompt_embeds"], sample["prompt_embeds"])
    assert torch.equal(
        kwargs["prompt_token_tags"], sample["prompt_token_tags"]
    )
    assert torch.equal(
        kwargs["prompt_attention_mask"], sample["prompt_attention_mask"]
    )


@pytest.mark.parametrize(
    ("field", "replacement", "message"),
    [
        ("video", torch.zeros(3, 4, 224, 448), r"video must be \[3,5,224,448\]"),
        ("action", torch.zeros(31, 7), r"action must be \[32,7\]"),
        ("proprio", torch.zeros(32, 7), r"proprio must be \[32,8\]"),
        ("prompt_embeds", torch.zeros(4, 5120), "schema-5 prompt_embeds"),
        ("prompt_token_tags", torch.zeros(3), "prompt_token_tags"),
        ("prompt_attention_mask", torch.ones(3), "prompt_attention_mask"),
    ],
)
def test_infer_kwargs_reject_incompatible_sample_contract(
    field,
    replacement,
    message,
):
    sample = _infer_sample()
    sample[field] = replacement

    with pytest.raises(ValueError, match=message):
        build_infer_kwargs(sample, flow_seed=3600)


def test_sample_data_fingerprint_binds_target_proprio_and_padding():
    sample = _infer_sample()
    sample["action_is_pad"] = torch.zeros(32, dtype=torch.bool)
    initial = sample_data_fingerprint(sample)

    changed_action = {
        key: value.clone() if isinstance(value, torch.Tensor) else value
        for key, value in sample.items()
    }
    changed_action["action"][0, 0] += 1
    changed_padding = {
        key: value.clone() if isinstance(value, torch.Tensor) else value
        for key, value in sample.items()
    }
    changed_padding["action_is_pad"][0] = True

    assert initial.startswith("sha256:")
    assert sample_data_fingerprint(sample) == initial
    assert sample_data_fingerprint(changed_action) != initial
    assert sample_data_fingerprint(changed_padding) != initial


def test_dataset_identity_binds_metadata_and_lengths(tmp_path: Path):
    dataset_dir = tmp_path / "libero_spatial_no_noops_lerobot"
    metadata_dir = dataset_dir / "meta"
    metadata_dir.mkdir(parents=True)
    for filename in (
        "info.json",
        "tasks.jsonl",
        "episodes.jsonl",
        "episodes_stats.jsonl",
    ):
        (metadata_dir / filename).write_text(f"{filename}\n")

    initial = build_dataset_identity([str(dataset_dir)], [123])
    repeated = build_dataset_identity([str(dataset_dir)], [123])
    changed_length = build_dataset_identity([str(dataset_dir)], [124])
    (metadata_dir / "tasks.jsonl").write_text("changed\n")
    changed_metadata = build_dataset_identity([str(dataset_dir)], [123])

    assert initial == repeated
    assert initial["fingerprint"].startswith("sha256:")
    assert initial["datasets"][0]["suite"] == "libero_spatial"
    assert initial["datasets"][0]["length"] == 123
    assert changed_length["fingerprint"] != initial["fingerprint"]
    assert changed_metadata["fingerprint"] != initial["fingerprint"]


def test_output_directory_must_be_new_or_empty(tmp_path: Path):
    output_dir = tmp_path / "run"
    ensure_fresh_output_directory(output_dir)
    assert output_dir.is_dir()

    (output_dir / "old-report.json").write_text("{}")
    with pytest.raises(FileExistsError, match="output directory is not empty"):
        ensure_fresh_output_directory(output_dir)


def _worker_merge_fixture():
    manifest_rows = [
        {
            "dataset_index": 5,
            "suite": "libero_spatial",
            "task": "task-a",
            "flow_seed": 3600,
            "condition_cache_key": "a" * 64,
            "condition_cache_payload_sha256": "sha256:" + "a" * 64,
            "sample_fingerprint": "sha256:" + "d" * 64,
        },
        {
            "dataset_index": 1,
            "suite": "libero_spatial",
            "task": "task-b",
            "flow_seed": 3700,
            "condition_cache_key": "b" * 64,
            "condition_cache_payload_sha256": "sha256:" + "b" * 64,
            "sample_fingerprint": "sha256:" + "e" * 64,
        },
        {
            "dataset_index": 9,
            "suite": "libero_spatial",
            "task": "task-b",
            "flow_seed": 3800,
            "condition_cache_key": "c" * 64,
            "condition_cache_payload_sha256": "sha256:" + "c" * 64,
            "sample_fingerprint": "sha256:" + "f" * 64,
        },
    ]

    def sample(row, error, support):
        target = torch.zeros(32, 7)
        pred = torch.full((32, 7), float(error))
        valid_mask = torch.zeros(32, 7, dtype=torch.bool)
        valid_mask.view(-1)[:support] = True
        return {
            **row,
            "pred_normalized": pred,
            "target_normalized": target,
            "pred_raw": pred.clone(),
            "target_raw": target.clone(),
            "valid_mask": valid_mask,
            "inference_wall_seconds": float(row["dataset_index"]),
            "peak_allocated_gib": 1.0,
            "peak_reserved_gib": 2.0,
        }

    worker_payloads = [
        {
            "schema_version": 1,
            "rank": 0,
            "world_size": 2,
            "contract_fingerprint": "sha256:" + "d" * 64,
            "samples": [
                sample(manifest_rows[1], error=3.0, support=7),
                sample(manifest_rows[0], error=1.0, support=1),
            ],
        },
        {
            "schema_version": 1,
            "rank": 1,
            "world_size": 2,
            "contract_fingerprint": "sha256:" + "d" * 64,
            "samples": [sample(manifest_rows[2], error=3.0, support=7)],
        },
    ]
    return manifest_rows, worker_payloads


def test_worker_merge_orders_manifest_and_pools_sufficient_statistics():
    manifest_rows, worker_payloads = _worker_merge_fixture()

    merged = merge_worker_payloads(
        worker_payloads,
        manifest_rows=manifest_rows,
        expected_world_size=2,
        expected_contract_fingerprint="sha256:" + "d" * 64,
    )

    assert [row["dataset_index"] for row in merged["samples"]] == [5, 1, 9]
    assert merged["summary"]["pooled_overall"]["normalized"]["mae"] == (
        pytest.approx(43.0 / 15.0)
    )
    assert merged["summary"]["macro_task"]["action_mae_normalized"] == (
        pytest.approx(2.0)
    )
    assert merged["summary"]["macro_task"]["task_count"] == 2
    assert merged["summary"]["pooled_overall"]["non_finite_count"] == 0
    assert merged["summary"]["non_finite_count"] == 0
    assert isinstance(merged["summary"]["macro_task"]["non_finite_count"], int)
    assert set(merged["summary"]["by_task"]) == {
        "libero_spatial/task-a",
        "libero_spatial/task-b",
    }
    assert set(merged["summary"]["by_suite"]) == {"libero_spatial"}
    assert len(merged["summary"]["by_horizon"]) == 32
    assert len(merged["summary"]["by_dimension"]) == 7


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("duplicate", "duplicate dataset index"),
        ("missing", "missing dataset indices"),
        ("metadata", "contract fingerprint"),
    ],
)
def test_worker_merge_rejects_invalid_shards(mutation, message):
    manifest_rows, worker_payloads = _worker_merge_fixture()
    if mutation == "duplicate":
        worker_payloads[1]["samples"][0]["dataset_index"] = 1
    elif mutation == "missing":
        worker_payloads[1]["samples"] = []
    else:
        worker_payloads[1]["contract_fingerprint"] = "sha256:" + "e" * 64

    with pytest.raises(ValueError, match=message):
        merge_worker_payloads(
            worker_payloads,
            manifest_rows=manifest_rows,
            expected_world_size=2,
            expected_contract_fingerprint="sha256:" + "d" * 64,
        )


def _report_metadata(contract=None):
    return {
        "formal": False,
        "formal_blockers": ["initialization_only"],
        "provenance": {"commit": "abc"},
        "contract": (
            {"mode": "initialization-smoke"}
            if contract is None
            else contract
        ),
        "checkpoint": {"initialization_only": True},
        "dataset": {"sample_count": 3},
        "condition_cache": {"schema_version": 5},
        "runtime": {"world_size": 2},
    }


def test_report_and_csv_outputs_follow_strict_contract(tmp_path: Path):
    manifest_rows, worker_payloads = _worker_merge_fixture()
    merged = merge_worker_payloads(
        worker_payloads,
        manifest_rows=manifest_rows,
        expected_world_size=2,
        expected_contract_fingerprint="sha256:" + "d" * 64,
    )

    contract = {
        "evaluation": "h3-offline-action-chunk-v1",
        "mode": "initialization-smoke",
        "num_samples": 3,
    }
    write_evaluation_outputs(
        tmp_path,
        merged=merged,
        report_metadata=_report_metadata(contract),
        contract=contract,
    )

    report = json.loads((tmp_path / "report.json").read_text())
    assert report["schema_version"] == 1
    assert report["evaluation"] == "h3-offline-action-chunk-v1"
    assert report["summary"] == merged["summary"]
    with (tmp_path / "rows.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [int(row["dataset_index"]) for row in rows] == [5, 1, 9]
    assert rows[0]["mode"] == "initialization-smoke"
    assert "action_mae_normalized" in rows[0]
    assert "action_mae_raw" in rows[0]
    assert "direction_accuracy" in rows[0]
    assert "gripper_accuracy" in rows[0]
    assert (tmp_path / "EVAL_CONTRACT.txt").read_text().splitlines() == [
        "evaluation=h3-offline-action-chunk-v1",
        "mode=initialization-smoke",
        "num_samples=3",
    ]
    assert not list(tmp_path.glob(".*.tmp.*"))


def test_report_rejects_nan_without_leaving_partial_files(tmp_path: Path):
    contract = {"evaluation": "h3-offline-action-chunk-v1"}
    metadata = _report_metadata(contract)
    metadata["runtime"]["wall_seconds"] = float("nan")

    with pytest.raises(ValueError, match="JSON"):
        write_evaluation_outputs(
            tmp_path,
            merged={"samples": [], "rows": [], "summary": {}},
            report_metadata=metadata,
            contract=contract,
        )

    assert not (tmp_path / "report.json").exists()
    assert not list(tmp_path.glob(".*.tmp.*"))


def test_report_rejects_contract_metadata_mismatch(tmp_path: Path):
    with pytest.raises(ValueError, match="report contract does not match"):
        write_evaluation_outputs(
            tmp_path,
            merged={"samples": [], "rows": [], "summary": {}},
            report_metadata=_report_metadata(),
            contract={"mode": "formal"},
        )
