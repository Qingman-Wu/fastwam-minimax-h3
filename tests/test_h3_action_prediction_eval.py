import pytest
import torch

from fastwam.evaluation.h3_action_prediction import (
    build_action_mask,
    compute_sample_statistics,
    denormalize_action_pair,
    summarize_statistics,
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
