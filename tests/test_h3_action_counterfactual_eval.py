from pathlib import Path

import pytest
import torch

from scripts.eval_h3_action_counterfactual import (
    _build_action_variants,
    _evaluate_variant_losses,
    _shuffled_partner_positions,
    _validate_request,
)


def test_counterfactual_evaluation_requires_two_samples():
    with pytest.raises(ValueError, match="at least 2 samples"):
        _validate_request(1, [0.5], None, True)


def test_shuffled_partner_positions_never_pair_a_sample_with_itself():
    assert _shuffled_partner_positions(2) == [1, 0]
    assert _shuffled_partner_positions(5) == [2, 3, 4, 0, 1]


def test_action_variants_change_only_action_values():
    real = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])
    shuffled = torch.tensor([[[9.0, 8.0], [7.0, 6.0]]])

    variants = _build_action_variants(real, shuffled)

    assert set(variants) == {"real", "zero", "shuffled"}
    assert torch.equal(variants["real"], real)
    assert torch.equal(variants["zero"], torch.zeros_like(real))
    assert torch.equal(variants["shuffled"], shuffled)
    assert all(value.shape == real.shape for value in variants.values())


def test_action_variants_reject_mismatched_shapes():
    with pytest.raises(ValueError, match="shuffled action shape"):
        _build_action_variants(torch.zeros(1, 4, 7), torch.zeros(1, 3, 7))


def test_formal_evaluation_requires_a_checkpoint(tmp_path: Path):
    with pytest.raises(ValueError, match="trained Scheme-A checkpoint"):
        _validate_request(2, [0.5], None, False)

    assert _validate_request(2, [0.5], None, True) is True
    checkpoint = tmp_path / "step_100000.pt"
    checkpoint.write_bytes(b"checkpoint")
    assert _validate_request(2, [0.5], checkpoint, False) is False


@pytest.mark.parametrize("progress", [-0.01, 1.01])
def test_progress_must_be_inside_closed_unit_interval(progress: float):
    with pytest.raises(ValueError, match="progress"):
        _validate_request(2, [progress], None, True)


class _StochasticVideoLossModel:
    device = torch.device("cpu")

    def training_loss(self, sample, **kwargs):
        noise = torch.rand(())
        shared_noise_sum = sum(
            kwargs[name].float().sum()
            for name in ("video_noise", "action_noise", "keyframe_noise")
        )
        loss_video = sample["action"].float().mean() + noise + shared_noise_sum
        return loss_video, {"loss_video": float(loss_video)}


def test_variant_evaluation_resets_rng_and_reuses_shared_noise():
    sample = {"action": torch.ones(1, 2, 1)}
    variants = {
        "real": torch.ones(1, 2, 1),
        "zero": torch.zeros(1, 2, 1),
        "shuffled": torch.full((1, 2, 1), 2.0),
    }

    losses = _evaluate_variant_losses(
        _StochasticVideoLossModel(),
        sample,
        variants,
        base_progress=torch.tensor([0.5]),
        video_noise=torch.tensor([1.0]),
        action_noise=torch.tensor([2.0]),
        keyframe_noise=torch.tensor([3.0]),
        rng_seed=123,
    )

    assert losses["real"] - losses["zero"] == pytest.approx(1.0)
    assert losses["shuffled"] - losses["zero"] == pytest.approx(2.0)
