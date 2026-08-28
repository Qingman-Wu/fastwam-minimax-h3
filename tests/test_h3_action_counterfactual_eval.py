import csv
import json
from pathlib import Path

import pytest
import torch

from scripts.eval_h3_action_counterfactual import (
    _build_action_variants,
    _build_result_row,
    _checkpoint_metadata,
    _evaluate_variant_losses,
    _load_selected_samples,
    _shuffled_partner_positions,
    _summarize_rows,
    _validate_request,
    _write_reports,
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


def test_result_row_uses_real_loss_as_counterfactual_baseline():
    row = _build_result_row(
        sample_index=3,
        shuffled_index=7,
        progress=0.5,
        losses={"real": 2.0, "zero": 3.0, "shuffled": 1.0},
    )

    assert row["zero_margin"] == pytest.approx(1.0)
    assert row["shuffled_margin"] == pytest.approx(-1.0)
    assert row["zero_relative_margin"] == pytest.approx(0.5)
    assert row["shuffled_relative_margin"] == pytest.approx(-0.5)
    assert row["real_beats_zero"] is True
    assert row["real_beats_shuffled"] is False


def test_summary_reports_hand_calculated_means_medians_and_win_rates():
    rows = [
        _build_result_row(
            0,
            1,
            0.5,
            {"real": 1.0, "zero": 3.0, "shuffled": 2.0},
        ),
        _build_result_row(
            1,
            0,
            0.5,
            {"real": 2.0, "zero": 1.0, "shuffled": 5.0},
        ),
    ]

    summary = _summarize_rows(rows)

    assert summary["overall"]["zero_margin_mean"] == pytest.approx(0.5)
    assert summary["overall"]["zero_margin_median"] == pytest.approx(0.5)
    assert summary["overall"]["real_beats_zero_rate"] == pytest.approx(0.5)
    assert summary["overall"]["shuffled_margin_mean"] == pytest.approx(2.0)
    assert summary["by_progress"]["0.5"] == summary["overall"]


def test_checkpoint_metadata_hashes_exact_file_bytes(tmp_path: Path):
    path = tmp_path / "checkpoint.pt"
    path.write_bytes(b"abc")
    payload = {
        "schema_version": 3,
        "step": 100000,
        "backbone": "MiniMax-H3-FL2VA-Scheme-A",
        "h3_lora_config": {"base_h3_fingerprint": "sha256:base"},
    }

    metadata = _checkpoint_metadata(path, payload)

    assert metadata["sha256"] == (
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )
    assert metadata["step"] == 100000
    assert metadata["schema_version"] == 3


def test_write_reports_creates_parseable_json_and_csv(tmp_path: Path):
    rows = [
        _build_result_row(
            0,
            1,
            0.5,
            {"real": 1.0, "zero": 2.0, "shuffled": 3.0},
        )
    ]
    report = {"schema_version": 1, "rows": rows}
    json_path = tmp_path / "report.json"
    csv_path = tmp_path / "rows.csv"

    _write_reports(json_path, csv_path, report, rows)

    assert json.loads(json_path.read_text())["schema_version"] == 1
    with csv_path.open() as handle:
        assert list(csv.DictReader(handle))[0]["sample_index"] == "0"
    assert not list(tmp_path.glob(".*.tmp.*"))


class _TinyDataset:
    def __len__(self):
        return 3

    def get_strict(self, index):
        return {
            "index": index,
            "action": torch.full((2, 1), float(index)),
        }

    def collate_fn(self, samples):
        sample = samples[0]
        return {
            "index": torch.tensor([sample["index"]]),
            "action": sample["action"].unsqueeze(0),
        }


def test_load_selected_samples_uses_strict_first_n_and_collates():
    samples = _load_selected_samples(_TinyDataset(), 2)

    assert [int(sample["index"].item()) for sample in samples] == [0, 1]
    assert all(sample["action"].shape == (1, 2, 1) for sample in samples)
