import csv
import json
from contextlib import nullcontext
from pathlib import Path

import pytest
import torch

from fastwam.datasets.h3_condition_cache import (
    build_h3_refined_cache_manifest,
    initialize_h3_condition_cache,
    initialize_h3_refined_condition_cache,
)
from scripts.eval_h3_action_counterfactual import (
    _build_action_variants,
    _build_result_row,
    _checkpoint_metadata,
    _evaluate_variant_losses,
    _git_provenance,
    _load_selected_samples,
    _seed_cpu_and_device,
    _shuffled_partner_positions,
    _summarize_rows,
    _validate_formal_checkpoint_payload,
    _validate_request,
    _validate_schema5_condition_cache,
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


def test_action_variant_shape_error_reports_pairing_context():
    with pytest.raises(
        ValueError,
        match=r"sample_index=4.*shuffled_index=7.*variant=shuffled",
    ):
        _build_action_variants(
            torch.zeros(1, 4, 7),
            torch.zeros(1, 3, 7),
            sample_index=4,
            shuffled_index=7,
        )


def test_formal_evaluation_requires_a_checkpoint(tmp_path: Path):
    with pytest.raises(ValueError, match="trained Scheme-A checkpoint"):
        _validate_request(2, [0.5], None, False)

    assert _validate_request(2, [0.5], None, True) is True
    checkpoint = tmp_path / "step_100000.pt"
    checkpoint.write_bytes(b"checkpoint")
    assert _validate_request(2, [0.5], checkpoint, False) is False


@pytest.mark.parametrize(
    "progress",
    [-0.01, 1.01, float("nan"), float("inf"), float("-inf")],
)
def test_progress_must_be_inside_closed_unit_interval(progress: float):
    with pytest.raises(ValueError, match="progress"):
        _validate_request(2, [progress], None, True)


@pytest.mark.parametrize(
    "payload",
    [
        {
            "schema_version": 3,
            "backbone": "MiniMax-H3-FL2VA-Scheme-A",
            "step": None,
        },
        {
            "schema_version": 3,
            "backbone": "MiniMax-H3-FL2VA-Scheme-A",
            "step": 0,
        },
        {
            "schema_version": 3,
            "backbone": "MiniMax-H3-FL2VA-Scheme-A",
            "step": True,
        },
        {"schema_version": 3, "backbone": "wrong", "step": 1},
        {
            "schema_version": 2,
            "backbone": "MiniMax-H3-FL2VA-Scheme-A",
            "step": 1,
        },
    ],
)
def test_formal_checkpoint_requires_trained_scheme_a_payload(payload):
    with pytest.raises(ValueError, match="trained Scheme-A checkpoint"):
        _validate_formal_checkpoint_payload(payload)


def test_formal_checkpoint_accepts_positive_integer_training_step():
    _validate_formal_checkpoint_payload(
        {
            "schema_version": 3,
            "backbone": "MiniMax-H3-FL2VA-Scheme-A",
            "step": 100000,
        }
    )


def test_condition_cache_gate_rejects_schema3(tmp_path: Path):
    initialize_h3_condition_cache(
        tmp_path,
        qwen_checkpoint_fingerprint="sha256:qwen",
        processor_fingerprint="sha256:processor",
    )

    with pytest.raises(ValueError, match="schema-5"):
        _validate_schema5_condition_cache(tmp_path)


def test_condition_cache_gate_accepts_valid_schema5(tmp_path: Path):
    source_manifest = initialize_h3_condition_cache(
        tmp_path / "source",
        qwen_checkpoint_fingerprint="sha256:qwen",
        processor_fingerprint="sha256:processor",
    )
    manifest = build_h3_refined_cache_manifest(
        source_manifest=source_manifest,
        source_manifest_sha256="sha256:source-manifest",
        refiner_fingerprint="sha256:refiner",
        refiner_artifact_stat_signature="stat:refiner",
        qwen_weight_shards_fingerprint="sha256:qwen-shards",
        qwen_weight_shards_stat_signature="stat:qwen-shards",
    )
    initialize_h3_refined_condition_cache(tmp_path / "refined", manifest)

    assert _validate_schema5_condition_cache(tmp_path / "refined") == manifest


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

    torch.manual_seed(999)
    caller_rng_state = torch.random.get_rng_state().clone()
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
    assert torch.equal(torch.random.get_rng_state(), caller_rng_state)


def test_device_seeding_never_calls_all_device_seed_apis(monkeypatch):
    cuda_seed_calls = []

    def reject_broad_seed(*args, **kwargs):
        raise AssertionError("broad RNG seeding API must not be called")

    monkeypatch.setattr(torch, "manual_seed", reject_broad_seed)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", reject_broad_seed)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(
        torch.cuda,
        "manual_seed",
        lambda seed: cuda_seed_calls.append(seed),
    )
    caller_rng_state = torch.random.get_rng_state().clone()
    try:
        _seed_cpu_and_device(123, torch.device("cuda:3"))
        assert cuda_seed_calls == [123]
    finally:
        torch.random.set_rng_state(caller_rng_state)


class _FailingVariantModel:
    device = torch.device("cpu")

    def training_loss(self, sample, **kwargs):
        if torch.count_nonzero(sample["action"]) == 0:
            raise RuntimeError("synthetic zero-action failure")
        return torch.tensor(1.0), {"loss_video": 1.0}


def test_variant_failure_reports_full_comparison_context():
    sample = {"action": torch.ones(1, 2, 1)}
    variants = {
        "real": torch.ones(1, 2, 1),
        "zero": torch.zeros(1, 2, 1),
        "shuffled": torch.full((1, 2, 1), 2.0),
    }

    with pytest.raises(
        RuntimeError,
        match=(
            r"sample_index=4.*shuffled_index=7.*progress=0.5.*variant=zero"
        ),
    ):
        _evaluate_variant_losses(
            _FailingVariantModel(),
            sample,
            variants,
            base_progress=torch.tensor([0.5]),
            video_noise=torch.tensor([1.0]),
            action_noise=torch.tensor([2.0]),
            keyframe_noise=torch.tensor([3.0]),
            rng_seed=123,
            sample_index=4,
            shuffled_index=7,
            progress=0.5,
        )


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


class _FailingDataset(_TinyDataset):
    def get_strict(self, index):
        if index == 1:
            raise FileNotFoundError("synthetic missing cache")
        return super().get_strict(index)


def test_load_selected_samples_reports_failing_index():
    with pytest.raises(RuntimeError, match=r"sample index=1"):
        _load_selected_samples(_FailingDataset(), 2)


def test_git_provenance_is_repo_scoped_and_hashes_evaluator(
    tmp_path: Path,
    monkeypatch,
):
    monkeypatch.chdir(tmp_path)

    provenance = _git_provenance()

    assert provenance["commit"]
    assert isinstance(provenance["dirty"], bool)
    assert len(provenance["evaluator_sha256"]) == 64
