import sys
from argparse import Namespace

import pytest
import torch

import scripts.audit_h3_scheme_b as scheme_b_audit
from scripts.diagnose_h3_joint_gradient import (
    _action_rollout_metrics,
    _beta_sweep,
    _gradient_stats,
    _representation_drift,
)
from scripts.audit_h3_scheme_b import (
    _condition_cache_report,
    _parse_args,
    _parameter_audit,
    _set_scheme_b_trainability,
    _vae_cache_report,
)
from scripts.smoke_h3_b2_memory import _PaddedH3ConditionDataset
from fastwam.datasets.h3_condition_cache import (
    initialize_h3_condition_cache,
    save_h3_condition_cache,
)
from fastwam.datasets.h3_vae_cache import (
    initialize_h3_vae_cache,
    save_h3_vae_cache,
)
from fastwam.models.minimax_h3.video_dit import (
    H3LoRALinear,
    MiniMaxH3VideoBackbone,
)


def test_gradient_stats_report_norm_ratio_and_cosine():
    stats = _gradient_stats(
        [torch.tensor([3.0, 4.0])],
        [torch.tensor([6.0, 8.0])],
    )

    assert stats["video_grad_norm"] == pytest.approx(5.0)
    assert stats["action_grad_norm"] == pytest.approx(10.0)
    assert stats["action_to_video_norm_ratio"] == pytest.approx(2.0)
    assert stats["cosine"] == pytest.approx(1.0)


def test_beta_sweep_reports_scaled_gradient_balance():
    sweep = _beta_sweep(
        {
            "video_grad_norm": 2.0,
            "action_grad_norm": 20.0,
            "cosine": 0.0,
        },
        [0.1],
    )

    assert sweep["0.1"]["scaled_action_to_video_norm_ratio"] == pytest.approx(1.0)
    assert sweep["0.1"]["combined_to_video_norm_ratio"] == pytest.approx(2**0.5)
    assert sweep["0.1"]["combined_video_cosine"] == pytest.approx(2**-0.5)


def test_representation_drift_is_zero_for_identical_hidden_states():
    hidden = torch.randn(2, 3, 4)

    drift = _representation_drift(hidden, hidden.clone())

    assert drift["rms"] == pytest.approx(0.0)
    assert drift["relative_l2"] == pytest.approx(0.0)
    assert drift["cosine"] == pytest.approx(1.0)


def test_lora_linear_captures_local_output_ratio():
    base = torch.nn.Linear(2, 2, bias=False)
    torch.nn.init.eye_(base.weight)
    projection = H3LoRALinear(
        base,
        rank=1,
        alpha=1.0,
        dropout=0.0,
    )
    projection.capture_diagnostics = True
    projection(torch.ones(1, 1, 2))

    assert projection.diagnostic_stats["lora_to_base_rms_ratio"] == 0.0

    torch.nn.init.ones_(projection.lora.lora_a.weight)
    torch.nn.init.ones_(projection.lora.lora_b.weight)
    projection(torch.ones(1, 1, 2))

    assert projection.diagnostic_stats["lora_to_base_rms_ratio"] == pytest.approx(2.0)


class _TinyConditionDataset:
    def __len__(self):
        return 2

    def __getitem__(self, index):
        return index

    def collate_fn(self, samples):
        del samples
        return {
            "prompt_embeds": torch.ones(2, 3, 4),
            "prompt_token_tags": torch.tensor([[1, 1, 1], [1, 1, 0]]),
            "prompt_attention_mask": torch.tensor(
                [[True, True, True], [True, True, False]]
            ),
        }


def test_memory_smoke_padding_creates_contiguous_valid_rows():
    dataset = _PaddedH3ConditionDataset(_TinyConditionDataset(), pad_to_length=5)

    batch = dataset.collate_fn([0, 1])

    assert batch["prompt_embeds"].shape == (2, 5, 4)
    assert batch["prompt_attention_mask"].all()


def test_action_rollout_metrics_ignore_padded_times_and_dimensions():
    target = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    predicted = target.clone()
    predicted[0, 0] = 2.0
    predicted[0, 1] = 1_000.0
    predicted[1] = -1_000.0

    metrics = _action_rollout_metrics(
        predicted,
        target,
        action_is_pad=torch.tensor([False, True]),
        action_dim_is_pad=torch.tensor([False, True]),
    )

    assert metrics["valid_element_count"] == 1
    assert metrics["l1"] == pytest.approx(1.0)
    assert metrics["mse"] == pytest.approx(1.0)


def test_scheme_b_parameter_audit_is_exclusive_and_tracks_trainability():
    backbone = MiniMaxH3VideoBackbone(
        hidden_size=8,
        ffn_hidden_size=16,
        num_layers=1,
        token_refiner_num_layers=0,
        num_attention_heads=2,
        attention_head_dim=8,
        latents_dim=2,
        patch_size=(1, 2, 2),
        text_dim=5,
        timestep_input_dim=4,
        time_embed_hidden_size=8,
        time_embed_dim=8,
        rope_inv_freq_len=1,
        state_dim=4,
        action_dim=3,
        action_horizon=4,
    )
    backbone.inject_attention_lora(rank=2, alpha=2.0)
    _set_scheme_b_trainability(backbone)

    audit = _parameter_audit(backbone)

    assert audit["total"]["parameters"] == (
        audit["frozen_official_h3"]["parameters"]
        + audit["attention_lora"]["parameters"]
        + audit["scheme_b_new"]["parameters"]
    )
    assert audit["frozen_official_h3"]["trainable_parameters"] == 0
    assert (
        audit["attention_lora"]["trainable_parameters"]
        == audit["attention_lora"]["parameters"]
    )
    assert (
        audit["scheme_b_new"]["trainable_parameters"]
        == audit["scheme_b_new"]["parameters"]
    )
    assert audit["meta_parameter_names"] == []
    assert audit["meta_buffer_names"] == []


def test_full_audit_defaults_to_libero_geometry_and_always_forwards(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "audit_h3_scheme_b.py",
            "--mode",
            "full-load",
            "--model-path",
            "/model",
            "--output-json",
            str(tmp_path / "audit.json"),
        ],
    )

    args = _parse_args()

    assert args.state_dim == 8
    assert args.action_dim == 7
    assert args.text_length == 140
    assert args.latent_frames == 7
    assert args.latent_height == 14
    assert args.latent_width == 28
    assert not hasattr(args, "attempt_forward")


def test_audit_strictly_reads_cache_payloads(tmp_path):
    vae_dir = tmp_path / "vae"
    initialize_h3_vae_cache(
        vae_dir,
        vae_fingerprint="sha256:vae",
        processor_signature="sha256:processor",
    )
    video = torch.zeros(3, 5, 32, 32)
    vae_path = save_h3_vae_cache(
        vae_dir,
        video=video,
        clean_keyframe_latents=torch.zeros(24, 1, 2, 2),
        video_posterior_mean=torch.zeros(24, 2, 2, 2),
        video_posterior_logvar=torch.zeros(24, 2, 2, 2),
    )
    condition_dir = tmp_path / "condition"
    initialize_h3_condition_cache(
        condition_dir,
        qwen_checkpoint_fingerprint="sha256:qwen",
        processor_fingerprint="sha256:processor",
    )
    condition_path = save_h3_condition_cache(
        condition_dir,
        first_frame=video[:, 0],
        instruction="move",
        embeddings=torch.zeros(3, 5120),
        token_tags=torch.tensor([1, 0, 1]),
    )

    vae_report = _vae_cache_report(str(vae_dir))
    condition_report = _condition_cache_report(str(condition_dir))

    assert vae_report["status"] == "passed"
    assert vae_report["sample_path"] == str(vae_path.resolve())
    assert vae_report["posterior_shape"] == [24, 2, 2, 2]
    assert condition_report["status"] == "passed"
    assert condition_report["sample_path"] == str(condition_path.resolve())
    assert condition_report["embedding_shape"] == [3, 5120]


def test_full_audit_cannot_pass_when_forward_fails(monkeypatch, tmp_path):
    class ForwardFailureBackbone:
        action_horizon = 32

        def forward_joint(self, **kwargs):
            del kwargs
            raise RuntimeError("forward sentinel")

    monkeypatch.setattr(
        scheme_b_audit,
        "load_h3_video_backbone",
        lambda *args, **kwargs: ForwardFailureBackbone(),
    )
    monkeypatch.setattr(
        scheme_b_audit, "_set_scheme_b_trainability", lambda backbone: None
    )
    monkeypatch.setattr(
        scheme_b_audit,
        "_parameter_audit",
        lambda backbone: {
            "action_adaln_proj": {"parameters": 4_336_819_200},
            "meta_parameter_names": [],
            "meta_buffer_names": [],
        },
    )
    monkeypatch.setattr(
        scheme_b_audit, "_full_forward_inputs", lambda *args, **kwargs: {}
    )
    args = Namespace(
        model_path=str(tmp_path),
        vae_cache_dir=None,
        condition_cache_dir=None,
        state_dim=8,
        action_dim=7,
        text_length=140,
        latent_frames=7,
        latent_height=14,
        latent_width=28,
    )

    report = scheme_b_audit._run_full_load(args, torch.device("cpu"))

    assert report["status"] == "failed"
    assert report["load"]["status"] == "passed"
    assert report["forward"]["status"] == "failed"
    assert report["forward"]["message"] == "forward sentinel"
