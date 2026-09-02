import inspect
from pathlib import Path
import tomllib

import pytest
import torch
from omegaconf import OmegaConf
from PIL import Image

from fastwam.models.minimax_h3.fastwam import FastWAMH3
from fastwam.runtime import (
    _prepare_h3_inference_state,
    create_fastwam_h3,
    run_inference,
)


ROOT = Path(__file__).resolve().parents[3]


def minimal_kwargs():
    return {
        "model_path": "/models/MiniMax-H3/FL2VA",
        "video_dit_config": {
            "num_layers": 50,
            "num_attention_heads": 56,
            "attention_head_dim": 128,
            "video_attention_mask_mode": "bidirectional",
        },
        "action_dim": 7,
        "state_dim": 8,
        "action_horizon": 32,
        "action_token_rope": True,
        "video_scheduler": {
            "train_shift": 12.0,
            "infer_shift": 12.0,
            "num_train_timesteps": 1000,
        },
        "action_scheduler": {
            "train_shift": 5.0,
            "infer_shift": 5.0,
            "num_train_timesteps": 1000,
        },
        "loss": {"lambda_video": 1.0, "lambda_action": 1.0},
        "load_text_encoder": True,
        "text_encoder_device": "cuda:3",
        "keyframe_condition_strength": 0.999,
        "video_fps": 24.0,
        "action_fps": 8.0,
        "use_gradient_checkpointing": False,
        "model_dtype": torch.float32,
        "device": "cpu",
    }


def test_runtime_wires_scheme_b_dimensions_schedulers_and_lora(monkeypatch):
    captured = {}
    sentinel = object()

    def fake_from_pretrained(cls, **kwargs):
        captured.update(kwargs)
        return sentinel

    monkeypatch.setattr(
        FastWAMH3, "from_pretrained", classmethod(fake_from_pretrained)
    )

    assert create_fastwam_h3(**minimal_kwargs()) is sentinel
    assert captured["load_text_encoder"] is True
    assert captured["text_encoder_device"] == "cuda:3"
    assert captured["video_train_shift"] == 12.0
    assert captured["action_train_shift"] == 5.0
    assert captured["keyframe_condition_strength"] == 0.999
    assert captured["loss_lambda_video"] == 1.0
    assert captured["loss_lambda_action"] == 1.0
    assert captured["state_dim"] == 8
    assert captured["action_dim"] == 7
    assert captured["action_horizon"] == 32
    assert captured["action_token_rope"] is True
    assert captured["use_gradient_checkpointing"] is False
    assert captured["gradient_checkpointing_blocks"] is None


def test_scheme_b_does_not_expose_full_backbone_trainability_switch():
    assert "freeze_video_expert" not in inspect.signature(
        create_fastwam_h3
    ).parameters
    assert "freeze_video_expert" not in inspect.signature(
        FastWAMH3.__init__
    ).parameters


def test_runtime_requires_complete_video_scheduler():
    kwargs = minimal_kwargs()
    kwargs["video_scheduler"] = None

    with pytest.raises(ValueError, match="video_scheduler"):
        create_fastwam_h3(**kwargs)


def test_runtime_rejects_non_32_action_horizon():
    kwargs = minimal_kwargs()
    kwargs["action_horizon"] = 31

    with pytest.raises(ValueError, match="action_horizon"):
        create_fastwam_h3(**kwargs)


def test_h3_yaml_selects_only_scheme_b_runtime():
    config = OmegaConf.load(ROOT / "configs/model/fastwam_h3.yaml")
    raw = OmegaConf.to_container(config, resolve=False)

    assert config.load_text_encoder is True
    assert config.keyframe_condition_strength == 0.999
    assert config.video_dit_config.video_attention_mask_mode == "bidirectional"
    assert "audio_latents_dim" not in config.video_dit_config
    assert raw["action_dim"] == "${data.train.processor.action_output_dim}"
    assert raw["state_dim"] == "${data.train.processor.proprio_output_dim}"
    assert config.action_horizon == 32
    assert config.action_token_rope is True
    assert "action_dit_config" not in config
    assert "action_dit_pretrained_path" not in config
    assert "freeze_video_expert" not in config
    assert config.loss.lambda_video == 1.0
    assert config.loss.lambda_action == 1.0


def test_h3_task_uses_native_prompt_path_and_no_t5_cache():
    config = OmegaConf.load(
        ROOT / "configs/task/libero_h3_uncond_2cam224_1e-4.yaml"
    )
    data_config = OmegaConf.load(ROOT / "configs/data/libero_2cam.yaml")

    assert config.data.train.text_embedding_cache_dir is None
    assert config.data.train.h3_condition_cache_dir is not None
    assert config.data.train.h3_vae_cache_dir.endswith("libero_2cam224_f22")
    assert config.data.train.max_padding_retry == 50
    assert config.model.action_fps == pytest.approx(24.0 * 32 / 21)
    assert config.model.load_text_encoder is False
    assert config.model.load_vae is False
    assert data_config.train.num_frames == 33
    assert config.data.train.num_video_frames == 22
    assert config.data.train.action_video_freq_ratio is None
    assert config.vae_cache_prefetch_batch_size == 2
    assert config.vae_cache_num_workers == 4
    assert config.batch_size == 1
    assert config.model.use_gradient_checkpointing is True
    assert config.gradient_accumulation_steps == 16


def test_transformers_pin_exposes_qwen3_vl_release():
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())

    dependencies = pyproject["project"]["dependencies"]
    assert "transformers==4.57.6" in dependencies


def test_h3_cli_inference_prepares_required_state_and_action_horizon():
    inference = OmegaConf.create(
        {
            "action_horizon": 32,
            "proprio": [0.1, 0.2, 0.3, 0.4],
            "proprio_dim_is_pad": [False, False, True, False],
        }
    )

    prepared = _prepare_h3_inference_state(inference, expected_state_dim=4)

    assert prepared["action_horizon"] == 32
    assert torch.allclose(
        prepared["proprio"], torch.tensor([0.1, 0.2, 0.3, 0.4])
    )
    assert prepared["proprio_dim_is_pad"].tolist() == [False, False, True, False]


def test_h3_cli_inference_rejects_missing_state():
    inference = OmegaConf.create({"action_horizon": 32})

    with pytest.raises(ValueError, match="proprio"):
        _prepare_h3_inference_state(inference, expected_state_dim=4)


def test_h3_cli_inference_passes_state_and_persists_primary_action(
    monkeypatch, tmp_path
):
    class FakeH3Model:
        inference_accepts_ground_truth_action = False
        device = torch.device("cpu")
        torch_dtype = torch.float32
        video_fps = 24.0
        text_conditioner = object()
        video_expert = type("BackboneInfo", (), {"state_dim": 4})()

        def __init__(self):
            self.kwargs = None

        def eval(self):
            return self

        def infer(self, **kwargs):
            self.kwargs = kwargs
            return {
                "video_latents": torch.ones(2, 2, 2, 2),
                "action": torch.arange(6).view(2, 3),
            }

    model = FakeH3Model()
    saved_video = {}
    monkeypatch.setattr("fastwam.runtime.instantiate", lambda *args, **kwargs: model)
    monkeypatch.setattr(
        "fastwam.runtime.save_mp4",
        lambda video, path, fps: saved_video.update(
            {"video": video, "path": path, "fps": fps}
        ),
    )
    image_path = tmp_path / "f0.png"
    Image.new("RGB", (32, 32)).save(image_path)
    output_mp4 = tmp_path / "aux.mp4"
    cfg = OmegaConf.create(
        {
            "mixed_precision": "no",
            "model": {"_target_": "unused"},
            "inference": {
                "device": "cpu",
                "input_image_path": str(image_path),
                "width": 32,
                "height": 32,
                "output_mp4": str(output_mp4),
                "prompt": "move",
                "num_frames": 5,
                "num_inference_steps": 3,
                "seed": 1,
                "action_horizon": 2,
                "proprio": [0.1, 0.2, 0.3, 0.4],
            },
        }
    )

    result = run_inference(cfg)

    assert model.kwargs["action_horizon"] == 2
    assert model.kwargs["proprio"].shape == (4,)
    assert "action" not in model.kwargs
    assert model.kwargs["decode_video"] is False
    assert saved_video == {}
    assert result["video_path"] is None
    assert result["video_latents_path"].endswith("aux.video_latents.pt")
    assert result["action_path"].endswith("aux.action.pt")
    assert torch.equal(
        torch.load(result["action_path"], weights_only=True),
        torch.arange(6).view(2, 3),
    )
