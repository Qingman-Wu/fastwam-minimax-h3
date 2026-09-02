import torch
import torch.nn as nn

from fastwam.models.minimax_h3.fastwam import FastWAMH3
from fastwam.models.minimax_h3.video_dit import MiniMaxH3VideoBackbone


class TinyVAE(nn.Module):
    def __init__(self, first_latent_value=1.0):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()), requires_grad=False)
        self.first_latent_value = float(first_latent_value)
        self.calls = []

    def encode_video(self, video, device=None, process_image=False):
        self.calls.append(process_image)
        batch = video.shape[0]
        if process_image:
            return torch.full((batch, 2, 1, 2, 2), 3.0, device=video.device)
        latent_frames = 2 + 5 * ((video.shape[2] - 5) // 17)
        latent = torch.full(
            (batch, 2, latent_frames, 2, 2), 2.0, device=video.device
        )
        latent[:, :, 0] = self.first_latent_value
        return latent

    def encode_video_posterior(self, video, device=None):
        latent = self.encode_video(video, device=device, process_image=False).float()
        return latent, torch.full_like(latent, -100.0)

    def encode_keyframe_condition(self, image, device=None, seed=42):
        del seed
        return self.encode_video(
            image.unsqueeze(2), device=device, process_image=True
        ).float()


class TinyJointVideoExpert(nn.Module):
    num_layers = 1
    num_heads = 1
    attn_head_dim = 2
    action_dim = 3
    state_dim = 4

    def __init__(self, action_horizon=4):
        super().__init__()
        self.action_horizon = int(action_horizon)
        self.weight = nn.Parameter(torch.zeros(()), requires_grad=False)
        self.scheme_b_anchor = nn.Linear(1, 1)
        self.last_inputs = None

    def scheme_b_trainable_modules(self):
        return [self.scheme_b_anchor]

    def forward_joint(self, **kwargs):
        self.last_inputs = kwargs
        output = {
            "video_prediction": torch.zeros_like(kwargs["noisy_video_latents"]),
            "action_prediction": torch.zeros_like(kwargs["noisy_action_tokens"]),
        }
        if kwargs.get("return_debug"):
            output["debug"] = {
                "action_gate_abs_mean": torch.zeros(()),
                "action_gate_abs_max": torch.zeros(()),
                "action_gate_abs_mean_by_layer": torch.zeros(1),
                "action_gate_abs_max_by_layer": torch.zeros(1),
                "h3_hidden_by_block": {
                    int(index): torch.full((1, 2, 2), float(index))
                    for index in kwargs.get("debug_block_indices", ())
                }
            }
        return output


def make_model(
    first_latent_value=1.0,
    *,
    vae=True,
    torch_dtype=torch.float32,
    action_horizon=4,
):
    return FastWAMH3(
        video_expert=TinyJointVideoExpert(action_horizon=action_horizon),
        vae=TinyVAE(first_latent_value) if vae else None,
        text_conditioner=None,
        device="cpu",
        torch_dtype=torch_dtype,
        video_train_shift=12.0,
        video_infer_shift=12.0,
        video_num_train_timesteps=1000,
        action_train_shift=5.0,
        action_infer_shift=5.0,
        action_num_train_timesteps=1000,
        keyframe_condition_strength=0.999,
        loss_lambda_video=1.0,
        loss_lambda_action=1.0,
        video_fps=24.0,
        action_fps=None,
    )


def make_sample():
    action = torch.ones(1, 4, 3)
    action[:, 2:, 1] = 1000.0
    return {
        "video": torch.zeros(1, 3, 5, 32, 32),
        "action": action,
        "action_is_pad": torch.tensor([[False, False, True, True]]),
        "action_dim_is_pad": torch.tensor([[False, True, False]]),
        "proprio": torch.tensor([[[1.0, 2.0, 300.0, 4.0]]]),
        "proprio_is_pad": torch.tensor([[False]]),
        "proprio_dim_is_pad": torch.tensor([[False, False, True, False]]),
        "prompt_embeds": torch.zeros(1, 3, 5120),
        "prompt_token_tags": torch.tensor([[1, 0, 1]]),
        "prompt_attention_mask": torch.tensor([[True, True, True]]),
    }


def deterministic_training_loss(model, sample):
    return model.training_loss(
        sample,
        base_progress=torch.tensor([0.5]),
        video_noise=torch.zeros(1, 2, 2, 2, 2),
        action_noise=torch.zeros(1, 4, 3),
        keyframe_noise=torch.zeros(1, 2, 1, 2, 2),
    )


def test_cache_only_h3_eval_and_train_modes_allow_absent_vae():
    model = make_model(vae=False)

    model.eval()
    assert not model.video_expert.training
    assert not model.video_expert.scheme_b_anchor.training

    model.train()
    assert not model.video_expert.training
    assert model.video_expert.scheme_b_anchor.training


def test_bf16_training_keeps_video_fp32_and_action_bf16():
    model = make_model(vae=False, torch_dtype=torch.bfloat16)
    sample = make_sample()
    sample.update(
        {
            "video_posterior_mean": torch.full(
                (1, 2, 2, 2, 2), 1.001, dtype=torch.float32
            ),
            "video_posterior_logvar": torch.full(
                (1, 2, 2, 2, 2), -100.0, dtype=torch.float32
            ),
            "clean_keyframe_latents": torch.full(
                (1, 2, 1, 2, 2), 1.001, dtype=torch.float32
            ),
        }
    )

    deterministic_training_loss(model, sample)
    inputs = model.video_expert.last_inputs

    assert inputs["noisy_video_latents"].dtype == torch.float32
    assert inputs["clean_keyframe_latents"].dtype == torch.float32
    assert inputs["noisy_action_tokens"].dtype == torch.bfloat16
    assert inputs["state_tokens"].dtype == torch.bfloat16
    assert not torch.equal(
        inputs["noisy_video_latents"],
        inputs["noisy_video_latents"].to(torch.bfloat16).float(),
    )


def test_training_encodes_full_video_once_and_keyframe_separately():
    model = make_model()

    deterministic_training_loss(model, make_sample())

    assert model.vae.calls == [False, True]
    inputs = model.video_expert.last_inputs
    assert inputs["clean_keyframe_latents"].shape == (1, 2, 1, 2, 2)
    assert inputs["noisy_video_latents"].shape == (1, 2, 2, 2, 2)
    assert inputs["clean_keyframe_latents"].data_ptr() != inputs[
        "noisy_video_latents"
    ].data_ptr()


def test_22_rgb_frames_noise_and_supervise_all_seven_target_latents():
    model = make_model(action_horizon=32)
    sample = make_sample()
    sample["video"] = torch.zeros(1, 3, 22, 32, 32)
    sample["action"] = torch.ones(1, 32, 3)
    sample["action_is_pad"] = torch.zeros(1, 32, dtype=torch.bool)

    loss, metrics = model.training_loss(
        sample,
        base_progress=torch.tensor([0.5]),
        video_noise=torch.zeros(1, 2, 7, 2, 2),
        action_noise=torch.zeros(1, 32, 3),
        keyframe_noise=torch.zeros(1, 2, 1, 2, 2),
    )

    inputs = model.video_expert.last_inputs
    assert inputs["noisy_video_latents"].shape == (1, 2, 7, 2, 2)
    assert inputs["clean_keyframe_latents"].shape == (1, 2, 1, 2, 2)
    assert torch.isfinite(loss)
    assert metrics["loss_video"] > 0


def test_each_of_seven_cached_video_latents_contributes_to_loss():
    for latent_index in range(7):
        model = make_model(vae=False, action_horizon=32)
        sample = make_sample()
        sample["video"] = torch.zeros(1, 3, 22, 32, 32)
        sample["action"] = torch.ones(1, 32, 3)
        sample["action_is_pad"] = torch.zeros(1, 32, dtype=torch.bool)
        sample["video_posterior_mean"] = torch.zeros(1, 2, 7, 2, 2)
        sample["video_posterior_mean"][:, :, latent_index] = 1.0
        sample["video_posterior_logvar"] = torch.full(
            (1, 2, 7, 2, 2), -1.0e9
        )
        sample["clean_keyframe_latents"] = torch.zeros(1, 2, 1, 2, 2)

        _, metrics = model.training_loss(
            sample,
            base_progress=torch.tensor([0.5]),
            video_noise=torch.zeros(1, 2, 7, 2, 2),
            action_noise=torch.zeros(1, 32, 3),
            keyframe_noise=torch.zeros(1, 2, 1, 2, 2),
        )

        assert metrics["loss_video"] > 0, latent_index


def test_training_can_skip_vae_when_static_latents_are_cached():
    model = make_model(vae=False)
    sample = make_sample()
    sample.update(
        {
            "video_posterior_mean": torch.full((1, 2, 2, 2, 2), 2.0),
            "video_posterior_logvar": torch.full((1, 2, 2, 2, 2), -100.0),
            "clean_keyframe_latents": torch.full((1, 2, 1, 2, 2), 3.0),
        }
    )

    loss, metrics = deterministic_training_loss(model, sample)

    assert torch.isfinite(loss)
    assert metrics["loss_video"] > 0


def test_training_diagnostics_return_tensor_losses_and_h3_snapshots():
    model = make_model()

    loss, metrics, diagnostics = model.training_loss(
        make_sample(),
        base_progress=torch.tensor([0.5]),
        video_noise=torch.zeros(1, 2, 2, 2, 2),
        action_noise=torch.zeros(1, 4, 3),
        keyframe_noise=torch.zeros(1, 2, 1, 2, 2),
        return_diagnostics=True,
        debug_block_indices=[0],
    )

    assert loss.ndim == 0
    assert diagnostics["loss_video"].ndim == 0
    assert diagnostics["loss_action"].ndim == 0
    assert diagnostics["action_gate_abs_mean"] == 0
    assert diagnostics["action_gate_abs_max"] == 0
    assert diagnostics["h3_hidden_by_block"][0].shape == (1, 2, 2)
    assert metrics["loss_video"] == float(diagnostics["loss_video"])


def test_video_loss_includes_first_temporal_latent():
    first_small = make_model(first_latent_value=1.0)
    first_large = make_model(first_latent_value=10.0)

    _, metrics_small = deterministic_training_loss(first_small, make_sample())
    _, metrics_large = deterministic_training_loss(first_large, make_sample())

    assert metrics_large["loss_video"] > metrics_small["loss_video"]


def test_action_loss_excludes_padded_times_and_dimensions():
    model = make_model()
    sample = make_sample()
    _, metrics = deterministic_training_loss(model, sample)

    changed = make_sample()
    changed["action"][:, 2:] = 1_000_000.0
    changed["action"][:, :, 1] = -1_000_000.0
    _, changed_metrics = deterministic_training_loss(model, changed)

    assert metrics["loss_action"] == changed_metrics["loss_action"]


def test_action_padding_is_removed_before_action_projection():
    model = make_model()

    deterministic_training_loss(model, make_sample())

    noisy_action = model.video_expert.last_inputs["noisy_action_tokens"]
    assert torch.equal(noisy_action[:, :, 1], torch.zeros(1, 4))
    assert torch.equal(noisy_action[:, 2:], torch.zeros(1, 2, 3))


def test_action_projection_receives_scheduler_noisy_target_not_clean_action():
    model = make_model()
    sample = make_sample()
    sample["action"] = torch.arange(12, dtype=torch.float32).view(1, 4, 3)
    sample["action_is_pad"] = torch.zeros(1, 4, dtype=torch.bool)
    sample["action_dim_is_pad"] = torch.zeros(1, 3, dtype=torch.bool)
    action_noise = torch.full((1, 4, 3), -2.0)
    base_progress = torch.tensor([0.5])

    model.training_loss(
        sample,
        base_progress=base_progress,
        video_noise=torch.zeros(1, 2, 2, 2, 2),
        action_noise=action_noise,
        keyframe_noise=torch.zeros(1, 2, 1, 2, 2),
    )

    action_timestep = model.train_action_scheduler.timestep_from_progress(
        base_progress, dtype=torch.float32
    )
    expected = model.train_action_scheduler.add_noise(
        sample["action"], action_noise, action_timestep
    )
    actual = model.video_expert.last_inputs["noisy_action_tokens"]
    assert torch.equal(actual, expected)
    assert not torch.equal(actual, sample["action"])


def test_state_is_current_aligned_condition_and_invalid_dimensions_are_zero():
    model = make_model()

    deterministic_training_loss(model, make_sample())

    state = model.video_expert.last_inputs["state_tokens"]
    assert torch.equal(state, torch.tensor([[1.0, 2.0, 0.0, 4.0]]))


def test_state_condition_only_uses_f0_even_if_observation_mask_is_longer():
    model = make_model()
    sample = make_sample()
    sample["proprio_is_pad"] = torch.tensor(
        [[False, False, False, False, False]]
    )

    deterministic_training_loss(model, sample)

    assert torch.equal(
        model.video_expert.last_inputs["state_tokens"],
        torch.tensor([[1.0, 2.0, 0.0, 4.0]]),
    )


def test_shared_progress_produces_separate_video_and_action_sigmas():
    model = make_model()

    _, metrics = deterministic_training_loss(model, make_sample())

    assert model.video_expert.last_inputs["video_timestep"].dtype == torch.float32
    assert model.video_expert.last_inputs["action_timestep"].dtype == torch.float32
    assert metrics["base_progress_mean"] == 0.5
    assert metrics["sigma_video_mean"] != metrics["sigma_action_mean"]
    assert metrics["sigma_video_mean"] > metrics["sigma_action_mean"]


def test_keyframe_is_near_clean_and_has_no_loss_row():
    model = make_model()

    deterministic_training_loss(model, make_sample())

    keyframe = model.video_expert.last_inputs["clean_keyframe_latents"]
    assert torch.allclose(keyframe, torch.full_like(keyframe, 2.997))
    assert "keyframe_loss_mask" not in model.video_expert.last_inputs


def test_real_tiny_single_stream_checkpoints_when_frozen_video_is_eval(monkeypatch):
    torch.manual_seed(17)
    video_expert = MiniMaxH3VideoBackbone(
        hidden_size=8,
        ffn_hidden_size=16,
        num_layers=3,
        token_refiner_num_layers=1,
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
        action_horizon=3,
        use_gradient_checkpointing=True,
        gradient_checkpointing_blocks=2,
    ).eval()
    for module in video_expert.scheme_b_trainable_modules():
        module.train()
    original_checkpoint = torch.utils.checkpoint.checkpoint
    checkpoint_calls = 0

    def recording_checkpoint(*args, **kwargs):
        nonlocal checkpoint_calls
        checkpoint_calls += 1
        return original_checkpoint(*args, **kwargs)

    monkeypatch.setattr(torch.utils.checkpoint, "checkpoint", recording_checkpoint)

    output = video_expert.forward_joint(
        qwen_embeddings=torch.randn(2, 3, 5),
        qwen_tags=torch.tensor([[1, 0, 1], [1, 0, 0]]),
        qwen_valid=torch.tensor([[True, True, True], [True, True, False]]),
        clean_keyframe_latents=torch.randn(2, 2, 1, 4, 4),
        noisy_video_latents=torch.randn(2, 2, 2, 4, 4),
        video_timestep=torch.tensor([500.0, 700.0]),
        noisy_action_tokens=torch.randn(2, 3, 3),
        action_timestep=torch.tensor([300.0, 600.0]),
        state_tokens=torch.randn(2, 4),
        action_valid=torch.tensor([[True, True, True], [True, True, False]]),
        keyframe_condition_strength=0.999,
        video_fps=24.0,
        action_fps=8.0,
        return_debug=True,
        debug_block_indices=[0],
    )

    assert output["video_prediction"].shape == (2, 2, 2, 4, 4)
    assert output["action_prediction"].shape == (2, 3, 3)
    assert torch.isfinite(output["video_prediction"]).all()
    assert torch.isfinite(output["action_prediction"]).all()
    assert output["debug"]["keyframe_rows"] == 4
    assert output["debug"]["video_target_rows"] == 8
    assert output["debug"]["audio_rows"] == 0
    assert output["debug"]["h3_hidden_by_block"][0].shape == (2, 15, 8)
    assert torch.allclose(
        output["debug"]["action_progress"], torch.tensor([0.7, 0.4])
    )

    loss = (
        output["video_prediction"].float().square().mean()
        + output["action_prediction"].float().square().mean()
    )
    loss.backward()
    assert checkpoint_calls == 2
    video_grads = [
        parameter.grad
        for parameter in video_expert.parameters()
        if parameter.grad is not None
    ]
    action_grads = [
        parameter.grad
        for module in video_expert.scheme_b_trainable_modules()
        for parameter in module.parameters()
        if parameter.grad is not None
    ]
    assert video_grads and action_grads
    assert all(torch.isfinite(grad).all() for grad in video_grads + action_grads)


def test_gradient_checkpointing_blocks_validates_partial_checkpoint_range():
    common = {
        "hidden_size": 8,
        "ffn_hidden_size": 16,
        "num_layers": 3,
        "token_refiner_num_layers": 0,
        "num_attention_heads": 2,
        "attention_head_dim": 8,
        "latents_dim": 2,
        "patch_size": (1, 2, 2),
        "text_dim": 5,
        "timestep_input_dim": 4,
        "time_embed_hidden_size": 8,
        "time_embed_dim": 8,
        "rope_inv_freq_len": 1,
        "state_dim": 4,
        "action_dim": 3,
        "action_horizon": 3,
        "use_gradient_checkpointing": True,
    }
    model = MiniMaxH3VideoBackbone(
        **common, gradient_checkpointing_blocks=2
    )
    assert model.gradient_checkpointing_blocks == 2

    for invalid in (-1, 4):
        try:
            MiniMaxH3VideoBackbone(
                **common, gradient_checkpointing_blocks=invalid
            )
        except ValueError as error:
            assert "gradient_checkpointing_blocks" in str(error)
        else:
            raise AssertionError(f"expected invalid block count {invalid}")
