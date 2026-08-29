import torch

from fastwam.models.minimax_h3.fastwam import FastWAMH3
from fastwam.models.minimax_h3.video_dit import MiniMaxH3VideoBackbone
from fastwam.trainer import Wan22Trainer


def _model():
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
    return FastWAMH3(
        video_expert=backbone,
        vae=None,
        text_conditioner=None,
        device="cpu",
        torch_dtype=torch.float32,
        video_train_shift=12.0,
        video_infer_shift=12.0,
        video_num_train_timesteps=1000,
        action_train_shift=5.0,
        action_infer_shift=5.0,
        action_num_train_timesteps=1000,
        freeze_video_expert=True,
        h3_lora_rank=2,
        h3_lora_alpha=2.0,
    )


def test_trainer_enables_exact_scheme_b_and_attention_lora_parameters():
    model = _model()
    Wan22Trainer._apply_dit_only_train_mode(model)

    trainable = {
        name for name, parameter in model.named_parameters() if parameter.requires_grad
    }
    expected_ids = {
        id(parameter)
        for module in model.video_expert.scheme_b_trainable_modules()
        for parameter in module.parameters()
    }
    expected_ids.update(
        id(parameter)
        for branch in model._h3_lora_branches()
        for parameter in branch.parameters()
    )
    expected = {
        name
        for name, parameter in model.named_parameters()
        if id(parameter) in expected_ids
    }
    assert trainable == expected
    assert any(name.startswith("video_expert.state_encoder.") for name in trainable)
    assert any("action_adaln_proj" in name for name in trainable)
    assert any(".lora." in name for name in trainable)
    assert not any(".mlp." in name for name in trainable)
    assert not any(
        ".adaln_proj." in name and "action_adaln_proj" not in name
        for name in trainable
    )


def test_train_restores_only_scheme_b_modules_and_lora_to_train_mode():
    model = _model().eval()
    model.train()

    assert not model.video_expert.training
    assert all(
        module.training
        for module in model.video_expert.scheme_b_trainable_modules()
    )
    assert all(branch.training for branch in model._h3_lora_branches())
    assert not model.video_expert.blocks[0].mlp.training
    assert not model.video_expert.blocks[0].adaln_proj.training
