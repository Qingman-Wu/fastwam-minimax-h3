import torch

from fastwam.models.minimax_h3.fastwam import FastWAMH3
from fastwam.models.minimax_h3.video_dit import (
    H3LoRALinear,
    MiniMaxH3VideoBackbone,
)


def parameter_grad_norm(module: torch.nn.Module) -> float:
    total = torch.zeros((), dtype=torch.float32)
    for parameter in module.parameters():
        if parameter.grad is not None:
            total = total + parameter.grad.detach().float().square().sum().cpu()
    return total.sqrt().item()


def modules_grad_norm(modules: list[torch.nn.Module]) -> float:
    total = torch.zeros((), dtype=torch.float32)
    for module in modules:
        for parameter in module.parameters():
            if parameter.grad is not None:
                total = total + parameter.grad.detach().float().square().sum().cpu()
    return total.sqrt().item()


def _tiny_model(*, use_gradient_checkpointing: bool = False) -> FastWAMH3:
    torch.manual_seed(101)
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
        use_gradient_checkpointing=use_gradient_checkpointing,
    )
    backbone.inject_attention_lora(rank=2, alpha=2.0)
    model = FastWAMH3(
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
    return model.train()


def _sample() -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(202)
    return {
        "video": torch.zeros(1, 3, 5, 32, 32),
        "video_posterior_mean": torch.randn((1, 2, 2, 2, 2), generator=generator),
        "video_posterior_logvar": torch.full((1, 2, 2, 2, 2), -100.0),
        "clean_keyframe_latents": torch.randn((1, 2, 1, 2, 2), generator=generator),
        "action": torch.randn((1, 4, 3), generator=generator),
        "action_is_pad": torch.zeros(1, 4, dtype=torch.bool),
        "action_dim_is_pad": torch.zeros(1, 3, dtype=torch.bool),
        "proprio": torch.randn((1, 1, 4), generator=generator),
        "proprio_is_pad": torch.zeros(1, 1, dtype=torch.bool),
        "proprio_dim_is_pad": torch.zeros(1, 4, dtype=torch.bool),
        "prompt_embeds": torch.randn((1, 2, 8), generator=generator),
        "prompt_token_tags": torch.tensor([[0, 1]], dtype=torch.long),
        "prompt_attention_mask": torch.ones(1, 2, dtype=torch.bool),
    }


def _loss_inputs() -> dict[str, torch.Tensor]:
    return {
        "base_progress": torch.tensor([0.5]),
        "video_noise": torch.full((1, 2, 2, 2, 2), 0.25),
        "action_noise": torch.full((1, 4, 3), -0.5),
        "keyframe_noise": torch.full((1, 2, 1, 2, 2), 0.75),
        "return_diagnostics": True,
    }


def _sidecar_gradient_branches(model: FastWAMH3) -> torch.Tensor:
    gradient = model.video_expert.blocks[0].action_adaln_proj.linear.weight.grad
    assert gradient is not None
    return gradient.view(6, model.video_expert.hidden_size, -1)


def _assert_frozen_h3_has_no_grad(model: FastWAMH3) -> None:
    block = model.video_expert.blocks[0]
    assert all(parameter.grad is None for parameter in block.mlp.parameters())
    assert all(parameter.grad is None for parameter in block.adaln_proj.parameters())
    assert all(
        parameter.grad is None
        for parameter in model.video_expert.time_embedder.parameters()
    )
    for projection in (block.attn.qkv_proj, block.attn.out_proj):
        assert isinstance(projection, H3LoRALinear)
        assert all(parameter.grad is None for parameter in projection.base.parameters())


def _forward_diagnostics(model: FastWAMH3) -> dict[str, torch.Tensor]:
    _, _, diagnostics = model.training_loss(_sample(), **_loss_inputs())
    return diagnostics


def test_phase_one_zero_gate_cold_start_gradient_contract():
    model = _tiny_model()

    diagnostics = _forward_diagnostics(model)
    diagnostics["loss_action"].backward()

    branches = _sidecar_gradient_branches(model)
    assert diagnostics["action_gate_abs_mean"] == 0
    assert diagnostics["action_gate_abs_max"] == 0
    assert parameter_grad_norm(model.video_expert.action_in_proj) > 0
    assert parameter_grad_norm(model.video_expert.action_out_norm) > 0
    assert parameter_grad_norm(model.video_expert.action_out_head) > 0
    assert branches[[2, 5]].abs().sum() > 0
    assert branches[[0, 1, 3, 4]].abs().max() == 0
    assert parameter_grad_norm(model.video_expert.state_encoder) == 0
    assert modules_grad_norm(model._h3_lora_branches()) == 0
    _assert_frozen_h3_has_no_grad(model)


def test_phase_two_gate_open_action_gradient_and_total_loss_contract():
    model = _tiny_model()
    optimizer = torch.optim.SGD(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=0.1,
    )

    phase_one = _forward_diagnostics(model)
    phase_one["loss_action"].backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    phase_two = _forward_diagnostics(model)
    assert phase_two["action_gate_abs_mean"] > 0
    assert phase_two["action_gate_abs_max"] > 0
    phase_two["loss_action"].backward()

    branches = _sidecar_gradient_branches(model)
    assert parameter_grad_norm(model.video_expert.state_encoder) > 0
    assert modules_grad_norm(model._h3_lora_branches()) > 0
    assert branches[[2, 5]].abs().sum() > 0
    assert branches[[0, 1, 3, 4]].abs().sum() > 0
    assert parameter_grad_norm(model.video_expert.action_in_proj) > 0
    assert parameter_grad_norm(model.video_expert.action_out_norm) > 0
    assert parameter_grad_norm(model.video_expert.action_out_head) > 0
    _assert_frozen_h3_has_no_grad(model)

    optimizer.zero_grad(set_to_none=True)
    total_loss, _, _ = model.training_loss(_sample(), **_loss_inputs())
    total_loss.backward()
    assert modules_grad_norm(model._h3_lora_branches()) > 0
    _assert_frozen_h3_has_no_grad(model)
