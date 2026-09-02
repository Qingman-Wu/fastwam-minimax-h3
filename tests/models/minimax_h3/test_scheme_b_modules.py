import pytest
import torch

from fastwam.models.minimax_h3.video_dit import MiniMaxH3VideoBackbone


def tiny_backbone(**overrides):
    config = {
        "hidden_size": 8,
        "ffn_hidden_size": 16,
        "num_layers": 1,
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
        "action_horizon": 4,
        "action_token_rope": True,
    }
    config.update(overrides)
    return MiniMaxH3VideoBackbone(**config)


def test_stock_adaln_shape_is_unchanged_and_action_sidecar_is_zero():
    model = tiny_backbone()
    block = model.blocks[0]
    assert block.adaln_proj.linear.weight.shape == (8 * 6 * 3, 8)
    assert block.action_adaln_proj.linear.weight.shape == (8 * 6, 8)
    assert torch.count_nonzero(block.action_adaln_proj.linear.weight) == 0
    assert torch.count_nonzero(block.action_adaln_proj.linear.bias) == 0


def test_state_action_projection_and_action_output_shapes():
    model = tiny_backbone()
    state = model.project_state(torch.zeros(2, 4))
    action = model.project_action(torch.zeros(2, 4, 3))
    prediction = model.predict_action(action)
    assert state.shape == (2, 1, 8)
    assert action.shape == (2, 4, 8)
    assert prediction.shape == (2, 4, 3)


def test_production_action_horizon_is_strictly_32_to_32():
    model = tiny_backbone(action_horizon=32)
    noisy_action = torch.zeros(2, 32, 3)
    hidden = model.project_action(noisy_action)
    assert hidden.shape == (2, 32, 8)
    assert model.predict_action(hidden).shape == noisy_action.shape
    with pytest.raises(ValueError, match="action_horizon"):
        model.project_action(torch.zeros(2, 31, 3))


def test_scheme_b_parameter_names_are_exact():
    names = set(tiny_backbone().scheme_b_named_parameters())
    assert "state_encoder.0.weight" in names
    assert "action_in_proj.weight" in names
    assert "action_out_norm.weight" in names
    assert "action_out_head.weight" in names
    assert "blocks.0.action_adaln_proj.linear.weight" in names
    assert not any("blocks.0.adaln_proj" in name for name in names)


def test_state_modulation_is_neutral_and_action_modulation_is_zero():
    model = tiny_backbone()
    block = model.blocks[0]
    hidden = torch.randn(1, 4, 8)
    time_embedding = torch.randn(2, 8)
    rope_freqs = torch.zeros(1, 4, 6)
    _, _, _, modulation = block.pre_attention_single_stream(
        hidden,
        time_embedding,
        rope_freqs,
        h3_combined_indices=torch.tensor([[0, 3]]),
        action_inverse_indices=torch.tensor([[1]]),
    )
    for branch_index, branch in enumerate(modulation):
        expected_state = 1.0 if branch_index in (2, 5) else 0.0
        assert torch.equal(
            branch[:, 2], torch.full_like(branch[:, 2], expected_state)
        )
        assert torch.count_nonzero(branch[:, 3]) == 0
