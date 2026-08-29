import torch

from fastwam.models.minimax_h3.video_dit import MiniMaxH3VideoBackbone


def _tiny_backbone(*, action_token_rope: bool = True):
    torch.manual_seed(11)
    return MiniMaxH3VideoBackbone(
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
        action_token_rope=action_token_rope,
        use_gradient_checkpointing=False,
    ).eval()


def _joint_inputs():
    generator = torch.Generator().manual_seed(23)
    return {
        "qwen_embeddings": torch.randn((1, 2, 5), generator=generator),
        "qwen_tags": torch.tensor([[0, 1]], dtype=torch.long),
        "qwen_valid": torch.ones(1, 2, dtype=torch.bool),
        "clean_keyframe_latents": torch.randn(
            (1, 2, 1, 2, 2), generator=generator
        ),
        "noisy_video_latents": torch.randn(
            (1, 2, 2, 2, 2), generator=generator
        ),
        "video_timestep": torch.tensor([200.0]),
        "noisy_action_tokens": torch.randn((1, 4, 3), generator=generator),
        "action_timestep": torch.tensor([800.0]),
        "state_tokens": torch.randn((1, 4), generator=generator),
        "action_valid": torch.ones(1, 4, dtype=torch.bool),
        "keyframe_condition_strength": 0.999,
        "video_fps": 24.0,
        "action_fps": 24.0 * 4 / 21,
        "video_timestep_scale": 1000.0,
        "action_timestep_scale": 1000.0,
        "return_debug": True,
    }


def _open_action_gates(model):
    hidden_size = model.hidden_size
    with torch.no_grad():
        for block in model.blocks:
            bias = block.action_adaln_proj.linear.bias.view(6, hidden_size)
            bias[2].fill_(0.5)
            bias[5].fill_(0.5)


def test_single_stream_layout_and_output_shapes():
    model = _tiny_backbone()
    inputs = _joint_inputs()
    output = model.forward_joint(**inputs)
    assert output["video_prediction"].shape == inputs["noisy_video_latents"].shape
    assert output["action_prediction"].shape == inputs["noisy_action_tokens"].shape
    layout = output["debug"]["layout"]
    assert layout["h3"] == output["debug"]["h3_valid"].shape[1]
    assert layout["state"] == 1
    assert layout["action"] == inputs["noisy_action_tokens"].shape[1]


def test_action_change_cannot_change_video_or_state():
    model = _tiny_backbone()
    _open_action_gates(model)
    inputs = _joint_inputs()
    baseline = model.forward_joint(**inputs)
    changed = dict(inputs)
    changed["noisy_action_tokens"] = inputs["noisy_action_tokens"] + 4
    perturbed = model.forward_joint(**changed)
    assert torch.equal(baseline["video_prediction"], perturbed["video_prediction"])
    assert torch.equal(
        baseline["debug"]["state_final_hidden"],
        perturbed["debug"]["state_final_hidden"],
    )


def test_state_change_cannot_change_video_but_changes_action():
    model = _tiny_backbone()
    _open_action_gates(model)
    inputs = _joint_inputs()
    baseline = model.forward_joint(**inputs)
    changed = dict(inputs)
    changed["state_tokens"] = inputs["state_tokens"] + 4
    perturbed = model.forward_joint(**changed)
    assert torch.equal(baseline["video_prediction"], perturbed["video_prediction"])
    assert not torch.equal(
        baseline["action_prediction"], perturbed["action_prediction"]
    )


def test_video_change_changes_state_and_action():
    model = _tiny_backbone()
    _open_action_gates(model)
    inputs = _joint_inputs()
    baseline = model.forward_joint(**inputs)
    changed = dict(inputs)
    changed["noisy_video_latents"] = inputs["noisy_video_latents"] + 4
    perturbed = model.forward_joint(**changed)
    assert not torch.equal(
        baseline["debug"]["state_final_hidden"],
        perturbed["debug"]["state_final_hidden"],
    )
    assert not torch.equal(
        baseline["action_prediction"], perturbed["action_prediction"]
    )


def test_later_action_changes_earlier_action_prediction():
    model = _tiny_backbone()
    _open_action_gates(model)
    inputs = _joint_inputs()
    baseline = model.forward_joint(**inputs)
    changed = dict(inputs)
    changed_action = inputs["noisy_action_tokens"].clone()
    changed_action[:, 3] += 4
    changed["noisy_action_tokens"] = changed_action
    perturbed = model.forward_joint(**changed)
    assert not torch.equal(
        baseline["action_prediction"][:, 0],
        perturbed["action_prediction"][:, 0],
    )


def test_action_rope_off_zeroes_only_action_frequencies():
    debug = _tiny_backbone(action_token_rope=False).forward_joint(
        **_joint_inputs()
    )["debug"]
    assert torch.count_nonzero(debug["action_rope_freqs"]) == 0
    assert torch.count_nonzero(debug["state_rope_freqs"]) > 0


def test_state_uses_current_video_frame_position():
    debug = _tiny_backbone().forward_joint(**_joint_inputs())["debug"]
    assert torch.equal(
        debug["state_mm_position_ids"],
        debug["current_video_mm_position_ids"],
    )
    assert torch.equal(
        debug["current_video_mm_position_ids"][..., 0], torch.tensor([[2.0]])
    )
    assert torch.count_nonzero(debug["state_mm_position_ids"][..., 1:]) == 0


def test_invalid_action_rows_are_zero_and_cannot_change_valid_outputs():
    model = _tiny_backbone()
    _open_action_gates(model)
    inputs = _joint_inputs()
    inputs["action_valid"] = torch.tensor([[True, True, True, False]])
    baseline = model.forward_joint(**inputs)["action_prediction"]
    changed = dict(inputs)
    changed_action = inputs["noisy_action_tokens"].clone()
    changed_action[:, 3] += 1_000
    changed["noisy_action_tokens"] = changed_action
    perturbed = model.forward_joint(**changed)["action_prediction"]

    assert torch.equal(baseline[:, :3], perturbed[:, :3])
    assert torch.count_nonzero(baseline[:, 3]) == 0
    assert torch.count_nonzero(perturbed[:, 3]) == 0


def test_h3_time_embedder_receives_clean_direction_progress():
    debug = _tiny_backbone().forward_joint(**_joint_inputs())["debug"]
    assert torch.allclose(debug["h3_progress_video"], torch.tensor([0.8]))
    assert torch.allclose(debug["h3_progress_action"], torch.tensor([0.2]))
    assert torch.allclose(debug["h3_progress_keyframe"], torch.tensor([0.999]))
