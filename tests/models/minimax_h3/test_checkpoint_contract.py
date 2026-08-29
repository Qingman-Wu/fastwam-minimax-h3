import pytest
import torch
import torch.nn as nn

from fastwam.models.minimax_h3.fastwam import FastWAMH3
from fastwam.models.minimax_h3.video_dit import MiniMaxH3VideoBackbone


class CheckpointVAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()), requires_grad=False)


def make_model(*, alpha=4.0, fingerprint="sha256:test-h3"):
    video = MiniMaxH3VideoBackbone(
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
        action_token_rope=True,
        use_gradient_checkpointing=False,
    )
    video.inject_attention_lora(rank=2, alpha=alpha, dropout=0.1)
    return FastWAMH3(
        video_expert=video,
        vae=CheckpointVAE(),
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
        h3_lora_alpha=alpha,
        h3_lora_dropout=0.1,
        base_h3_fingerprint=fingerprint,
    )


def test_schema4_checkpoint_round_trip_saves_only_scheme_b_and_lora(tmp_path):
    model = make_model()
    with torch.no_grad():
        model.video_expert.action_out_head.weight.fill_(0.25)
        for index, branch in enumerate(model._named_h3_lora_branches().values()):
            branch.lora_b.weight.fill_(index + 1)
    expected_new = {
        name: parameter.detach().clone()
        for name, parameter in model.video_expert.scheme_b_named_parameters().items()
    }
    expected_lora = {
        name: branch.lora_b.weight.detach().clone()
        for name, branch in model._named_h3_lora_branches().items()
    }
    path = tmp_path / "scheme-b-v4.pt"

    model.save_checkpoint(path, step=17)
    payload = torch.load(path, map_location="cpu", weights_only=True)

    assert payload["schema_version"] == 4
    assert payload["backbone"] == "MiniMax-H3-FL2VA-Scheme-B-v1"
    assert payload["step"] == 17
    assert payload["base_h3_fingerprint"] == "sha256:test-h3"
    assert set(payload["scheme_b_new_modules"]) == set(expected_new)
    assert "video_expert" not in payload
    assert "action_expert" not in payload
    assert payload["scheme_b_config"] == model._scheme_b_checkpoint_config()
    assert set(payload["h3_lora"]) == {
        "blocks.0.attn.qkv_proj",
        "blocks.0.attn.out_proj",
    }

    restored = make_model()
    restored.load_checkpoint(path)
    for name, parameter in restored.video_expert.scheme_b_named_parameters().items():
        assert torch.equal(parameter, expected_new[name]), name
    for name, branch in restored._named_h3_lora_branches().items():
        assert torch.equal(branch.lora_b.weight, expected_lora[name])


@pytest.mark.parametrize(
    "field,value,match",
    [
        ("schema_version", 3, "schema-4"),
        ("backbone", "MiniMax-H3-FL2VA-Scheme-A", "backbone"),
        ("base_h3_fingerprint", "sha256:other", "fingerprint"),
    ],
)
def test_schema4_rejects_incompatible_checkpoint_family(
    tmp_path, field, value, match
):
    path = tmp_path / "scheme-b-v4.pt"
    make_model().save_checkpoint(path)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    payload[field] = value
    torch.save(payload, path)

    with pytest.raises(ValueError, match=match):
        make_model().load_checkpoint(path)


def test_schema4_rejects_config_and_lora_semantic_mismatches(tmp_path):
    path = tmp_path / "scheme-b-v4.pt"
    make_model(alpha=4.0).save_checkpoint(path)

    with pytest.raises(ValueError, match="LoRA config"):
        make_model(alpha=2.0).load_checkpoint(path)

    payload = torch.load(path, map_location="cpu", weights_only=True)
    payload["scheme_b_config"]["action_token_rope"] = False
    torch.save(payload, path)
    with pytest.raises(ValueError, match="Scheme-B config"):
        make_model(alpha=4.0).load_checkpoint(path)


@pytest.mark.parametrize("mutation", ["missing", "unexpected", "shape", "finite"])
def test_schema4_validates_all_new_tensors_before_copying(tmp_path, mutation):
    path = tmp_path / "scheme-b-v4.pt"
    source = make_model()
    source.save_checkpoint(path)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    state = payload["scheme_b_new_modules"]
    key = "action_out_head.weight"
    if mutation == "missing":
        state.pop(key)
    elif mutation == "unexpected":
        state["unexpected.weight"] = torch.zeros(1)
    elif mutation == "shape":
        state[key] = state[key][:-1]
    else:
        state[key] = state[key].clone()
        state[key].view(-1)[0] = float("nan")
    torch.save(payload, path)

    restored = make_model()
    before = {
        name: parameter.detach().clone()
        for name, parameter in restored.video_expert.scheme_b_named_parameters().items()
    }
    with pytest.raises(ValueError, match="Scheme-B|shape|finite"):
        restored.load_checkpoint(path)
    after = restored.video_expert.scheme_b_named_parameters()
    assert all(torch.equal(after[name], value) for name, value in before.items())


def test_schema4_rejects_wrong_lora_tensor_shape_before_copy(tmp_path):
    path = tmp_path / "scheme-b-v4.pt"
    make_model().save_checkpoint(path)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    branch = payload["h3_lora"]["blocks.0.attn.qkv_proj"]
    branch["lora_b.weight"] = branch["lora_b.weight"][:-1]
    torch.save(payload, path)

    with pytest.raises(ValueError, match="LoRA.*shape"):
        make_model().load_checkpoint(path)
