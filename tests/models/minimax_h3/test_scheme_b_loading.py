import json

import pytest
import torch
from safetensors.torch import save_file

from fastwam.models.minimax_h3.video_dit import (
    MiniMaxH3VideoBackbone,
    load_h3_video_backbone,
)


def _tiny_config():
    return {
        "hidden_size": 8,
        "ffn_hidden_size": 16,
        "num_layers": 1,
        "token_refiner_num_layers": 0,
        "num_attention_heads": 2,
        "attention_head_dim": 8,
        "latents_dim": 2,
        "patch_size": [1, 2, 2],
        "text_dim": 5,
        "timestep_input_dim": 4,
        "time_embed_hidden_size": 8,
        "time_embed_dim": 8,
        "rope_inv_freq_len": 1,
    }


def _write_official_fixture(tmp_path, *, missing_key=False, wrong_shape=False):
    torch.manual_seed(31)
    reference = MiniMaxH3VideoBackbone(
        **_tiny_config(),
        state_dim=4,
        action_dim=3,
        action_horizon=4,
    )
    new_keys = set(reference.scheme_b_named_parameters())
    official = {
        key: value.detach().clone().contiguous()
        for key, value in reference.state_dict().items()
        if key not in new_keys
    }
    if missing_key:
        official.pop(sorted(official)[0])
    if wrong_shape:
        key = next(
            name
            for name, value in official.items()
            if value.ndim > 0 and value.shape[0] > 1
        )
        official[key] = official[key][:-1].contiguous()
    shard_name = "model-00001-of-00001.safetensors"
    save_file(official, tmp_path / shard_name)
    (tmp_path / "config.json").write_text(json.dumps(_tiny_config()))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {key: shard_name for key in official}})
    )
    return official


def _load(tmp_path, **overrides):
    kwargs = {
        "device": "cpu",
        "dtype": torch.bfloat16,
        "state_dim": 4,
        "action_dim": 3,
        "action_horizon": 4,
        "action_token_rope": True,
        "use_gradient_checkpointing": False,
        "lora_rank": 2,
        "lora_alpha": 2.0,
        "lora_dropout": 0.0,
    }
    kwargs.update(overrides)
    return load_h3_video_backbone(tmp_path, **kwargs)


def test_exact_loader_preserves_official_tensors_and_materializes_only_new_modules(
    tmp_path,
):
    official = _write_official_fixture(tmp_path)
    model = _load(tmp_path, lora_rank=0)

    loaded = model.state_dict()
    for key, expected in official.items():
        assert torch.equal(loaded[key], expected), key
    assert not any(parameter.is_meta for parameter in model.parameters())
    assert not any(buffer.is_meta for buffer in model.buffers())
    assert not model.named_lora_branches()
    for name, parameter in model.scheme_b_named_parameters().items():
        assert parameter.dtype == torch.bfloat16, name
    for block in model.blocks:
        assert torch.count_nonzero(block.action_adaln_proj.linear.weight) == 0
        assert torch.count_nonzero(block.action_adaln_proj.linear.bias) == 0


def test_exact_loader_injects_attention_lora(tmp_path):
    _write_official_fixture(tmp_path)
    model = _load(tmp_path)
    assert set(model.named_lora_branches()) == {
        "blocks.0.attn.qkv_proj",
        "blocks.0.attn.out_proj",
    }


def test_exact_loader_rejects_a_missing_required_official_key(tmp_path):
    _write_official_fixture(tmp_path, missing_key=True)
    with pytest.raises((KeyError, RuntimeError), match="missing|required"):
        _load(tmp_path, lora_rank=0)


def test_exact_loader_rejects_wrong_official_tensor_shape(tmp_path):
    _write_official_fixture(tmp_path, wrong_shape=True)
    with pytest.raises(ValueError, match="shape"):
        _load(tmp_path, lora_rank=0)
