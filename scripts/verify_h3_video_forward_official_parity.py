"""Compare complete official and FastWAM H3 video-only forward paths."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from diffusers.models.transformers.transformer_minimax_h3 import (
    MiniMaxH3Transformer3DModel,
)
from fastwam.models.minimax_h3.packed_sequence import build_h3_packed_sample
from fastwam.models.minimax_h3.video_dit import load_h3_video_backbone


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--transformer-dir",
        default="/root/wuqingman/models/MiniMax-H3/FL2VA/transformer",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--atol", type=float, default=0.0)
    parser.add_argument("--rtol", type=float, default=0.0)
    return parser.parse_args()


def _inputs() -> dict[str, torch.Tensor]:
    generator = torch.Generator(device="cpu").manual_seed(20260823)
    return {
        "qwen": torch.randn(1, 3, 5120, generator=generator).to(
            torch.bfloat16
        ),
        "tags": torch.tensor([1, 0, 1], dtype=torch.long),
        "keyframe": torch.randn(
            1, 24, 1, 2, 2, generator=generator, dtype=torch.float32
        ),
        "video": torch.randn(
            1, 24, 2, 2, 2, generator=generator, dtype=torch.float32
        ),
    }


def _patchify(latents: torch.Tensor) -> torch.Tensor:
    batch, channels, frames, height, width = latents.shape
    value = latents.reshape(
        batch, channels, frames, 1, height // 2, 2, width // 2, 2
    )
    value = torch.einsum("bctrhpwq->bthwcrpq", value)
    return value.reshape(batch, frames * (height // 2) * (width // 2), -1)


@torch.no_grad()
def _map_attention_block(local, official) -> None:
    official.norm1.weight.copy_(local.norm1.weight)
    official.norm2.weight.copy_(local.norm2.weight)
    official.attn.norm_q.weight.copy_(local.attn.q_norm.weight)
    official.attn.norm_k.weight.copy_(local.attn.k_norm.weight)
    official.attn.to_out[0].weight.copy_(local.attn.out_proj.weight)
    fused = local.attn.qkv_proj.weight.view(
        local.attn.num_heads,
        3,
        local.attn.head_dim,
        local.attn.qkv_proj.in_features,
    )
    official.attn.to_q.weight.copy_(fused[:, 0].flatten(0, 1))
    official.attn.to_k.weight.copy_(fused[:, 1].flatten(0, 1))
    official.attn.to_v.weight.copy_(fused[:, 2].flatten(0, 1))
    official.attn.fuse_projections()
    official.attn.to_qkv.weight.copy_(
        torch.cat(
            (
                official.attn.to_q.weight,
                official.attn.to_k.weight,
                official.attn.to_v.weight,
            )
        )
    )
    official.attn.processor._attention_backend = "native"
    local_gate, local_up = local.mlp.fc1.weight.chunk(2, dim=0)
    official.ff.net[0].proj.weight.copy_(
        torch.cat((local_up, local_gate), dim=0)
    )
    official.ff.net[2].weight.copy_(local.mlp.fc2.weight)
    if hasattr(local, "adaln_proj"):
        official.adaln_proj.linear.load_state_dict(
            local.adaln_proj.linear.state_dict()
        )


@torch.no_grad()
def _load_official_from_local_checkpoint(
    transformer_dir: str,
    device: torch.device,
) -> MiniMaxH3Transformer3DModel:
    config = json.loads((Path(transformer_dir) / "config.json").read_text())
    previous_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        with torch.device(device):
            official = MiniMaxH3Transformer3DModel(
                num_attention_heads=config["num_attention_heads"],
                attention_head_dim=config["attention_head_dim"],
                hidden_size=config["hidden_size"],
                num_layers=config["num_layers"],
                num_refiner_layers=config["token_refiner_num_layers"],
                ffn_dim=config["ffn_hidden_size"],
                in_channels=config["latents_dim"],
                audio_in_channels=config["audio_latents_dim"],
                patch_size=tuple(config["patch_size"]),
                text_dim=config["text_dim"],
                freq_dim=config["timestep_input_dim"],
                time_embed_hidden_dim=config["time_embed_hidden_size"],
                time_embed_dim=config["time_embed_dim"],
                rope_freq_dim=config["rope_inv_freq_len"],
                norm_eps=config["norm_eps"],
                qk_norm_eps=config["qk_norm_eps"],
                final_norm_eps=config["final_norm_eps"],
            )
    finally:
        torch.set_default_dtype(previous_dtype)
    official.proj_in.float()
    official.audio_proj_in.float()
    official.time_embedder.float()
    official.proj_out.float()
    official.audio_proj_out.float()

    local = load_h3_video_backbone(
        transformer_dir, device="cpu", dtype=torch.bfloat16
    )
    official.proj_in.load_state_dict(local.video_patch_proj.state_dict())
    official.context_embedder.load_state_dict(local.condition_proj.state_dict())
    for local_block, official_block in zip(
        local.token_refiner.blocks, official.token_refiner.refiner_blocks
    ):
        _map_attention_block(local_block, official_block)
    official.token_refiner.final_norm.weight.copy_(
        local.token_refiner.final_norm.weight
    )
    official.time_embedder.linear_1.load_state_dict(
        local.time_embedder.proj_in.state_dict()
    )
    official.time_embedder.linear_2.load_state_dict(
        local.time_embedder.proj_out.state_dict()
    )
    official.rope.inv_freq.copy_(local.rope.inv_freq)
    for local_block, official_block in zip(
        local.blocks, official.transformer_blocks
    ):
        _map_attention_block(local_block, official_block)
    official.norm_out.norm.weight.copy_(local.final_layer.norm.weight)
    official.norm_out.linear.load_state_dict(
        local.final_layer.adaln_proj.linear.state_dict()
    )
    official.proj_out.load_state_dict(local.final_layer.video_out.state_dict())
    del local
    gc.collect()
    return official.eval()


@torch.no_grad()
def _official_forward(
    transformer_dir: str,
    device: torch.device,
    inputs: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    model = _load_official_from_local_checkpoint(transformer_dir, device)

    keyframe = inputs["keyframe"].to(device)
    video = inputs["video"].to(device)
    keyframe_patches = _patchify(keyframe)
    video_patches = _patchify(video)
    packed = build_h3_packed_sample(
        qwen_tags=inputs["tags"].to(device),
        latent_t=2,
        latent_h=2,
        latent_w=2,
    )
    video_indices = torch.cat(
        (packed.keyframe_indices, packed.video_target_indices)
    )
    target_progress = torch.tensor(0.375, device=device)
    keyframe_progress = torch.tensor(0.999, device=device)
    progress = torch.stack((target_progress, keyframe_progress))
    timestep_indices = torch.zeros(
        packed.sequence_length, device=device, dtype=torch.long
    )
    timestep_indices[packed.keyframe_indices] = 1
    first_hidden = []
    hook = model.transformer_blocks[0].register_forward_pre_hook(
        lambda _module, args: first_hidden.append(args[0].detach().cpu())
    )
    output = model(
        hidden_states=torch.cat((keyframe_patches, video_patches), dim=1),
        audio_hidden_states=torch.empty(
            1, 0, model.config.audio_in_channels, device=device
        ),
        encoder_hidden_states=inputs["qwen"].to(device),
        timestep=progress,
        timestep_indices=timestep_indices,
        token_tags=packed.token_tags.to(device),
        position_ids=packed.position_ids.to(device),
        video_indices=video_indices.to(device),
        audio_indices=torch.empty(0, device=device, dtype=torch.long),
        text_indices=packed.text_indices.to(device),
    ).sample
    hook.remove()
    target_rows = output[:, packed.keyframe_indices.numel() :].cpu()
    projected = first_hidden[0]
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return projected, target_rows


@torch.no_grad()
def _local_forward(
    transformer_dir: str,
    device: torch.device,
    inputs: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    model = load_h3_video_backbone(
        transformer_dir, device=device, dtype=torch.bfloat16
    )
    qwen = inputs["qwen"].to(device)
    tags = inputs["tags"].to(device)
    cu = torch.tensor([0, qwen.shape[1]], device=device, dtype=torch.int32)
    refined = model.refine_text_condition(qwen[0], tags, cu).unsqueeze(0)
    keyframe_patches, keyframe_meta = model.patchify(
        inputs["keyframe"].to(device)
    )
    video_patches, video_meta = model.patchify(inputs["video"].to(device))
    projected_video = model.project_video_patches(
        torch.cat((keyframe_patches, video_patches), dim=1)
    )
    hidden = torch.cat((refined, projected_video), dim=1)
    projected = hidden.detach().cpu()
    packed = build_h3_packed_sample(
        qwen_tags=tags,
        latent_t=video_meta["ft"],
        latent_h=video_meta["height"],
        latent_w=video_meta["width"],
    )
    progress = torch.tensor([0.375, 0.999], device=device)
    timestep_indices = torch.zeros(
        packed.sequence_length, device=device, dtype=torch.long
    )
    timestep_indices[packed.keyframe_indices] = 1
    combined_indices = (
        timestep_indices * 3 + packed.token_tags.to(device)
    ).unsqueeze(0)
    time_embedding = model.time_embedder(progress)
    rope = model.rope(packed.position_ids.to(device))
    for block in model.blocks:
        q, k, v, modulation = block.pre_attention(
            hidden, time_embedding, rope, combined_indices
        )
        attended = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
        ).transpose(1, 2)
        hidden = block.post_attention(hidden, attended, modulation)
    logits = model.final_layer(
        hidden, time_embedding, timestep_indices.unsqueeze(0)
    )
    target_rows = logits[:, qwen.shape[1] + keyframe_patches.shape[1] :]
    del keyframe_meta
    return projected, target_rows.cpu()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    inputs = _inputs()
    official_projected, official_target = _official_forward(
        args.transformer_dir, device, inputs
    )
    local_projected, local_target = _local_forward(
        args.transformer_dir, device, inputs
    )
    torch.testing.assert_close(
        local_projected,
        official_projected,
        atol=args.atol,
        rtol=args.rtol,
    )
    # FastWAM applies the released model's velocity sign only after unpatchify.
    torch.testing.assert_close(
        local_target,
        official_target,
        atol=args.atol,
        rtol=args.rtol,
    )
    print(
        "official_video_forward_parity=PASS "
        f"projected_shape={tuple(local_projected.shape)} "
        f"target_shape={tuple(local_target.shape)}"
    )


if __name__ == "__main__":
    main()
