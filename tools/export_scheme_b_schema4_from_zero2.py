#!/usr/bin/env python3
"""Export a FastWAM-H3 Scheme-B schema-4 checkpoint from ZeRO-2 state."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path

import torch
import yaml


def h3_fingerprint(model_path: Path) -> str:
    manifests = sorted((model_path / "transformer").glob("*.json"))
    if not manifests:
        raise FileNotFoundError(f"no transformer JSON manifests below {model_path}")
    digest = hashlib.sha256()
    for manifest in manifests:
        digest.update(manifest.name.encode())
        digest.update(b"\0")
        digest.update(manifest.read_bytes())
        digest.update(b"\0")
    return f"sha256:{digest.hexdigest()}"


def is_scheme_b_parameter(name: str) -> bool:
    if name.startswith(
        ("state_encoder.", "action_in_proj.", "action_out_norm.", "action_out_head.")
    ):
        return True
    return name.startswith("blocks.") and ".action_adaln_proj." in name


def require_finite(label: str, tensors: dict[str, torch.Tensor]) -> None:
    for name, tensor in tensors.items():
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{label} {name!r} is not a tensor")
        if (tensor.is_floating_point() or tensor.is_complex()) and not bool(
            torch.isfinite(tensor).all()
        ):
            raise ValueError(f"{label} {name!r} contains non-finite values")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-state", required=True, type=Path)
    parser.add_argument("--training-config", required=True, type=Path)
    parser.add_argument("--expected-step", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    config = yaml.safe_load(args.training_config.read_text(encoding="utf-8"))
    model_config = config["model"]
    video_config = model_config["video_dit_config"]

    print(f"Loading ZeRO-2 model state with mmap: {args.model_state}", flush=True)
    state = torch.load(
        args.model_state, map_location="cpu", mmap=True, weights_only=False
    )
    if state.get("global_steps") != args.expected_step:
        raise ValueError(
            f"expected global_steps={args.expected_step}, "
            f"got {state.get('global_steps')}"
        )
    if state.get("dp_world_size") != 32:
        raise ValueError(f"expected dp_world_size=32, got {state.get('dp_world_size')}")
    module = state.get("module")
    if not isinstance(module, dict):
        raise TypeError("ZeRO-2 model state has no module tensor dictionary")

    prefix = "video_expert."
    scheme_b_new_modules = {
        name[len(prefix) :]: tensor
        for name, tensor in module.items()
        if name.startswith(prefix) and is_scheme_b_parameter(name[len(prefix) :])
    }
    if len(scheme_b_new_modules) != 109:
        raise ValueError(
            f"unexpected Scheme-B tensor count: {len(scheme_b_new_modules)} != 109"
        )

    targets = [
        f"blocks.{block_index}.attn.{projection_name}"
        for block_index in range(int(video_config["num_layers"]))
        for projection_name in ("qkv_proj", "out_proj")
    ]
    h3_lora: dict[str, dict[str, torch.Tensor]] = {}
    for target in targets:
        lora_prefix = f"{prefix}{target}.lora."
        branch = {
            name[len(lora_prefix) :]: tensor
            for name, tensor in module.items()
            if name.startswith(lora_prefix)
        }
        if set(branch) != {"lora_a.weight", "lora_b.weight"}:
            raise ValueError(f"unexpected LoRA tensors for {target}: {sorted(branch)}")
        h3_lora[target] = branch

    require_finite("Scheme-B tensor", scheme_b_new_modules)
    for target, branch in h3_lora.items():
        require_finite(f"LoRA branch {target}", branch)

    payload = {
        "schema_version": 4,
        "backbone": "MiniMax-H3-FL2VA-Scheme-B-v1",
        "scheme_b_config": {
            "hidden_size": int(video_config["hidden_size"]),
            "time_embed_dim": int(video_config["time_embed_dim"]),
            "num_layers": int(video_config["num_layers"]),
            "state_dim": int(model_config["state_dim"]),
            "action_dim": int(model_config["action_dim"]),
            "action_horizon": int(model_config["action_horizon"]),
            "action_token_rope": bool(model_config["action_token_rope"]),
            "state_position_mode": "current_frame",
            "attention_layout": "h3_state_action_segmented",
            "action_scheduler_shift": float(
                model_config["action_scheduler"]["train_shift"]
            ),
            "video_scheduler_shift": float(
                model_config["video_scheduler"]["train_shift"]
            ),
            "action_adaln_mode": "full_width_zero_init",
        },
        "scheme_b_new_modules": scheme_b_new_modules,
        "h3_lora_config": {
            "rank": int(model_config["h3_lora_rank"]),
            "alpha": float(model_config["h3_lora_alpha"]),
            "dropout": float(model_config["h3_lora_dropout"]),
            "targets": targets,
        },
        "h3_lora": h3_lora,
        "base_h3_fingerprint": h3_fingerprint(
            Path(model_config["model_path"]).resolve()
        ),
        "step": int(state["global_steps"]),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(f".{args.output.name}.tmp")
    if temporary.exists():
        temporary.unlink()
    print(
        f"Writing schema-4 checkpoint: scheme_b={len(scheme_b_new_modules)} "
        f"tensors, lora={sum(len(x) for x in h3_lora.values())} tensors, "
        f"fingerprint={payload['base_h3_fingerprint']}",
        flush=True,
    )
    torch.save(payload, temporary)
    os.replace(temporary, args.output)
    print(f"Wrote {args.output} ({args.output.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    main()
