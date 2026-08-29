"""Audit Scheme-B parameter lifecycle and zero-gate gradient contracts."""

from __future__ import annotations

import argparse
import json
import platform
import traceback
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import torch
import torch.nn as nn

from fastwam.datasets.h3_condition_cache import (
    H3_CACHE_SCHEMA_VERSION,
    H3_REFINED_CACHE_SCHEMA_VERSION,
    H3_REFINED_CACHE_SUFFIX,
    _load_cache_manifest,
    load_h3_condition_cache_file,
)
from fastwam.datasets.h3_vae_cache import (
    H3_VAE_CACHE_KEYS,
    H3_VAE_CACHE_SCHEMA_VERSION,
    _tensor_digest,
    load_h3_vae_cache_manifest,
)
from fastwam.models.minimax_h3.fastwam import FastWAMH3
from fastwam.models.minimax_h3.video_dit import (
    MiniMaxH3VideoBackbone,
    load_h3_video_backbone,
)


def _gradient_norm(parameters: Iterable[nn.Parameter]) -> float:
    total = torch.zeros((), dtype=torch.float32)
    for parameter in parameters:
        if parameter.grad is not None:
            total += parameter.grad.detach().float().square().sum().cpu()
    return total.sqrt().item()


def _parameter_group_report(
    named_parameters: dict[str, nn.Parameter],
) -> dict[str, Any]:
    parameters = list(named_parameters.values())
    return {
        "parameter_tensors": len(parameters),
        "parameters": sum(parameter.numel() for parameter in parameters),
        "trainable_parameters": sum(
            parameter.numel() for parameter in parameters if parameter.requires_grad
        ),
        "grad_is_none_tensors": sum(parameter.grad is None for parameter in parameters),
        "grad_norm_fp32": _gradient_norm(parameters),
        "dtypes": dict(
            sorted(Counter(str(parameter.dtype) for parameter in parameters).items())
        ),
    }


def _named_parameter_families(
    backbone: MiniMaxH3VideoBackbone,
) -> dict[str, dict[str, nn.Parameter]]:
    named = dict(backbone.named_parameters())
    scheme_b = backbone.scheme_b_named_parameters()
    lora = {name: parameter for name, parameter in named.items() if ".lora." in name}
    scheme_b_ids = {id(parameter) for parameter in scheme_b.values()}
    lora_ids = {id(parameter) for parameter in lora.values()}
    if scheme_b_ids & lora_ids:
        raise RuntimeError("Scheme-B and Attention LoRA parameter families overlap")
    official = {
        name: parameter
        for name, parameter in named.items()
        if id(parameter) not in scheme_b_ids | lora_ids
    }
    families = {
        "total": named,
        "frozen_official_h3": official,
        "attention_lora": lora,
        "scheme_b_new": scheme_b,
        "state_encoder": {
            name: parameter
            for name, parameter in scheme_b.items()
            if name.startswith("state_encoder.")
        },
        "action_in_proj": {
            name: parameter
            for name, parameter in scheme_b.items()
            if name.startswith("action_in_proj.")
        },
        "action_out_norm": {
            name: parameter
            for name, parameter in scheme_b.items()
            if name.startswith("action_out_norm.")
        },
        "action_out_head": {
            name: parameter
            for name, parameter in scheme_b.items()
            if name.startswith("action_out_head.")
        },
        "action_adaln_proj": {
            name: parameter
            for name, parameter in scheme_b.items()
            if ".action_adaln_proj." in name
        },
    }
    new_breakdown = (
        len(families["state_encoder"])
        + len(families["action_in_proj"])
        + len(families["action_out_norm"])
        + len(families["action_out_head"])
        + len(families["action_adaln_proj"])
    )
    if new_breakdown != len(scheme_b):
        raise RuntimeError("Unclassified Scheme-B parameter tensors")
    if len(official) + len(lora) + len(scheme_b) != len(named):
        raise RuntimeError("Parameter family audit does not cover the backbone")
    return families


def _parameter_audit(backbone: MiniMaxH3VideoBackbone) -> dict[str, Any]:
    families = _named_parameter_families(backbone)
    report = {
        name: _parameter_group_report(parameters)
        for name, parameters in families.items()
    }
    report["meta_parameter_names"] = [
        name for name, parameter in backbone.named_parameters() if parameter.is_meta
    ]
    report["meta_buffer_names"] = [
        name for name, buffer in backbone.named_buffers() if buffer.is_meta
    ]
    return report


def _set_scheme_b_trainability(backbone: MiniMaxH3VideoBackbone) -> None:
    backbone.requires_grad_(False)
    for module in backbone.scheme_b_trainable_modules():
        module.requires_grad_(True)
    for branch in backbone.lora_branches():
        branch.requires_grad_(True)


def _tiny_model(device: torch.device) -> FastWAMH3:
    torch.manual_seed(101)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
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
        use_gradient_checkpointing=True,
    ).to(device=device, dtype=dtype)
    if device.type == "cuda":
        backbone.video_patch_proj.float()
        backbone.time_embedder.float()
    backbone.inject_attention_lora(rank=2, alpha=2.0)
    return FastWAMH3(
        video_expert=backbone,
        vae=None,
        text_conditioner=None,
        device=device,
        torch_dtype=dtype,
        video_train_shift=12.0,
        video_infer_shift=12.0,
        video_num_train_timesteps=1000,
        action_train_shift=5.0,
        action_infer_shift=5.0,
        action_num_train_timesteps=1000,
        h3_lora_rank=2,
        h3_lora_alpha=2.0,
    ).train()


def _tiny_sample(device: torch.device) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(202)
    host_values = {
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
    return {name: value.to(device) for name, value in host_values.items()}


def _tiny_loss_inputs(device: torch.device) -> dict[str, Any]:
    return {
        "base_progress": torch.tensor([0.5], device=device),
        "video_noise": torch.full((1, 2, 2, 2, 2), 0.25, device=device),
        "action_noise": torch.full((1, 4, 3), -0.5, device=device),
        "keyframe_noise": torch.full((1, 2, 1, 2, 2), 0.75, device=device),
        "return_diagnostics": True,
    }


def _sidecar_branch_gradient(backbone: MiniMaxH3VideoBackbone) -> dict[str, float]:
    gradient = backbone.blocks[0].action_adaln_proj.linear.weight.grad
    if gradient is None:
        return {"gate_abs_sum": 0.0, "shift_scale_abs_sum": 0.0}
    branches = gradient.detach().float().view(6, backbone.hidden_size, -1)
    return {
        "gate_abs_sum": float(branches[[2, 5]].abs().sum()),
        "shift_scale_abs_sum": float(branches[[0, 1, 3, 4]].abs().sum()),
    }


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def _run_tiny_gradient(device: torch.device) -> dict[str, Any]:
    model = _tiny_model(device)
    sample = _tiny_sample(device)
    loss_inputs = _tiny_loss_inputs(device)
    optimizer = torch.optim.SGD(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=0.1,
    )
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    _, _, phase_one_diagnostics = model.training_loss(sample, **loss_inputs)
    phase_one_diagnostics["loss_action"].backward()
    phase_one = {
        "action_gate_abs_mean": float(
            phase_one_diagnostics["action_gate_abs_mean"].float().cpu()
        ),
        "action_gate_abs_max": float(
            phase_one_diagnostics["action_gate_abs_max"].float().cpu()
        ),
        "sidecar_rows": _sidecar_branch_gradient(model.video_expert),
        "parameters": _parameter_audit(model.video_expert),
    }
    _require(phase_one["action_gate_abs_mean"] == 0.0, "Phase-1 mean gate is not zero")
    _require(phase_one["action_gate_abs_max"] == 0.0, "Phase-1 max gate is not zero")
    _require(
        phase_one["sidecar_rows"]["gate_abs_sum"] > 0.0,
        "Phase-1 gate rows have no gradient",
    )
    _require(
        phase_one["sidecar_rows"]["shift_scale_abs_sum"] == 0.0,
        "Phase-1 shift/scale rows have gradient",
    )
    _require(
        phase_one["parameters"]["state_encoder"]["grad_norm_fp32"] == 0.0,
        "Phase-1 State encoder has gradient",
    )
    _require(
        phase_one["parameters"]["attention_lora"]["grad_norm_fp32"] == 0.0,
        "Phase-1 LoRA has Action gradient",
    )

    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    _, _, phase_two_diagnostics = model.training_loss(sample, **loss_inputs)
    phase_two_gate_mean = float(
        phase_two_diagnostics["action_gate_abs_mean"].float().cpu()
    )
    phase_two_gate_max = float(
        phase_two_diagnostics["action_gate_abs_max"].float().cpu()
    )
    phase_two_diagnostics["loss_action"].backward()
    phase_two = {
        "action_gate_abs_mean": phase_two_gate_mean,
        "action_gate_abs_max": phase_two_gate_max,
        "sidecar_rows": _sidecar_branch_gradient(model.video_expert),
        "parameters": _parameter_audit(model.video_expert),
    }
    _require(phase_two_gate_mean > 0.0, "Phase-2 mean gate did not open")
    _require(phase_two_gate_max > 0.0, "Phase-2 max gate did not open")
    _require(
        phase_two["sidecar_rows"]["gate_abs_sum"] > 0.0,
        "Phase-2 gate rows have no gradient",
    )
    _require(
        phase_two["sidecar_rows"]["shift_scale_abs_sum"] > 0.0,
        "Phase-2 shift/scale rows have no gradient",
    )
    _require(
        phase_two["parameters"]["state_encoder"]["grad_norm_fp32"] > 0.0,
        "Phase-2 State encoder has no gradient",
    )
    _require(
        phase_two["parameters"]["attention_lora"]["grad_norm_fp32"] > 0.0,
        "Phase-2 LoRA has no Action gradient",
    )

    optimizer.zero_grad(set_to_none=True)
    _, _, video_loss_diagnostics = model.training_loss(sample, **loss_inputs)
    video_loss_diagnostics["loss_video"].backward()
    video_loss_parameters = _parameter_audit(model.video_expert)
    _require(
        video_loss_parameters["attention_lora"]["grad_norm_fp32"] > 0.0,
        "Video loss does not train LoRA",
    )
    for phase_name, phase in (
        ("phase_one", phase_one),
        ("phase_two", phase_two),
        ("video_loss", {"parameters": video_loss_parameters}),
    ):
        _require(
            phase["parameters"]["frozen_official_h3"]["grad_norm_fp32"] == 0.0,
            f"{phase_name} gives gradients to frozen official H3",
        )

    return {
        "mode": "tiny-gradient",
        "dtype": str(model.torch_dtype),
        "gradient_checkpointing": model.video_expert.use_gradient_checkpointing,
        "phase_one": phase_one,
        "phase_two": phase_two,
        "video_loss": {"parameters": video_loss_parameters},
        "peak_memory": _cuda_memory(device),
        "status": "passed",
    }


def _cuda_memory(device: torch.device) -> dict[str, int] | None:
    if device.type != "cuda":
        return None
    return {
        "allocated_bytes": int(torch.cuda.memory_allocated(device)),
        "reserved_bytes": int(torch.cuda.memory_reserved(device)),
        "max_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
        "max_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
    }


def _vae_cache_report(value: str | None) -> dict[str, Any] | None:
    if value is None:
        return None
    cache_dir = Path(value).expanduser().resolve()
    manifest = load_h3_vae_cache_manifest(cache_dir)
    sample_paths = sorted(cache_dir.glob("*.h3-vae-v1.pt"))
    if not sample_paths:
        raise FileNotFoundError(f"No H3 VAE cache payloads in {cache_dir}")
    sample_path = sample_paths[0]
    payload = torch.load(sample_path, map_location="cpu", weights_only=True)
    tensors = tuple(payload.get(key) for key in H3_VAE_CACHE_KEYS)
    if (
        payload.get("schema_version") != H3_VAE_CACHE_SCHEMA_VERSION
        or payload.get("vae_fingerprint") != manifest["vae_fingerprint"]
        or payload.get("processor_signature") != manifest["processor_signature"]
        or not str(payload.get("video_content_sha256", "")).startswith("sha256:")
        or any(not isinstance(tensor, torch.Tensor) for tensor in tensors)
    ):
        raise ValueError(f"Incompatible H3 VAE cache payload: {sample_path}")
    keyframe, mean, logvar = tensors
    if (
        any(
            tensor.dtype != torch.float32
            or tensor.ndim != 4
            or not torch.isfinite(tensor).all()
            for tensor in tensors
        )
        or keyframe.shape[0] != 24
        or keyframe.shape[1] != 1
        or mean.shape[0] != 24
        or mean.shape != logvar.shape
        or keyframe.shape[-2:] != mean.shape[-2:]
        or payload.get("payload_sha256") != _tensor_digest(*tensors)
    ):
        raise ValueError(f"Invalid H3 VAE cache tensors: {sample_path}")
    return {
        "status": "passed",
        "path": str(cache_dir),
        "schema_version": manifest["schema_version"],
        "payload_count": len(sample_paths),
        "sample_path": str(sample_path.resolve()),
        "keyframe_shape": list(keyframe.shape),
        "posterior_shape": list(mean.shape),
        "dtype": str(mean.dtype),
    }


def _condition_cache_report(value: str | None) -> dict[str, Any] | None:
    if value is None:
        return None
    cache_dir = Path(value).expanduser().resolve()
    manifest = _load_cache_manifest(cache_dir)
    schema_version = manifest["schema_version"]
    if schema_version == H3_REFINED_CACHE_SCHEMA_VERSION:
        sample_paths = sorted(cache_dir.glob(f"*{H3_REFINED_CACHE_SUFFIX}"))
    elif schema_version == H3_CACHE_SCHEMA_VERSION:
        sample_paths = sorted(cache_dir.glob("*.h3-qwen-prenorm-layer50-v3.pt"))
    else:
        raise ValueError(f"Unsupported H3 condition cache schema: {schema_version}")
    if not sample_paths:
        raise FileNotFoundError(f"No H3 condition cache payloads in {cache_dir}")
    sample_path = sample_paths[0]
    payload = load_h3_condition_cache_file(sample_path, manifest=manifest)
    embeddings = payload["prompt_embeds"]
    return {
        "status": "passed",
        "path": str(cache_dir),
        "schema_version": schema_version,
        "payload_count": len(sample_paths),
        "sample_path": str(sample_path.resolve()),
        "embedding_shape": list(embeddings.shape),
        "dtype": str(embeddings.dtype),
    }


def _full_forward_inputs(
    backbone: MiniMaxH3VideoBackbone,
    device: torch.device,
    *,
    text_length: int,
    latent_frames: int,
    latent_height: int,
    latent_width: int,
) -> dict[str, Any]:
    dtype = backbone.action_in_proj.weight.dtype
    return {
        "qwen_embeddings": torch.zeros(
            1, text_length, backbone.hidden_size, device=device, dtype=dtype
        ),
        "qwen_tags": torch.ones(1, text_length, device=device, dtype=torch.long),
        "qwen_valid": torch.ones(1, text_length, device=device, dtype=torch.bool),
        "clean_keyframe_latents": torch.zeros(
            1,
            backbone.latents_dim,
            1,
            latent_height,
            latent_width,
            device=device,
            dtype=dtype,
        ),
        "noisy_video_latents": torch.zeros(
            1,
            backbone.latents_dim,
            latent_frames,
            latent_height,
            latent_width,
            device=device,
            dtype=dtype,
        ),
        "video_timestep": torch.tensor([500.0], device=device),
        "noisy_action_tokens": torch.zeros(
            1,
            backbone.action_horizon,
            backbone.action_dim,
            device=device,
            dtype=dtype,
        ),
        "action_timestep": torch.tensor([500.0], device=device),
        "state_tokens": torch.zeros(1, backbone.state_dim, device=device, dtype=dtype),
        "action_valid": torch.ones(
            1, backbone.action_horizon, device=device, dtype=torch.bool
        ),
        "keyframe_condition_strength": 0.999,
        "video_fps": 24.0,
        "action_fps": 24.0 * backbone.action_horizon / 21.0,
        "return_debug": True,
    }


def _run_full_load(args: argparse.Namespace, device: torch.device) -> dict[str, Any]:
    if args.model_path is None:
        raise ValueError("--model-path is required in full-load mode")
    model_path = Path(args.model_path).expanduser().resolve()
    transformer_dir = (
        model_path
        if (model_path / "config.json").is_file()
        else model_path / "transformer"
    )
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    report: dict[str, Any] = {
        "mode": "full-load",
        "model_path": str(model_path),
        "transformer_dir": str(transformer_dir),
        "vae_cache": {"status": "pending"} if args.vae_cache_dir else None,
        "condition_cache": (
            {"status": "pending"} if args.condition_cache_dir else None
        ),
        "load": {"status": "pending"},
    }
    try:
        if args.vae_cache_dir:
            report["vae_cache"] = {"status": "started"}
        report["vae_cache"] = _vae_cache_report(args.vae_cache_dir)
        if args.condition_cache_dir:
            report["condition_cache"] = {"status": "started"}
        report["condition_cache"] = _condition_cache_report(args.condition_cache_dir)
        report["load"] = {"status": "started"}
        backbone = load_h3_video_backbone(
            transformer_dir,
            device=device,
            dtype=torch.bfloat16,
            state_dim=args.state_dim,
            action_dim=args.action_dim,
            action_horizon=32,
            action_token_rope=True,
            use_gradient_checkpointing=True,
            lora_rank=32,
            lora_alpha=32.0,
            lora_dropout=0.0,
        )
        _set_scheme_b_trainability(backbone)
        report["load"] = {
            "status": "passed",
            "parameters": _parameter_audit(backbone),
            "memory": _cuda_memory(device),
        }
        expected_sidecars = 4_336_819_200
        actual_sidecars = report["load"]["parameters"]["action_adaln_proj"][
            "parameters"
        ]
        report["load"]["action_adaln_expected_parameters"] = expected_sidecars
        report["load"]["action_adaln_matches_expected"] = (
            actual_sidecars == expected_sidecars
        )
        if actual_sidecars != expected_sidecars:
            raise RuntimeError(
                "Full-width Action AdaLN parameter count differs from the frozen "
                f"contract: {actual_sidecars} != {expected_sidecars}"
            )
        if (
            report["load"]["parameters"]["meta_parameter_names"]
            or report["load"]["parameters"]["meta_buffer_names"]
        ):
            raise RuntimeError("Full load left meta tensors")

        report["forward"] = {"status": "started"}
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        with torch.no_grad():
            output = backbone.forward_joint(
                **_full_forward_inputs(
                    backbone,
                    device,
                    text_length=args.text_length,
                    latent_frames=args.latent_frames,
                    latent_height=args.latent_height,
                    latent_width=args.latent_width,
                )
            )
        report["forward"] = {
            "status": "passed",
            "video_prediction_shape": list(output["video_prediction"].shape),
            "action_prediction_shape": list(output["action_prediction"].shape),
            "action_gate_abs_mean": float(
                output["debug"]["action_gate_abs_mean"].float().cpu()
            ),
            "action_gate_abs_max": float(
                output["debug"]["action_gate_abs_max"].float().cpu()
            ),
            "sequence_geometry": {
                "text_length": args.text_length,
                "latent_frames": args.latent_frames,
                "latent_height": args.latent_height,
                "latent_width": args.latent_width,
                "action_horizon": backbone.action_horizon,
            },
            "memory": _cuda_memory(device),
        }
        report["status"] = "passed"
    except Exception as error:
        failure = {
            "status": "oom" if isinstance(error, torch.OutOfMemoryError) else "failed",
            "type": type(error).__name__,
            "message": str(error),
            "traceback": traceback.format_exc(),
            "memory": _cuda_memory(device),
        }
        target = "load"
        for candidate in ("forward", "load", "condition_cache", "vae_cache"):
            if report.get(candidate, {}).get("status") == "started":
                target = candidate
                break
        report[target] = failure
        report["status"] = failure["status"]
    return report


def _environment(device: torch.device) -> dict[str, Any]:
    result = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
    }
    if device.type == "cuda":
        result["gpu"] = torch.cuda.get_device_name(device)
        result["gpu_total_memory_bytes"] = int(
            torch.cuda.get_device_properties(device).total_memory
        )
    return result


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("tiny-gradient", "full-load"), required=True)
    parser.add_argument("--model-path")
    parser.add_argument("--vae-cache-dir")
    parser.add_argument("--condition-cache-dir")
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--state-dim", type=int, default=8)
    parser.add_argument("--action-dim", type=int, default=7)
    parser.add_argument("--text-length", type=int, default=140)
    parser.add_argument("--latent-frames", type=int, default=7)
    parser.add_argument("--latent-height", type=int, default=14)
    parser.add_argument("--latent-width", type=int, default=28)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA audit requested but CUDA is unavailable")
    report = {"environment": _environment(device)}
    if args.mode == "tiny-gradient":
        report.update(_run_tiny_gradient(device))
    else:
        report.update(_run_full_load(args, device))
    output_path = Path(args.output_json).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
