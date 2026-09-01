"""Small runtime guards shared by LIBERO evaluation entry points."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def prepare_model_for_eval(model: Any) -> Any:
    """Enter eval mode without changing the model's established device layout."""

    return model.eval()


def atomic_write_json(
    path: Path,
    payload: Any,
    *,
    encoder_cls: type[json.JSONEncoder] | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, cls=encoder_cls)
        handle.write("\n")
    temporary.replace(path)


def select_official_initial_states(states: Any, *, trials: int) -> list[Any]:
    trials = int(trials)
    if trials <= 0:
        raise ValueError("trials must be positive")
    available = list(states)
    if len(available) < trials:
        raise ValueError(
            f"LIBERO returned {len(available)} official init states, "
            f"but {trials} distinct states are required"
        )
    return available[:trials]


def get_scheme_b_num_video_frames(cfg: Any) -> int:
    value = cfg.data.train.get("num_video_frames")
    if value is None or int(value) != 22:
        raise ValueError(
            "Scheme B closed-loop evaluation requires exactly 22 video frames"
        )
    return int(value)


def build_task_protocol(cfg: Any, suite: str) -> dict[str, Any]:
    max_steps_by_suite = {
        "libero_spatial": 400,
        "libero_object": 400,
        "libero_goal": 400,
        "libero_10": 700,
    }
    if suite not in max_steps_by_suite:
        raise ValueError(f"Unknown LIBERO suite: {suite}")
    return {
        "seed": None if cfg.get("seed") is None else int(cfg.seed),
        "num_steps_wait": int(cfg.EVALUATION.num_steps_wait),
        "replan_steps": int(cfg.EVALUATION.replan_steps),
        "max_steps": max_steps_by_suite[suite],
        "action_horizon": int(cfg.EVALUATION.action_horizon),
        "num_inference_steps": int(cfg.EVALUATION.num_inference_steps),
        "binarize_gripper": bool(cfg.EVALUATION.binarize_gripper),
        "use_action_ensembler": bool(cfg.EVALUATION.use_action_ensembler),
        "num_video_frames": get_scheme_b_num_video_frames(cfg),
    }


def validate_h3_local_device_mapping(
    text_encoder_device: str,
    model_device: str,
) -> tuple[str, str]:
    qwen = str(text_encoder_device)
    h3 = str(model_device)
    if (qwen, h3) != ("cuda:0", "cuda:1"):
        raise ValueError(
            "H3 closed-loop workers require Qwen on local cuda:0 and "
            f"H3 VAE/video/action on local cuda:1, got {qwen}/{h3}"
        )
    return qwen, h3
