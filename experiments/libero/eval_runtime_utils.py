"""Small runtime guards shared by LIBERO evaluation entry points."""

from __future__ import annotations

from typing import Any


def prepare_model_for_eval(model: Any) -> Any:
    """Enter eval mode without changing the model's established device layout."""

    return model.eval()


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
