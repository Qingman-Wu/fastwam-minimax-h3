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
