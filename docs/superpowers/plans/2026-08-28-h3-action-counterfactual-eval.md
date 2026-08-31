# H3 动作反事实评测实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 为 FastWAM-H3 Scheme A 增加固定随机量的 real/zero/shuffled action 视频去噪反事实评测，并在单张 A800 上用 8 条 LIBERO 小缓存完成端到端验证。

**Architecture:** 新增一个独立 Hydra 脚本，复用 commit `2a2a90b` 的 dataset、schema-5 condition cache、FP32 VAE cache 和 `FastWAMH3.training_loss()`，不修改模型或原生 `infer()`。脚本把确定性动作配对、RNG 隔离计算、指标汇总和文件输出拆成小型 helper，以便用轻量张量单测；完整 H3 只在服务器 integration smoke 中加载。

**Tech Stack:** Python 3.11、PyTorch 2.7.1、Hydra/OmegaConf、pytest 8.3.5、MiniMax-H3 FL2VA、LIBERO LeRobot cache。

**Spec:** `docs/superpowers/specs/2026-08-28-h3-action-counterfactual-eval-design.md`

## Global Constraints

- 训练运行时只以 `2a2a90bcbf7b9f7c9262be9b44948618f2c68005` 为准。
- 不修改 `FastWAMH3.infer()`、scheduler、cache schema/provenance、VAE 两次 FP32 encode、checkpoint schema 或 optimizer 行为。
- Action RoPE `inv_freq` 进入 AdamW 的已知问题不在本计划修复。
- 4.83 GB Action 文件仅是初始化权重；没有 Scheme-A schema-3 训练 checkpoint 时，报告必须标记 `initialization_only: true`。
- 当前服务器只使用 `cuda:0`，所有 cache 和 audit 命令单进程运行。
- 远端源码工作区为 `$HOME/HDD_POOL/wuqingman/FastWAM-H3-action-eval`，分支为 `codex/h3-action-counterfactual-eval-2026-08-28`。
- Python 入口使用已验证的 Python 3.11 binary 加 `PYTHONHOME/PYTHONPATH`；不得依赖归档中写死 `/root/wuqingman` 的 console-script shebang。

## 统一测试环境

远端每个 pytest 命令前使用：

```bash
export H3_ROOT="$HOME/HDD_POOL/wuqingman"
export H3_WT="$H3_ROOT/FastWAM-H3-action-eval"
export H3_PY="$H3_ROOT/miniconda3/envs/llamafactory2/bin/python3.11"
export PYTHONHOME="$H3_ROOT/miniconda3/envs/llamafactory2"
export PYTHONPATH="$H3_ROOT/.deps-h3-test:$H3_ROOT/.deps-transformers-4.57.6:$H3_ROOT/.venv-fastwam/lib/python3.11/site-packages:$H3_WT/src:$H3_WT"
cd "$H3_WT"
```

若 `$H3_ROOT/.deps-h3-test` 尚未包含 pytest，则只向该独立目录安装测试工具：

```bash
source /app/bin/proxy.sh
export PIP_CERT=/etc/ssl/certs/ca-certificates.crt
export SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt
export REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt
"$H3_PY" -m pip install --disable-pip-version-check --target "$H3_ROOT/.deps-h3-test" \
  pytest==8.3.5 iniconfig==2.0.0 packaging==24.2 pluggy==1.5.0
"$H3_PY" -m pytest --version
```

---

### Task 1: 请求校验与确定性动作配对

**Files:**
- Create: `scripts/eval_h3_action_counterfactual.py`
- Create: `tests/test_h3_action_counterfactual_eval.py`

**Interfaces:**
- Produces: `_validate_request(num_samples, progress_values, checkpoint_path, allow_untrained_initialization) -> bool`
- Produces: `_shuffled_partner_positions(num_samples) -> list[int]`
- Produces: `_build_action_variants(real_action, shuffled_action) -> dict[str, torch.Tensor]`
- The boolean returned by `_validate_request` is the `initialization_only` report flag.

- [ ] **Step 1: Write the failing tests**

```python
from pathlib import Path

import pytest
import torch

from scripts.eval_h3_action_counterfactual import (
    _build_action_variants,
    _shuffled_partner_positions,
    _validate_request,
)


def test_counterfactual_evaluation_requires_two_samples():
    with pytest.raises(ValueError, match="at least 2 samples"):
        _validate_request(1, [0.5], None, True)


def test_shuffled_partner_positions_never_pair_a_sample_with_itself():
    assert _shuffled_partner_positions(2) == [1, 0]
    assert _shuffled_partner_positions(5) == [2, 3, 4, 0, 1]


def test_action_variants_change_only_action_values():
    real = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])
    shuffled = torch.tensor([[[9.0, 8.0], [7.0, 6.0]]])

    variants = _build_action_variants(real, shuffled)

    assert set(variants) == {"real", "zero", "shuffled"}
    assert torch.equal(variants["real"], real)
    assert torch.equal(variants["zero"], torch.zeros_like(real))
    assert torch.equal(variants["shuffled"], shuffled)
    assert all(value.shape == real.shape for value in variants.values())


def test_action_variants_reject_mismatched_shapes():
    with pytest.raises(ValueError, match="shuffled action shape"):
        _build_action_variants(torch.zeros(1, 4, 7), torch.zeros(1, 3, 7))


def test_formal_evaluation_requires_a_checkpoint(tmp_path: Path):
    with pytest.raises(ValueError, match="trained Scheme-A checkpoint"):
        _validate_request(2, [0.5], None, False)

    assert _validate_request(2, [0.5], None, True) is True
    checkpoint = tmp_path / "step_100000.pt"
    checkpoint.write_bytes(b"checkpoint")
    assert _validate_request(2, [0.5], checkpoint, False) is False


@pytest.mark.parametrize("progress", [-0.01, 1.01])
def test_progress_must_be_inside_closed_unit_interval(progress: float):
    with pytest.raises(ValueError, match="progress"):
        _validate_request(2, [progress], None, True)
```

- [ ] **Step 2: Run the test and observe RED**

Run:

```bash
"$H3_PY" -m pytest tests/test_h3_action_counterfactual_eval.py -q
```

Expected: collection fails with `ModuleNotFoundError: No module named 'scripts.eval_h3_action_counterfactual'`.

- [ ] **Step 3: Implement the minimal helpers**

Create `scripts/eval_h3_action_counterfactual.py` with these imports, source
commit constant, and behaviors:

```python
from pathlib import Path

import torch


TRAINING_SOURCE_COMMIT = "2a2a90bcbf7b9f7c9262be9b44948618f2c68005"


def _validate_request(num_samples, progress_values, checkpoint_path, allow_untrained_initialization):
    if int(num_samples) < 2:
        raise ValueError("counterfactual evaluation requires at least 2 samples")
    values = [float(value) for value in progress_values]
    if not values or any(value < 0.0 or value > 1.0 for value in values):
        raise ValueError("every progress value must be inside [0, 1]")
    if checkpoint_path is None:
        if not allow_untrained_initialization:
            raise ValueError("formal evaluation requires a trained Scheme-A checkpoint")
        return True
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Counterfactual checkpoint not found: {checkpoint_path}")
    return False


def _shuffled_partner_positions(num_samples):
    if int(num_samples) < 2:
        raise ValueError("shuffled pairing requires at least 2 samples")
    shift = int(num_samples) // 2
    return [(position + shift) % int(num_samples) for position in range(int(num_samples))]


def _build_action_variants(real_action, shuffled_action):
    if real_action.shape != shuffled_action.shape:
        raise ValueError(
            f"shuffled action shape {tuple(shuffled_action.shape)} does not match "
            f"real action shape {tuple(real_action.shape)}"
        )
    return {
        "real": real_action.clone(),
        "zero": torch.zeros_like(real_action),
        "shuffled": shuffled_action.clone(),
    }
```

- [ ] **Step 4: Run the test and observe GREEN**

```bash
"$H3_PY" -m pytest tests/test_h3_action_counterfactual_eval.py -q
```

Expected: all Task 1 tests pass.

- [ ] **Step 5: Commit**

```bash
git add scripts/eval_h3_action_counterfactual.py tests/test_h3_action_counterfactual_eval.py
git commit -m "test: define H3 counterfactual action contracts"
```

---

### Task 2: 固定 RNG 的三变体 loss 计算

**Files:**
- Modify: `scripts/eval_h3_action_counterfactual.py`
- Modify: `tests/test_h3_action_counterfactual_eval.py`

**Interfaces:**
- Consumes: `_build_action_variants(...)` from Task 1.
- Produces: `_evaluate_variant_losses(model, sample, variants, base_progress, video_noise, action_noise, keyframe_noise, rng_seed) -> dict[str, float]`.

- [ ] **Step 1: Add a failing stochastic-behavior test**

```python
class _StochasticVideoLossModel:
    device = torch.device("cpu")

    def training_loss(self, sample, **kwargs):
        noise = torch.rand(())
        shared_noise_sum = sum(
            kwargs[name].float().sum()
            for name in ("video_noise", "action_noise", "keyframe_noise")
        )
        loss_video = sample["action"].float().mean() + noise + shared_noise_sum
        return loss_video, {"loss_video": float(loss_video)}


def test_variant_evaluation_resets_rng_and_reuses_shared_noise():
    sample = {"action": torch.ones(1, 2, 1)}
    variants = {
        "real": torch.ones(1, 2, 1),
        "zero": torch.zeros(1, 2, 1),
        "shuffled": torch.full((1, 2, 1), 2.0),
    }

    losses = _evaluate_variant_losses(
        _StochasticVideoLossModel(),
        sample,
        variants,
        base_progress=torch.tensor([0.5]),
        video_noise=torch.tensor([1.0]),
        action_noise=torch.tensor([2.0]),
        keyframe_noise=torch.tensor([3.0]),
        rng_seed=123,
    )

    assert losses["real"] - losses["zero"] == pytest.approx(1.0)
    assert losses["shuffled"] - losses["zero"] == pytest.approx(2.0)
```

Add `_evaluate_variant_losses` to the test import list.

- [ ] **Step 2: Run the focused test and observe RED**

```bash
"$H3_PY" -m pytest \
  tests/test_h3_action_counterfactual_eval.py::test_variant_evaluation_resets_rng_and_reuses_shared_noise -q
```

Expected: import fails because `_evaluate_variant_losses` is absent.

- [ ] **Step 3: Implement RNG-isolated evaluation**

```python
import math


@torch.no_grad()
def _evaluate_variant_losses(
    model,
    sample,
    variants,
    *,
    base_progress,
    video_noise,
    action_noise,
    keyframe_noise,
    rng_seed,
):
    device = torch.device(model.device)
    cuda_devices = []
    if device.type == "cuda":
        cuda_devices = [device.index if device.index is not None else torch.cuda.current_device()]
    losses = {}
    for variant_name in ("real", "zero", "shuffled"):
        variant_sample = dict(sample)
        variant_sample["action"] = variants[variant_name]
        with torch.random.fork_rng(devices=cuda_devices):
            torch.manual_seed(int(rng_seed))
            if device.type == "cuda":
                torch.cuda.manual_seed_all(int(rng_seed))
            _, metrics = model.training_loss(
                variant_sample,
                base_progress=base_progress,
                video_noise=video_noise,
                action_noise=action_noise,
                keyframe_noise=keyframe_noise,
            )
        value = float(metrics["loss_video"])
        if not math.isfinite(value):
            raise ValueError(f"non-finite video loss for variant {variant_name}")
        losses[variant_name] = value
    return losses
```

- [ ] **Step 4: Run all evaluator unit tests and observe GREEN**

```bash
"$H3_PY" -m pytest tests/test_h3_action_counterfactual_eval.py -q
```

- [ ] **Step 5: Commit**

```bash
git add scripts/eval_h3_action_counterfactual.py tests/test_h3_action_counterfactual_eval.py
git commit -m "feat: compare H3 action variants with fixed noise"
```

---

### Task 3: 指标汇总、checkpoint metadata 与原子报告

**Files:**
- Modify: `scripts/eval_h3_action_counterfactual.py`
- Modify: `tests/test_h3_action_counterfactual_eval.py`

**Interfaces:**
- Produces: `_build_result_row(sample_index, shuffled_index, progress, losses) -> dict[str, object]`.
- Produces: `_summarize_rows(rows) -> dict[str, object]` with `overall` and `by_progress`.
- Produces: `_checkpoint_metadata(path, payload) -> dict[str, object]`.
- Produces: `_write_reports(json_path, csv_path, report, rows) -> None`.

- [ ] **Step 1: Add failing hand-calculated metric tests**

```python
def test_result_row_uses_real_loss_as_counterfactual_baseline():
    row = _build_result_row(
        sample_index=3,
        shuffled_index=7,
        progress=0.5,
        losses={"real": 2.0, "zero": 3.0, "shuffled": 1.0},
    )

    assert row["zero_margin"] == pytest.approx(1.0)
    assert row["shuffled_margin"] == pytest.approx(-1.0)
    assert row["zero_relative_margin"] == pytest.approx(0.5)
    assert row["shuffled_relative_margin"] == pytest.approx(-0.5)
    assert row["real_beats_zero"] is True
    assert row["real_beats_shuffled"] is False


def test_summary_reports_hand_calculated_means_medians_and_win_rates():
    rows = [
        _build_result_row(0, 1, 0.5, {"real": 1.0, "zero": 3.0, "shuffled": 2.0}),
        _build_result_row(1, 0, 0.5, {"real": 2.0, "zero": 1.0, "shuffled": 5.0}),
    ]

    summary = _summarize_rows(rows)

    assert summary["overall"]["zero_margin_mean"] == pytest.approx(0.5)
    assert summary["overall"]["zero_margin_median"] == pytest.approx(0.5)
    assert summary["overall"]["real_beats_zero_rate"] == pytest.approx(0.5)
    assert summary["overall"]["shuffled_margin_mean"] == pytest.approx(2.0)
    assert summary["by_progress"]["0.5"] == summary["overall"]


def test_checkpoint_metadata_hashes_exact_file_bytes(tmp_path: Path):
    path = tmp_path / "checkpoint.pt"
    path.write_bytes(b"abc")
    payload = {
        "schema_version": 3,
        "step": 100000,
        "backbone": "MiniMax-H3-FL2VA-Scheme-A",
        "h3_lora_config": {"base_h3_fingerprint": "sha256:base"},
    }

    metadata = _checkpoint_metadata(path, payload)

    assert metadata["sha256"] == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    assert metadata["step"] == 100000
    assert metadata["schema_version"] == 3


def test_write_reports_creates_parseable_json_and_csv(tmp_path: Path):
    rows = [_build_result_row(0, 1, 0.5, {"real": 1.0, "zero": 2.0, "shuffled": 3.0})]
    report = {"schema_version": 1, "rows": rows}
    json_path = tmp_path / "report.json"
    csv_path = tmp_path / "rows.csv"

    _write_reports(json_path, csv_path, report, rows)

    assert json.loads(json_path.read_text())["schema_version"] == 1
    assert list(csv.DictReader(csv_path.open()))[0]["sample_index"] == "0"
    assert not list(tmp_path.glob(".*.tmp.*"))
```

Add the required `csv`, `json`, and helper imports to the test file.

- [ ] **Step 2: Run focused tests and observe RED**

```bash
"$H3_PY" -m pytest tests/test_h3_action_counterfactual_eval.py -q
```

Expected: import fails for the four new helpers.

- [ ] **Step 3: Implement metrics and atomic output**

Add these imports and exact helpers:

```python
import csv
import hashlib
import json
import os
import statistics
import uuid
from pathlib import Path
from typing import Any, Sequence


def _build_result_row(
    sample_index: int,
    shuffled_index: int,
    progress: float,
    losses: dict[str, float],
) -> dict[str, object]:
    real_loss = float(losses["real"])
    zero_loss = float(losses["zero"])
    shuffled_loss = float(losses["shuffled"])
    values = (real_loss, zero_loss, shuffled_loss, float(progress))
    if not all(math.isfinite(value) for value in values):
        raise ValueError("counterfactual result contains a non-finite value")
    zero_margin = zero_loss - real_loss
    shuffled_margin = shuffled_loss - real_loss
    denominator = max(real_loss, 1e-12)
    return {
        "sample_index": int(sample_index),
        "shuffled_index": int(shuffled_index),
        "progress": float(progress),
        "loss_video_real": real_loss,
        "loss_video_zero": zero_loss,
        "loss_video_shuffled": shuffled_loss,
        "zero_margin": zero_margin,
        "shuffled_margin": shuffled_margin,
        "zero_relative_margin": zero_margin / denominator,
        "shuffled_relative_margin": shuffled_margin / denominator,
        "real_beats_zero": real_loss < zero_loss,
        "real_beats_shuffled": real_loss < shuffled_loss,
    }


def _summarize_group(rows: Sequence[dict[str, object]]) -> dict[str, object]:
    if not rows:
        raise ValueError("cannot summarize an empty counterfactual result group")

    def values(key: str) -> list[float]:
        result = [float(row[key]) for row in rows]
        if not all(math.isfinite(value) for value in result):
            raise ValueError(f"counterfactual summary input {key} is non-finite")
        return result

    summary: dict[str, object] = {"row_count": len(rows)}
    for key in (
        "zero_margin",
        "shuffled_margin",
        "zero_relative_margin",
        "shuffled_relative_margin",
    ):
        metric_values = values(key)
        summary[f"{key}_mean"] = statistics.mean(metric_values)
        summary[f"{key}_median"] = statistics.median(metric_values)
    summary["real_beats_zero_rate"] = statistics.mean(
        float(bool(row["real_beats_zero"])) for row in rows
    )
    summary["real_beats_shuffled_rate"] = statistics.mean(
        float(bool(row["real_beats_shuffled"])) for row in rows
    )
    return summary


def _summarize_rows(rows: Sequence[dict[str, object]]) -> dict[str, object]:
    if not rows:
        raise ValueError("cannot summarize empty counterfactual results")
    progress_values = sorted({float(row["progress"]) for row in rows})
    return {
        "overall": _summarize_group(rows),
        "by_progress": {
            f"{progress:g}": _summarize_group(
                [row for row in rows if float(row["progress"]) == progress]
            )
            for progress in progress_values
        },
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _checkpoint_metadata(path: Path, payload: dict[str, Any]) -> dict[str, object]:
    return {
        "path": str(path.resolve()),
        "size_bytes": int(path.stat().st_size),
        "sha256": _sha256_file(path),
        "schema_version": payload.get("schema_version"),
        "step": payload.get("step"),
        "backbone": payload.get("backbone"),
        "base_h3_fingerprint": payload.get("h3_lora_config", {}).get(
            "base_h3_fingerprint"
        ),
    }


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{uuid.uuid4().hex}")
    try:
        temporary.write_text(text, encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_reports(
    json_path: Path,
    csv_path: Path,
    report: dict[str, object],
    rows: Sequence[dict[str, object]],
) -> None:
    if not rows:
        raise ValueError("cannot write an empty counterfactual report")
    _atomic_write_text(
        json_path,
        json.dumps(report, indent=2, sort_keys=True) + "\n",
    )
    csv_lines: list[str] = []
    fieldnames = list(rows[0])
    import io

    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)
    csv_lines.append(stream.getvalue())
    _atomic_write_text(csv_path, "".join(csv_lines))
```

- [ ] **Step 4: Run tests and observe GREEN**

```bash
"$H3_PY" -m pytest tests/test_h3_action_counterfactual_eval.py -q
```

- [ ] **Step 5: Commit**

```bash
git add scripts/eval_h3_action_counterfactual.py tests/test_h3_action_counterfactual_eval.py
git commit -m "feat: report H3 action counterfactual margins"
```

---

### Task 4: Hydra 端到端评测入口

**Files:**
- Modify: `scripts/eval_h3_action_counterfactual.py`
- Modify: `tests/test_h3_action_counterfactual_eval.py`

**Interfaces:**
- Consumes: all helpers from Tasks 1-3.
- Produces: Hydra `main(cfg: DictConfig) -> None` reading `counterfactual_eval`.
- Produces: report schema version 1 with `metadata`, `summary`, and `rows`.

- [ ] **Step 1: Add failing sample-selection and metadata tests**

```python
class _TinyDataset:
    def __len__(self):
        return 3

    def get_strict(self, index):
        return {"index": index, "action": torch.full((2, 1), float(index))}

    def collate_fn(self, samples):
        sample = samples[0]
        return {
            "index": torch.tensor([sample["index"]]),
            "action": sample["action"].unsqueeze(0),
        }


def test_load_selected_samples_uses_strict_first_n_and_collates():
    samples = _load_selected_samples(_TinyDataset(), 2)

    assert [int(sample["index"].item()) for sample in samples] == [0, 1]
    assert all(sample["action"].shape == (1, 2, 1) for sample in samples)
```

Add `_load_selected_samples` to the imports.

- [ ] **Step 2: Run the focused test and observe RED**

```bash
"$H3_PY" -m pytest \
  tests/test_h3_action_counterfactual_eval.py::test_load_selected_samples_uses_strict_first_n_and_collates -q
```

- [ ] **Step 3: Implement `_load_selected_samples` and Hydra `main`**

Add these imports, resolver registration, and exact implementation below the
Task 1-3 helpers:

```python
import subprocess

import hydra
from hydra.utils import instantiate
from omegaconf import DictConfig

from fastwam.runtime import (
    _mixed_precision_to_model_dtype,
    _normalize_mixed_precision,
)
from fastwam.utils.config_resolvers import register_default_resolvers
from fastwam.utils.logging_config import setup_logging


register_default_resolvers()


def _load_selected_samples(dataset, num_samples: int) -> list[dict[str, Any]]:
    if int(num_samples) > len(dataset):
        raise ValueError(
            f"requested {num_samples} counterfactual samples from dataset of "
            f"length {len(dataset)}"
        )
    getter = getattr(dataset, "get_strict", None)
    if not callable(getter):
        getter = dataset.__getitem__
    return [
        dataset.collate_fn([getter(index)])
        for index in range(int(num_samples))
    ]


def _git_head() -> str | None:
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip() if completed.returncode == 0 else None


def _require_cache_only_sample(sample: dict[str, Any], sample_index: int) -> None:
    required = {
        "video",
        "action",
        "proprio",
        "prompt_embeds",
        "prompt_token_tags",
        "prompt_attention_mask",
        "video_posterior_mean",
        "video_posterior_logvar",
        "clean_keyframe_latents",
    }
    missing = sorted(required - set(sample))
    if missing:
        raise KeyError(
            f"counterfactual sample {sample_index} is missing cached keys: {missing}"
        )


@hydra.main(config_path="../configs", config_name="train", version_base="1.3")
def main(cfg: DictConfig) -> None:
    setup_logging()
    eval_cfg = cfg.get("counterfactual_eval", {})
    num_samples = int(eval_cfg.get("num_samples", 8))
    progress_values = [
        float(value)
        for value in eval_cfg.get("progress_values", [0.25, 0.5, 0.75])
    ]
    seed = int(eval_cfg.get("seed", 42))
    checkpoint_value = eval_cfg.get("checkpoint_path")
    checkpoint_path = (
        None
        if checkpoint_value in (None, "")
        else Path(str(checkpoint_value)).expanduser().resolve()
    )
    initialization_only = _validate_request(
        num_samples,
        progress_values,
        checkpoint_path,
        bool(eval_cfg.get("allow_untrained_initialization", False)),
    )
    output_json = Path(
        str(
            eval_cfg.get(
                "output_json",
                "artifacts/h3_action_counterfactual_report.json",
            )
        )
    ).expanduser()
    output_csv = Path(
        str(
            eval_cfg.get(
                "output_csv",
                "artifacts/h3_action_counterfactual_rows.csv",
            )
        )
    ).expanduser()

    if not torch.cuda.is_available():
        raise RuntimeError("H3 action counterfactual evaluation requires CUDA")
    if bool(cfg.model.get("load_text_encoder", True)):
        raise ValueError("counterfactual evaluation requires model.load_text_encoder=false")
    if bool(cfg.model.get("load_vae", True)):
        raise ValueError("counterfactual evaluation requires model.load_vae=false")
    condition_cache_value = cfg.data.train.get("h3_condition_cache_dir")
    vae_cache_value = cfg.data.train.get("h3_vae_cache_dir")
    if condition_cache_value in (None, "") or vae_cache_value in (None, ""):
        raise ValueError(
            "counterfactual evaluation requires schema-5 condition and VAE cache directories"
        )

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    model_dtype = _mixed_precision_to_model_dtype(
        _normalize_mixed_precision(cfg.mixed_precision)
    )
    dataset = instantiate(cfg.data.train)
    samples = _load_selected_samples(dataset, num_samples)
    for sample_index, sample in enumerate(samples):
        _require_cache_only_sample(sample, sample_index)

    model = instantiate(cfg.model, model_dtype=model_dtype, device=str(device))
    if model.vae is not None or model.text_conditioner is not None:
        raise RuntimeError("counterfactual model must use cache-only VAE/text conditions")
    checkpoint_report = None
    if checkpoint_path is not None:
        payload = model.load_checkpoint(checkpoint_path)
        checkpoint_report = _checkpoint_metadata(checkpoint_path, payload)
        del payload
    model.eval()

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.reset_peak_memory_stats(device)
    partner_positions = _shuffled_partner_positions(num_samples)
    rows: list[dict[str, object]] = []
    autocast_enabled = model_dtype in {torch.float16, torch.bfloat16}
    for sample_index, sample in enumerate(samples):
        shuffled_index = partner_positions[sample_index]
        variants = _build_action_variants(
            sample["action"], samples[shuffled_index]["action"]
        )
        for progress_position, progress in enumerate(progress_values):
            comparison_seed = (
                seed + sample_index * 1009 + progress_position * 9176
            )
            generator = torch.Generator(device="cpu").manual_seed(comparison_seed)
            video_noise = torch.randn(
                tuple(sample["video_posterior_mean"].shape),
                generator=generator,
                dtype=torch.float32,
            ).to(device=device)
            action_noise = torch.randn(
                tuple(sample["action"].shape),
                generator=generator,
                dtype=torch.float32,
            ).to(device=device, dtype=model_dtype)
            keyframe_noise = torch.randn(
                tuple(sample["clean_keyframe_latents"].shape),
                generator=generator,
                dtype=torch.float32,
            ).to(device=device)
            base_progress = torch.full(
                (sample["action"].shape[0],),
                progress,
                device=device,
                dtype=torch.float32,
            )
            with torch.autocast(
                device_type="cuda",
                dtype=model_dtype,
                enabled=autocast_enabled,
            ):
                losses = _evaluate_variant_losses(
                    model,
                    sample,
                    variants,
                    base_progress=base_progress,
                    video_noise=video_noise,
                    action_noise=action_noise,
                    keyframe_noise=keyframe_noise,
                    rng_seed=comparison_seed,
                )
            rows.append(
                _build_result_row(
                    sample_index,
                    shuffled_index,
                    progress,
                    losses,
                )
            )

    metadata = {
        "training_source_commit": TRAINING_SOURCE_COMMIT,
        "evaluator_git_head": _git_head(),
        "checkpoint": checkpoint_report,
        "initialization_only": initialization_only,
        "base_h3_fingerprint": model.base_h3_fingerprint,
        "seed": seed,
        "progress_values": progress_values,
        "selected_indices": list(range(num_samples)),
        "condition_cache_dir": str(
            Path(str(condition_cache_value)).expanduser().resolve()
        ),
        "vae_cache_dir": str(Path(str(vae_cache_value)).expanduser().resolve()),
        "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / (1024**3),
        "peak_reserved_gib": torch.cuda.max_memory_reserved(device) / (1024**3),
    }
    report: dict[str, object] = {
        "schema_version": 1,
        "metadata": metadata,
        "summary": _summarize_rows(rows),
        "rows": rows,
    }
    _write_reports(output_json, output_csv, report, rows)
    print(json.dumps(report["summary"], indent=2, sort_keys=True))
    print(f"Wrote counterfactual JSON to {output_json}")
    print(f"Wrote counterfactual CSV to {output_csv}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run unit tests and static compile**

```bash
"$H3_PY" -m pytest tests/test_h3_action_counterfactual_eval.py -q
"$H3_PY" -m py_compile \
  scripts/eval_h3_action_counterfactual.py \
  tests/test_h3_action_counterfactual_eval.py
```

- [ ] **Step 5: Commit**

```bash
git add scripts/eval_h3_action_counterfactual.py tests/test_h3_action_counterfactual_eval.py
git commit -m "feat: add H3 action counterfactual evaluator"
```

---

### Task 5: 同步远端、准备 FL2VA 与 8 条 cache、执行 GPU smoke

**Files:**
- Runtime artifact: `$H3_ROOT/models/MiniMax-H3/FL2VA/`
- Runtime artifact: `$H3_ROOT/h3_action_eval_cache/condition_schema3/`
- Runtime artifact: `$H3_ROOT/h3_action_eval_cache/condition_schema5/`
- Runtime artifact: `$H3_ROOT/h3_action_eval_cache/vae_fp32_v3/`
- Runtime artifact: `$H3_ROOT/h3_action_eval_artifacts/`

**Interfaces:**
- Consumes: evaluator branch from Tasks 1-4.
- Produces: partial audit JSON, initialization-only report JSON, and row CSV.

- [ ] **Step 1: Synchronize the local branch to the existing remote worktree**

Create a Git bundle locally, copy it over the restored SSH master, then fast-forward
the remote worktree without touching the original verify checkout:

```bash
git -C /tmp/fastwam-h3-eval-local-20260828 bundle create \
  /tmp/h3-action-eval-20260828.bundle \
  codex/h3-action-counterfactual-eval-2026-08-28
scp -o ControlPath=/tmp/codex-fastwam-h3.sock \
  /tmp/h3-action-eval-20260828.bundle \
  sysu_xdliang_3@pytorch-ng-12121927:/HOME/sysu_xdliang/sysu_xdliang_3/HDD_POOL/wuqingman/
ssh -S /tmp/codex-fastwam-h3.sock \
  sysu_xdliang_3@pytorch-ng-12121927 \
  'cd "$HOME/HDD_POOL/wuqingman/FastWAM-H3-action-eval" && \
   git fetch "$HOME/HDD_POOL/wuqingman/h3-action-eval-20260828.bundle" \
     codex/h3-action-counterfactual-eval-2026-08-28 && \
   git merge --ff-only FETCH_HEAD'
```

Verify:

```bash
git -C "$H3_WT" status --short
git -C "$H3_WT" log -5 --oneline
```

- [ ] **Step 2: Download only official `FL2VA/**` from ModelScope**

The official ModelScope CLI documents `--model` and `--local_dir`; confirm the
installed CLI also exposes `--include`, then resume/download only FL2VA:

```bash
source /app/bin/proxy.sh
MS="$H3_ROOT/miniconda3/envs/omnisvg/bin/modelscope"
"$MS" download --help | grep -- --include
mkdir -p "$H3_ROOT/models/MiniMax-H3"
"$MS" download \
  --model MiniMax/MiniMax-H3 \
  --include 'FL2VA/**' \
  --local_dir "$H3_ROOT/models/MiniMax-H3"
test -f "$H3_ROOT/models/MiniMax-H3/FL2VA/transformer/config.json"
test -d "$H3_ROOT/models/MiniMax-H3/FL2VA/video_vae"
```

If the installed CLI lacks `--include`, stop and inspect its help instead of
downloading the whole repository.

- [ ] **Step 3: Define absolute dataset and cache paths**

```bash
export H3_DATA="$H3_ROOT/FastWAM/data/libero_mujoco3.3.2"
export H3_MODEL="$H3_ROOT/models/MiniMax-H3/FL2VA"
export H3_INIT="$H3_ROOT/FastWAM-H3-scheme-a-verify/checkpoints/H3ActionDiT_video_interp_1024hdim.pt"
export H3_CACHE="$H3_ROOT/h3_action_eval_cache"
export H3_ART="$H3_ROOT/h3_action_eval_artifacts"
export H3_DATASETS="[$H3_DATA/libero_spatial_no_noops_lerobot,$H3_DATA/libero_object_no_noops_lerobot,$H3_DATA/libero_goal_no_noops_lerobot,$H3_DATA/libero_10_no_noops_lerobot]"
# The 100-GiB HOME mount is full on this pod. Hugging Face datasets must build
# their local parquet cache on HDD_POOL instead of the default ~/.cache path.
export XDG_CACHE_HOME="$H3_ROOT/.cache"
export HF_HOME="$H3_ROOT/.cache/huggingface"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
mkdir -p "$H3_CACHE" "$H3_ART" "$HF_DATASETS_CACHE"
test -f "$H3_INIT"
```

- [ ] **Step 4: Generate schema-3 and schema-5 condition cache for 8 samples**

```bash
"$H3_PY" scripts/precompute_h3_conditions.py \
  task=libero_h3_uncond_2cam224_1e-4 \
  "data.train.dataset_dirs=$H3_DATASETS" \
  "data.train.h3_condition_cache_dir=$H3_CACHE/condition_schema3" \
  "model.model_path=$H3_MODEL" \
  +cache_batch_size=1 +max_samples=8 +overwrite=false

"$H3_PY" scripts/convert_h3_post_refiner_cache.py \
  --source-dir "$H3_CACHE/condition_schema3" \
  --output-dir "$H3_CACHE/condition_schema5" \
  --transformer-dir "$H3_MODEL/transformer" \
  --device cuda:0 --max-files 8 --batch-size 1

"$H3_PY" scripts/precompute_h3_post_refiner_complete.py \
  task=libero_h3_uncond_2cam224_1e-4 \
  "data.train.dataset_dirs=$H3_DATASETS" \
  "model.model_path=$H3_MODEL" \
  "+source_qwen_cache_dir=$H3_CACHE/condition_schema3" \
  "+post_refiner_cache_dir=$H3_CACHE/condition_schema5" \
  +cache_batch_size=1 +max_samples=8
```

- [ ] **Step 5: Generate FP32 VAE cache for the same 8 samples**

```bash
"$H3_PY" scripts/precompute_h3_vae_cache.py \
  task=libero_h3_uncond_2cam224_1e-4 \
  "data.train.dataset_dirs=$H3_DATASETS" \
  "model.model_path=$H3_MODEL" \
  "+vae_cache_dir=$H3_CACHE/vae_fp32_v3" \
  +max_samples=8 +overwrite=false
```

- [ ] **Step 6: Run partial audits and inspect zero-error conditions**

```bash
"$H3_PY" scripts/audit_h3_condition_cache.py \
  task=libero_h3_uncond_2cam224_1e-4 \
  "data.train.dataset_dirs=$H3_DATASETS" \
  "data.train.h3_condition_cache_dir=$H3_CACHE/condition_schema5" \
  +cache_audit.allow_partial=true \
  +cache_audit.max_samples=8 \
  +cache_audit.expected_sample_count=null \
  "+cache_audit.output_path=$H3_ART/condition_partial_audit.json"

"$H3_PY" scripts/audit_h3_vae_cache.py \
  task=libero_h3_uncond_2cam224_1e-4 \
  "data.train.dataset_dirs=$H3_DATASETS" \
  "+vae_cache_audit.cache_dir=$H3_CACHE/vae_fp32_v3" \
  +vae_cache_audit.allow_partial=true \
  +vae_cache_audit.max_samples=8 \
  "+vae_cache_audit.output_path=$H3_ART/vae_partial_audit.json"

"$H3_PY" - <<'PY'
import json
from pathlib import Path
import os

root = Path(os.environ["H3_ART"])
condition = json.loads((root / "condition_partial_audit.json").read_text())
vae = json.loads((root / "vae_partial_audit.json").read_text())
assert condition["passed"] is True
assert condition["audited_sample_count"] == 8
assert condition["file_errors"] == []
assert condition["reference_errors"] == []
assert condition["missing_referenced_files"] == []
assert vae["audited_sample_count"] == 8
assert vae["errors"] == []
assert vae["missing_referenced_files"] == []
print("partial audits have 8/8 references and zero errors")
PY
```

The VAE report's production `passed` field remains false for a deliberately
partial reference audit; the explicit assertions above are the small-cache gate.

- [ ] **Step 7: Run the initialization-only two-sample GPU smoke**

Use one progress point to keep the smoke bounded to six H3 forwards:

```bash
HYDRA_FULL_ERROR=1 "$H3_PY" scripts/eval_h3_action_counterfactual.py \
  task=libero_h3_uncond_2cam224_1e-4 \
  "data.train.dataset_dirs=$H3_DATASETS" \
  "data.train.h3_condition_cache_dir=$H3_CACHE/condition_schema5" \
  "+data.train.h3_vae_cache_dir=$H3_CACHE/vae_fp32_v3" \
  "model.model_path=$H3_MODEL" \
  "model.action_dit_pretrained_path=$H3_INIT" \
  model.load_text_encoder=false \
  +model.load_vae=false \
  +counterfactual_eval.num_samples=2 \
  +counterfactual_eval.progress_values='[0.5]' \
  +counterfactual_eval.seed=42 \
  +counterfactual_eval.allow_untrained_initialization=true \
  "+counterfactual_eval.output_json=$H3_ART/init_smoke_report.json" \
  "+counterfactual_eval.output_csv=$H3_ART/init_smoke_rows.csv"

"$H3_PY" - <<'PY'
import csv
import json
from pathlib import Path
import os

root = Path(os.environ["H3_ART"])
report = json.loads((root / "init_smoke_report.json").read_text())
rows = list(csv.DictReader((root / "init_smoke_rows.csv").open()))
assert report["metadata"]["training_source_commit"] == "2a2a90bcbf7b9f7c9262be9b44948618f2c68005"
assert report["metadata"]["initialization_only"] is True
assert report["metadata"]["checkpoint"] is None
assert len(rows) == 2
print("initialization-only smoke report verified")
PY
```

- [ ] **Step 8: Run regression tests**

```bash
"$H3_PY" -m pytest -q \
  tests/test_h3_action_counterfactual_eval.py \
  tests/models/minimax_h3/test_inference_contract.py \
  tests/models/minimax_h3/test_training_contract.py \
  tests/models/minimax_h3/test_condition_cache.py \
  tests/models/minimax_h3/test_vae_cache.py \
  tests/test_h3_cache_audit.py \
  tests/test_precompute_h3_vae_cache.py \
  tests/test_trainer_h3_eval.py
git diff --check 2a2a90b..HEAD
git status --short
```

Expected: pytest exits 0, `git diff --check` exits 0, and the worktree contains
only intentional tracked changes. Runtime cache/model/artifact directories remain
outside the Git worktree.

---

### Task 6: Trained-checkpoint formal run handoff

**Files:**
- Runtime input: a future Scheme-A schema-3 `weights/step_*.pt` checkpoint.
- Runtime output: `$H3_ART/formal_report.json` and `$H3_ART/formal_rows.csv`.

**Interfaces:**
- Consumes: the exact evaluator and cache from Tasks 1-5.
- Produces: a non-initialization report with validated checkpoint metadata.

- [ ] **Step 1: Locate and validate the requested trained checkpoint without guessing**

```bash
find "$H3_ROOT" -type f -path '*/weights/step_*.pt' -print | sort
```

Select only the checkpoint path explicitly identified by the user. Do not use an
Action initialization weight or a DeepSpeed optimizer state as the formal input.

- [ ] **Step 2: Run the formal eight-sample evaluation**

Repeat Task 5 Step 7 with these changed overrides:

```bash
+counterfactual_eval.num_samples=8
+counterfactual_eval.progress_values='[0.25,0.5,0.75]'
"+counterfactual_eval.checkpoint_path=$H3_TRAINED_CHECKPOINT"
+counterfactual_eval.allow_untrained_initialization=false
"+counterfactual_eval.output_json=$H3_ART/formal_report.json"
"+counterfactual_eval.output_csv=$H3_ART/formal_rows.csv"
```

Expected report assertions:

```python
assert report["metadata"]["initialization_only"] is False
assert report["metadata"]["checkpoint"]["schema_version"] == 3
assert report["metadata"]["checkpoint"]["backbone"] == "MiniMax-H3-FL2VA-Scheme-A"
assert report["metadata"]["checkpoint"]["step"] is not None
assert len(report["rows"]) == 24
```

- [ ] **Step 3: Do not interpret margins beyond the diagnostic contract**

Report overall and per-progress margins/win rates, checkpoint SHA-256, and sample
count. State explicitly that the result is a local denoising counterfactual and
does not establish decoded rollout quality, LIBERO success rate, or closed-loop
action following.
