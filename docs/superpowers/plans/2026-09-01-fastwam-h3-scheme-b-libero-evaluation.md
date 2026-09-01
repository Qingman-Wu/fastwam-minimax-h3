# FastWAM-H3 Scheme B LIBERO Evaluation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a Scheme-B-only, fail-closed LIBERO closed-loop evaluator that reuses Scheme A's validated outer protocol while strictly loading schema-4 checkpoints and running 22-frame joint video/action inference.

**Architecture:** Port the Scheme A manager, long-lived pair worker, runtime utilities, task/result contracts, and task-level rollout entry points into the Scheme B branch. Keep one evaluator interface backed directly by `FastWAMH3.infer_action`; specialize configuration and validation for 22 video frames, 32 actions, online Qwen, strict schema-4 loading, and a configurable number of disjoint dual-GPU workers.

**Tech Stack:** Python 3.12, PyTorch 2.7, Hydra/OmegaConf, Accelerate, LIBERO, MuJoCo 3.3.2, pytest, CUDA/EGL.

**Spec:** `docs/superpowers/specs/2026-09-01-fastwam-h3-scheme-b-libero-evaluation-design.md`

## Global Constraints

- Implement only Scheme B; do not add an A/B adapter, runtime flag, alternate model constructor, or second evaluator interface.
- Preserve the formal policy protocol: four LIBERO suites, 10 tasks per suite, 50 distinct official initial states, 30 no-op steps, 32 predicted actions, 10 executed actions per replan, 10 sigma points, and exactly 2,000 episodes.
- Require `data.train.num_video_frames=22`; do not derive Scheme B video length from `action_video_freq_ratio`.
- Construct the policy through the existing Scheme B Hydra target `fastwam.runtime.create_fastwam_h3` and load through strict `FastWAMH3.load_checkpoint()` only.
- Require schema version 4 and backbone `MiniMax-H3-FL2VA-Scheme-B-v1`; never use `strict=False`, raw `load_state_dict`, Scheme A ActionDiT weights, or Scheme A checkpoint SHA values.
- Keep Qwen on local `cuda:0` and H3/VAE on local `cuda:1`; after construction, call `.eval()` but never whole-model `.to(cuda:1)`.
- Keep online Qwen and joint video latent denoising enabled even when future video pixels are not decoded.
- Formal mode requires explicit valid checkpoint and stats SHA256 values. Their config defaults are deliberately `null` until real Scheme B artifacts exist.
- The current remote host `starlight-pytorch` has one 2 x H100 pair. GPU pair count controls parallelism only and must not alter the 2,000-episode protocol.
- Do not touch or clean the dirty remote worktree at `/HOME/sysu_xdliang/sysu_xdliang_3/HDD_POOL/wuqingman/FastWAM-H3-scheme-b-2026-08-30`.
- Follow TDD for every production behavior: write the test, observe the expected failure, implement the minimum code, and rerun the focused and relevant regression tests.

---

### Task 1: Freeze the Scheme B configuration and runtime protocol

**Files:**
- Create: `configs/sim_libero_h3_scheme_b_closed_loop.yaml`
- Create: `experiments/libero/eval_runtime_utils.py`
- Create: `tests/experiments/libero/test_h3_dual_device_eval.py`

**Interfaces:**
- Produces: `prepare_model_for_eval(model: Any) -> Any`
- Produces: `atomic_write_json(path: Path, payload: Any, *, encoder_cls: type[json.JSONEncoder] | None = None) -> None`
- Produces: `select_official_initial_states(states: Any, *, trials: int) -> list[Any]`
- Produces: `get_scheme_b_num_video_frames(cfg: Any) -> int`
- Produces: `build_task_protocol(cfg: Any, suite: str) -> dict[str, Any]`
- Produces: `validate_h3_local_device_mapping(text_encoder_device: str, model_device: str) -> tuple[str, str]`
- Consumes later: Tasks 3-5 use these functions without redefining model or protocol behavior.

- [ ] **Step 1: Create the focused test directory and write failing config/runtime tests**

Create `tests/experiments/libero/test_h3_dual_device_eval.py` with tests that import the wished-for interfaces and assert the Scheme B constants:

```python
import json
from pathlib import Path

import pytest
import yaml
from omegaconf import OmegaConf

from experiments.libero.eval_runtime_utils import (
    atomic_write_json,
    build_task_protocol,
    get_scheme_b_num_video_frames,
    prepare_model_for_eval,
    select_official_initial_states,
    validate_h3_local_device_mapping,
)


class RecordingModel:
    def __init__(self):
        self.eval_calls = 0
        self.to_calls = 0

    def eval(self):
        self.eval_calls += 1
        return self

    def to(self, *_args, **_kwargs):
        self.to_calls += 1
        return self


def _scheme_b_cfg():
    return OmegaConf.create(
        {
            "seed": 42,
            "EVALUATION": {
                "num_steps_wait": 30,
                "replan_steps": 10,
                "action_horizon": 32,
                "num_inference_steps": 10,
                "binarize_gripper": True,
                "use_action_ensembler": False,
            },
            "data": {
                "train": {
                    "num_frames": 33,
                    "num_video_frames": 22,
                    "action_video_freq_ratio": None,
                }
            },
        }
    )


def test_scheme_b_protocol_uses_explicit_22_frames():
    cfg = _scheme_b_cfg()
    assert get_scheme_b_num_video_frames(cfg) == 22
    assert build_task_protocol(cfg, "libero_10") == {
        "seed": 42,
        "num_steps_wait": 30,
        "replan_steps": 10,
        "max_steps": 700,
        "action_horizon": 32,
        "num_inference_steps": 10,
        "binarize_gripper": True,
        "use_action_ensembler": False,
        "num_video_frames": 22,
    }


def test_scheme_b_protocol_rejects_non_22_frame_geometry():
    cfg = _scheme_b_cfg()
    cfg.data.train.num_video_frames = 5
    with pytest.raises(ValueError, match="22 video frames"):
        get_scheme_b_num_video_frames(cfg)


def test_prepare_model_for_eval_preserves_dual_device_placement():
    model = RecordingModel()
    assert prepare_model_for_eval(model) is model
    assert model.eval_calls == 1
    assert model.to_calls == 0


def test_scheme_b_config_freezes_model_and_protocol_fields():
    root = Path(__file__).resolve().parents[3]
    config = yaml.safe_load(
        (root / "configs/sim_libero_h3_scheme_b_closed_loop.yaml").read_text()
    )
    assert config["model"] == {
        "load_text_encoder": True,
        "load_vae": True,
        "text_encoder_device": "cuda:0",
        "use_gradient_checkpointing": False,
        "gradient_checkpointing_blocks": 0,
    }
    assert config["EVALUATION"]["device"] == "cuda:1"
    assert config["EVALUATION"]["action_horizon"] == 32
    assert config["EVALUATION"]["replan_steps"] == 10
    assert config["EVALUATION"]["expected_checkpoint_sha256"] is None
    assert config["MULTIRUN"]["gpu_pairs"] == [[0, 1]]
```

Also port the Scheme A tests for atomic JSON publication, unique official init-state selection, and exact local device mapping. Change only the protocol expectation from 5 frames to 22.

- [ ] **Step 2: Run the focused test and verify RED**

Run:

```bash
pytest -q tests/experiments/libero/test_h3_dual_device_eval.py
```

Expected: collection fails because `eval_runtime_utils.py` and the Scheme B config do not exist. The failure must not be an unrelated missing dependency; if imports fail earlier, use the repository's configured test environment and rerun until the missing interfaces are the reason.

- [ ] **Step 3: Create the Scheme B Hydra config**

Create `configs/sim_libero_h3_scheme_b_closed_loop.yaml` with these exact semantic overrides:

```yaml
# @package _global_

defaults:
  - sim_libero
  - override /task: libero_h3_uncond_2cam224_1e-4
  - _self_

model:
  load_text_encoder: true
  load_vae: true
  text_encoder_device: cuda:0
  use_gradient_checkpointing: false
  gradient_checkpointing_blocks: 0

EVALUATION:
  mode: formal
  device: cuda:1
  num_trials: 50
  num_steps_wait: 30
  replan_steps: 10
  binarize_gripper: true
  use_action_ensembler: false
  visualize_future_video: false
  action_horizon: 32
  num_inference_steps: 10
  sigma_shift: null
  text_cfg_scale: 1.0
  negative_prompt: ""
  rand_device: cpu
  tiled: false
  dataset_stats_path: null
  expected_checkpoint_sha256: null
  expected_dataset_stats_sha256: null

MULTIRUN:
  task_suite_names:
    - libero_spatial
    - libero_object
    - libero_goal
    - libero_10
  tasks_per_suite: 10
  gpu_pairs:
    - [0, 1]

WORKER:
  manager_config_path: null
  assignment_path: null
  physical_qwen_gpu: null
  physical_h3_gpu: null
  run_contract_sha256: null
```

Do not add Scheme A fields such as `skip_dit_load_from_pretrain` or `action_dit_pretrained_path`.

- [ ] **Step 4: Implement the minimum Scheme B runtime utilities**

Port Scheme A's small utility functions, but define video geometry explicitly:

```python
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
```

`prepare_model_for_eval` must return `model.eval()` and must never call `.to()`.

- [ ] **Step 5: Run focused tests and relevant config regressions**

Run:

```bash
pytest -q tests/experiments/libero/test_h3_dual_device_eval.py \
  tests/models/minimax_h3/test_runtime_config.py \
  tests/models/minimax_h3/test_inference_contract.py
```

Expected: all selected tests pass.

- [ ] **Step 6: Commit Task 1**

```bash
git add configs/sim_libero_h3_scheme_b_closed_loop.yaml \
  experiments/libero/eval_runtime_utils.py \
  tests/experiments/libero/test_h3_dual_device_eval.py
git commit -m "feat: freeze Scheme B LIBERO eval protocol"
```

---

### Task 2: Implement schema-4 artifact and exact result contracts

**Files:**
- Create: `experiments/libero/h3_eval_contract.py`
- Create: `tests/experiments/libero/test_h3_eval_contract.py`

**Interfaces:**
- Produces: `contract_sha256(contract: dict[str, Any]) -> str`
- Produces: `sha256_file(path: Path, *, chunk_size: int = 8 * 1024 * 1024) -> str`
- Produces: `verify_artifact(path: Path, expected_sha256: str, label: str) -> str`
- Produces: `inspect_scheme_b_checkpoint(path: Path) -> dict[str, Any]`
- Produces: `validate_task_result(payload: dict[str, Any], *, suite: str, task_id: int, expected_trials: int, expected_contract_sha256: str | None = None) -> None`
- Produces: `build_formal_summary(result_paths: Sequence[Path], *, contract: dict[str, Any], suites: Sequence[str], tasks_per_suite: int, trials_per_task: int, expected_contract_sha256: str | None = None) -> dict[str, Any]`
- Consumes later: Task 5 uses checkpoint metadata, hashing, result validation, and aggregation.

- [ ] **Step 1: Write failing artifact and result-contract tests**

Create `tests/experiments/libero/test_h3_eval_contract.py`. Port Scheme A's hash, task partition, duplicate, missing-task, and summary tests, then add Scheme B checkpoint preflight tests:

```python
def _schema4_payload() -> dict:
    return {
        "schema_version": 4,
        "backbone": "MiniMax-H3-FL2VA-Scheme-B-v1",
        "base_h3_fingerprint": "sha256:test-h3",
        "scheme_b_config": {"action_horizon": 32},
        "h3_lora_config": {"rank": 32},
        "scheme_b_new_modules": {"state_embed.weight": torch.zeros(1)},
        "h3_lora": {"video_expert.blocks.0.to_q": {"A": torch.zeros(1)}},
    }


def test_checkpoint_preflight_accepts_scheme_b_schema4(tmp_path: Path):
    checkpoint = tmp_path / "step_010000.pt"
    torch.save(_schema4_payload(), checkpoint)

    metadata = inspect_scheme_b_checkpoint(checkpoint)

    assert metadata == {
        "schema_version": 4,
        "backbone": "MiniMax-H3-FL2VA-Scheme-B-v1",
        "base_h3_fingerprint": "sha256:test-h3",
        "scheme_b_config": {"action_horizon": 32},
        "h3_lora_config": {"rank": 32},
    }


@pytest.mark.parametrize(
    ("mutation", "match"),
    [
        ({"schema_version": 3}, "schema-4"),
        ({"backbone": "MiniMax-H3-FL2VA-Scheme-A"}, "backbone"),
        ({"base_h3_fingerprint": ""}, "fingerprint"),
        ({"scheme_b_config": None}, "scheme_b_config"),
        ({"h3_lora_config": None}, "h3_lora_config"),
        ({"scheme_b_new_modules": None}, "scheme_b_new_modules"),
        ({"h3_lora": None}, "h3_lora"),
    ],
)
def test_checkpoint_preflight_rejects_non_scheme_b_payloads(
    tmp_path: Path, mutation: dict, match: str
):
    payload = _schema4_payload()
    payload.update(mutation)
    checkpoint = tmp_path / "bad.pt"
    torch.save(payload, checkpoint)
    with pytest.raises(ValueError, match=match):
        inspect_scheme_b_checkpoint(checkpoint)
```

Add a formal-size aggregation test that writes 40 task payloads with 50 episodes each and asserts `tasks_completed == 40`, `episodes_completed == 2000`, and `complete is True`.

- [ ] **Step 2: Run the contract tests and verify RED**

Run:

```bash
pytest -q tests/experiments/libero/test_h3_eval_contract.py
```

Expected: import fails because `h3_eval_contract.py` does not exist.

- [ ] **Step 3: Port Scheme A's generic hash, task, and summary logic**

Copy the validated implementations from Scheme A commit `1b706655bc54aa785c671ac72b274fc140b9c91e` for `contract_sha256`, `sha256_file`, `verify_artifact`, `_required_int`, `validate_task_result`, and `build_formal_summary`. Do not rename fields or loosen exact partition checks.

- [ ] **Step 4: Implement Scheme B checkpoint preflight**

Implement strict metadata validation without touching live model parameters:

```python
def inspect_scheme_b_checkpoint(path: Path) -> dict[str, Any]:
    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint is not a file: {checkpoint_path}")
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or payload.get("schema_version") != 4:
        raise ValueError("Checkpoint is not a Scheme B schema-4 checkpoint")
    if payload.get("backbone") != "MiniMax-H3-FL2VA-Scheme-B-v1":
        raise ValueError("Checkpoint backbone is not Scheme B v1")
    fingerprint = payload.get("base_h3_fingerprint")
    if not isinstance(fingerprint, str) or not fingerprint.strip():
        raise ValueError("Checkpoint base H3 fingerprint must be a non-empty string")
    for key in ("scheme_b_config", "h3_lora_config", "scheme_b_new_modules", "h3_lora"):
        if not isinstance(payload.get(key), dict):
            raise ValueError(f"Checkpoint {key} must be a mapping")
    return {
        "schema_version": 4,
        "backbone": payload["backbone"],
        "base_h3_fingerprint": fingerprint,
        "scheme_b_config": payload["scheme_b_config"],
        "h3_lora_config": payload["h3_lora_config"],
    }
```

Do not claim that this metadata preflight proves tensor compatibility. Preserve the separate authoritative `FastWAMH3.load_checkpoint()` check in Task 3.

- [ ] **Step 5: Run focused and existing checkpoint tests**

Run:

```bash
pytest -q tests/experiments/libero/test_h3_eval_contract.py \
  tests/models/minimax_h3/test_checkpoint_contract.py
```

Expected: all tests pass.

- [ ] **Step 6: Commit Task 2**

```bash
git add experiments/libero/h3_eval_contract.py \
  tests/experiments/libero/test_h3_eval_contract.py
git commit -m "feat: validate Scheme B eval artifacts and results"
```

---

### Task 3: Adapt the single-task LIBERO evaluator to Scheme B joint inference

**Files:**
- Modify: `experiments/libero/eval_libero_single.py`
- Modify: `tests/experiments/libero/test_h3_dual_device_eval.py`

**Interfaces:**
- Produces: immutable `EvalRuntime` dataclass containing model, processor, geometry, devices, artifact paths, metadata, and load duration.
- Produces: `_get_num_video_frames(cfg: DictConfig) -> int`, requiring the explicit Scheme B value for the Scheme B config.
- Produces: `load_eval_runtime(cfg: DictConfig) -> EvalRuntime`
- Produces: `evaluate_libero_task(runtime: EvalRuntime, cfg: DictConfig, suite: str, task_id: int, physical_pair: tuple[int, int] | None, *, output_file: Path | None = None) -> Path`
- Consumes: Task 1 runtime utilities and Task 2 artifact verification.
- Consumed later: Task 4 worker loads one `EvalRuntime` and calls `evaluate_libero_task` repeatedly.

- [ ] **Step 1: Write failing tests for explicit 22-frame inference and placement preservation**

Add tests that call real evaluator functions with narrow fakes. The production change that makes the first test pass is `_get_num_video_frames` reading `num_video_frames`, not the null ratio:

```python
class RecordingInferActionModel:
    torch_dtype = torch.float32

    def __init__(self):
        self.last_kwargs = None

    def infer_action(self, **kwargs):
        self.last_kwargs = kwargs
        return {"action": torch.zeros(32, 7)}


def fake_model_input(*_args, **_kwargs):
    return (
        torch.zeros(1, 3, 224, 448),
        torch.zeros(1, 8),
        {"image": np.zeros((224, 224, 3), dtype=np.uint8)},
    )


def test_libero_action_prediction_passes_22_frames_to_scheme_b(monkeypatch):
    cfg = _scheme_b_cfg()
    cfg.EVALUATION.update(
        {
            "negative_prompt": "",
            "text_cfg_scale": 1.0,
            "sigma_shift": None,
            "rand_device": "cpu",
            "tiled": False,
            "visualize_future_video": False,
        }
    )
    model = RecordingInferActionModel()
    monkeypatch.setattr(eval_single, "_obs_to_model_input", fake_model_input)
    monkeypatch.setattr(
        eval_single,
        "_denormalize_action",
        lambda action, _processor: action.unsqueeze(0).numpy(),
    )

    eval_single._predict_action_chunk(
        obs={},
        task_description="pick up the object",
        model=model,
        processor=object(),
        cfg=cfg,
        action_horizon=32,
        input_w=448,
        input_h=224,
        model_device="cpu",
    )

    assert model.last_kwargs["num_video_frames"] == 22
    assert model.last_kwargs["action_horizon"] == 32
```

Add tests that:

- `_get_num_video_frames` returns 22 while `action_video_freq_ratio` is `None`;
- `load_eval_runtime` invokes `model.load_checkpoint(path)` exactly once;
- `load_eval_runtime` calls `.eval()` and never whole-model `.to()`;
- `run_single_task` closes the environment in a `finally` block on success and exception;
- `evaluate_libero_task` writes a task JSON whose episode partition, task protocol, and run-contract hash validate.

- [ ] **Step 2: Run the new tests and verify RED**

Run:

```bash
pytest -q \
  tests/experiments/libero/test_h3_dual_device_eval.py::test_libero_action_prediction_passes_22_frames_to_scheme_b \
  tests/experiments/libero/test_h3_dual_device_eval.py::test_prepare_model_for_eval_preserves_dual_device_placement
```

Then run the complete file. Confirm the expected failures are caused by the old ratio calculation, whole-model `.to()`, missing `EvalRuntime`, or missing task-level entry points.

- [ ] **Step 3: Port the Scheme A long-lived runtime structure**

Use Scheme A commit `1b706655bc54aa785c671ac72b274fc140b9c91e` as the source for `EvalRuntime`, `_run_single_task_with_env`, `load_eval_runtime`, and `evaluate_libero_task`.

Make these Scheme B changes during the port:

```python
def _get_num_video_frames(cfg: DictConfig) -> int:
    return get_scheme_b_num_video_frames(cfg)
```

`load_eval_runtime` must instantiate the current Scheme B `cfg.model`, call `_load_model_checkpoint(model, str(checkpoint_path))`, then call `prepare_model_for_eval(model)`. Delete the unreachable legacy checkpoint-loading body after the existing `return`; strict `model.load_checkpoint()` is the only supported path.

The runtime dataclass must include `num_video_frames: int` and `checkpoint_metadata: dict[str, Any]`. Obtain metadata through `inspect_scheme_b_checkpoint` before model construction and verify optional configured SHA values through `verify_artifact`.

- [ ] **Step 4: Make action inference unconditionally carry Scheme B geometry**

For the Scheme B evaluator path, build `infer_kwargs` with:

```python
infer_kwargs = {
    "prompt": prompt,
    "input_image": image,
    "action_horizon": action_horizon,
    "num_video_frames": _get_num_video_frames(cfg),
    "negative_prompt": "",
    "text_cfg_scale": 1.0,
    "num_inference_steps": int(cfg.EVALUATION.num_inference_steps),
    "proprio": proprio,
    "sigma_shift": None,
    "seed": None if cfg.get("seed") is None else int(cfg.seed),
    "rand_device": str(cfg.EVALUATION.rand_device),
    "tiled": bool(cfg.EVALUATION.tiled),
}
```

Keep the current `infer_joint` branch only for optional future-video visualization; both branches receive 22 frames. Do not introduce a Scheme A model check or adapter.

- [ ] **Step 5: Make task execution fail closed and atomic**

Use `select_official_initial_states` instead of repeating states. Wrap environment use in `try/finally: env.close()`. Attach these fields to task results before `atomic_write_json`:

```python
{
    "task_suite": suite,
    "task_id": int(task_id),
    "total_episodes": int(cfg.EVALUATION.num_trials),
    "run_contract_sha256": str(cfg.WORKER.run_contract_sha256),
    "task_protocol": build_task_protocol(cfg, suite),
    "physical_gpu_pair": None if physical_pair is None else list(physical_pair),
    "checkpoint_path": str(runtime.checkpoint_path),
    "dataset_stats_path": str(runtime.dataset_stats_path),
}
```

Do not publish the result before all trials finish.

- [ ] **Step 6: Preserve the standalone entry point without whole-model movement**

Refactor `eval_single_process` to reuse `load_eval_runtime` and the task-level API where practical. If the existing standalone result filename must remain for compatibility, keep it, but its model placement and state-selection semantics must match the new runtime. Do not call `model.to(model_device)`.

- [ ] **Step 7: Run focused evaluator and Scheme B inference regressions**

Run:

```bash
pytest -q tests/experiments/libero/test_h3_dual_device_eval.py \
  tests/models/minimax_h3/test_inference_contract.py \
  tests/models/minimax_h3/test_checkpoint_contract.py \
  tests/test_trainer_h3_eval.py
```

Expected: all tests pass.

- [ ] **Step 8: Commit Task 3**

```bash
git add experiments/libero/eval_libero_single.py \
  tests/experiments/libero/test_h3_dual_device_eval.py
git commit -m "feat: run Scheme B joint inference in LIBERO"
```

---

### Task 4: Add the long-lived two-GPU Scheme B worker

**Files:**
- Create: `experiments/libero/eval_h3_libero_pair_worker.py`
- Create: `tests/experiments/libero/test_h3_pair_worker.py`

**Interfaces:**
- Produces: `load_manager_config_for_worker(cli_cfg: DictConfig) -> DictConfig`
- Produces: `validate_visible_pair(raw_visible_devices: str | None, physical_pair: tuple[int, int]) -> tuple[int, int]`
- Produces: `load_assignment(path: Path) -> list[tuple[str, int]]`
- Produces: `result_path_for_task(output_dir: Path, suite: str, task_id: int) -> Path`
- Produces: `run_assignment(cfg: DictConfig, assignment_path: Path, *, physical_pair: tuple[int, int], runtime_loader: Callable | None = None, task_evaluator: Callable | None = None) -> list[Path]`
- Consumes: `load_eval_runtime`, `evaluate_libero_task`, `validate_h3_local_device_mapping`, and `validate_task_result`.
- Consumed later: Task 5 manager launches this file once per non-empty pair assignment.

- [ ] **Step 1: Port and write failing worker tests**

Port Scheme A's worker tests from commit `1b706655bc54aa785c671ac72b274fc140b9c91e`, preserving cases for:

- malformed and duplicate assignment items;
- exact `CUDA_VISIBLE_DEVICES` pair matching;
- manager resolved-config ownership of inference parameters;
- loading the runtime once for multiple tasks;
- skipping a complete same-contract result without loading the model;
- rerunning a result from another contract.

Update no model-facing assumptions; the worker should remain architecture-light.

- [ ] **Step 2: Run the worker tests and verify RED**

Run:

```bash
pytest -q tests/experiments/libero/test_h3_pair_worker.py
```

Expected: import fails because the worker module does not exist.

- [ ] **Step 3: Port the worker with the Scheme B config default**

Port Scheme A's implementation and set:

```python
@hydra.main(
    version_base="1.3",
    config_path="../../configs",
    config_name="sim_libero_h3_scheme_b_closed_loop.yaml",
)
def main(cfg: DictConfig) -> None:
    cfg = load_manager_config_for_worker(cfg)
    assignment_path = Path(str(cfg.WORKER.assignment_path)).expanduser()
    physical_pair = (
        int(cfg.WORKER.physical_qwen_gpu),
        int(cfg.WORKER.physical_h3_gpu),
    )
    validate_visible_pair(os.environ.get("CUDA_VISIBLE_DEVICES"), physical_pair)
    paths = run_assignment(cfg, assignment_path, physical_pair=physical_pair)
    print(f"Worker {physical_pair} completed {len(paths)} task(s).")
```

Keep `run_assignment` dependency-injectable so unit tests use real orchestration logic without loading H3. Require exact local mapping `cuda:0/cuda:1` before reading assignments.

- [ ] **Step 4: Run worker, runtime, and contract tests**

Run:

```bash
pytest -q tests/experiments/libero/test_h3_pair_worker.py \
  tests/experiments/libero/test_h3_dual_device_eval.py \
  tests/experiments/libero/test_h3_eval_contract.py
```

Expected: all tests pass.

- [ ] **Step 5: Commit Task 4**

```bash
git add experiments/libero/eval_h3_libero_pair_worker.py \
  tests/experiments/libero/test_h3_pair_worker.py
git commit -m "feat: add Scheme B LIBERO pair worker"
```

---

### Task 5: Add the fail-closed Scheme B manager and formal aggregator

**Files:**
- Create: `experiments/libero/run_h3_libero_pair_manager.py`
- Create: `tests/experiments/libero/test_h3_pair_manager.py`

**Interfaces:**
- Produces: `FORMAL_SUITES: tuple[str, ...]`
- Produces: `build_task_list(suites: Sequence[str], tasks_per_suite: int) -> list[tuple[str, int]]`
- Produces: `distribute_tasks(tasks: Sequence[tuple[str, int]], pair_count: int) -> list[list[tuple[str, int]]]`
- Produces: `filter_pending_tasks(tasks: Sequence[tuple[str, int]], *, output_dir: Path, expected_trials: int, expected_contract_sha256: str | None = None) -> tuple[list[tuple[str, int]], list[Path]]`
- Produces: `build_worker_command(*, python_executable: str, assignment_path: Path, physical_pair: tuple[int, int], checkpoint_path: Path, dataset_stats_path: Path, output_dir: Path, manager_config_path: Path, run_contract_sha256: str, extra_overrides: Sequence[str] = ()) -> tuple[list[str], dict[str, str]]`
- Produces: `_normalise_pairs(raw_pairs: Sequence[Sequence[int]]) -> tuple[tuple[int, int], ...]`
- Produces: `_validate_protocol(cfg: DictConfig, suites: tuple[str, ...], pairs: tuple[tuple[int, int], ...]) -> None`
- Produces: `_write_or_validate_contract(path: Path, contract: dict[str, Any]) -> None`
- Consumes: all Task 1-4 public interfaces.

- [ ] **Step 1: Write failing manager tests**

Port Scheme A's manager tests, then replace fixed four-pair and fixed SHA assumptions with Scheme B behavior:

```python
def _formal_cfg():
    return OmegaConf.create(
        {
            "EVALUATION": {
                "mode": "formal",
                "num_trials": 50,
                "num_steps_wait": 30,
                "replan_steps": 10,
                "action_horizon": 32,
                "binarize_gripper": True,
                "use_action_ensembler": False,
                "visualize_future_video": False,
                "num_inference_steps": 10,
                "sigma_shift": None,
                "text_cfg_scale": 1.0,
                "negative_prompt": "",
                "rand_device": "cpu",
                "tiled": False,
                "device": "cuda:1",
                "expected_checkpoint_sha256": "0" * 64,
                "expected_dataset_stats_sha256": "1" * 64,
            },
            "MULTIRUN": {"tasks_per_suite": 10},
            "data": {
                "train": {
                    "num_frames": 33,
                    "num_video_frames": 22,
                    "action_video_freq_ratio": None,
                }
            },
            "model": {
                "load_text_encoder": True,
                "load_vae": True,
                "text_encoder_device": "cuda:0",
            },
        }
    )


def test_formal_tasks_remain_40_for_one_h100_pair():
    tasks = build_task_list(FORMAL_SUITES, tasks_per_suite=10)
    assignments = distribute_tasks(tasks, pair_count=1)
    assert len(tasks) == 40
    assert assignments == [tasks]


def test_gpu_pairs_must_be_unique_disjoint_pairs():
    assert _normalise_pairs([[0, 1]]) == ((0, 1),)
    assert _normalise_pairs([[0, 1], [2, 3]]) == ((0, 1), (2, 3))
    for bad in ([], [[0]], [[0, 0]], [[0, 1], [1, 2]], [[0, 1], [0, 1]]):
        with pytest.raises(ValueError, match="GPU pair"):
            _normalise_pairs(bad)


def test_formal_protocol_requires_artifact_digests():
    cfg = _formal_cfg()
    cfg.EVALUATION.expected_checkpoint_sha256 = None
    with pytest.raises(ValueError, match="checkpoint SHA256"):
        _validate_protocol(cfg, FORMAL_SUITES, ((0, 1),))


@pytest.mark.parametrize(
    ("dotted_key", "changed"),
    [
        ("data.train.num_video_frames", 5),
        ("EVALUATION.action_horizon", 31),
        ("EVALUATION.num_inference_steps", 2),
        ("EVALUATION.text_cfg_scale", 2.0),
        ("EVALUATION.negative_prompt", "bad"),
        ("model.load_text_encoder", False),
        ("model.load_vae", False),
        ("model.text_encoder_device", "cuda:1"),
        ("EVALUATION.device", "cuda:0"),
    ],
)
def test_formal_protocol_rejects_policy_changes(dotted_key: str, changed):
    cfg = _formal_cfg()
    OmegaConf.update(cfg, dotted_key, changed)
    with pytest.raises(ValueError, match="formal protocol mismatch"):
        _validate_protocol(cfg, FORMAL_SUITES, ((0, 1),))
```

Add tests for:

- worker command mapping physical `[0,1]` to local Qwen/H3 `cuda:0/cuda:1`;
- valid result reuse only under the same contract;
- new contract refusing a non-empty output directory;
- manager contract containing full code commit, both artifact SHA values,
  checkpoint metadata, 22-frame protocol, and GPU pairs;
- formal summary not being written when any task is missing.

- [ ] **Step 2: Run manager tests and verify RED**

Run:

```bash
pytest -q tests/experiments/libero/test_h3_pair_manager.py
```

Expected: import fails because the manager module does not exist.

- [ ] **Step 3: Port task, result-filtering, worker-command, and contract helpers**

Port Scheme A's corresponding functions. Change the worker script target to `experiments/libero/eval_h3_libero_pair_worker.py` and ensure command overrides include:

```text
model.text_encoder_device=cuda:0
EVALUATION.device=cuda:1
WORKER.physical_qwen_gpu=0
WORKER.physical_h3_gpu=1
WORKER.manager_config_path=/tmp/scheme-b-eval/resolved_config.yaml
WORKER.assignment_path=/tmp/scheme-b-eval/assignments/pair0.json
WORKER.run_contract_sha256=0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef
```

- [ ] **Step 4: Implement flexible but strict pair validation**

`_normalise_pairs` must require at least one pair, exactly two distinct non-negative integer IDs per pair, no duplicate pair, and no physical ID shared between pairs. Do not require four pairs.

- [ ] **Step 5: Implement Scheme B formal protocol validation**

Formal mode must require these exact values:

```python
expected = {
    "EVALUATION.num_trials": 50,
    "EVALUATION.num_steps_wait": 30,
    "EVALUATION.replan_steps": 10,
    "EVALUATION.action_horizon": 32,
    "EVALUATION.num_inference_steps": 10,
    "EVALUATION.binarize_gripper": True,
    "EVALUATION.use_action_ensembler": False,
    "EVALUATION.visualize_future_video": False,
    "EVALUATION.sigma_shift": None,
    "EVALUATION.text_cfg_scale": 1.0,
    "EVALUATION.negative_prompt": "",
    "EVALUATION.rand_device": "cpu",
    "EVALUATION.tiled": False,
    "EVALUATION.device": "cuda:1",
    "MULTIRUN.tasks_per_suite": 10,
    "data.train.num_frames": 33,
    "data.train.num_video_frames": 22,
    "model.load_text_encoder": True,
    "model.load_vae": True,
    "model.text_encoder_device": "cuda:0",
}
```

Validate both formal digests with the same exact 64-hex rule used by `verify_artifact`. Do not compare them to Scheme A constants.

- [ ] **Step 6: Implement manager preflight and orchestration**

Port Scheme A's manager `main` flow with these changes:

- config name is `sim_libero_h3_scheme_b_closed_loop.yaml`;
- checkpoint metadata comes from `inspect_scheme_b_checkpoint`;
- the contract uses actual artifact digests and the inspected schema-4 metadata;
- configured pairs come from `MULTIRUN.gpu_pairs`;
- tasks distribute across `len(pairs)`;
- `summary.json` is written atomically only after `build_formal_summary` succeeds and `summary["completeness"]["complete"] is True`;
- smoke mode may use fewer suites/tasks/trials, but it still requires real artifact files and records its exact non-formal contract.

Require a clean Git worktree before launching workers. Capture `git rev-parse HEAD` as the full code commit.

- [ ] **Step 7: Run all evaluator tests and targeted regressions**

Run:

```bash
pytest -q tests/experiments/libero \
  tests/models/minimax_h3/test_checkpoint_contract.py \
  tests/models/minimax_h3/test_inference_contract.py \
  tests/models/minimax_h3/test_runtime_config.py \
  tests/test_trainer_h3_eval.py
```

Expected: all tests pass.

- [ ] **Step 8: Commit Task 5**

```bash
git add experiments/libero/run_h3_libero_pair_manager.py \
  tests/experiments/libero/test_h3_pair_manager.py
git commit -m "feat: orchestrate Scheme B LIBERO evaluation"
```

---

### Task 6: Document operation and verify the full implementation

**Files:**
- Create: `docs/FASTWAM_H3_SCHEME_B_LIBERO_CLOSED_LOOP_EVAL_2026-09-01.md`
- Modify only if verification exposes an evaluator defect: files created or modified in Tasks 1-5, with a new failing regression test first.

**Interfaces:**
- Produces: exact local and remote environment-smoke commands.
- Produces: future checkpoint-load, two-episode smoke, and formal 2,000-episode commands.
- Produces: a verification record that separates code readiness, environment readiness, and deferred model readiness.

- [ ] **Step 1: Write the operating document**

Document:

- branch and implementation commit;
- fixed Scheme B protocol and 22-frame geometry;
- required Python, MiniMax-H3, LIBERO, MuJoCo, EGL, checkpoint, and stats assets;
- current `starlight-pytorch` topology of 2 x H100 80GB;
- exact environment smoke commands;
- exact manager commands for a future one-task/two-trial smoke and formal run;
- required SHA overrides;
- output directory layout and `summary.json` interpretation;
- resume contract;
- the dirty remote checkout that must not be touched;
- a clear statement that no Scheme B checkpoint currently exists and no model success rate has been measured.

Use this future smoke command form:

```bash
python experiments/libero/run_h3_libero_pair_manager.py \
  --config-name=sim_libero_h3_scheme_b_closed_loop.yaml \
  ckpt="$H3_CKPT" \
  EVALUATION.dataset_stats_path="$H3_STATS" \
  EVALUATION.expected_checkpoint_sha256="$H3_CKPT_SHA" \
  EVALUATION.expected_dataset_stats_sha256="$H3_STATS_SHA" \
  EVALUATION.mode=smoke \
  EVALUATION.num_trials=2 \
  EVALUATION.output_dir="$H3_SMOKE_OUTPUT" \
  'MULTIRUN.task_suite_names=[libero_spatial]' \
  MULTIRUN.tasks_per_suite=1 \
  'MULTIRUN.gpu_pairs=[[0,1]]'
```

If Hydra rejects `--config-name` after script-path placement, test and document the exact accepted invocation rather than leaving an unverified template.

- [ ] **Step 2: Run plan and contract static checks**

Run:

```bash
git diff --check
python -m compileall -q experiments/libero
python - <<'PY'
from hydra import compose, initialize_config_dir
from pathlib import Path

config_dir = str((Path.cwd() / "configs").resolve())
with initialize_config_dir(version_base="1.3", config_dir=config_dir):
    cfg = compose(config_name="sim_libero_h3_scheme_b_closed_loop")
assert cfg.data.train.num_video_frames == 22
assert cfg.data.train.action_video_freq_ratio is None
assert cfg.model._target_ == "fastwam.runtime.create_fastwam_h3"
assert cfg.MULTIRUN.gpu_pairs == [[0, 1]]
print("Scheme B eval config composition passed")
PY
```

Expected: no whitespace or syntax failures and the composed config assertions pass.

- [ ] **Step 3: Run focused and full first-party tests**

First run:

```bash
pytest -q tests/experiments/libero \
  tests/models/minimax_h3/test_checkpoint_contract.py \
  tests/models/minimax_h3/test_inference_contract.py \
  tests/models/minimax_h3/test_runtime_config.py \
  tests/test_trainer_h3_eval.py
```

Then run:

```bash
pytest -q
```

Record exact pass/fail counts. Do not describe pre-existing failures as evaluator regressions without reproducing them on the baseline commit.

- [ ] **Step 4: Create an isolated remote verification worktree**

On `starlight-pytorch`, fetch the reviewed implementation branch and create a new isolated worktree outside the dirty Scheme B checkout. Verify the worktree path is ignored or outside any tracked repository directory. Do not reset, clean, switch, or write inside the existing dirty checkout.

- [ ] **Step 5: Verify the remote environment without checkpoint**

Using the actual restored FastWAM Python interpreter, run:

```bash
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
python - <<'PY'
import mujoco
import torch
import transformers
from libero.libero import benchmark

print("torch", torch.__version__)
print("cuda_devices", torch.cuda.device_count())
print("transformers", transformers.__version__)
print("mujoco", mujoco.__version__)
print("suites", sorted(benchmark.get_benchmark_dict()))
assert torch.cuda.device_count() == 2
assert mujoco.__version__ == "3.3.2"
PY
```

Then instantiate, reset, render, and close one `libero_spatial` environment through the repository's `get_libero_env` helper. Assert both `agentview_image` and `robot0_eye_in_hand_image` exist and are non-empty arrays. Record the exact interpreter path and output.

- [ ] **Step 6: Verify no-checkpoint failure is intentional and clear**

Compose the Scheme B config and run manager preflight with `ckpt=null`. Expected: a clear failure that the checkpoint is required. Also test formal mode with a temporary file but null expected digests. Expected: rejection before worker launch because formal artifact SHA values are required.

- [ ] **Step 7: Fix only evidence-backed defects with TDD**

If verification exposes an evaluator defect, add one focused failing regression test, verify RED, implement the smallest fix, and rerun the focused and full suites. Do not modify training or model architecture.

- [ ] **Step 8: Commit documentation and any verified fixes**

```bash
git add docs/FASTWAM_H3_SCHEME_B_LIBERO_CLOSED_LOOP_EVAL_2026-09-01.md
git commit -m "docs: add Scheme B LIBERO evaluation runbook"
```

- [ ] **Step 9: Final review evidence**

Collect:

```bash
git status --short
git log --oneline --decorate -8
git diff f34b06f306eb2a195b3713f836cdb913e1ab8534...HEAD --stat
```

Expected: clean implementation worktree; commits correspond to the six tasks; no Scheme A ActionDiT field, checkpoint SHA, or 5-frame inference helper appears in the new evaluator files.
