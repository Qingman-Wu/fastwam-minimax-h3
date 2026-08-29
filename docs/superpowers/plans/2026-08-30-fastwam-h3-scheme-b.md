# FastWAM-H3 Scheme B v1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the separate `H3ActionDiT` runtime with a single MiniMax-H3 stream containing H3, Current State, and 32 noisy Action rows while preserving the existing data, cache, target, scheduler, and evaluation contracts.

**Architecture:** `MiniMaxH3VideoBackbone` owns State/Action projection, full-width Action AdaLN sidecars, three-segment attention, and Video/Action output splitting. `FastWAMH3` retains scheduler, cache, loss, inference, and checkpoint orchestration but no longer constructs an Action Expert. Official H3 weights remain frozen; only Attention LoRA and Scheme-B modules train.

**Tech Stack:** Python 3, PyTorch/SDPA, Safetensors, Hydra/OmegaConf, pytest, Accelerate/DeepSpeed, MiniMax-H3 FL2VA.

**Spec:** `docs/superpowers/specs/2026-08-30-fastwam-h3-scheme-b.md`

## Global Constraints

- Work only on `codex/fastwam-h3-scheme-b-2026-08-30`, based on `5a56aac`; Scheme A remains on its original branch.
- Do not introduce a Scheme A/Scheme B runtime switch or a parallel Scheme-B backbone class.
- Do not modify Dataset, processor, 22-frame sampling, 32-step Action horizon, cache schemas, processor signature, targets, loss weights, or evaluation protocol.
- Token order is exactly `[Qwen/Text | Keyframe | Noisy Video | Current State | Noisy Action x32]`.
- H3/State/Action visibility is exactly `H3->H3`, `State->H3+State`, `Action->H3+State+all Action`.
- Action self-attention is bidirectional; no full `[S,S]` dense mask may be introduced.
- Stock H3 three-modality AdaLN shapes and official checkpoint key names must remain unchanged.
- Each of 50 blocks owns a full-width zero-initialized `Linear(2688, 32256)` Action AdaLN sidecar.
- `base_u` is scheduler-base noise progress; the H3 time embedder receives clean-direction `1 - timestep/N`, never `base_u` directly.
- Official H3 base/MLP/AdaLN/time/Video/condition parameters remain frozen; Attention QKV/out LoRA and Scheme-B modules train.
- Existing `5a56aac` VAE and condition caches must load without conversion or regeneration.
- `2 x H100 80GB` is a validation limit, not permission to shrink the architecture.
- Do not start production training during this plan.

---

### Task 0: Establish a clean local and server baseline

**Files:**
- Read: `pyproject.toml`
- Read: `tests/models/minimax_h3/`
- Remote worktree: `/HOME/sysu_xdliang/sysu_xdliang_3/HDD_POOL/wuqingman/FastWAM-H3-scheme-b-2026-08-30`

**Interfaces:**
- Consumes: local branch `codex/fastwam-h3-scheme-b-2026-08-30` at the approved-spec commit.
- Produces: a remote worktree at the same commit and a recorded Scheme-A-derived test baseline before production-code edits.

- [ ] **Step 1: Verify the local branch and clean status**

Run:

```bash
git branch --show-current
git status --short
git rev-parse HEAD
```

Expected: branch is `codex/fastwam-h3-scheme-b-2026-08-30`; status contains no uncommitted production-code changes.

- [ ] **Step 2: Transfer the branch to the server without touching the existing Scheme-A checkout**

Run locally:

```bash
bundle_path=/tmp/fastwam-h3-scheme-b-2026-08-30.bundle
git bundle create "$bundle_path" codex/fastwam-h3-scheme-b-2026-08-30
scp "$bundle_path" starlight-pytorch:/tmp/fastwam-h3-scheme-b-2026-08-30.bundle
```

Run remotely:

```bash
source_repo=/HOME/sysu_xdliang/sysu_xdliang_3/HDD_POOL/wuqingman/FastWAM-H3-scheme-a-verify
scheme_b_repo=/HOME/sysu_xdliang/sysu_xdliang_3/HDD_POOL/wuqingman/FastWAM-H3-scheme-b-2026-08-30
git -C "$source_repo" fetch /tmp/fastwam-h3-scheme-b-2026-08-30.bundle \
  codex/fastwam-h3-scheme-b-2026-08-30:codex/fastwam-h3-scheme-b-2026-08-30
git -C "$source_repo" worktree add "$scheme_b_repo" \
  codex/fastwam-h3-scheme-b-2026-08-30
```

Expected: the existing Scheme-A checkout remains at its original commit; the new path owns the Scheme-B branch.

- [ ] **Step 3: Reuse server data without copying or modifying it**

Run remotely after verifying the destination does not already contain `data`:

```bash
source_data=/HOME/sysu_xdliang/sysu_xdliang_3/HDD_POOL/wuqingman/FastWAM-H3-scheme-a-verify/data
scheme_b_data=/HOME/sysu_xdliang/sysu_xdliang_3/HDD_POOL/wuqingman/FastWAM-H3-scheme-b-2026-08-30/data
test -e "$source_data"
test ! -e "$scheme_b_data"
ln -s "$source_data" "$scheme_b_data"
```

Expected: Scheme B sees the existing cache/data tree through a symlink; no cache file is written.

- [ ] **Step 4: Run the inherited H3 unit baseline on the server**

Run remotely:

```bash
cd /HOME/sysu_xdliang/sysu_xdliang_3/HDD_POOL/wuqingman/FastWAM-H3-scheme-b-2026-08-30
/usr/bin/python -m pytest tests/models/minimax_h3 -q
```

Expected: record exact pass/fail counts. Any pre-existing failure is reported before Scheme-B implementation and is not silently attributed to later changes.

---

### Task 1: Add the three-segment attention primitive

**Files:**
- Create: `src/fastwam/models/minimax_h3/segmented_attention.py`
- Create: `tests/models/minimax_h3/test_segmented_attention.py`

**Interfaces:**
- Consumes: Q/K/V shaped `[B,S,heads,head_dim]`, H3 validity `[B,P]`, Action validity `[B,A]`.
- Produces: `SegmentedAttentionLayout` and `segmented_h3_state_action_attention(q, k, v, layout) -> Tensor[B,S,heads,head_dim]`.

- [ ] **Step 1: Write deterministic single-variable perturbation tests**

Create tests with the production visibility matrix:

```python
import pytest
import torch

from fastwam.models.minimax_h3.segmented_attention import (
    SegmentedAttentionLayout,
    segmented_h3_state_action_attention,
)


def attend(hidden: torch.Tensor) -> torch.Tensor:
    qkv = hidden.unsqueeze(2)
    layout = SegmentedAttentionLayout(
        h3_length=3,
        action_length=3,
        h3_valid=torch.ones(1, 3, dtype=torch.bool),
        action_valid=torch.ones(1, 3, dtype=torch.bool),
    )
    return segmented_h3_state_action_attention(qkv, qkv, qkv, layout).squeeze(2)


def test_action_change_cannot_change_h3_or_state_outputs():
    hidden = torch.randn(1, 7, 4, generator=torch.Generator().manual_seed(1))
    changed = hidden.clone()
    changed[:, 4:] += 20
    baseline = attend(hidden)
    perturbed = attend(changed)
    assert torch.equal(baseline[:, :4], perturbed[:, :4])


def test_state_change_cannot_change_h3_but_changes_action():
    hidden = torch.randn(1, 7, 4, generator=torch.Generator().manual_seed(2))
    changed = hidden.clone()
    changed[:, 3] += 20
    baseline = attend(hidden)
    perturbed = attend(changed)
    assert torch.equal(baseline[:, :3], perturbed[:, :3])
    assert not torch.equal(baseline[:, 4:], perturbed[:, 4:])


def test_later_action_changes_earlier_action_output():
    hidden = torch.randn(1, 7, 4, generator=torch.Generator().manual_seed(3))
    changed = hidden.clone()
    changed[:, 6] += 20
    assert not torch.equal(attend(hidden)[:, 4], attend(changed)[:, 4])
```

- [ ] **Step 2: Run the tests and verify RED**

Run on the server:

```bash
/usr/bin/python -m pytest tests/models/minimax_h3/test_segmented_attention.py -q
```

Expected: collection fails because `segmented_attention` does not exist.

- [ ] **Step 3: Implement the minimal segmented SDPA primitive**

Implement exact contiguous slices and per-segment key validity:

```python
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class SegmentedAttentionLayout:
    h3_length: int
    action_length: int
    h3_valid: torch.Tensor
    action_valid: torch.Tensor

    def validate(self, batch_size: int, total_length: int) -> None:
        if self.h3_valid.shape != (batch_size, self.h3_length):
            raise ValueError("h3_valid does not match [B,P]")
        if self.action_valid.shape != (batch_size, self.action_length):
            raise ValueError("action_valid does not match [B,A]")
        if total_length != self.h3_length + 1 + self.action_length:
            raise ValueError("single-stream length must be P+1+A")


def _attend(q, k, v, key_valid):
    return F.scaled_dot_product_attention(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        attn_mask=key_valid[:, None, None, :],
    ).transpose(1, 2)


def segmented_h3_state_action_attention(q, k, v, layout):
    if q.ndim != 4 or q.shape != k.shape or q.shape != v.shape:
        raise ValueError("q/k/v must share [B,S,H,D]")
    batch_size, total_length = q.shape[:2]
    layout.validate(batch_size, total_length)
    p = int(layout.h3_length)
    state_end = p + 1
    action_end = state_end + int(layout.action_length)
    h3_valid = layout.h3_valid.to(q.device, torch.bool)
    action_valid = layout.action_valid.to(q.device, torch.bool)
    state_valid = torch.ones((batch_size, 1), device=q.device, dtype=torch.bool)
    h3_out = _attend(q[:, :p], k[:, :p], v[:, :p], h3_valid)
    state_keys = torch.cat((h3_valid, state_valid), dim=1)
    state_out = _attend(
        q[:, p:state_end], k[:, :state_end], v[:, :state_end], state_keys
    )
    all_valid = torch.cat((h3_valid, state_valid, action_valid), dim=1)
    action_out = _attend(
        q[:, state_end:action_end], k[:, :action_end], v[:, :action_end], all_valid
    )
    h3_out = h3_out * h3_valid[:, :, None, None]
    action_out = action_out * action_valid[:, :, None, None]
    return torch.cat((h3_out, state_out, action_out), dim=1)
```

- [ ] **Step 4: Run tests and verify GREEN**

Run:

```bash
/usr/bin/python -m pytest tests/models/minimax_h3/test_segmented_attention.py -q
```

Expected: all segmented-attention tests pass; no `[S,S]` mask is allocated.

- [ ] **Step 5: Commit**

```bash
git add src/fastwam/models/minimax_h3/segmented_attention.py \
  tests/models/minimax_h3/test_segmented_attention.py
git commit -m "feat: add H3 state action segmented attention"
```

---

### Task 2: Add Scheme-B modules and row-specific modulation

**Files:**
- Modify: `src/fastwam/models/minimax_h3/video_dit.py:377-468`
- Create: `tests/models/minimax_h3/test_scheme_b_modules.py`

**Interfaces:**
- Consumes: stock H3 `time_embedding [M,Td]`, H3 combined indices `[B,P]`, Action inverse indices `[B,A]`.
- Produces: `H3SingleModalityAdaLNProjection`, `H3VideoBlock.pre_attention_single_stream(...)`, exact Scheme-B parameter enumeration, selective materialization, State/Action projections, and Action output decoding.

- [ ] **Step 1: Write failing module-contract tests**

The tests instantiate a one-layer, width-8 backbone and assert the production contracts:

```python
import torch

from fastwam.models.minimax_h3.video_dit import MiniMaxH3VideoBackbone


def tiny_backbone():
    return MiniMaxH3VideoBackbone(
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
    )


def test_stock_adaln_shape_is_unchanged_and_action_sidecar_is_zero():
    model = tiny_backbone()
    block = model.blocks[0]
    assert block.adaln_proj.linear.weight.shape == (8 * 6 * 3, 8)
    assert block.action_adaln_proj.linear.weight.shape == (8 * 6, 8)
    assert torch.count_nonzero(block.action_adaln_proj.linear.weight) == 0
    assert torch.count_nonzero(block.action_adaln_proj.linear.bias) == 0


def test_state_action_projection_and_action_output_shapes():
    model = tiny_backbone()
    state = model.project_state(torch.zeros(2, 4))
    action = model.project_action(torch.zeros(2, 4, 3))
    prediction = model.predict_action(action)
    assert state.shape == (2, 1, 8)
    assert action.shape == (2, 4, 8)
    assert prediction.shape == (2, 4, 3)


def test_production_action_horizon_is_strictly_32_to_32():
    model = tiny_backbone()
    model.action_horizon = 32
    noisy_action = torch.zeros(2, 32, 3)
    hidden = model.project_action(noisy_action)
    assert hidden.shape == (2, 32, 8)
    assert model.predict_action(hidden).shape == noisy_action.shape
    with pytest.raises(ValueError, match="action_horizon"):
        model.project_action(torch.zeros(2, 31, 3))


def test_scheme_b_parameter_names_are_exact():
    names = set(tiny_backbone().scheme_b_named_parameters())
    assert "state_encoder.0.weight" in names
    assert "action_in_proj.weight" in names
    assert "action_out_norm.weight" in names
    assert "action_out_head.weight" in names
    assert "blocks.0.action_adaln_proj.linear.weight" in names
    assert not any("blocks.0.adaln_proj" in name for name in names)
```

- [ ] **Step 2: Run tests and verify RED**

Run:

```bash
/usr/bin/python -m pytest tests/models/minimax_h3/test_scheme_b_modules.py -q
```

Expected: failures identify the missing sidecar and Scheme-B module methods.

- [ ] **Step 3: Implement single-modality AdaLN and Scheme-B modules**

Add one-modality projection with the same branch order as stock H3:

```python
class H3SingleModalityAdaLNProjection(nn.Module):
    def __init__(self, hidden_size: int, time_embed_dim: int) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.linear = nn.Linear(time_embed_dim, hidden_size * 6, bias=True)

    def forward(self, time_embedding: torch.Tensor) -> tuple[torch.Tensor, ...]:
        activated = F.silu(time_embedding).to(self.linear.weight.dtype)
        values = self.linear(activated).view(time_embedding.shape[0], 6, self.hidden_size)
        return values.unbind(dim=1)

    def select(self, time_embedding, inverse_indices):
        values = self(time_embedding)
        flat = inverse_indices.reshape(-1).to(torch.long)
        return tuple(value.index_select(0, flat).view(*inverse_indices.shape, -1) for value in values)
```

Add to `MiniMaxH3VideoBackbone.__init__`:

```python
self.state_dim = int(state_dim)
self.action_dim = int(action_dim)
self.action_horizon = int(action_horizon)
self.action_token_rope = bool(action_token_rope)
self.use_gradient_checkpointing = bool(use_gradient_checkpointing)
self.state_encoder = nn.Sequential(
    nn.Linear(self.state_dim, self.hidden_size),
    nn.SiLU(),
    nn.Linear(self.hidden_size, self.hidden_size),
)
self.action_in_proj = nn.Linear(self.action_dim, self.hidden_size)
self.action_out_norm = H3RMSNorm(self.hidden_size, norm_eps)
self.action_out_head = nn.Linear(self.hidden_size, self.action_dim)
for block in self.blocks:
    block.action_adaln_proj = H3SingleModalityAdaLNProjection(
        self.hidden_size, time_embed_dim
    )
```

Implement `project_state`, `project_action`, `predict_action`, module-identity-based `scheme_b_named_parameters()`, `scheme_b_trainable_modules()`, and `materialize_scheme_b_parameters(device, dtype)`. The materializer calls `to_empty()` only on the four top-level Scheme-B modules and the 50 sidecars, resets normal modules, fills output-norm weight with one, and zeroes every sidecar weight/bias.

- [ ] **Step 4: Implement neutral State and Action-sidecar modulation**

Add `H3VideoBlock.pre_attention_single_stream` with the exact composition:

```python
stock = self.adaln_proj.select(time_embedding, h3_combined_indices)
action = self.action_adaln_proj.select(time_embedding, action_inverse_indices)
batch_size = x.shape[0]
neutral_zero = x.new_zeros((batch_size, 1, x.shape[-1]))
neutral_one = x.new_ones((batch_size, 1, x.shape[-1]))
modulation = tuple(
    torch.cat((stock[index], neutral_one if index in (2, 5) else neutral_zero, action[index]), dim=1)
    for index in range(6)
)
```

Normalize/modulate all rows, call shared `attn.project_qkv` once, and return Q/K/V plus the six full-sequence modulation tensors. Retain the existing `pre_attention` method for stock H3-only utilities such as `prefill`.

- [ ] **Step 5: Run tests and verify GREEN**

Run:

```bash
/usr/bin/python -m pytest \
  tests/models/minimax_h3/test_scheme_b_modules.py \
  tests/models/minimax_h3/test_scheduler_parity.py -q
```

Expected: module tests pass and stock scheduler/H3 primitive tests remain green.

- [ ] **Step 6: Commit**

```bash
git add src/fastwam/models/minimax_h3/video_dit.py \
  tests/models/minimax_h3/test_scheme_b_modules.py
git commit -m "feat: add H3 native state and action modules"
```

---

### Task 3: Rebuild `forward_joint` as the single H3 stream

**Files:**
- Modify: `src/fastwam/models/minimax_h3/video_dit.py:660-971`
- Modify: `src/fastwam/models/minimax_h3/packed_sequence.py:185-244`
- Create: `tests/models/minimax_h3/test_scheme_b_joint_forward.py`
- Modify: `tests/models/minimax_h3/test_packed_sequence.py`

**Interfaces:**
- Consumes: refined Qwen rows, keyframe/video latents, `state_tokens [B,Ds]`, `noisy_action_tokens [B,32,Da]`, separate Video/Action timesteps, validity masks.
- Produces: `forward_joint(...) -> {video_prediction, action_prediction, debug}` with no `action_expert` argument.

- [ ] **Step 1: Write failing layout, routing, RoPE, and influence tests**

Use the tiny backbone from Task 2. Add a helper that sets only Action gate biases to `0.5` for influence tests, leaving shift/scale zero. Verify:

```python
def open_action_gates(model):
    hidden = model.hidden_size
    with torch.no_grad():
        for block in model.blocks:
            bias = block.action_adaln_proj.linear.bias.view(6, hidden)
            bias[2].fill_(0.5)
            bias[5].fill_(0.5)


def test_single_stream_layout_and_output_shapes(joint_inputs):
    model = tiny_backbone().eval()
    output = model.forward_joint(**joint_inputs)
    assert output["video_prediction"].shape == joint_inputs["noisy_video_latents"].shape
    assert output["action_prediction"].shape == joint_inputs["noisy_action_tokens"].shape
    layout = output["debug"]["layout"]
    assert layout["h3"] == output["debug"]["h3_valid"].shape[1]
    assert layout["state"] == 1
    assert layout["action"] == joint_inputs["noisy_action_tokens"].shape[1]


def test_action_and_state_cannot_change_video(joint_inputs):
    model = tiny_backbone().eval()
    open_action_gates(model)
    baseline = model.forward_joint(**joint_inputs)
    changed_action = dict(joint_inputs)
    changed_action["noisy_action_tokens"] = joint_inputs["noisy_action_tokens"] + 4
    changed_state = dict(joint_inputs)
    changed_state["state_tokens"] = joint_inputs["state_tokens"] + 4
    assert torch.equal(
        baseline["video_prediction"], model.forward_joint(**changed_action)["video_prediction"]
    )
    assert torch.equal(
        baseline["video_prediction"], model.forward_joint(**changed_state)["video_prediction"]
    )


def test_action_rope_off_zeroes_only_action_frequencies(joint_inputs):
    model = tiny_backbone()
    model.action_token_rope = False
    debug = model.forward_joint(**joint_inputs)["debug"]
    assert torch.count_nonzero(debug["action_rope_freqs"]) == 0
    assert torch.count_nonzero(debug["state_rope_freqs"]) > 0


def test_state_uses_current_video_frame_position(joint_inputs):
    debug = tiny_backbone().forward_joint(**joint_inputs)["debug"]
    assert torch.equal(
        debug["state_mm_position_ids"], debug["current_video_mm_position_ids"]
    )


def test_h3_time_embedder_receives_clean_direction_progress(joint_inputs):
    inputs = dict(joint_inputs)
    inputs["video_timestep"] = torch.tensor([200.0])
    inputs["action_timestep"] = torch.tensor([800.0])
    inputs["video_timestep_scale"] = 1000.0
    inputs["action_timestep_scale"] = 1000.0
    inputs["keyframe_condition_strength"] = 0.999
    debug = tiny_backbone().forward_joint(**inputs)["debug"]
    assert torch.equal(debug["h3_progress_video"], torch.tensor([0.8]))
    assert torch.equal(debug["h3_progress_action"], torch.tensor([0.2]))
    assert torch.equal(debug["h3_progress_keyframe"], torch.tensor([0.999]))
```

Also perturb Video and assert final State hidden and Action prediction change; perturb State and assert Action changes; perturb Action index 3 and assert Action index 0 changes.

- [ ] **Step 2: Run the joint tests and verify RED**

Run:

```bash
/usr/bin/python -m pytest \
  tests/models/minimax_h3/test_scheme_b_joint_forward.py \
  tests/models/minimax_h3/test_packed_sequence.py -q
```

Expected: failures show the old `action_expert` signature and missing single-stream debug/layout.

- [ ] **Step 3: Build `[H3 | State | Action]` hidden and position rows**

Inside `forward_joint`, retain Qwen refinement and video patch projection, then construct:

```python
h3_hidden = torch.cat((qwen_hidden, projected_keyframe, projected_target), dim=1)
state_hidden = self.project_state(state_tokens)
action_hidden = self.project_action(noisy_action_tokens)
hidden = torch.cat((h3_hidden, state_hidden, action_hidden), dim=1)
```

Use existing `state_mm_position_ids` and `action_mm_position_ids`; stack full `[H3|State|Action]` position IDs. Compute native H3 RoPE for all rows, then replace only Action frequencies with zero when `action_token_rope` is false.

- [ ] **Step 4: Implement unambiguous D07 progress routing**

Use exact names and scheduler scales:

```python
h3_progress_video = (
    1.0 - video_timestep.float() / float(video_timestep_scale)
).clamp(0.0, 1.0)
h3_progress_action = (
    1.0 - action_timestep.float() / float(action_timestep_scale)
).clamp(0.0, 1.0)
h3_progress_keyframe = torch.maximum(
    h3_progress_video,
    torch.full_like(h3_progress_video, float(keyframe_condition_strength)),
)
```

Build stock per-H3-row progress using Video progress except Keyframe rows, append Action progress repeated over 32 rows, call `torch.unique(..., return_inverse=True)`, and split inverse indices back into `[B,P]` stock and `[B,A]` Action tensors. Never pass `base_u` to `time_embedder`.

- [ ] **Step 5: Run each block with shared QKV/MLP and segmented attention**

For each block:

```python
q, k, v, modulation = block.pre_attention_single_stream(
    hidden,
    time_embedding,
    rope_freqs,
    h3_combined_indices=h3_combined_indices,
    action_inverse_indices=action_inverse_indices,
)
attended = segmented_h3_state_action_attention(q, k, v, layout)
hidden = block.post_attention(hidden, attended, modulation)
```

Wrap this complete block call in non-reentrant gradient checkpointing only when `self.use_gradient_checkpointing`, training mode, and gradients are enabled.

- [ ] **Step 6: Split Video, State debug, and Action outputs**

Run the stock final layer only on `hidden[:, :P]`, retain the current Video sign convention, and decode Action only from `hidden[:, P+1:P+1+A]`. Return debug rows including layout lengths, H3/Action progress, State final hidden, Action RoPE frequencies, and per-layer Action gate mean/max.

- [ ] **Step 7: Run tests and verify GREEN**

Run:

```bash
/usr/bin/python -m pytest \
  tests/models/minimax_h3/test_segmented_attention.py \
  tests/models/minimax_h3/test_scheme_b_modules.py \
  tests/models/minimax_h3/test_scheme_b_joint_forward.py \
  tests/models/minimax_h3/test_packed_sequence.py -q
```

Expected: deterministic visibility, bidirectional Action, D07 routing, and RoPE tests pass.

- [ ] **Step 8: Commit**

```bash
git add src/fastwam/models/minimax_h3/video_dit.py \
  src/fastwam/models/minimax_h3/packed_sequence.py \
  tests/models/minimax_h3/test_scheme_b_joint_forward.py \
  tests/models/minimax_h3/test_packed_sequence.py
git commit -m "feat: run action in the native H3 stream"
```

---

### Task 4: Make official loading and runtime construction Scheme-B-native

**Files:**
- Modify: `src/fastwam/models/minimax_h3/video_dit.py:1069-1178`
- Modify: `src/fastwam/runtime.py:160-272`
- Modify: `configs/model/fastwam_h3.yaml`
- Modify: `tests/models/minimax_h3/test_runtime_config.py`
- Create: `tests/models/minimax_h3/test_scheme_b_loading.py`

**Interfaces:**
- Consumes: official H3 transformer directory, Scheme-B dimensions/options, LoRA configuration.
- Produces: strict `load_h3_video_backbone(...)` with selective Scheme-B materialization and `create_fastwam_h3(...)` without ActionDiT configuration/artifacts.

- [ ] **Step 1: Write failing runtime/config tests**

Replace Scheme-A expectations with the production Scheme-B contract:

```python
def test_h3_yaml_selects_only_scheme_b_runtime():
    config = OmegaConf.load(ROOT / "configs/model/fastwam_h3.yaml")
    raw = OmegaConf.to_container(config, resolve=False)
    assert raw["action_dim"] == "${data.train.processor.action_output_dim}"
    assert raw["state_dim"] == "${data.train.processor.proprio_output_dim}"
    assert config.action_horizon == 32
    assert config.action_token_rope is True
    assert "action_dit_config" not in config
    assert "action_dit_pretrained_path" not in config


def test_runtime_wires_scheme_b_dimensions_and_lora(monkeypatch):
    captured = {}
    monkeypatch.setattr(
        FastWAMH3,
        "from_pretrained",
        classmethod(lambda cls, **kwargs: captured.update(kwargs) or object()),
    )
    create_fastwam_h3(**minimal_scheme_b_kwargs())
    assert captured["state_dim"] == 8
    assert captured["action_dim"] == 7
    assert captured["action_horizon"] == 32
    assert captured["action_token_rope"] is True
    assert captured["use_gradient_checkpointing"] is False
```

- [ ] **Step 2: Write failing exact-loader lifecycle tests**

Construct a tiny meta backbone, assign known official tensors, selectively materialize Scheme-B modules, and assert official tensors retain exact values. Add rejection tests for one missing required official key and one wrong shape. Assert all tensors are non-meta and every sidecar is BF16 zero after materialization.

- [ ] **Step 3: Run tests and verify RED**

Run:

```bash
/usr/bin/python -m pytest \
  tests/models/minimax_h3/test_runtime_config.py \
  tests/models/minimax_h3/test_scheme_b_loading.py -q
```

Expected: old ActionDiT runtime arguments and whole-model materialization violate the new tests.

- [ ] **Step 4: Implement exact official-key loading**

Change loader construction to include Scheme-B kwargs on meta. Compute:

```python
scheme_b_new_keys = set(model.scheme_b_named_parameters())
model_state_keys = set(model.state_dict())
required_official_keys = model_state_keys - scheme_b_new_keys
```

Build shard jobs only for `required_official_keys`. For every extracted shard payload, require its keys to be a subset of the outstanding exact required set, assert every tensor shape against the meta model, assign-load the payload, and track global coverage. After all shards:

```python
missing = required_official_keys - loaded
if missing:
    raise RuntimeError(f"missing official H3 keys: {sorted(missing)[:10]}")
```

Do not reject official checkpoint-index keys for audio or other components that the Video backbone never requests.

- [ ] **Step 5: Selectively materialize new modules, inject LoRA, and move once**

Call only:

```python
model.materialize_scheme_b_parameters(device="cpu", dtype=dtype)
assert not any(parameter.is_meta for parameter in model.parameters())
assert not any(buffer.is_meta for buffer in model.buffers())
model.inject_attention_lora(rank=lora_rank, alpha=lora_alpha, dropout=lora_dropout)
return model.to(device=device).eval()
```

Delete the whole-model `model.to_empty(device="cpu")` call. Pass LoRA arguments into the loader so LoRA is created before the final GPU move.

- [ ] **Step 6: Remove ActionDiT runtime configuration**

Change `create_fastwam_h3` and `FastWAMH3.from_pretrained` call sites to accept `action_dim`, `state_dim`, `action_horizon`, `action_token_rope`, and `use_gradient_checkpointing`. Remove ActionDiT geometry checks, artifact path, skip-load flag, and `stop_action_gradient_to_h3`.

- [ ] **Step 7: Run tests and verify GREEN**

Run:

```bash
/usr/bin/python -m pytest \
  tests/models/minimax_h3/test_runtime_config.py \
  tests/models/minimax_h3/test_scheme_b_loading.py -q
```

Expected: every runtime/loading test passes. Schema-4 checkpoint tests are introduced and made green independently in Task 6.

- [ ] **Step 8: Commit**

```bash
git add src/fastwam/models/minimax_h3/video_dit.py src/fastwam/runtime.py \
  configs/model/fastwam_h3.yaml \
  tests/models/minimax_h3/test_runtime_config.py \
  tests/models/minimax_h3/test_scheme_b_loading.py
git commit -m "refactor: construct FastWAM H3 Scheme B directly"
```

---

### Task 5: Remove Action Expert orchestration from training and inference

**Files:**
- Modify: `src/fastwam/models/minimax_h3/fastwam.py`
- Modify: `tests/models/minimax_h3/test_training_contract.py`
- Modify: `tests/models/minimax_h3/test_inference_contract.py`
- Modify: `tests/models/minimax_h3/test_joint_gradient_diagnostics.py`

**Interfaces:**
- Consumes: the Scheme-B-native `MiniMaxH3VideoBackbone.forward_joint` from Task 3.
- Produces: Scheme-B `FastWAMH3.training_loss`, `infer`, state/action validation, and diagnostics with unchanged external sample/cache contracts.

- [ ] **Step 1: Rewrite test fakes to expose Scheme-B backbone metadata**

Replace `TinyActionExpert` with fields on fake Video backbones:

```python
class TinyJointVideoExpert(nn.Module):
    action_dim = 3
    state_dim = 4
    action_horizon = 4
    num_layers = 1

    def __init__(self):
        super().__init__()
        self.scheme_b_anchor = nn.Linear(1, 1)
        self.last_inputs = None

    def scheme_b_trainable_modules(self):
        return [self.scheme_b_anchor]

    def forward_joint(self, **kwargs):
        self.last_inputs = kwargs
        return {
            "video_prediction": torch.zeros_like(kwargs["noisy_video_latents"]),
            "action_prediction": torch.zeros_like(kwargs["noisy_action_tokens"]),
        }
```

Construct `FastWAMH3(video_expert=..., vae=..., text_conditioner=...)` without `action_expert`.

- [ ] **Step 2: Add the exact noisy-Action leakage test**

Use fixed clean Action, noise, and `base_progress`; after `training_loss`, compute the scheduler result independently:

```python
expected_t = model.train_action_scheduler.timestep_from_progress(
    torch.tensor([0.5]), dtype=torch.float32
)
expected_noisy = model.train_action_scheduler.add_noise(
    sample["action"], action_noise, expected_t
)
actual = model.video_expert.last_inputs["noisy_action_tokens"]
assert torch.equal(actual, expected_noisy)
assert not torch.equal(actual, sample["action"])
```

In the same test file, mark the last Action row invalid and assert the tensor sent
to `video_expert.forward_joint` is exactly zero at that row *before*
`action_in_proj`; valid rows must still equal the independently computed scheduler
noise result.

- [ ] **Step 3: Run training/inference tests and verify RED**

Run:

```bash
/usr/bin/python -m pytest \
  tests/models/minimax_h3/test_training_contract.py \
  tests/models/minimax_h3/test_inference_contract.py \
  tests/models/minimax_h3/test_joint_gradient_diagnostics.py -q
```

Expected: constructor and `forward_joint` calls fail because they still require `action_expert`.

- [ ] **Step 4: Remove `action_expert` from `FastWAMH3`**

Delete ActionDiT imports, constructor fields, artifact loading, `self.dit = action_expert`, Action Expert train/eval handling, and `action_expert=` forward arguments. Set `self.dit = self.video_expert` only for generic trainer compatibility, while `trainable_modules()` remains explicit in Task 6.

Validate Action/State against:

```python
self.video_expert.action_dim
self.video_expert.state_dim
self.video_expert.action_horizon
```

- [ ] **Step 5: Preserve aligned training and inference semantics**

Keep `base_progress` -> separate scheduler timesteps, posterior sampling, near-clean Keyframe, losses, padding, and Euler updates unchanged. Retain the two independent `build_inference_schedule()` calls and zip by the same step index; only remove `action_expert` and `detach_h3_for_action` arguments.

- [ ] **Step 6: Run tests and verify GREEN**

Run:

```bash
/usr/bin/python -m pytest \
  tests/models/minimax_h3/test_training_contract.py \
  tests/models/minimax_h3/test_inference_contract.py \
  tests/models/minimax_h3/test_scheduler_parity.py \
  tests/models/minimax_h3/test_joint_gradient_diagnostics.py -q
```

Expected: Action input equals scheduler noisy Action; Video remains FP32; Action remains BF16 in BF16 tests; inference schedules remain aligned.

- [ ] **Step 7: Commit**

```bash
git add src/fastwam/models/minimax_h3/fastwam.py \
  tests/models/minimax_h3/test_training_contract.py \
  tests/models/minimax_h3/test_inference_contract.py \
  tests/models/minimax_h3/test_joint_gradient_diagnostics.py
git commit -m "refactor: orchestrate Scheme B without ActionDiT"
```

---

### Task 6: Implement trainability audit and schema-4 checkpoints

**Files:**
- Modify: `src/fastwam/models/minimax_h3/fastwam.py:258-276,1040-1120`
- Replace Scheme-A assertions in: `tests/models/minimax_h3/test_checkpoint_contract.py`
- Create: `tests/models/minimax_h3/test_scheme_b_trainability.py`

**Interfaces:**
- Consumes: exact Scheme-B named parameters and named Attention LoRA branches.
- Produces: exact `trainable_modules()`, train/eval restoration, `_scheme_b_checkpoint_config()`, schema-4 save/load, and automatic frozen/trainable reports.

- [ ] **Step 1: Write failing trainability-boundary tests**

After trainer-style freezing and selective enabling, assert exact names:

```python
Wan22Trainer._apply_dit_only_train_mode(model)
trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
assert any(name.startswith("video_expert.state_encoder.") for name in trainable)
assert any(name.startswith("video_expert.action_in_proj.") for name in trainable)
assert any("action_adaln_proj" in name for name in trainable)
assert any(".lora." in name for name in trainable)
assert not any(".mlp." in name for name in trainable)
assert not any(".adaln_proj." in name and "action_adaln_proj" not in name for name in trainable)
```

Also assert `model.train()` restores Scheme-B modules and LoRA to train mode while frozen H3 remains eval.

- [ ] **Step 2: Write failing schema-4 tests**

Test round-trip and strict failures:

```python
payload = torch.load(path, map_location="cpu", weights_only=True)
assert payload["schema_version"] == 4
assert payload["backbone"] == "MiniMax-H3-FL2VA-Scheme-B-v1"
assert set(payload["scheme_b_new_modules"]) == set(
    model.video_expert.scheme_b_named_parameters()
)
```

Create mutated payloads for: schema 3, wrong backbone, `action_token_rope` mismatch, missing sidecar bias, unexpected key, wrong tensor shape, non-finite tensor, LoRA target mismatch, and base manifest fingerprint mismatch. Each must raise `ValueError` before any parameter is changed.

- [ ] **Step 3: Run tests and verify RED**

Run:

```bash
/usr/bin/python -m pytest \
  tests/models/minimax_h3/test_checkpoint_contract.py \
  tests/models/minimax_h3/test_scheme_b_trainability.py -q
```

Expected: old schema-3 Action Expert payload and old trainable-module selection fail.

- [ ] **Step 4: Implement exact trainable modules and mode restoration**

Return:

```python
modules = list(self.video_expert.scheme_b_trainable_modules())
modules.extend(self._h3_lora_branches())
return modules
```

In `train(mode)`, keep `video_expert.eval()`, then explicitly call `train(mode)` on each Scheme-B module and LoRA branch.

- [ ] **Step 5: Implement canonical schema-4 config and payload**

Canonical config includes exact hidden/time/layer/state/action/horizon/RoPE/layout/scheduler/AdaLN values from the live model and schedulers. Save all and only:

```python
scheme_b_state = {
    name: parameter.detach().cpu()
    for name, parameter in self.video_expert.scheme_b_named_parameters().items()
}
payload = {
    "schema_version": 4,
    "backbone": "MiniMax-H3-FL2VA-Scheme-B-v1",
    "scheme_b_config": self._scheme_b_checkpoint_config(),
    "scheme_b_new_modules": scheme_b_state,
    "h3_lora_config": self._h3_lora_checkpoint_config(),
    "h3_lora": {
        name: branch.state_dict() for name, branch in branches.items()
    },
    "base_h3_fingerprint": self.base_h3_fingerprint,
    "step": step,
}
```

Load validates the complete payload and every tensor key/shape/finite value into temporary dictionaries before copying any value into live parameters. Reject every non-schema-4 family; do not migrate Scheme A.

- [ ] **Step 6: Run tests and verify GREEN**

Run:

```bash
/usr/bin/python -m pytest \
  tests/models/minimax_h3/test_checkpoint_contract.py \
  tests/models/minimax_h3/test_scheme_b_trainability.py \
  tests/models/minimax_h3/test_runtime_config.py -q
```

Expected: all schema-4 and trainability tests pass.

- [ ] **Step 7: Commit**

```bash
git add src/fastwam/models/minimax_h3/fastwam.py \
  tests/models/minimax_h3/test_checkpoint_contract.py \
  tests/models/minimax_h3/test_scheme_b_trainability.py
git commit -m "feat: add strict Scheme B checkpoints"
```

---

### Task 7: Verify zero-gate cold start and gate-open gradients

**Files:**
- Replace Scheme-A assumptions in: `tests/models/minimax_h3/test_joint_gradient_diagnostics.py`
- Create: `tests/models/minimax_h3/test_scheme_b_gradients.py`
- Create: `scripts/audit_h3_scheme_b.py`

**Interfaces:**
- Consumes: tiny real Scheme-B backbone, `FastWAMH3.training_loss(..., return_diagnostics=True)`, named Scheme-B/LoRA/frozen parameters.
- Produces: two-phase Action-loss-only gradient contract, gate statistics, and reusable parameter/gradient audit JSON.

- [ ] **Step 1: Write the Phase-1 failing test**

Use a tiny real backbone with one block and Attention LoRA. Define exact helpers that treat `None` gradients as zero:

```python
def parameter_grad_norm(module):
    total = torch.zeros((), dtype=torch.float32)
    for parameter in module.parameters():
        if parameter.grad is not None:
            total = total + parameter.grad.detach().float().square().sum().cpu()
    return total.sqrt().item()


def modules_grad_norm(modules):
    total = torch.zeros((), dtype=torch.float32)
    for module in modules:
        for parameter in module.parameters():
            if parameter.grad is not None:
                total = total + parameter.grad.detach().float().square().sum().cpu()
    return total.sqrt().item()
```

Run fresh Action-loss-only backward, reshape sidecar output rows as `[6,H,Td]`, and assert:

```python
_, _, diagnostics = model.training_loss(
    sample,
    base_progress=torch.tensor([0.5], device=device),
    video_noise=video_noise,
    action_noise=action_noise,
    keyframe_noise=keyframe_noise,
    return_diagnostics=True,
)
diagnostics["loss_action"].backward()
sidecar_grad = model.video_expert.blocks[0].action_adaln_proj.linear.weight.grad
branches = sidecar_grad.view(6, model.video_expert.hidden_size, -1)
assert branches[[2, 5]].abs().sum() > 0
assert branches[[0, 1, 3, 4]].abs().max() == 0
assert parameter_grad_norm(model.video_expert.state_encoder) == 0
assert modules_grad_norm(model._h3_lora_branches()) == 0
assert diagnostics["action_gate_abs_mean"] == 0
assert diagnostics["action_gate_abs_max"] == 0
```

Assert Action input/output modules have non-zero gradients and frozen base/MLP have `grad is None`.

- [ ] **Step 2: Write the Phase-2 and total-loss failing tests**

After Phase-1 `optimizer.step()`, clear gradients and run a new Action-loss-only forward/backward. Assert gate mean/max, State encoder gradient, Attention LoRA gradient, and Action shift/scale gradients are all positive. In a third clean pass, backward total loss and assert LoRA receives Video-loss-compatible gradients while frozen H3 remains grad-free.

- [ ] **Step 3: Run CPU tests and verify RED**

Run:

```bash
/usr/bin/python -m pytest tests/models/minimax_h3/test_scheme_b_gradients.py -q
```

Expected: diagnostics and exact two-phase behavior are not yet fully exposed.

- [ ] **Step 4: Add gate/gradient diagnostics without changing forward semantics**

Return differentiable `loss_video`/`loss_action` as currently done, plus detached gate mean/max from `forward_joint`. Add audit helpers that classify exact parameter families and report `requires_grad`, `grad_is_none`, and FP32 gradient norm without registering hooks or changing losses.

- [ ] **Step 5: Implement `scripts/audit_h3_scheme_b.py`**

The script accepts `--mode tiny-gradient|full-load`, `--model-path`, `--vae-cache-dir`, `--condition-cache-dir`, `--output-json`, and `--device`. Tiny-gradient mode runs both phases and writes parameter/gate/gradient fields. Full-load mode instantiates the production config, reports counts/dtypes/meta/trainability, and optionally attempts no-grad forward.

- [ ] **Step 6: Run CPU and CUDA tests and verify GREEN**

Run CPU:

```bash
/usr/bin/python -m pytest \
  tests/models/minimax_h3/test_scheme_b_gradients.py \
  tests/models/minimax_h3/test_joint_gradient_diagnostics.py -q
```

Run on CUDA H100:

```bash
CUDA_VISIBLE_DEVICES=0 /usr/bin/python scripts/audit_h3_scheme_b.py \
  --mode tiny-gradient \
  --device cuda \
  --output-json /tmp/fastwam-h3-scheme-b-tiny-gradient.json
```

Expected: BF16/checkpointed tiny smoke satisfies both gradient phases and records gate statistics.

- [ ] **Step 7: Commit**

```bash
git add tests/models/minimax_h3/test_scheme_b_gradients.py \
  tests/models/minimax_h3/test_joint_gradient_diagnostics.py \
  scripts/audit_h3_scheme_b.py
git commit -m "test: audit Scheme B gate opening gradients"
```

---

### Task 8: Run cache regressions, full suite, and full-size server audit

**Files:**
- Test only: `tests/models/minimax_h3/test_vae_cache.py`
- Test only: `tests/models/minimax_h3/test_condition_cache.py`
- Create: `docs/audits/2026-08-30-fastwam-h3-scheme-b.md`
- Create: `docs/audits/2026-08-30-fastwam-h3-scheme-b.json`

**Interfaces:**
- Consumes: completed Scheme-B branch, existing `5a56aac` caches, official H3 FL2VA model, audit script.
- Produces: complete regression evidence, full-size parameter/load/forward result or exact OOM record, and unresolved-issue list.

- [ ] **Step 1: Run the complete local-code test suite on the server**

Run:

```bash
/usr/bin/python -m pytest tests/models/minimax_h3 tests/test_precompute_h3_vae_cache.py \
  tests/test_robot_video_sampling.py -q
```

Expected: every selected Scheme-B and unchanged cache/data test passes; no failure is exempted merely because it covers the now-unused standalone ActionDiT.

- [ ] **Step 2: Prove cache and processor compatibility**

Run the existing strict cache tests and inspect repository diff:

```bash
/usr/bin/python -m pytest \
  tests/models/minimax_h3/test_vae_cache.py \
  tests/models/minimax_h3/test_condition_cache.py \
  tests/models/minimax_h3/test_dataset_contract.py \
  tests/models/minimax_h3/test_dataset_padding.py -q
git diff 5a56aac -- src/fastwam/datasets configs/data
```

Expected: tests pass; dataset source and data config diff is empty. Record an actual existing VAE cache and condition cache sample path and strict-load result in the audit.

- [ ] **Step 3: Run the production full-load audit**

Run remotely:

```bash
CUDA_VISIBLE_DEVICES=0 /usr/bin/python scripts/audit_h3_scheme_b.py \
  --mode full-load \
  --model-path /HOME/sysu_xdliang/sysu_xdliang_3/HDD_POOL/wuqingman/models/MiniMax-H3/FL2VA \
  --vae-cache-dir data/h3_vae_cache/libero_2cam224_f22 \
  --condition-cache-dir data/h3_condition_cache/libero_2cam224 \
  --device cuda \
  --output-json docs/audits/2026-08-30-fastwam-h3-scheme-b.json
```

Expected count for `action_adaln_proj`: exactly `4,336,819,200`. Report total/frozen H3/LoRA/State encoder/Action input/output counts, dtypes, and zero meta tensors.

- [ ] **Step 4: Attempt full-size no-grad forward without changing architecture**

Use the production 22-frame, 32-Action, BF16 configuration and one existing cached sample. If it succeeds, record shapes and CUDA allocated/reserved peaks. If it OOMs, catch only for reporting and record GPU, exception site, allocated/reserved memory, sequence geometry, and dtype; do not lower width/layers/AdaLN size.

- [ ] **Step 5: Write the human-readable audit**

Summarize commits, changed files, source locations for D07/D08/D11/D16/D17, parameter/dtype/meta/trainability tables, unit/CUDA results, gate phases, visibility probes, cache compatibility, full-load/forward evidence, and every unresolved issue. Do not claim full-size success when only tiny tests ran.

- [ ] **Step 6: Run final verification before the audit commit**

Run:

```bash
git diff --check
git status --short
/usr/bin/python -m pytest tests/models/minimax_h3 -q
```

Expected: clean diff checks and the recorded final pass count match the audit.

- [ ] **Step 7: Commit audit artifacts**

```bash
git add docs/audits/2026-08-30-fastwam-h3-scheme-b.md \
  docs/audits/2026-08-30-fastwam-h3-scheme-b.json
git commit -m "docs: record Scheme B implementation audit"
```

---

## Final review checkpoint

Before production training, compare every requirement in the approved spec to Tasks 1-8, inspect `git diff 5a56aac`, and report:

```text
branch and commits
modified files
source mapping for every frozen decision
parameter counts
dtype and meta lifecycle
trainable/frozen boundary
unit and CUDA test results
two-phase gradients and gate values
visibility and target-leakage probes
cache regression
full-size load/forward or OOM evidence
unresolved issues
```

Stop after delivering this audit. Do not launch a large training job.
