# FastWAM-H3 Scheme B 8x96GB Training Readiness Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Prove, with complete production caches and real optimizer steps, whether the frozen FastWAM-H3 Scheme-B architecture can safely begin its 100,000-step Experiment 37 run on one eight-GPU machine with at least 90 GiB usable memory per GPU.

**Architecture:** Keep the Scheme-B model and data contracts unchanged. First validate the existing DeepSpeed ZeRO-2 path on 8x96GB using increasingly realistic gates: complete cache audit, one-sample optimizer step, real-dataset optimizer steps, checkpoint/resume, and a 10-step production canary. ZeRO-3 is not introduced speculatively; if ZeRO-2 OOMs or fails the memory-margin gate, stop and return evidence for a separate ZeRO-3 loading/checkpoint compatibility plan.

**Tech Stack:** Python 3.10+, PyTorch 2.7.1+cu128, Accelerate 1.12.0, DeepSpeed 0.18.5, Hydra/OmegaConf, BF16, NCCL, eight 96GB-class NVIDIA GPUs, MiniMax-H3 FL2VA.

**Spec:** `docs/superpowers/specs/2026-08-30-fastwam-h3-scheme-b.md`

## Global Constraints

- Scheme B architecture is frozen. Do not change H3 width, 50-layer depth, full-width Action AdaLN, State/Action dimensions, attention visibility, AdaLN routing, RoPE, losses, or trainability.
- Do not modify or regenerate the architecture figure under `docs/figures/`.
- Do not modify Dataset, processor, 22-frame sampling, 32-step Action horizon, cache schemas, cache keys, processor signature, or evaluation semantics.
- The audited implementation commit `a00fb82` must be an ancestor of the execution checkout. Execute from a clean commit on `codex/fastwam-h3-scheme-b-2026-08-30` or a dedicated readiness branch created from it.
- Production geometry is `batch_size=1`, 22 RGB frames -> seven H3 latent frames, 32 Action rows, BF16, and gradient checkpointing enabled.
- Formal hardware is exactly one eight-GPU job. Every visible GPU must report at least 90 GiB through `torch.cuda.get_device_properties(...).total_memory`; do not mix 80GB and 96GB cards in one run.
- `starlight-pytorch` with `2 x H100 80GB` remains a validation host, not the production-training host.
- The existing launcher is ZeRO-2. DeepSpeed Stage 2 partitions optimizer states and reduced gradients but replicates model parameters; Stage 3 additionally partitions parameters. Do not describe Stage 2 as gradient-replicated.
- ZeRO-2 is allowed on 8x96GB only after the real memory gates below pass. A no-grad forward is not training-readiness evidence.
- Do not create a ZeRO-3 config as an ad-hoc fallback during this plan. The current custom official-weight load and schema-4 weights-only checkpoint need a reviewed ZeRO-3 compatibility design.
- Existing production caches must be mounted and audited. If they cannot be found, stop; do not start cache regeneration without separate user authorization.
- No 100,000-step run starts automatically. The final task produces a GO/NO-GO report and the exact launch command; the user must explicitly approve GO.
- Never print `SWANLAB_API_KEY` or any other secret. Only test whether the variable is non-empty.
- Never delete or overwrite an existing checkout, cache, run directory, or checkpoint. Every readiness run uses a new timestamped directory.

## Known Baseline Evidence

- Branch: `codex/fastwam-h3-scheme-b-2026-08-30`.
- Current pushed head at plan authoring: `99642624d10c13290918c94f5c062bf496f3e10f`.
- Audited production-code head: `a00fb82`.
- Tests already reported: 186/186 first-party, 172/172 selected server H3, 35/35 cache/dataset, 78/78 review-fix.
- Full model: 37,551,582,183 parameters.
- Trainable: 4,428,938,759 parameters.
- One-H100 full no-grad peak: 75,610,460,672 allocated bytes and 75,858,182,144 reserved bytes.
- Current formal launcher: `scripts/train_experiment37.sh -> scripts/train_zero2.sh -> ds_zero2_config.json`, Stage 2.
- Current production task: `batch_size=1`, `gradient_accumulation_steps=16`, `max_steps=100000`, `save_every=10000`, `max_checkpoints=2`.
- Current validation host does not contain the production cache directories; it only contains the old eight-sample/five-frame partial cache.

## Canonical Paths and Shell State

Use these exact environment variables in every shell used for the readiness run:

```bash
export FASTWAM_WORK_ROOT=/HOME/sysu_xdliang/sysu_xdliang_3/HDD_POOL/wuqingman
export FASTWAM_REPO="$FASTWAM_WORK_ROOT/FastWAM-H3-scheme-b-train-96g-2026-08-30"
export FASTWAM_VENV="$FASTWAM_WORK_ROOT/.venv-fastwam"
export VAE_CACHE_DIR="$FASTWAM_REPO/data/h3_vae_cache/libero_2cam224_f22"
export CONDITION_CACHE_DIR="$FASTWAM_REPO/data/h3_condition_cache/libero_2cam224"
export READINESS_RUN_ID="scheme_b_96gb_$(date +%Y-%m-%d_%H-%M-%S)"
export READINESS_DIR="$FASTWAM_REPO/artifacts/training_readiness_96gb/$READINESS_RUN_ID"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export TOKENIZERS_PARALLELISM=false
export NCCL_ASYNC_ERROR_HANDLING=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export PYTHONPATH="$FASTWAM_REPO/src${PYTHONPATH:+:$PYTHONPATH}"
```

Resolve the H3 model once, without guessing:

```bash
if [[ -d /root/wuqingman/models/MiniMax-H3/FL2VA ]]; then
  export H3_MODEL_PATH=/root/wuqingman/models/MiniMax-H3/FL2VA
elif [[ -d "$FASTWAM_WORK_ROOT/models/MiniMax-H3/FL2VA" ]]; then
  export H3_MODEL_PATH="$FASTWAM_WORK_ROOT/models/MiniMax-H3/FL2VA"
else
  echo "MiniMax-H3 FL2VA checkpoint is not mounted" >&2
  exit 2
fi
```

Every later command assumes:

```bash
cd "$FASTWAM_REPO"
mkdir -p "$READINESS_DIR"
```

## File Map

- Read only: `docs/superpowers/specs/2026-08-30-fastwam-h3-scheme-b.md` — frozen architecture and validation contracts.
- Read only: `docs/audits/2026-08-30-fastwam-h3-scheme-b.md` — existing implementation evidence and unresolved cache gap.
- Read only: `configs/model/fastwam_h3.yaml` — H3 geometry, LoRA, scheduler, and gradient-checkpointing configuration.
- Read only: `configs/task/libero_h3_uncond_2cam224_1e-4.yaml` — production data geometry and optimizer-step budget.
- Read only: `scripts/train_experiment37.sh` — final Experiment 37 wrapper.
- Read only: `scripts/train_zero2.sh` — current eight-process Accelerate launcher.
- Read only: `scripts/ds_configs/ds_zero2_config.json` — Stage-2 partitioning configuration.
- Read only: `scripts/audit_h3_vae_cache.py` — complete 22-frame VAE reference audit.
- Read only: `scripts/audit_h3_condition_cache.py` — complete condition-file and dataset-reference audit.
- Read only: `scripts/smoke_h3_one_sample_cache_training.py` — minimal real-cache optimizer-step smoke.
- Read only: `src/fastwam/trainer.py` — peak-memory logging, save/resume, accumulation, and optimizer-step implementation.
- Create at execution time: `artifacts/training_readiness_96gb/$READINESS_RUN_ID/` — immutable logs, JSON reports, environment snapshot, and final decision.
- Modify only if an observed bug blocks a gate: the narrow training-infrastructure file responsible for that bug plus a focused failing test. No architecture file may be changed without returning to the user.

---

### Task 0: Create a clean, reproducible 96GB execution checkout

**Files:**
- Create: `$FASTWAM_REPO` as a new Git checkout.
- Create: `$READINESS_DIR/environment.txt`.
- Read: `docs/superpowers/specs/2026-08-30-fastwam-h3-scheme-b.md`.

**Interfaces:**
- Consumes: pushed branch `origin/codex/fastwam-h3-scheme-b-2026-08-30`.
- Produces: a clean readiness branch with `a00fb82` in its history and a hardware/software inventory.

- [ ] **Step 1: Refuse to reuse an existing training checkout**

Run:

```bash
test ! -e "$FASTWAM_REPO"
git clone https://github.com/Qingman-Wu/fastwam-minimax-h3.git "$FASTWAM_REPO"
cd "$FASTWAM_REPO"
git fetch origin codex/fastwam-h3-scheme-b-2026-08-30
git switch -c codex/fastwam-h3-96gb-training-readiness-2026-08-30 \
  --track origin/codex/fastwam-h3-scheme-b-2026-08-30
```

Expected: a new checkout exists. No existing directory was removed or overwritten.

- [ ] **Step 2: Prove the checkout contains the audited implementation**

Run:

```bash
git merge-base --is-ancestor a00fb82 HEAD
git status --short
git rev-parse HEAD
git log --oneline -5
```

Expected: `merge-base` exits 0; `git status --short` is empty. Record the full HEAD in the final report.

- [ ] **Step 3: Verify the Python environment without changing dependency versions**

Run:

```bash
test -x "$FASTWAM_VENV/bin/python"
"$FASTWAM_VENV/bin/python" - <<'PY' | tee "$READINESS_DIR/python_environment.txt"
import accelerate
import deepspeed
import torch
print("python_torch", torch.__version__)
print("cuda_runtime", torch.version.cuda)
print("accelerate", accelerate.__version__)
print("deepspeed", deepspeed.__version__)
print("cuda_available", torch.cuda.is_available())
print("device_count", torch.cuda.device_count())
PY
```

Expected: PyTorch `2.7.1+cu128`, Accelerate `1.12.0`, DeepSpeed `0.18.5`, CUDA available, device count 8. Version drift is a STOP condition until its compatibility is reviewed.

- [ ] **Step 4: Record and validate all eight GPUs**

Run:

```bash
{
  hostname
  nvidia-smi --query-gpu=index,uuid,name,memory.total,driver_version --format=csv,noheader
  nvidia-smi topo -m
  df -h "$FASTWAM_WORK_ROOT"
} | tee "$READINESS_DIR/hardware.txt"

"$FASTWAM_VENV/bin/python" - <<'PY'
import torch
assert torch.cuda.device_count() == 8, torch.cuda.device_count()
totals = []
names = []
for index in range(8):
    props = torch.cuda.get_device_properties(index)
    totals.append(props.total_memory / 2**30)
    names.append(props.name)
print("gpu_names", names)
print("total_memory_gib", totals)
assert min(totals) >= 90.0, totals
assert len(set(names)) == 1, names
PY
```

Expected: exactly eight identical GPUs and every `total_memory_gib >= 90.0`.

- [ ] **Step 5: Prove there is enough checkpoint space**

Run:

```bash
"$FASTWAM_VENV/bin/python" - <<'PY'
import shutil
path = "/HOME/sysu_xdliang/sysu_xdliang_3/HDD_POOL/wuqingman"
free = shutil.disk_usage(path).free / 2**30
print("free_disk_gib", free)
assert free >= 500.0, free
PY
```

Expected: at least 500 GiB free before checkpoint/resume testing. Less space is a STOP condition, not permission to disable production checkpointing.

- [ ] **Step 6: Confirm the architecture files match the pushed branch**

Run:

```bash
git diff --exit-code origin/codex/fastwam-h3-scheme-b-2026-08-30 -- \
  src/fastwam/models/minimax_h3 \
  src/fastwam/runtime.py \
  configs/model/fastwam_h3.yaml \
  configs/data
```

Expected: exit 0 and no diff.

---

### Task 1: Mount and completely audit the production caches

**Files:**
- Read: `scripts/audit_h3_vae_cache.py`.
- Read: `scripts/audit_h3_condition_cache.py`.
- Create: `$READINESS_DIR/vae_cache_audit.json`.
- Create: `$READINESS_DIR/condition_cache_audit.json`.

**Interfaces:**
- Consumes: complete existing 22-frame VAE cache and complete post-Refiner condition cache.
- Produces: strict machine-readable proof for every dataset reference and every cache file.

- [ ] **Step 1: Search for manifests, not directory names alone**

Run:

```bash
find "$FASTWAM_WORK_ROOT" -maxdepth 8 -type f \
  -name 'h3-vae-cache-manifest.json' -print \
  | tee "$READINESS_DIR/vae_manifest_candidates.txt"
find "$FASTWAM_WORK_ROOT" -maxdepth 8 -type f \
  -name 'h3-post-refiner-cache-manifest.json' -print \
  | tee "$READINESS_DIR/condition_manifest_candidates.txt"
```

Expected: at least one candidate of each kind. Zero candidates is a hard STOP. Multiple candidates must be inspected by manifest identity; do not pick the newest directory by timestamp.

- [ ] **Step 2: Select caches only after verifying their manifests**

For every candidate, run:

```bash
"$FASTWAM_VENV/bin/python" - <<'PY'
import json
import os
from pathlib import Path
readiness_dir = Path(os.environ["READINESS_DIR"])
for listing in (
    readiness_dir / "vae_manifest_candidates.txt",
    readiness_dir / "condition_manifest_candidates.txt",
):
    for line in listing.read_text().splitlines():
        path = Path(line)
        payload = json.loads(path.read_text())
        print(path)
        print(json.dumps(payload, indent=2, sort_keys=True))
PY
```

Selection requirements:

- VAE manifest schema is the existing `h3-vae-v1` contract and processor signature matches the production dataset processor.
- VAE payloads represent 22-frame samples and seven latent frames, not the old five-frame/two-latent audit cache.
- Condition manifest is the post-Refiner schema used by the current loader and embeddings have width 5376.
- Qwen, processor, Refiner, and weight-shard fingerprints match the current official artifacts.
- The selected directories contain far more than the nine files in the old partial audit cache.

If identity cannot be proved, STOP and report the candidate manifests.

- [ ] **Step 3: Mount selected directories at the canonical config paths**

Before creating links, set the two source directories to the manifest parents selected in Step 2:

```bash
export VAE_CACHE_SOURCE="$(dirname "$(head -n 1 "$READINESS_DIR/vae_manifest_candidates.txt")")"
export CONDITION_CACHE_SOURCE="$(dirname "$(head -n 1 "$READINESS_DIR/condition_manifest_candidates.txt")")"
test -f "$VAE_CACHE_SOURCE/h3-vae-cache-manifest.json"
test -f "$CONDITION_CACHE_SOURCE/h3-post-refiner-cache-manifest.json"
test ! -e "$VAE_CACHE_DIR"
test ! -e "$CONDITION_CACHE_DIR"
mkdir -p "$(dirname "$VAE_CACHE_DIR")" "$(dirname "$CONDITION_CACHE_DIR")"
ln -s "$VAE_CACHE_SOURCE" "$VAE_CACHE_DIR"
ln -s "$CONDITION_CACHE_SOURCE" "$CONDITION_CACHE_DIR"
readlink -f "$VAE_CACHE_DIR"
readlink -f "$CONDITION_CACHE_DIR"
```

Important: using `head -n 1` is allowed only when Step 2 proved that the first candidate is the correct unique production cache. Otherwise set the source variables manually to the verified manifest parents and record them.

- [ ] **Step 4: Run the complete VAE reference audit across eight processes**

Run:

```bash
set -o pipefail
"$FASTWAM_VENV/bin/torchrun" --standalone --nproc_per_node=8 \
  scripts/audit_h3_vae_cache.py \
  task=libero_h3_uncond_2cam224_1e-4 \
  model.model_path="$H3_MODEL_PATH" \
  data.train.h3_vae_cache_dir="$VAE_CACHE_DIR" \
  +vae_cache_audit.output_path="$READINESS_DIR/vae_cache_audit.json" \
  +vae_cache_audit.expected_sample_count=277713 \
  2>&1 | tee "$READINESS_DIR/vae_cache_audit.log"
```

Expected: exit 0 and `H3_VAE_CACHE_AUDIT passed=True`.

- [ ] **Step 5: Validate the VAE JSON with hard assertions**

Run:

```bash
"$FASTWAM_VENV/bin/python" - <<'PY'
import json, os
from pathlib import Path
p = Path(os.environ["READINESS_DIR"]) / "vae_cache_audit.json"
r = json.loads(p.read_text())
assert r["passed"] is True
assert r["complete_reference_audit"] is True
assert r["dataset_length"] == 277713
assert r["audited_sample_count"] == 277713
assert r["latent_t_histogram"] == {"7": 277713}, r["latent_t_histogram"]
assert not r["errors"]
assert not r["missing_referenced_files"]
assert not r["unreferenced_cache_files"]
assert not r["foreign_files"]
print("VAE_CACHE_GATE=PASS")
PY
```

Expected: `VAE_CACHE_GATE=PASS`.

- [ ] **Step 6: Run the complete condition-file and dataset-reference audit**

Run:

```bash
set -o pipefail
"$FASTWAM_VENV/bin/torchrun" --standalone --nproc_per_node=8 \
  scripts/audit_h3_condition_cache.py \
  task=libero_h3_uncond_2cam224_1e-4 \
  model.model_path="$H3_MODEL_PATH" \
  data.train.h3_vae_cache_dir="$VAE_CACHE_DIR" \
  data.train.h3_condition_cache_dir="$CONDITION_CACHE_DIR" \
  +cache_audit.output_path="$READINESS_DIR/condition_cache_audit.json" \
  +cache_audit.expected_sample_count=277713 \
  +cache_audit.b2_verified_max_rows=140 \
  2>&1 | tee "$READINESS_DIR/condition_cache_audit.log"
```

Expected: exit 0. The legacy config key is named `b2_verified_max_rows`; for this plan it is only a maximum condition-row boundary, not an instruction to change production batch size from one to two.

- [ ] **Step 7: Validate the condition JSON with hard assertions**

Run:

```bash
"$FASTWAM_VENV/bin/python" - <<'PY'
import json, os
from pathlib import Path
p = Path(os.environ["READINESS_DIR"]) / "condition_cache_audit.json"
r = json.loads(p.read_text())
assert r["passed"] is True
assert r["cache_integrity_passed"] is True
assert r["formal_cache_gate_passed"] is True
assert r["complete_file_audit"] is True
assert r["complete_reference_audit"] is True
assert r["dataset_length"] == 277713
assert r["audited_sample_count"] == 277713
assert r["max_rows"] <= 140, r["max_rows"]
assert r["replacement_count"] == 0
assert r["strict_lower_fetch_error_count"] == 0
assert not r["file_errors"]
assert not r["reference_errors"]
assert not r["missing_referenced_files"]
assert not r["foreign_cache_files"]
print("CONDITION_CACHE_GATE=PASS", "max_rows", r["max_rows"])
PY
```

Expected: `CONDITION_CACHE_GATE=PASS`. If cache integrity passes but `max_rows > 140`, STOP and return the observed maximum; do not weaken the assertion.

---

### Task 2: Re-run the clean code and configuration baseline

**Files:**
- Test: `tests/`.
- Read: `scripts/train_experiment37.sh`.
- Read: `scripts/ds_configs/ds_zero2_config.json`.
- Create: `$READINESS_DIR/tests.log`.

**Interfaces:**
- Consumes: clean checkout and mounted caches.
- Produces: fresh proof that the code under test matches the audited Scheme-B implementation and the launcher is actually Stage 2.

- [ ] **Step 1: Run all first-party tests**

Run:

```bash
set -o pipefail
"$FASTWAM_VENV/bin/python" -m pytest tests -q \
  2>&1 | tee "$READINESS_DIR/tests.log"
```

Expected: 186 passed and zero failed. If the collected count differs because the branch contains additional tests, every collected test must pass and the difference must be listed in the final report.

- [ ] **Step 2: Validate launcher syntax and effective ZeRO stage**

Run:

```bash
bash -n scripts/train_experiment37.sh scripts/train_zero2.sh
"$FASTWAM_VENV/bin/python" -m json.tool \
  scripts/ds_configs/ds_zero2_config.json >/dev/null
"$FASTWAM_VENV/bin/python" - <<'PY'
import json
from pathlib import Path
cfg = json.loads(Path("scripts/ds_configs/ds_zero2_config.json").read_text())
assert cfg["zero_optimization"]["stage"] == 2
launcher = Path("scripts/train_experiment37.sh").read_text()
assert "scripts/train_zero2.sh 8" in launcher
print("LAUNCHER_GATE=PASS stage=2 processes=8")
PY
```

Expected: `LAUNCHER_GATE=PASS stage=2 processes=8`.

- [ ] **Step 3: Render the production Hydra configuration without constructing the model**

Run:

```bash
"$FASTWAM_VENV/bin/python" scripts/train.py --cfg job \
  task=libero_h3_uncond_2cam224_1e-4 \
  model.model_path="$H3_MODEL_PATH" \
  data.train.h3_vae_cache_dir="$VAE_CACHE_DIR" \
  data.train.h3_condition_cache_dir="$CONDITION_CACHE_DIR" \
  > "$READINESS_DIR/resolved_config.yaml"

rg -n 'batch_size: 1|num_video_frames: 22|action_horizon: 32|gradient_accumulation_steps: 16|max_steps: 100000|use_gradient_checkpointing: true' \
  "$READINESS_DIR/resolved_config.yaml"
```

Expected: all six contracts appear. Review the resolved cache and model paths before proceeding.

---

### Task 3: Run one real-cache ZeRO-2 optimizer step on 8x96GB

**Files:**
- Execute: `scripts/smoke_h3_one_sample_cache_training.py`.
- Create: `$READINESS_DIR/zero2_one_sample.log`.

**Interfaces:**
- Consumes: one strictly loaded real 22-frame cache sample and the production model.
- Produces: the first full-size `forward -> backward -> optimizer.step -> zero_grad` evidence on eight 96GB GPUs.

- [ ] **Step 1: Start from idle GPUs and record free memory**

Run:

```bash
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory,process_name \
  --format=csv,noheader | tee "$READINESS_DIR/processes_before_one_sample.txt"
nvidia-smi --query-gpu=index,memory.total,memory.used,memory.free \
  --format=csv,noheader | tee "$READINESS_DIR/memory_before_one_sample.txt"
```

Expected: no unrelated compute process occupies any of the eight selected GPUs. If the GPUs are shared, STOP.

- [ ] **Step 2: Launch the existing one-sample smoke through the real Stage-2 config**

Run:

```bash
set -o pipefail
export MASTER_PORT=29631
"$FASTWAM_VENV/bin/accelerate" launch \
  --config_file scripts/accelerate_configs/accelerate_zero2_ds.yaml \
  --num_processes 8 \
  scripts/smoke_h3_one_sample_cache_training.py \
  task=libero_h3_uncond_2cam224_1e-4 \
  model.model_path="$H3_MODEL_PATH" \
  data.train.h3_vae_cache_dir="$VAE_CACHE_DIR" \
  data.train.h3_condition_cache_dir="$CONDITION_CACHE_DIR" \
  +sample_index=0 \
  +one_sample_output_dir="$READINESS_DIR/one_sample_run" \
  2>&1 | tee "$READINESS_DIR/zero2_one_sample.log"
```

Expected: exit 0; log contains `zero_stage=2`, `step=1/1`, finite Video and Action losses, and `H3_ONE_SAMPLE_CACHE_TRAINING_SMOKE=PASS`.

- [ ] **Step 3: Enforce the first memory-margin gate**

Run:

```bash
"$FASTWAM_VENV/bin/python" - <<'PY'
import os, re, subprocess
from pathlib import Path
log = (Path(os.environ["READINESS_DIR"]) / "zero2_one_sample.log").read_text()
assert "H3_ONE_SAMPLE_CACHE_TRAINING_SMOKE=PASS" in log
assert "zero_stage=2" in log
assert not re.search(r"\b(?:nan|inf)\b", log, flags=re.IGNORECASE), "non-finite token in log"
peaks = [(float(a), float(r)) for a, r in re.findall(r"peak=([0-9.]+)/([0-9.]+) GiB", log)]
assert peaks, "trainer peak memory was not logged"
peak_reserved = max(value[1] for value in peaks)
query = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
    text=True,
)
total_gib = min(float(line.strip()) for line in query.splitlines()) / 1024
headroom = total_gib - peak_reserved
print("peak_reserved_gib", peak_reserved)
print("total_gib", total_gib)
print("headroom_gib", headroom)
assert headroom >= 4.0, headroom
PY
```

Expected: at least 4.0 GiB headroom after the optimizer step. This is a minimal canary margin, not the final production gate.

---

### Task 4: Run two real-dataset optimizer steps with production accumulation

**Files:**
- Execute: `scripts/train_zero2.sh` and `scripts/train.py`.
- Create: `$READINESS_DIR/zero2_real_acc16_two_steps.log`.

**Interfaces:**
- Consumes: complete production dataset/cache references and the exact production `gradient_accumulation_steps=16` path.
- Produces: two optimizer steps over real distributed batches, including optimizer-state materialization and steady-state memory evidence.

- [ ] **Step 1: Launch two optimizer steps with the 100k scheduler horizon intact**

Run:

```bash
set -o pipefail
export MASTER_PORT=29641
export RUN_ID="${READINESS_RUN_ID}_real_acc16_two_steps"
bash scripts/train_zero2.sh 8 \
  task=libero_h3_uncond_2cam224_1e-4 \
  model.model_path="$H3_MODEL_PATH" \
  data.train.h3_vae_cache_dir="$VAE_CACHE_DIR" \
  data.train.h3_condition_cache_dir="$CONDITION_CACHE_DIR" \
  output_dir="$READINESS_DIR/real_acc16_two_steps" \
  batch_size=1 \
  gradient_accumulation_steps=16 \
  max_steps=100000 \
  stop_after_step=2 \
  num_workers=4 \
  log_every=1 \
  save_every=0 \
  save_final_checkpoint=false \
  eval_every=0 \
  wandb.enabled=false \
  swanlab.enabled=false \
  2>&1 | tee "$READINESS_DIR/zero2_real_acc16_two_steps.log"
```

Expected: exit 0, exactly two optimizer-step log lines, no skipped/OOM/NCCL failure, finite total/Video/Action losses, and finite learning rate.

- [ ] **Step 2: Validate the two-step log and steady memory**

Run:

```bash
"$FASTWAM_VENV/bin/python" - <<'PY'
import os, re, subprocess
from pathlib import Path
log = (Path(os.environ["READINESS_DIR"]) / "zero2_real_acc16_two_steps.log").read_text()
assert "zero_stage=2" in log
assert "step=1/100000" in log
assert "step=2/100000" in log
for forbidden in ("OutOfMemoryError", "CUDA out of memory", "NCCL error", "Traceback"):
    assert forbidden not in log, forbidden
train_lines = [line for line in log.splitlines() if "[train]" in line]
assert len(train_lines) == 2, len(train_lines)
assert not any(re.search(r"\b(?:nan|inf)\b", line, re.I) for line in train_lines)
peaks = [(float(a), float(r)) for a, r in re.findall(r"peak=([0-9.]+)/([0-9.]+) GiB", log)]
assert len(peaks) >= 2, peaks
peak_reserved = max(value[1] for value in peaks)
query = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
    text=True,
)
total_gib = min(float(line.strip()) for line in query.splitlines()) / 1024
headroom = total_gib - peak_reserved
print("step_peaks_gib", peaks)
print("headroom_gib", headroom)
assert headroom >= 4.0, headroom
PY
```

Expected: both steps pass and maximum reserved-memory headroom remains at least 4 GiB.

- [ ] **Step 3: Apply the ZeRO-2 decision rule**

Decision:

- `headroom >= 8 GiB`: strong ZeRO-2 memory pass; continue.
- `4 GiB <= headroom < 8 GiB`: conditional pass; continue only to the 10-step canary and require stable memory with no growth.
- `headroom < 4 GiB`, OOM, NCCL failure, or non-finite loss: immediate NO-GO. Do not lower architecture size, Action AdaLN, horizon, frame count, or precision. Stop and request a separate ZeRO-3 compatibility plan.

Record the decision and exact peak values in `$READINESS_DIR/decision.md`.

---

### Task 5: Prove full ZeRO-2 checkpoint save and resume

**Files:**
- Execute: `src/fastwam/trainer.py` checkpoint path through `scripts/train_zero2.sh`.
- Create: `$READINESS_DIR/checkpoint_source.log`.
- Create: `$READINESS_DIR/checkpoint_resume.log`.

**Interfaces:**
- Consumes: passing Task-4 model/data/memory path.
- Produces: one full DeepSpeed state plus schema-4 weights checkpoint and proof that a new eight-process job resumes from it.

- [ ] **Step 1: Save at optimizer step one**

Run:

```bash
set -o pipefail
export MASTER_PORT=29651
export RUN_ID="${READINESS_RUN_ID}_checkpoint_source"
bash scripts/train_zero2.sh 8 \
  task=libero_h3_uncond_2cam224_1e-4 \
  model.model_path="$H3_MODEL_PATH" \
  data.train.h3_vae_cache_dir="$VAE_CACHE_DIR" \
  data.train.h3_condition_cache_dir="$CONDITION_CACHE_DIR" \
  output_dir="$READINESS_DIR/checkpoint_source" \
  batch_size=1 \
  gradient_accumulation_steps=1 \
  max_steps=100000 \
  stop_after_step=1 \
  num_workers=0 \
  log_every=1 \
  save_every=1 \
  save_final_checkpoint=false \
  max_checkpoints=1 \
  eval_every=0 \
  wandb.enabled=false \
  swanlab.enabled=false \
  2>&1 | tee "$READINESS_DIR/checkpoint_source.log"
```

Expected files:

```text
$READINESS_DIR/checkpoint_source/checkpoints/weights/step_000001.pt
$READINESS_DIR/checkpoint_source/checkpoints/state/step_000001/trainer_state.json
```

- [ ] **Step 2: Validate checkpoint identity and trainer state**

Run:

```bash
test -s "$READINESS_DIR/checkpoint_source/checkpoints/weights/step_000001.pt"
test -s "$READINESS_DIR/checkpoint_source/checkpoints/state/step_000001/trainer_state.json"
"$FASTWAM_VENV/bin/python" - <<'PY'
import json, os, torch
from pathlib import Path
root = Path(os.environ["READINESS_DIR"]) / "checkpoint_source/checkpoints"
state = json.loads((root / "state/step_000001/trainer_state.json").read_text())
assert state["global_step"] == 1, state
payload = torch.load(root / "weights/step_000001.pt", map_location="cpu", weights_only=True)
assert payload["schema_version"] == 4
assert payload["backbone"] == "MiniMax-H3-FL2VA-Scheme-B-v1"
assert payload["step"] == 1
assert set(payload) >= {
    "scheme_b_config", "scheme_b_new_modules", "h3_lora_config",
    "h3_lora", "base_h3_fingerprint",
}
print("CHECKPOINT_CONTENT_GATE=PASS")
PY
```

Expected: `CHECKPOINT_CONTENT_GATE=PASS`.

- [ ] **Step 3: Start a new eight-process job and resume to step two**

Run:

```bash
set -o pipefail
export MASTER_PORT=29652
export RUN_ID="${READINESS_RUN_ID}_checkpoint_resume"
bash scripts/train_zero2.sh 8 \
  task=libero_h3_uncond_2cam224_1e-4 \
  model.model_path="$H3_MODEL_PATH" \
  data.train.h3_vae_cache_dir="$VAE_CACHE_DIR" \
  data.train.h3_condition_cache_dir="$CONDITION_CACHE_DIR" \
  output_dir="$READINESS_DIR/checkpoint_resume" \
  batch_size=1 \
  gradient_accumulation_steps=1 \
  max_steps=100000 \
  stop_after_step=2 \
  num_workers=0 \
  log_every=1 \
  save_every=0 \
  save_final_checkpoint=false \
  eval_every=0 \
  resume="$READINESS_DIR/checkpoint_source/checkpoints/state/step_000001" \
  wandb.enabled=false \
  swanlab.enabled=false \
  2>&1 | tee "$READINESS_DIR/checkpoint_resume.log"
```

Expected: log reports restored global step 1, restored optimizer/scheduler state and dataloader progress, then completes `step=2/100000` without restarting the schedule.

- [ ] **Step 4: Hard-check resume evidence**

Run:

```bash
rg -n 'Loaded accelerate training state|Restored dataloader progress|step=2/100000' \
  "$READINESS_DIR/checkpoint_resume.log"
```

Expected: all three patterns appear. Missing dataloader progress restoration is a NO-GO for long-run restart safety.

---

### Task 6: Run a 10-step production canary on 8x96GB

**Files:**
- Execute: `scripts/train_experiment37.sh`.
- Create: `$READINESS_DIR/production_canary_10_steps.log`.

**Interfaces:**
- Consumes: passing cache, two-step, and checkpoint/resume gates.
- Produces: short-horizon stability, throughput, tracker, and memory evidence through the exact formal launcher.

- [ ] **Step 1: Verify tracking authorization without printing the secret**

Run:

```bash
test -n "${SWANLAB_API_KEY:-}"
echo "SWANLAB_API_KEY_PRESENT=yes" | tee "$READINESS_DIR/tracker_preflight.txt"
```

Expected: exit 0. If the key is absent, the canary may run with `swanlab.enabled=false`, but production launch remains NO-GO until tracker initialization is tested.

- [ ] **Step 2: Run the exact production wrapper for ten optimizer steps**

Run:

```bash
set -o pipefail
export MASTER_PORT=29661
export RUN_ID="${READINESS_RUN_ID}_production_canary_10"
bash scripts/train_experiment37.sh \
  model.model_path="$H3_MODEL_PATH" \
  data.train.h3_vae_cache_dir="$VAE_CACHE_DIR" \
  data.train.h3_condition_cache_dir="$CONDITION_CACHE_DIR" \
  output_dir="$READINESS_DIR/production_canary_10_steps" \
  stop_after_step=10 \
  log_every=1 \
  save_every=0 \
  save_final_checkpoint=false \
  eval_every=0 \
  2>&1 | tee "$READINESS_DIR/production_canary_10_steps.log"
```

Expected: ten optimizer steps at `batch_size=1`, accumulation 16, BF16, GC enabled, Stage 2, with SwanLab initialized.

- [ ] **Step 3: Validate ten-step numerical and memory stability**

Run:

```bash
"$FASTWAM_VENV/bin/python" - <<'PY'
import os, re, subprocess
from pathlib import Path
log = (Path(os.environ["READINESS_DIR"]) / "production_canary_10_steps.log").read_text()
for forbidden in ("OutOfMemoryError", "CUDA out of memory", "NCCL error", "Traceback"):
    assert forbidden not in log, forbidden
train_lines = [line for line in log.splitlines() if "[train]" in line]
assert len(train_lines) == 10, len(train_lines)
assert "step=10/100000" in train_lines[-1]
assert not any(re.search(r"\b(?:nan|inf)\b", line, re.I) for line in train_lines)
losses = [float(x) for x in re.findall(r"\bloss=([0-9.eE+-]+)", "\n".join(train_lines))]
assert len(losses) == 10 and all(value >= 0 for value in losses), losses
peaks = [(float(a), float(r)) for a, r in re.findall(r"peak=([0-9.]+)/([0-9.]+) GiB", log)]
assert len(peaks) >= 10, peaks
query = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
    text=True,
)
total_gib = min(float(line.strip()) for line in query.splitlines()) / 1024
peak_reserved = max(value[1] for value in peaks)
headroom = total_gib - peak_reserved
late_reserved = [value[1] for value in peaks[-5:]]
late_growth = max(late_reserved) - min(late_reserved)
print("losses", losses)
print("peak_reserved_gib", peak_reserved)
print("headroom_gib", headroom)
print("last_five_reserved_growth_gib", late_growth)
assert headroom >= 4.0, headroom
assert late_growth <= 1.0, late_growth
PY
```

Expected: all ten losses finite, at least 4 GiB memory headroom, and no more than 1 GiB reserved-memory growth across the final five logged steps.

- [ ] **Step 4: Record post-canary GPU and process state**

Run:

```bash
nvidia-smi --query-gpu=index,temperature.gpu,power.draw,memory.used,ecc.errors.uncorrected.aggregate \
  --format=csv,noheader | tee "$READINESS_DIR/hardware_after_canary.txt"
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory,process_name \
  --format=csv,noheader | tee "$READINESS_DIR/processes_after_canary.txt"
```

Expected: no uncorrected ECC error and no orphaned training process after the canary exits.

---

### Task 7: Produce the GO/NO-GO handoff and stop for approval

**Files:**
- Create: `$READINESS_DIR/FINAL_READINESS_REPORT.md`.
- Create: `$READINESS_DIR/FINAL_READINESS_REPORT.json`.
- Do not modify: production model or architecture files.

**Interfaces:**
- Consumes: all artifacts from Tasks 0-6.
- Produces: one evidence-backed production decision and, only for GO, an exact 100k launch command.

- [ ] **Step 1: Apply the mandatory GO conditions**

Every item must be true:

```text
[ ] Clean commit with a00fb82 as ancestor
[ ] Exactly 8 identical GPUs, each >= 90 GiB
[ ] >= 500 GiB free disk before checkpoint gate
[ ] First-party tests all pass
[ ] VAE complete-reference audit passes 277713/277713
[ ] VAE latent_t histogram is exactly seven for every sample
[ ] Condition complete-file and complete-reference audits pass
[ ] Condition max rows <= 140
[ ] replacement_count = 0
[ ] strict_lower_fetch_error_count = 0
[ ] One-sample eight-GPU optimizer step passes
[ ] Two real production-accumulation optimizer steps pass
[ ] Peak reserved headroom >= 4 GiB
[ ] Checkpoint schema 4 content passes
[ ] Full DeepSpeed state resumes from step 1 to step 2
[ ] 10-step exact-launcher canary passes
[ ] Final-five-step reserved-memory growth <= 1 GiB
[ ] Losses remain finite
[ ] SwanLab initialization passes
[ ] No OOM, NCCL error, uncorrected ECC error, or orphan process
```

One false or unknown item means `NO-GO`.

- [ ] **Step 2: Write the report with exact evidence**

`FINAL_READINESS_REPORT.md` must contain:

```text
Decision: GO or NO-GO
Git branch and full commit
GPU model, count, total memory, topology, driver
PyTorch/CUDA/Accelerate/DeepSpeed versions
Absolute H3 model path
Absolute VAE and condition cache paths
Manifest identities/fingerprints
Full cache audit counts and failures
Test counts
ZeRO stage
Batch size / accumulation / global batch
One-step and two-step losses
Per-step ten-canary losses
Peak allocated/reserved GiB and minimum headroom
Checkpoint sizes and paths
Resume evidence
Tracker evidence
Every warning or unresolved issue
```

`FINAL_READINESS_REPORT.json` must contain the same decision fields in machine-readable form and direct paths to every source log/JSON artifact.

- [ ] **Step 3: If NO-GO, stop without changing architecture**

Classify the failure:

- `cache_missing_or_invalid`
- `environment_version_drift`
- `zero2_oom`
- `zero2_insufficient_headroom`
- `numerical_nonfinite`
- `checkpoint_save_failure`
- `checkpoint_resume_failure`
- `nccl_or_hardware_failure`
- `tracker_failure`

For `zero2_oom` or `zero2_insufficient_headroom`, recommend a separate ZeRO-3 compatibility task covering early Accelerator/DeepSpeed initialization, official assign-load behavior, trainable-parameter gathering, schema-4 weights-only checkpoint saving, and sharded-state resume. Do not implement that work inside this runbook.

- [ ] **Step 4: If GO, include but do not execute the final launch command**

The report may include this command only when every gate passes:

```bash
cd "$FASTWAM_REPO"
test -n "${SWANLAB_API_KEY:-}"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export MASTER_PORT=29671
export RUN_ID="experiment37_scheme_b_96gb_$(date +%Y-%m-%d_%H-%M-%S)"
nohup bash scripts/train_experiment37.sh \
  model.model_path="$H3_MODEL_PATH" \
  data.train.h3_vae_cache_dir="$VAE_CACHE_DIR" \
  data.train.h3_condition_cache_dir="$CONDITION_CACHE_DIR" \
  stop_after_step=null \
  max_steps=100000 \
  batch_size=1 \
  gradient_accumulation_steps=16 \
  save_every=10000 \
  max_checkpoints=2 \
  save_final_checkpoint=true \
  eval_every=0 \
  > "$FASTWAM_REPO/experiment37_scheme_b_96gb.log" 2>&1 &
echo $! > "$FASTWAM_REPO/experiment37_scheme_b_96gb.pid"
```

The agent must stop after writing the report and ask the user for explicit production-launch approval. It must not run the `nohup` command on its own.

## Production Monitoring After User Approval

The first 100 optimizer steps are a live operational gate even after GO:

- Check the process and all eight GPUs every 10 optimizer steps.
- Confirm SwanLab receives total, Video, and Action losses, learning rate, throughput, and peak memory.
- Confirm step numbering advances by optimizer step, not microstep.
- Abort on any non-finite loss, OOM, NCCL failure, uncorrected ECC error, repeated skipped optimizer step, cache exception, or disappearance of a rank.
- At step 100, record peak memory, mean throughput over steps 51-100, loss ranges, and remaining disk.
- Do not alter learning rate, loss weights, accumulation, model dimensions, or cache behavior during the run without a reviewed experiment change.

## References

- Scheme-B specification: `docs/superpowers/specs/2026-08-30-fastwam-h3-scheme-b.md`
- Scheme-B implementation audit: `docs/audits/2026-08-30-fastwam-h3-scheme-b.md`
- DeepSpeed ZeRO stages: <https://deepspeed.readthedocs.io/en/stable/zero3.html>
- Accelerate DeepSpeed integration: <https://huggingface.co/docs/accelerate/usage_guides/deepspeed>
