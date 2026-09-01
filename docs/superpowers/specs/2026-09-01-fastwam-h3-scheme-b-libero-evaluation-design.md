# FastWAM-H3 Scheme B LIBERO Closed-Loop Evaluation Design

**Date:** 2026-09-01

**Status:** Proposed for implementation

**Target branch:** `codex/fastwam-h3-scheme-b-2026-08-30`

**Baseline commit:** `f34b06f306eb2a195b3713f836cdb913e1ab8534`

**North-star relevance:** This evaluator measures B1 multi-view conditioning,
B2 long closed-loop interaction, and B3 action following under self-generated
history. Its formal LIBERO success rate also provides evidence for A2
interaction plausibility and A3 object consistency through saved rollouts.

## 1. Purpose

Build the production LIBERO closed-loop evaluator for FastWAM-H3 Scheme B.
The evaluator should inherit Scheme A's already validated simulator protocol,
observation and action processing, long-lived dual-GPU worker model, resumable
task execution, artifact verification, and fail-closed result aggregation.

The evaluator must nevertheless remain a Scheme-B-only implementation. It
must not introduce an A/B adapter, architecture switch, compatibility mode, or
second public evaluation interface. All model construction, checkpoint
validation, inference geometry, and run-contract fields must describe Scheme B.

## 2. Current State

The Scheme B branch already provides:

- `fastwam.runtime.create_fastwam_h3`, which constructs the Scheme B model;
- `FastWAMH3.load_checkpoint`, which strictly loads schema-4 checkpoints;
- `FastWAMH3.infer_action`, which exposes evaluator-compatible action output
  while internally running the joint video/state/action sampler;
- a 22-video-frame, 32-action training contract;
- the shared LIBERO single-process evaluator from before Scheme A's final
  production evaluation work.

Scheme A commit `1b706655bc54aa785c671ac72b274fc140b9c91e` contains the
validated outer evaluation machinery that Scheme B should selectively inherit:

- `experiments/libero/eval_libero_single.py` additions for long-lived runtimes
  and task-level evaluation;
- `experiments/libero/eval_runtime_utils.py`;
- `experiments/libero/h3_eval_contract.py`;
- `experiments/libero/eval_h3_libero_pair_worker.py`;
- `experiments/libero/run_h3_libero_pair_manager.py`;
- the associated tests under `tests/experiments/libero`.

No Scheme B checkpoint or matching `dataset_stats.json` exists yet. The code
must therefore be complete and testable without pretending that model-level or
closed-loop success has been measured.

## 3. Goals

1. Preserve the Scheme A outer LIBERO protocol so Scheme A and B success rates
   remain comparable.
2. Load only strict Scheme B schema-4 checkpoints and reject Scheme A or
   malformed artifacts before launching expensive workers.
3. Run Scheme B's native 22-frame joint video/action inference at every replan.
4. Keep Qwen on local `cuda:0` and H3/VAE on local `cuda:1` without moving the
   whole model after construction.
5. Support one or more disjoint dual-GPU worker pairs. The current
   `starlight-pytorch` server defaults to one pair, `[0, 1]`; additional pairs
   may be supplied later without changing the policy protocol.
6. Resume only task results produced under the exact same run contract.
7. Write a formal summary only when all 40 tasks and exactly 2,000 episodes are
   complete and valid.
8. Provide unit and environment verification that can run before a Scheme B
   checkpoint exists.

## 4. Non-Goals

- Supporting Scheme A from the new evaluator.
- Adding an A/B model adapter or runtime flag.
- Evaluating the old Scheme A schema-3/schema-5 checkpoint families.
- Reusing the Scheme A ActionDiT initializer or any Action Expert path.
- Replacing online Qwen conditioning with cached condition features.
- Using offline manifests, validation losses, or action reconstruction metrics
  as a substitute for closed-loop success.
- Running the 2,000-episode formal evaluation before a real Scheme B checkpoint
  and stats artifact are available.
- Changing training geometry, schedulers, LoRA settings, processor behavior,
  LIBERO protocol, or model architecture.

## 5. Fixed Evaluation Protocol

The policy-facing protocol is inherited from Scheme A and frozen as follows:

- suites: `libero_spatial`, `libero_object`, `libero_goal`, `libero_10`;
- 10 tasks per suite;
- 50 distinct official initial states per task;
- 2,000 total episodes;
- 30 initial no-op environment steps;
- 32 predicted actions per replan;
- execute the first 10 actions, then read a new observation and replan;
- maximum 400 task steps for spatial/object/goal and 700 for `libero_10`;
- two RGB observations: agent view and wrist view;
- center crop and resize each view to 224 x 224, then horizontally concatenate
  into a 224 x 448 model image;
- 8-dimensional state: end-effector position, quaternion converted to axis
  angle, and two gripper positions;
- `FastWAMProcessor` normalization and denormalization from the exact stats
  artifact supplied for the checkpoint;
- LIBERO gripper sign restoration and binarization enabled;
- action ensemble disabled;
- online Qwen conditioning at every replan;
- CFG-distilled single branch: text/action CFG scales equal 1 and negative
  prompt empty;
- 10 inference sigma points;
- environment `done` is the only success criterion;
- save every rollout video.

Scheme B adds these non-negotiable inference constraints:

- `data.train.num_video_frames == 22`;
- `EVALUATION.action_horizon == 32`;
- `data.train.action_video_freq_ratio` is not used to derive video frames;
- `FastWAMH3.infer_action(..., num_video_frames=22)` is called directly;
- VAE and text encoder are loaded;
- future video pixel decoding may be disabled, but joint video latent denoising
  must still run;
- checkpoint schema is exactly 4;
- checkpoint backbone is exactly `MiniMax-H3-FL2VA-Scheme-B-v1`.

## 6. Architecture

### 6.1 Configuration

Create `configs/sim_libero_h3_scheme_b_closed_loop.yaml`. It inherits the
existing LIBERO and Scheme B task configs, then freezes evaluation-specific
values.

The default worker topology is one pair:

```yaml
MULTIRUN:
  gpu_pairs:
    - [0, 1]
```

The pair count is deployment topology, not policy semantics. Formal mode may
accept any non-empty list of unique, disjoint, two-GPU pairs, while continuing
to require the same 40 tasks and 2,000 episodes.

`expected_checkpoint_sha256` and `expected_dataset_stats_sha256` default to
`null` because the artifacts do not exist yet. This is a deliberate unset
state, not a placeholder. Formal mode must reject it. A future formal command
must provide two valid 64-character digests and the manager must verify that
the files match before writing the run contract or starting workers.

### 6.2 Single-task rollout and runtime

Extend `experiments/libero/eval_libero_single.py` with the Scheme A
long-lived-runtime and task-level entry points, while preserving the current
shared LIBERO observation/action implementation.

`load_eval_runtime(cfg)` will:

1. validate checkpoint and stats paths;
2. resolve Qwen and H3 local devices;
3. instantiate Scheme B through the existing Hydra model target, which resolves
   to `create_fastwam_h3`;
4. call `model.load_checkpoint()` with no `strict=False` fallback;
5. call only `model.eval()` after construction;
6. load the stats artifact into `FastWAMProcessor`;
7. validate and store action horizon 32, video frames 22, input shape, paths,
   artifact metadata, and model-load duration.

`evaluate_libero_task(...)` will select distinct official initial states, run
one task through the existing rollout loop, write videos, build the task
protocol, attach run-contract identity and device/timing evidence, and atomically
publish the task JSON only after the full episode partition is known.

The rollout call must obtain video length from an explicit helper that prefers
and, for this Scheme-B config, requires `data.train.num_video_frames`. It must
not evaluate or cast `action_video_freq_ratio` when the explicit field exists.

### 6.3 Runtime utilities

Port `experiments/libero/eval_runtime_utils.py` and modify
`build_task_protocol` for Scheme B. Its responsibilities remain small:

- enter eval mode without changing device placement;
- atomically write JSON;
- choose distinct official initial states and fail on shortage;
- build the exact executed task protocol with 22 video frames;
- require Qwen on local `cuda:0` and H3 on local `cuda:1`.

No Scheme A geometry fallback belongs in this module.

### 6.4 Artifact and result contract

Port `experiments/libero/h3_eval_contract.py` as a Scheme-B-only contract
module. Retain canonical hashing, file hashing, artifact verification, task
partition validation, and formal aggregation.

Add lightweight Scheme B checkpoint metadata validation before workers launch.
The manager-level checkpoint contract must require:

- a mapping payload;
- `schema_version == 4`;
- `backbone == "MiniMax-H3-FL2VA-Scheme-B-v1"`;
- a non-empty `base_h3_fingerprint` string;
- a `scheme_b_config` mapping;
- an `h3_lora_config` mapping;
- a `scheme_b_new_modules` tensor mapping;
- an `h3_lora` mapping.

This preflight does not replace `FastWAMH3.load_checkpoint()`. It fails cheaply
before worker launch; the model loader remains authoritative for fingerprint,
config, tensor key, shape, dtype, and finite-value equality against the actual
model.

The run contract records:

- full code commit and clean-worktree assertion;
- checkpoint path and SHA256;
- stats path and SHA256;
- schema, backbone, base H3 fingerprint, Scheme B config, and H3 LoRA config;
- resolved fixed evaluation protocol;
- suite/task/trial counts;
- configured GPU pairs;
- model and text-encoder local devices;
- output directory;
- mode (`smoke` or `formal`).

Contract hashing is canonical. Existing task JSON is reusable only if it has
the exact same contract hash and a complete, non-overlapping partition of the
expected episode indices.

### 6.5 Long-lived pair worker

Port `experiments/libero/eval_h3_libero_pair_worker.py` with a Scheme B config
default.

Each process sees exactly its assigned physical pair through
`CUDA_VISIBLE_DEVICES`. Within the process, physical devices are remapped so
Qwen is local `cuda:0` and H3 is local `cuda:1`. The worker loads the model once,
runs all pending assigned tasks sequentially, and skips only results that pass
the full task and contract validation.

The worker must load the manager's saved resolved config. CLI overrides may set
only worker assignment identity and physical mapping; they must not silently
change inference parameters.

### 6.6 Manager

Port `experiments/libero/run_h3_libero_pair_manager.py` and make it Scheme B
specific.

The manager will:

1. resolve and validate the configuration;
2. require a clean worktree and capture the full commit;
3. verify checkpoint and stats paths and digests;
4. validate Scheme B checkpoint metadata;
5. validate the fixed Scheme B protocol;
6. create or verify the immutable run contract;
7. enumerate exactly 40 tasks;
8. validate reusable task results;
9. distribute pending tasks round-robin across configured pairs;
10. save assignments and the resolved config;
11. launch one worker per non-empty assignment;
12. collect logs and fail if any worker fails;
13. validate all task results;
14. write `summary.json` only when formal completeness is exact.

Formal validation must not hardcode four GPU pairs. It validates pair shape,
uniqueness, disjointness, and non-emptiness. On the current 2 x H100 server,
all 40 tasks run sequentially through one long-lived pair worker.

## 7. File Plan

### Create

- `configs/sim_libero_h3_scheme_b_closed_loop.yaml`: Scheme B protocol and
  deployment defaults.
- `experiments/libero/eval_runtime_utils.py`: shared runtime guards specialized
  to the Scheme B evaluation contract.
- `experiments/libero/h3_eval_contract.py`: Scheme B artifact and result
  validation.
- `experiments/libero/eval_h3_libero_pair_worker.py`: long-lived dual-GPU task
  worker.
- `experiments/libero/run_h3_libero_pair_manager.py`: preflight, launch,
  resumability, and formal aggregation.
- `tests/experiments/libero/test_h3_dual_device_eval.py`: runtime placement,
  config, 22-frame protocol, and atomic result tests.
- `tests/experiments/libero/test_h3_eval_contract.py`: artifact, schema-4,
  contract, task, and summary tests.
- `tests/experiments/libero/test_h3_pair_worker.py`: worker assignment and
  load-once/resume tests.
- `tests/experiments/libero/test_h3_pair_manager.py`: formal protocol,
  topology, task distribution, preflight, and command tests.
- `docs/FASTWAM_H3_SCHEME_B_LIBERO_CLOSED_LOOP_EVAL_2026-09-01.md`: operating
  procedure, current no-checkpoint status, smoke/formal commands, output
  interpretation, and prohibited shortcuts.

### Modify

- `experiments/libero/eval_libero_single.py`: long-lived Scheme B runtime,
  explicit 22-frame inference, task-level API, atomic formal results, and
  preservation of model device placement.

No Scheme A model or evaluator file will be added.

## 8. Error Handling and Fail-Closed Behavior

The evaluator must stop before worker launch when any of these are true:

- worktree is dirty;
- checkpoint or stats file is absent;
- formal SHA is absent, malformed, or mismatched;
- checkpoint is not Scheme B schema-4;
- checkpoint backbone is wrong;
- required checkpoint metadata is missing;
- protocol differs from 22 frames, 32 actions, 10 sigma points, CFG-free
  inference, online Qwen, or required VAE loading;
- GPU pairs are empty, malformed, duplicated, or overlapping;
- output directory is non-empty and has no matching run contract.

A task result must be rerun when malformed, incomplete, duplicated, produced by
another contract, or missing any expected episode index. A formal summary must
not be published if a task is missing or the episode count is not exactly
2,000.

## 9. Testing Strategy

All production behavior is implemented with test-first red/green cycles.

### 9.1 Unit tests without model weights

- config parses with Scheme B model fields and no Scheme A ActionDiT fields;
- task protocol reports 22 frames without reading
  `action_video_freq_ratio=null`;
- the rollout passes exactly 22 frames and 32 actions to `infer_action`;
- model preparation calls `.eval()` without calling whole-model `.to()`;
- official init states are unique and insufficient states fail;
- checkpoint preflight accepts a minimal valid schema-4 payload and rejects
  Scheme A, missing metadata, or wrong backbone;
- formal mode requires explicit valid checkpoint and stats digests;
- one or multiple disjoint GPU pairs are accepted and overlapping pairs fail;
- 40 tasks distribute evenly enough across the available pairs;
- workers load runtime once, skip only same-contract complete results, and rerun
  stale results;
- contract hashes are canonical;
- task success/failure partitions are exact;
- aggregation requires every expected task and exactly 2,000 episodes.

### 9.2 Existing Scheme B regression tests

Run the current Scheme B inference, checkpoint, runtime, conditioning, and
training-contract tests to ensure evaluation work does not change model or
training semantics. Then run the full first-party suite available in the
selected environment.

### 9.3 Remote environment smoke without checkpoint

On `starlight-pytorch`, in a clean isolated worktree:

- verify Python, PyTorch, CUDA, transformers, MuJoCo 3.3.2, and LIBERO imports;
- verify two H100 GPUs are visible;
- verify `~/.libero/config.yaml` paths exist;
- verify `libEGL_nvidia.so.0` resolves;
- create and reset one LIBERO environment under EGL;
- render both required camera observations;
- validate config composition and manager preflight failure for an absent
  checkpoint.

This evidence is reported as environment readiness only.

### 9.4 Deferred checkpoint smoke

When a Scheme B checkpoint and stats file exist:

1. freeze their SHA256 values;
2. run manager preflight and strict model load;
3. run one task with two official init states;
4. verify two videos and a complete task JSON;
5. record per-GPU peak memory and episode duration;
6. confirm two consecutive episodes do not show unbounded memory growth;
7. only then approve a new output directory for the 2,000-episode run.

## 10. Development and Remote Safety

Local implementation starts from `f34b06f` in an isolated feature worktree.
The remote directory
`/HOME/sysu_xdliang/sysu_xdliang_3/HDD_POOL/wuqingman/FastWAM-H3-scheme-b-2026-08-30`
is an old linked worktree at `234aae7` with extensive uncommitted and untracked
work. It must not be modified, cleaned, reset, or used as the evaluation
implementation checkout.

Remote verification uses a new isolated worktree derived from the reviewed
implementation commit. It may reuse read-only data and LIBERO assets through
explicit paths or symlinks, but it must not reuse the old worktree's Git state.

## 11. Completion Criteria

This implementation phase is complete only when:

1. all new evaluation unit tests have been observed failing before their
   production changes and then pass;
2. relevant existing Scheme B tests pass;
3. the full available first-party test suite passes or every unrelated baseline
   failure is explicitly documented;
4. the remote Python/LIBERO/MuJoCo/EGL reset-and-render smoke passes in an
   isolated worktree;
5. formal mode demonstrably refuses to run without checkpoint and stats SHA;
6. the operating document contains exact future smoke and formal commands;
7. no Scheme A runtime switch, ActionDiT assumption, checkpoint SHA, or 5-frame
   helper remains in the Scheme B evaluator;
8. no claim is made that Scheme B closed-loop model performance passed before a
   real checkpoint exists.
