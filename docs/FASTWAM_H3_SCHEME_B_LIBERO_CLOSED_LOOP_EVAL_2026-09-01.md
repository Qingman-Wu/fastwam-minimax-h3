# FastWAM-H3 Scheme B LIBERO closed-loop evaluation

Updated: 2026-09-02 (Asia/Shanghai)

## Status

The Scheme B closed-loop evaluator, long-lived two-GPU worker, fail-closed
manager, resume contract, and result aggregation are implemented on branch
`codex/scheme-b-eval-2026-09-01`. The first real step-5000 debug smoke passed
end to end at commit `4d8f2e91c45fc8965a730b776248344f4f3f65dc`.

Code readiness, the EGL/LIBERO environment, schema-4 checkpoint loading, and a
two-episode closed-loop rollout are verified. A formal model success rate has
not been measured. The exact `dataset_stats.json` used by the distributed
training job was not preserved with the checkpoint, so a 2,000-episode formal
run must not be started until that artifact is recovered or its identity is
proven.

The dirty training checkout below is still used by the running/retained
training experiment and must not be switched, reset, cleaned, or edited:

```text
/root/wuqingman/FastWAM-H3-scheme-b-train-96g-2026-08-30
```

Use the isolated evaluation worktree:

```text
/root/wuqingman/FastWAM-H3-scheme-b-eval-2026-09-01
```

## Fixed evaluation contract

- checkpoint schema: 4
- backbone: `MiniMax-H3-FL2VA-Scheme-B-v1`
- input geometry: 33 dataset frames, comprising 11 time points and two cameras
- H3 video input: 22 frames at `224x448`
- action chunk: exactly 32 actions, action dimension 7
- state dimension: 8
- initial wait: 30 environment steps
- replanning interval: 10 steps
- diffusion inference steps: 10
- official LIBERO initial states in their original order
- normal suites: 400 action steps; `libero_10`: 700 action steps
- formal suites: `libero_spatial`, `libero_object`, `libero_goal`, `libero_10`
- formal total: 40 tasks x 50 episodes = 2,000 episodes

Each worker receives a physical GPU pair through `CUDA_VISIBLE_DEVICES`. Inside
the worker Qwen is `cuda:0`, while H3 and the VAE are `cuda:1`. The model is
loaded once and all assigned tasks/episodes run in that same process.

## Verified machine and environment

The 2026-09-02 verification machine has eight 96-GB NVIDIA GPUs. The smoke used
physical pair `(0,1)`; the remaining cards stayed unused.

Required paths and versions:

```text
Python              /root/wuqingman/.venv-fastwam/bin/python
torch               2.7.1+cu128
transformers        4.57.6 (isolated overlay)
tokenizers          0.22.2
MuJoCo               3.3.2
robosuite           1.4.1
LIBERO source        /root/wuqingman/LIBERO-src
simulation site     /root/wuqingman/venvs/egowam-libero-mj332/lib/python3.11/site-packages
transformers overlay /root/wuqingman/.deps-transformers-4.57.6
MiniMax-H3           /root/wuqingman/models/MiniMax-H3/FL2VA
```

Set the environment in this order so the exact transformers pin overrides the
older `4.49.0` installed in the shared virtual environment:

```bash
cd /root/wuqingman/FastWAM-H3-scheme-b-eval-2026-09-01
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export MUJOCO_EGL_DEVICE_ID=0
export PYTHONPATH="$PWD:$PWD/src:/root/wuqingman/.deps-transformers-4.57.6:/root/wuqingman/venvs/egowam-libero-mj332/lib/python3.11/site-packages:/root/wuqingman/LIBERO-src${PYTHONPATH:+:$PYTHONPATH}"
```

Environment smoke:

```bash
/root/wuqingman/.venv-fastwam/bin/python - <<'PY'
import mujoco, robosuite, tokenizers, torch, transformers
from libero.libero import benchmark
print("torch", torch.__version__)
print("cuda_devices", torch.cuda.device_count())
print("transformers", transformers.__version__)
print("tokenizers", tokenizers.__version__)
print("mujoco", mujoco.__version__)
print("robosuite", robosuite.__version__)
print("suites", sorted(benchmark.get_benchmark_dict()))
assert torch.cuda.device_count() == 8
assert transformers.__version__ == "4.57.6"
assert mujoco.__version__ == "3.3.2"
assert robosuite.__version__ == "1.4.1"
PY
```

The absence of a robosuite private macro file and the warning that the LIBERO
demonstration dataset directory is absent do not block closed-loop evaluation.
Task BDDL files and official initial states are present. A real EGL environment
reset and both 256x256 RGB camera renders were verified.

## Artifacts

Exported step-5000 checkpoint:

```text
/root/wuqingman/eval_ckpts/exp1-fastwam-h3-scheme-b-4n8g/step_005000-schema4.pt
SHA256 eeed89aa41d580186c10e095f9d4faf07ad80affa613ed774a5b892ed37af88d
base fingerprint sha256:b6a8681a2e915373360b35f98b16fcd913bbd862a3bc98f675c3f0c3a015d9f6
```

The checkpoint passed strict `FastWAMH3.load_checkpoint()` and reports schema
4, the Scheme B backbone above, and training step 5000.

Debug-only candidate stats:

```text
/root/wuqingman/FastWAM-H3-scheme-b-train-96g-2026-08-30/runs/dataset_stats.json
SHA256 145bde8507d06d845d86084d5ef8cc08cad77699a59979fbdd3129107ad35a9d
```

This file is from the same Scheme B repository and data configuration, but its
byte identity with the file used by the large distributed training run is not
proven. It is allowed for debugging only. Do not cite success rates obtained
with it as formal model results.

## Two-episode debug smoke

Always choose a new output directory unless resuming an identical run contract.

```bash
export H3_CKPT=/root/wuqingman/eval_ckpts/exp1-fastwam-h3-scheme-b-4n8g/step_005000-schema4.pt
export H3_STATS=/root/wuqingman/FastWAM-H3-scheme-b-train-96g-2026-08-30/runs/dataset_stats.json
export H3_CKPT_SHA=eeed89aa41d580186c10e095f9d4faf07ad80affa613ed774a5b892ed37af88d
export H3_STATS_SHA=145bde8507d06d845d86084d5ef8cc08cad77699a59979fbdd3129107ad35a9d
export H3_SMOKE_OUTPUT=/root/wuqingman/evaluate_results/NEW_SCHEME_B_SMOKE_OUTPUT

/root/wuqingman/.venv-fastwam/bin/python \
  experiments/libero/run_h3_libero_pair_manager.py \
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

The manager's default config is already
`sim_libero_h3_scheme_b_closed_loop.yaml`; the verified invocation does not
need a Hydra `--config-name` argument.

## Formal 2,000-episode command

Replace `H3_STATS` and `H3_STATS_SHA` with the exact recovered training
artifact. Use a new empty output directory. The command deliberately supplies
all four disjoint GPU pairs.

```bash
export H3_FORMAL_OUTPUT=/root/wuqingman/evaluate_results/NEW_SCHEME_B_FORMAL_OUTPUT

/root/wuqingman/.venv-fastwam/bin/python \
  experiments/libero/run_h3_libero_pair_manager.py \
  ckpt="$H3_CKPT" \
  EVALUATION.dataset_stats_path="$H3_STATS" \
  EVALUATION.expected_checkpoint_sha256="$H3_CKPT_SHA" \
  EVALUATION.expected_dataset_stats_sha256="$H3_STATS_SHA" \
  EVALUATION.mode=formal \
  EVALUATION.num_trials=50 \
  EVALUATION.output_dir="$H3_FORMAL_OUTPUT" \
  'MULTIRUN.task_suite_names=[libero_spatial,libero_object,libero_goal,libero_10]' \
  MULTIRUN.tasks_per_suite=10 \
  'MULTIRUN.gpu_pairs=[[0,1],[2,3],[4,5],[6,7]]'
```

## Output and resume semantics

The output root contains:

```text
resolved_config.yaml
run_contract.json
assignments/pairN.json
worker_logs/pairN.log
SUITE/taskN_results.json
SUITE/videos/*.mp4
summary.json
```

Each task JSON is atomically published only after all expected episodes finish.
It contains the success/failure partition, fixed task protocol, physical pair,
artifact paths, per-episode duration and CUDA memory, and final current/peak
CUDA memory. `summary.json` is published only when every expected task and
episode validates. A valid formal result must have
`completeness.complete == true`, `tasks_completed == 40`, and
`episodes_completed == 2000`.

Rerunning the exact command against the same output directory skips complete,
contract-valid task files and schedules only pending work. Any difference in
artifacts, SHA values, code commit, dirty state, protocol, suite/task/trial
shape, GPU pairs, or resolved configuration causes a fail-closed run-contract
mismatch. Do not delete or edit contract files to force a resume; use a new
output directory for a changed run.

## 2026-09-02 verification record

Successful debug output:

```text
/root/wuqingman/evaluate_results/h3_scheme_b_step005000_smoke_debug_stats_20260902_v2
```

- checkpoint and candidate-stats SHA verification passed;
- model load took 80.52 seconds;
- `libero_spatial/task0`, two official initial states, completed atomically;
- episode 0: success, 234.15 seconds;
- episode 1: failure, 230.80 seconds;
- debug-only aggregate: 1/2; this is not a formal model metric;
- both rollout MP4 files were written;
- completeness: 1/1 tasks and 2/2 episodes, `complete: true`;
- local `cuda:0` current allocated after each episode: 51,555,676,672 bytes;
- local `cuda:0` peak allocated: 51,588,936,704 bytes;
- local `cuda:1` current allocated after each episode: 85,723,734,528 bytes;
- local `cuda:1` peak allocated: 86,037,922,816 bytes;
- identical post-episode snapshots show no sustained growth across the two
  episodes;
- both GPUs returned to 0 MiB after the worker exited.

An earlier debug directory without the transformers overlay is retained as
failure evidence. It correctly failed before rollout because the shared
environment had transformers 4.49.0 instead of the required 4.57.6. It did not
publish `summary.json`.

Verification commands and results:

```text
git diff --check                                      PASS
python -m compileall -q experiments/libero            PASS
Scheme B Hydra composition assertions                 PASS
focused evaluator/H3/trainer tests                    102 passed
pytest -q tests                                       251 passed, 3 warnings
```

Bare `pytest -q` from the repository root collects third-party RoboTwin scripts
and stops on two optional missing packages (`openai` and `sapien`). These are
outside the first-party `tests/` tree and are not dependencies of the LIBERO
evaluator. The three first-party warnings are robosuite's missing private macro
warnings described above.
