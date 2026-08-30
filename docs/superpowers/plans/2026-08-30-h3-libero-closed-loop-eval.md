# FastWAM-H3 LIBERO Closed-Loop Evaluation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run the Scheme-A H3 Action Expert as a dual-GPU online policy in official LIBERO and produce a fail-closed 2,000-episode success-rate summary.

**Architecture:** Four long-lived worker processes each expose one physical GPU pair as local `cuda:0,cuda:1`; Qwen stays on local GPU 0 and the H3 VAE/video/action stack stays on local GPU 1. Workers load the models once and evaluate round-robin task assignments sequentially, while a Python manager validates artifacts, supports task-level resume, and creates the formal aggregate.

**Tech Stack:** Python 3.11, PyTorch, Hydra/OmegaConf, LIBERO/MuJoCo 3.3.2, pytest, subprocess.

**Spec:** `docs/superpowers/specs/2026-08-30-h3-libero-closed-loop-eval.md`

## Global Constraints

- Base all runtime behavior on commit `2a2a90bcbf7b9f7c9262be9b44948618f2c68005` on `codex/fastwam-h3-scheme-a-2026-08-19`.
- Never read schema-5 or VAE training caches during closed-loop evaluation.
- Use Qwen on local `cuda:0` and H3 VAE/video/action on local `cuda:1` inside every worker.
- Keep protocol values at 4 suites × 10 tasks × 50 trials, wait 30, replan 10, max steps 400/700, and binarized gripper.
- Require checkpoint SHA256 `74e7a44d09c70837e7bbafb331640a13d5864d75b76c92cb007fe969a27f92d5`.
- Require dataset-stats SHA256 `d0f5f91129133c49e1fc3bcf3dc4edbf72e34af6704cb6cb152bc04de8362286`.
- Load Qwen and H3 once per pair worker, not once per task.
- Formal summaries fail closed unless all 40 tasks and all 2,000 episodes are present exactly once.

---

### Task 1: Artifact gates and formal result aggregation

**Files:**
- Create: `experiments/libero/h3_eval_contract.py`
- Test: `tests/experiments/libero/test_h3_eval_contract.py`

**Interfaces:**
- Produces: `sha256_file(path: Path) -> str`, `verify_artifact(path: Path, expected_sha256: str, label: str) -> str`, `validate_task_result(payload: dict, suite: str, task_id: int, expected_trials: int) -> None`, and `build_formal_summary(result_paths: Sequence[Path], contract: dict, suites: Sequence[str], tasks_per_suite: int, trials_per_task: int) -> dict`.
- The manager and worker consume these functions in Tasks 3 and 4.

- [ ] **Step 1: Write failing artifact and summary tests**

  Add literal fixtures proving: a known file digest passes; a wrong digest raises before use; a malformed/incomplete task result raises; four suites with two tasks and three trials aggregate to hand-calculated task/suite/overall rates; a duplicate or missing task fails closed.

- [ ] **Step 2: Run the tests and verify RED**

  Run: `pytest -q tests/experiments/libero/test_h3_eval_contract.py`

  Expected: collection fails because `experiments.libero.h3_eval_contract` does not exist.

- [ ] **Step 3: Implement the minimal contract module**

  Stream files into SHA256 in fixed-size chunks. Validate suite/task identity, `total_episodes`, success/failure partition, and success count. Aggregate only after proving the expected Cartesian product is present exactly once; return literal numerators, denominators, and floating rates without rounding.

- [ ] **Step 4: Run Task 1 tests and verify GREEN**

  Run: `pytest -q tests/experiments/libero/test_h3_eval_contract.py`

  Expected: all Task 1 tests pass.

- [ ] **Step 5: Commit Task 1**

  ```bash
  git add experiments/libero/h3_eval_contract.py tests/experiments/libero/test_h3_eval_contract.py
  git commit -m "test: gate H3 LIBERO formal results"
  ```

### Task 2: Preserve the H3 dual-device model placement

**Files:**
- Modify: `experiments/libero/eval_libero_single.py`
- Create: `configs/sim_libero_h3_closed_loop.yaml`
- Create: `tests/experiments/libero/test_h3_dual_device_eval.py`

**Interfaces:**
- Produces: `prepare_model_for_eval(model: torch.nn.Module) -> torch.nn.Module`, which only calls `eval()` and never applies a whole-model device transfer.
- Task 3 consumes the existing `run_single_task` plus the new safe model preparation behavior.

- [ ] **Step 1: Write the failing device-preservation test**

  Define a real `torch.nn.Module` test fixture whose `to()` raises because a whole-model transfer would collapse its intentionally split children. Assert `prepare_model_for_eval` returns the same module, sets training false, and does not raise.

- [ ] **Step 2: Run the focused test and verify RED**

  Run: `pytest -q tests/experiments/libero/test_h3_dual_device_eval.py`

  Expected: import fails because `prepare_model_for_eval` is absent.

- [ ] **Step 3: Implement safe preparation and use it**

  Add the one-purpose helper and replace `model = model.to(model_device).eval()` with `model = prepare_model_for_eval(model)`. Keep model instantiation authoritative: `device=model_device` places H3, while `model.text_encoder_device` places Qwen.

- [ ] **Step 4: Add and verify H3 config assertions**

  Extend the test to load the dedicated config and assert resolved values `model.load_text_encoder=true`, `model.load_vae=true`, `model.text_encoder_device=cuda:0`, `EVALUATION.device=cuda:1`, action horizon 32, replan 10, wait 30, and gripper binarization true.

- [ ] **Step 5: Run focused and existing evaluator tests**

  Run: `pytest -q tests/experiments/libero/test_h3_dual_device_eval.py tests/test_trainer_h3_eval.py`

  Expected: all selected tests pass.

- [ ] **Step 6: Commit Task 2**

  ```bash
  git add experiments/libero/eval_libero_single.py tests/experiments/libero/test_h3_dual_device_eval.py configs/sim_libero_h3_closed_loop.yaml
  git commit -m "feat: preserve split devices in H3 LIBERO eval"
  ```

### Task 3: Long-lived pair worker

**Files:**
- Create: `experiments/libero/eval_h3_libero_pair_worker.py`
- Modify: `experiments/libero/eval_libero_single.py`
- Test: `tests/experiments/libero/test_h3_pair_worker.py`

**Interfaces:**
- Produces: `load_eval_runtime(cfg) -> EvalRuntime`, `evaluate_libero_task(runtime: EvalRuntime, cfg: DictConfig, suite: str, task_id: int, physical_pair: tuple[int, int]) -> Path`, `load_assignment(path: Path) -> list[tuple[str, int]]`, and `run_assignment(cfg, assignment_path: Path, physical_pair: tuple[int, int]) -> list[Path]`.
- Task 4 invokes the worker CLI once per physical GPU pair.

- [ ] **Step 1: Write failing assignment and single-load tests**

  Use a literal JSON assignment with two tasks. Assert malformed task entries fail. Use a lightweight real runtime factory and task evaluator seam to prove the runtime is constructed once while both tasks execute and produce distinct stable result paths.

- [ ] **Step 2: Run the worker test and verify RED**

  Run: `pytest -q tests/experiments/libero/test_h3_pair_worker.py`

  Expected: import fails because the pair worker and reusable runtime interface do not exist.

- [ ] **Step 3: Extract reusable runtime/task evaluation**

  Move only the model/processor setup and one-task result-writing boundary from `eval_single_process` into focused functions. Preserve simulator preprocessing, action conversion, official init-state order, `done` success criterion, and video behavior byte-for-byte where possible. Write task results atomically via a temporary file followed by `Path.replace`.

- [ ] **Step 4: Implement the worker CLI**

  Require exactly two visible CUDA devices; assert local Qwen/H3 mapping is `cuda:0/cuda:1`; load the assignment; load the runtime once; validate and skip complete results; execute remaining tasks sequentially; record physical and local device identities in every result.

- [ ] **Step 5: Run worker and evaluator tests**

  Run: `pytest -q tests/experiments/libero/test_h3_pair_worker.py tests/experiments/libero/test_h3_dual_device_eval.py tests/test_trainer_h3_eval.py`

  Expected: all selected tests pass.

- [ ] **Step 6: Commit Task 3**

  ```bash
  git add experiments/libero/eval_h3_libero_pair_worker.py experiments/libero/eval_libero_single.py tests/experiments/libero/test_h3_pair_worker.py
  git commit -m "feat: add long-lived H3 LIBERO pair worker"
  ```

### Task 4: Four-pair manager, resume, and formal summary

**Files:**
- Create: `experiments/libero/run_h3_libero_pair_manager.py`
- Modify: `configs/sim_libero_h3_closed_loop.yaml`
- Test: `tests/experiments/libero/test_h3_pair_manager.py`

**Interfaces:**
- Produces: `build_task_list(suites: Sequence[str], tasks_per_suite: int) -> list[tuple[str, int]]`, `distribute_tasks(tasks: Sequence[tuple[str, int]], pair_count: int) -> list[list[tuple[str, int]]]`, `build_worker_command(...) -> tuple[list[str], dict[str, str]]`, and the Hydra manager CLI.
- Consumes Task 1 contract gates/summary and Task 3 worker CLI.

- [ ] **Step 1: Write failing scheduling and command tests**

  Assert the frozen suite order yields exactly 40 unique tasks; round-robin assignment gives 10 tasks to each pair and distributes LIBERO-10 across all pairs; pair `(2,3)` produces `CUDA_VISIBLE_DEVICES=2,3` while worker-local devices remain `cuda:0/cuda:1`; complete results are omitted from assignments.

- [ ] **Step 2: Run manager tests and verify RED**

  Run: `pytest -q tests/experiments/libero/test_h3_pair_manager.py`

  Expected: import fails because the manager does not exist.

- [ ] **Step 3: Implement configuration and preflight**

  Add the dedicated H3 closed-loop config with the frozen protocol, expected hashes, four GPU pairs, `task=libero_h3_uncond_2cam224_1e-4`, Qwen on local `cuda:0`, and H3 on local `cuda:1`. Manager preflight verifies artifacts, records resolved config/code revision/run contract, and rejects a non-empty output directory containing a mismatched contract.

- [ ] **Step 4: Implement concurrent workers and resume**

  Validate any existing task JSONs, distribute only missing tasks, write one assignment JSON per pair, and launch exactly four subprocesses concurrently. Each subprocess receives only its physical pair. Propagate non-zero worker exits and retain assignments/logs for diagnosis.

- [ ] **Step 5: Implement formal aggregation**

  After workers succeed, call `build_formal_summary`; atomically write `summary.json`; print each suite and overall numerator/denominator/rate. Refuse to write a formal summary until 40 tasks and 2,000 episodes validate.

- [ ] **Step 6: Run manager and full CPU tests**

  Run: `pytest -q tests/experiments/libero/test_h3_pair_manager.py tests/experiments/libero/test_h3_eval_contract.py tests/experiments/libero/test_h3_pair_worker.py tests/experiments/libero/test_h3_dual_device_eval.py`

  Expected: all new closed-loop tests pass.

- [ ] **Step 7: Commit Task 4**

  ```bash
  git add experiments/libero/run_h3_libero_pair_manager.py configs/sim_libero_h3_closed_loop.yaml tests/experiments/libero/test_h3_pair_manager.py
  git commit -m "feat: orchestrate four-pair H3 LIBERO eval"
  ```

### Task 5: Operator documentation and server smoke command

**Files:**
- Create: `docs/FASTWAM_H3_LIBERO_CLOSED_LOOP_EVAL_2026-08-30.md`
- Modify: `README.md`

**Interfaces:**
- Documents the manager CLI from Task 4; no new runtime interface.

- [ ] **Step 1: Write the operator runbook**

  Include exact server paths, environment activation, LIBERO/EGL preflight, checkpoint/stats digest expectations, one-pair two-trial smoke command, four-pair formal command, resume semantics, output tree, `summary.json` interpretation, logs, and explicit statement that the 400-row offline manifest/cache is not used.

- [ ] **Step 2: Add the minimal README link**

  Add one link under evaluation documentation without restructuring unrelated README content.

- [ ] **Step 3: Run static and focused verification**

  Run: `python -m compileall -q experiments/libero && pytest -q tests/experiments/libero`

  Expected: compilation succeeds and all LIBERO closed-loop tests pass.

- [ ] **Step 4: Commit Task 5**

  ```bash
  git add docs/FASTWAM_H3_LIBERO_CLOSED_LOOP_EVAL_2026-08-30.md README.md
  git commit -m "docs: add H3 LIBERO closed-loop runbook"
  ```

### Task 6: Final local verification and H20 handoff

**Files:**
- Verify only; no planned production edits.

**Interfaces:**
- Produces the exact remote smoke command and evidence bundle for server execution.

- [ ] **Step 1: Run the full relevant local suite**

  Run: `pytest -q tests/experiments/libero tests/models/minimax_h3 tests/test_trainer_h3_eval.py`

  Expected: all selected tests pass with zero failures.

- [ ] **Step 2: Inspect the diff against the training commit**

  Run: `git diff --check 2a2a90b...HEAD && git status --short && git log --oneline --decorate -8`

  Expected: no whitespace errors; only planned files changed; commits are based directly on `2a2a90b`.

- [ ] **Step 3: Run the one-pair server smoke**

  On the H20 server, use physical GPUs `0,1`, one spatial task, two trials, the exact checkpoint/stats paths, and the dedicated config. Do not launch formal evaluation until the result JSON contains two outcomes and both GPUs show the intended model placement.

- [ ] **Step 4: Record smoke evidence**

  Record command, code commit, artifact digests, resolved config, GPU memory, duration, result JSON, and video paths in the run output. If smoke fails, stop and diagnose; do not report a success rate.
