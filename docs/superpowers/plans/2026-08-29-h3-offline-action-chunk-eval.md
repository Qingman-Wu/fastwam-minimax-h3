# FastWAM-H3 Offline Action Chunk Evaluation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a reproducible cache-backed evaluator that predicts one 32-step LIBERO action chunk from each fixed H3 observation and reports normalized/raw action metrics without claiming simulator success.

**Architecture:** Put metric, manifest, gate, provenance, and merge logic in a CPU-testable `fastwam.evaluation` module. Keep the Hydra/torchrun evaluator and manifest builder as thin orchestration scripts, with a shell launcher that writes the immutable contract before invoking torchrun. One model process owns one GPU; rank 0 merges worker shards by manifest order using sufficient statistics.

**Tech Stack:** Python 3.11, PyTorch, torch.distributed, Hydra/OmegaConf, pytest, existing FastWAM H3 model/dataset/cache utilities, Bash.

**Spec:** `docs/superpowers/specs/2026-08-28-h3-offline-action-chunk-eval-design.md`

**Progress (2026-08-29):** Tasks 1-4 are implemented. Task 5 CPU regression (`231 passed`) and repeat single-A800 initialization smoke are verified with exact cross-run prediction equality. Two-GPU parity remains blocked because the current Pod exposes one GPU. Formal evaluation remains blocked on a trained Scheme-A checkpoint, full schema-5 audit, and the committed 400-sample manifest.

## Global Constraints

- Runtime behavior is interpreted from training source commit `2a2a90bcbf7b9f7c9262be9b44948618f2c68005`.
- Do not modify H3 training loss, `FastWAMH3.infer()`, schedulers, Action RoPE, cache schemas, or Ego-WAM files.
- Action inference uses schema-5 post-Refiner condition cache, `load_text_encoder=false`, `load_vae=true`, `decode_video=false`, five video frames, 32 actions, ten sigma points, BF16, and CPU-created noise.
- Do not pass ground-truth action to the model.
- Do not use the H3 VAE cache in this evaluator; the current inference API encodes the keyframe online.
- Dataset stats must be supplied by file and fingerprinted; runtime stats recomputation is forbidden.
- Smoke uses eight selected references. Formal uses the fixed 400-reference manifest and a fully audited schema-5 cache.
- A formal report requires a trained Scheme-A schema-3 checkpoint, clean Git state, training stats identity, 400 samples, and a passing full condition-cache integrity audit.
- Invalid cache payloads, sample substitution, non-finite tensors, shape mismatches, missing rank shards, and duplicate indices are fatal.
- Existing C0 counterfactual metrics remain separate; this evaluator never reports LIBERO simulator success.
- Every production behavior is introduced by a failing test first.

---

### Task 1: CPU-Testable Action Metrics and Denormalization

**Files:**
- Create: `src/fastwam/evaluation/__init__.py`
- Create: `src/fastwam/evaluation/h3_action_prediction.py`
- Create: `tests/test_h3_action_prediction_eval.py`

**Interfaces:**
- Consumes: normalized prediction/target tensors `[T,D]`, optional time/dimension padding masks, raw prediction/target tensors, and a configured `FastWAMProcessor`.
- Produces: `build_action_mask(...) -> torch.Tensor`, `denormalize_action_pair(...) -> tuple[torch.Tensor, torch.Tensor]`, `compute_sample_statistics(...) -> dict[str, Any]`, and `summarize_statistics(...) -> dict[str, Any]`.

- [ ] **Step 1: Write failing tests for mask construction and invalid shapes**

```python
def test_action_mask_excludes_padded_steps_and_dimensions():
    mask = build_action_mask(
        torch.zeros(3, 3),
        action_is_pad=torch.tensor([False, True, False]),
        action_dim_is_pad=torch.tensor([False, False, True]),
    )
    assert torch.equal(
        mask,
        torch.tensor(
            [[True, True, False], [False, False, False], [True, True, False]]
        ),
    )


def test_action_mask_rejects_empty_support():
    with pytest.raises(ValueError, match="no valid action elements"):
        build_action_mask(
            torch.zeros(2, 2),
            action_is_pad=torch.ones(2, dtype=torch.bool),
            action_dim_is_pad=None,
        )
```

- [ ] **Step 2: Run the mask tests and verify RED**

Run: `python -m pytest -q tests/test_h3_action_prediction_eval.py -k 'action_mask'`

Expected: collection/import fails because `fastwam.evaluation.h3_action_prediction` does not exist.

- [ ] **Step 3: Implement the minimal mask function**

```python
def build_action_mask(action, *, action_is_pad=None, action_dim_is_pad=None):
    if action.ndim != 2:
        raise ValueError("action must be [T,D]")
    mask = torch.ones_like(action, dtype=torch.bool)
    if action_is_pad is not None:
        mask &= ~action_is_pad.to(torch.bool).view(-1, 1)
    if action_dim_is_pad is not None:
        mask &= ~action_dim_is_pad.to(torch.bool).view(1, -1)
    if not mask.any():
        raise ValueError("no valid action elements")
    return mask
```

- [ ] **Step 4: Run the mask tests and verify GREEN**

Run: `python -m pytest -q tests/test_h3_action_prediction_eval.py -k 'action_mask'`

Expected: both mask tests pass.

- [ ] **Step 5: Write failing tests for hand-calculated action statistics**

```python
def test_sample_statistics_match_hand_calculated_errors():
    target = torch.tensor([[1.0, -2.0, 0.0, 0.0, 0.0, 0.0, 1.0]])
    pred = torch.tensor([[2.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    stats = compute_sample_statistics(
        pred_normalized=pred,
        target_normalized=target,
        pred_raw=pred,
        target_raw=target,
        valid_mask=torch.ones_like(pred, dtype=torch.bool),
    )
    assert stats["normalized"]["absolute_error_sum"] == pytest.approx(3.0)
    assert stats["normalized"]["squared_error_sum"] == pytest.approx(3.0)
    assert stats["normalized"]["support"] == 7
    assert stats["gripper"]["correct"] == 0
    assert stats["gripper"]["support"] == 1
```

Add separate tests for translation/rotation direction support, zero-GT exclusion, gripper open/close support, `[-1.0001,1.0001]` range violations, horizon/dimension sufficient statistics, and NaN rejection.

- [ ] **Step 6: Run the statistics tests and verify RED**

Run: `python -m pytest -q tests/test_h3_action_prediction_eval.py -k 'statistics or direction or gripper or finite'`

Expected: failures report missing `compute_sample_statistics` behavior.

- [ ] **Step 7: Implement metric sufficient statistics and summaries**

Implement literal groups `translation=(0,1,2)`, `rotation=(3,4,5)`, `gripper=(6,)`. Store sums and integer supports rather than only per-sample means. `summarize_statistics` computes pooled MAE/MSE/RMSE and never averages rank means.

```python
def _error_sums(pred, target, mask):
    diff = (pred - target)[mask].float()
    return {
        "absolute_error_sum": float(diff.abs().sum()),
        "squared_error_sum": float(diff.square().sum()),
        "support": int(diff.numel()),
    }
```

- [ ] **Step 8: Run statistics tests and verify GREEN**

Run: `python -m pytest -q tests/test_h3_action_prediction_eval.py -k 'statistics or direction or gripper or finite'`

Expected: all selected tests pass.

- [ ] **Step 9: Write a failing real-processor denormalization test**

Construct a real `FastWAMProcessor` with `ConcatLeftAlign` and literal min/max stats. Use normalized `-1`, `0`, and `1` values whose raw outputs are hand calculated.

```python
pred_raw, target_raw = denormalize_action_pair(
    processor=processor,
    pred_normalized=torch.zeros(2, 7),
    target_normalized=torch.ones(2, 7),
    proprio_normalized=torch.zeros(1, 8),
)
assert torch.equal(pred_raw[:, 6], torch.full((2,), 0.5))
assert torch.equal(target_raw[:, 6], torch.ones(2))
```

- [ ] **Step 10: Run denormalization test and verify RED**

Run: `python -m pytest -q tests/test_h3_action_prediction_eval.py -k denormalize`

Expected: failure because `denormalize_action_pair` is absent.

- [ ] **Step 11: Implement denormalization with the trainer-verified order**

Use `action_state_merger.backward`, `normalizer.backward`, then `action_state_merger.forward`. Reject any result not shaped `[T,7]` or containing non-finite values.

- [ ] **Step 12: Run Task 1 tests and commit**

Run: `python -m pytest -q tests/test_h3_action_prediction_eval.py`

Expected: all Task 1 tests pass.

```bash
git add src/fastwam/evaluation tests/test_h3_action_prediction_eval.py
git commit -m "feat: add H3 action evaluation metrics"
```

---

### Task 2: Manifest, Seed, Formal Gates, and Provenance

**Files:**
- Modify: `src/fastwam/evaluation/h3_action_prediction.py`
- Modify: `tests/test_h3_action_prediction_eval.py`
- Create: `scripts/build_h3_action_eval_manifest.py`

**Interfaces:**
- Consumes: manifest JSON, dataset/cache/stats identities, suite/task candidate rows, checkpoint payload metadata, cache audit JSON, Git state.
- Produces: `load_sample_manifest(...)`, `select_formal_samples(...)`, `flow_seed_for_position(...)`, `validate_eval_mode(...)`, `validate_formal_checkpoint_payload(...)`, and `build_h3_action_eval_manifest.py`.

- [ ] **Step 1: Write failing seed and deterministic selection tests**

```python
def test_flow_seed_does_not_depend_on_rank():
    assert flow_seed_for_position(2, 3, 4) == 2_034_000


def test_formal_selection_uses_literal_sha256_order_per_task():
    selected = select_formal_samples(candidate_fixture, samples_per_task=2)
    assert [(row["suite"], row["task"], row["dataset_index"]) for row in selected] == [
        ("libero_spatial", "task-a", 11),
        ("libero_spatial", "task-a", 7),
    ]
```

The fixture expected order must be calculated once outside the production helper and stored as literals.

- [ ] **Step 2: Run seed/selection tests and verify RED**

Run: `python -m pytest -q tests/test_h3_action_prediction_eval.py -k 'flow_seed or formal_selection'`

Expected: missing functions fail collection or assertions.

- [ ] **Step 3: Implement seed and selection**

Use the exact domain-separated digest from the spec and reject padded/cache-invalid candidates before grouping. Require exactly four known suites, ten tasks per suite, and the requested sample count per task when `formal=True`.

- [ ] **Step 4: Run seed/selection tests and verify GREEN**

Run: `python -m pytest -q tests/test_h3_action_prediction_eval.py -k 'flow_seed or formal_selection'`

Expected: all selected tests pass.

- [ ] **Step 5: Write failing manifest and gate tests**

Cover: wrong schema, duplicate dataset indices, wrong stats/cache fingerprints, non-finite seed types, checkpoint-smoke without checkpoint, formal with partial audit, formal with dirty Git, formal with 399 samples, and a valid formal request.

```python
def test_formal_mode_rejects_partial_condition_audit(tmp_path):
    audit = {
        "formal_cache_gate_passed": False,
        "complete_file_audit": False,
        "complete_reference_audit": False,
        "dataset_length": 277713,
        "expected_sample_count": 277713,
    }
    with pytest.raises(ValueError, match="full schema-5 cache audit"):
        validate_eval_mode(
            mode="formal",
            checkpoint_path=tmp_path / "step.pt",
            sample_count=400,
            git_dirty=False,
            condition_audit=audit,
        )
```

- [ ] **Step 6: Run manifest/gate tests and verify RED**

Run: `python -m pytest -q tests/test_h3_action_prediction_eval.py -k 'manifest or mode or checkpoint_payload'`

Expected: missing validation functions fail.

- [ ] **Step 7: Implement strict manifest and formal gates**

Load JSON with `parse_constant` rejection, validate exact field types, compute file SHA256, and return immutable plain data plus fingerprint metadata. Use `formal_cache_gate_passed`, complete file/reference audit, `dataset_length=expected_sample_count=277713`, zero replacement/fetch errors, and no reported cache errors.

- [ ] **Step 8: Run manifest/gate tests and verify GREEN**

Run: `python -m pytest -q tests/test_h3_action_prediction_eval.py -k 'manifest or mode or checkpoint_payload'`

Expected: all selected tests pass.

- [ ] **Step 9: Write failing provenance and atomic manifest-writer tests**

Assert exact file SHA256, repo-scoped Git identity, JSON parseability, stable row ordering, and absence of temporary files after a successful write.

- [ ] **Step 10: Run provenance/writer tests and verify RED**

Run: `python -m pytest -q tests/test_h3_action_prediction_eval.py -k 'provenance or atomic or manifest_writer'`

Expected: missing writer/provenance behavior fails.

- [ ] **Step 11: Implement provenance and the thin manifest builder**

The script composes the existing training config, forces `h3_vae_cache_dir=null`, scans candidate metadata deterministically, strictly loads only shortlisted references to verify no padding and schema-5 cache identity, then writes the manifest atomically. It never substitutes a failed sample.

- [ ] **Step 12: Run Task 2 tests and commit**

Run: `python -m pytest -q tests/test_h3_action_prediction_eval.py`

Expected: Task 1 and Task 2 tests pass.

```bash
git add src/fastwam/evaluation/h3_action_prediction.py tests/test_h3_action_prediction_eval.py scripts/build_h3_action_eval_manifest.py
git commit -m "feat: add H3 action evaluation manifests"
```

---

### Task 3: Distributed Evaluator and Result Contract

**Files:**
- Modify: `src/fastwam/evaluation/h3_action_prediction.py`
- Modify: `tests/test_h3_action_prediction_eval.py`
- Create: `scripts/eval_h3_action_prediction.py`

**Interfaces:**
- Consumes: Hydra `train` config plus `action_prediction_eval` block, sample manifest, dataset stats, schema-5 cache, optional checkpoint, optional formal cache audit.
- Produces: `partition_manifest_rows(...)`, `build_infer_kwargs(...)`, `merge_worker_payloads(...)`, `write_evaluation_outputs(...)`, per-rank `.pt`/JSON shards, `rows.csv`, and `report.json`.

- [ ] **Step 1: Write failing partition and inference-argument tests**

```python
def test_partition_is_stable_across_world_sizes():
    rows = [{"dataset_index": index} for index in range(8)]
    assert [r["dataset_index"] for r in partition_manifest_rows(rows, 1, 3)] == [1, 4, 7]


def test_infer_kwargs_never_include_ground_truth_action():
    kwargs = build_infer_kwargs(sample_fixture, flow_seed=3600)
    assert "action" not in kwargs
    assert kwargs["num_video_frames"] == 5
    assert kwargs["action_horizon"] == 32
    assert kwargs["num_inference_steps"] == 10
    assert kwargs["decode_video"] is False
```

- [ ] **Step 2: Run partition/inference tests and verify RED**

Run: `python -m pytest -q tests/test_h3_action_prediction_eval.py -k 'partition or infer_kwargs'`

Expected: missing helpers fail.

- [ ] **Step 3: Implement stable partition and exact infer kwargs**

Use `rows[rank::world_size]`. Require `video [3,5,224,448]`, `proprio [32,8]`, `action [32,7]`, and schema-5 `prompt_embeds/tags/mask`; take `video[:,0]` and `proprio[0]` only.

- [ ] **Step 4: Run partition/inference tests and verify GREEN**

Run: `python -m pytest -q tests/test_h3_action_prediction_eval.py -k 'partition or infer_kwargs'`

Expected: selected tests pass.

- [ ] **Step 5: Write failing worker-merge and report tests**

Cover correct manifest ordering, duplicate index rejection, missing index rejection, incompatible shard metadata, pooled sums rather than mean-of-means, macro-task aggregation, per-suite/task/horizon/dimension sections, CSV fields, no JSON NaN, and atomic output cleanup.

- [ ] **Step 6: Run merge/report tests and verify RED**

Run: `python -m pytest -q tests/test_h3_action_prediction_eval.py -k 'worker or merge or report or csv'`

Expected: missing merge/output functions fail.

- [ ] **Step 7: Implement merge and result contract**

Worker payloads contain normalized predictions/targets/masks and per-sample metadata. Rank 0 validates exact set equality with manifest indices, recalculates all summaries from sufficient statistics, writes `EVAL_CONTRACT.txt`, `rows.csv`, and strict JSON using `allow_nan=False`.

- [ ] **Step 8: Run merge/report tests and verify GREEN**

Run: `python -m pytest -q tests/test_h3_action_prediction_eval.py -k 'worker or merge or report or csv'`

Expected: selected tests pass.

- [ ] **Step 9: Implement the evaluator orchestration after its helpers are green**

The script must:

1. Initialize NCCL only when `WORLD_SIZE>1`.
2. Bind `cuda:LOCAL_RANK` before model construction.
3. Validate mode, manifest, stats, cache manifest/audit, and checkpoint before inference.
4. Instantiate the dataset with supplied stats, schema-5 cache, no VAE cache, and no random replacement path.
5. Instantiate H3 with text encoder disabled and VAE enabled.
6. Load/validate checkpoint when required.
7. Run each sample inside `torch.random.fork_rng(devices=[local_device])` with CPU/current-device seed only.
8. Call `model.infer_action(**kwargs)` under BF16 autocast.
9. Write rank shards atomically, barrier, merge on rank 0, barrier, destroy process group.

- [ ] **Step 10: Run evaluator unit tests and syntax checks**

Run:

```bash
python -m pytest -q tests/test_h3_action_prediction_eval.py
python -m py_compile scripts/eval_h3_action_prediction.py scripts/build_h3_action_eval_manifest.py src/fastwam/evaluation/h3_action_prediction.py
```

Expected: all tests pass and compilation exits 0.

- [ ] **Step 11: Commit the distributed evaluator**

```bash
git add src/fastwam/evaluation/h3_action_prediction.py tests/test_h3_action_prediction_eval.py scripts/eval_h3_action_prediction.py
git commit -m "feat: add distributed H3 action evaluator"
```

---

### Task 4: Portable Launcher and Operator Documentation

**Files:**
- Create: `scripts/eval_h3_action_prediction_libero.sh`
- Modify: `docs/superpowers/specs/2026-08-28-h3-offline-action-chunk-eval-design.md`
- Modify: `docs/superpowers/plans/2026-08-29-h3-offline-action-chunk-eval.md`

**Interfaces:**
- Consumes: `H3_ROOT`, `CHECKPOINT`, `MODE`, `GPU_IDS`, `SAMPLE_MANIFEST`, `CONDITION_CACHE`, `DATASET_STATS`, `CONDITION_AUDIT`, and optional `OUTPUT_DIR`.
- Produces: a validated torchrun command and the exact output directory expected by the evaluator.

- [ ] **Step 1: Add the launcher with strict environment validation**

Use `set -euo pipefail`, derive the repository root from the script location, require explicit paths, set HDD-backed Hugging Face caches, convert comma-separated `GPU_IDS` to process count, and invoke the Python evaluator. The launcher must not run Ego-WAM restore scripts or reference `/root/wuqingman`.

- [ ] **Step 2: Verify shell syntax and missing-input failure**

Run:

```bash
bash -n scripts/eval_h3_action_prediction_libero.sh
env -i PATH="$PATH" bash scripts/eval_h3_action_prediction_libero.sh
```

Expected: syntax exits 0; empty-environment invocation exits nonzero with a message naming `H3_ROOT`.

- [ ] **Step 3: Add exact smoke/formal commands without claiming verification**

Keep the spec status as implementation in progress. Add commands using `$HOME/HDD_POOL/wuqingman`, `+data.train.pretrained_norm_stats=...`, `+model.load_vae=true`, and `model.load_text_encoder=false`. Keep formal command visibly blocked on checkpoint/full audit/formal manifest.

- [ ] **Step 4: Commit launcher and operator docs**

```bash
git add scripts/eval_h3_action_prediction_libero.sh docs/superpowers/specs/2026-08-28-h3-offline-action-chunk-eval-design.md docs/superpowers/plans/2026-08-29-h3-offline-action-chunk-eval.md
git commit -m "docs: add H3 action evaluation workflow"
```

---

### Task 5: Regression, Remote GPU Smoke, and Distributed Parity

**Files:**
- Modify after successful verification: `docs/superpowers/specs/2026-08-28-h3-offline-action-chunk-eval-design.md`
- Modify only if a failing test exposes a defect: files introduced in Tasks 1-4 and their tests.
- Produce on server: `$HOME/HDD_POOL/wuqingman/h3_action_eval_artifacts/action_prediction/...`

**Interfaces:**
- Consumes: the eight-reference schema-5 cache, candidate dataset stats, MiniMax-H3 FL2VA, Action initialization weight, and the implementation branch.
- Produces: fresh CPU regression evidence, initialization-smoke artifacts, and one-GPU/two-GPU parity evidence.

- [ ] **Step 1: Run the complete relevant CPU regression suite**

Run on the server with the established H3 Python/PYTHONPATH:

```bash
python -m pytest -q \
  tests/test_h3_action_prediction_eval.py \
  tests/test_h3_action_counterfactual_eval.py \
  tests/test_h3_cache_audit.py \
  tests/test_precompute_h3_vae_cache.py \
  tests/test_trainer_h3_eval.py \
  tests/models/minimax_h3
```

Expected: zero failures. The existing environment may emit the known `pynvml` deprecation warning.

- [ ] **Step 2: Run an eight-sample, one-GPU initialization smoke**

Use mode `initialization-smoke`, schema-5 small cache, candidate stats SHA256 `120b3ca...`, ten inference steps, and one free A800. Verify report schema, `formal=false`, the three formal blockers, eight CSV rows, finite metrics, and eight predictions in the rank shard.

- [ ] **Step 3: Run the same manifest with two GPUs**

Use the same sample manifest/output settings except a new run directory and `nproc_per_node=2`.

- [ ] **Step 4: Compare one-GPU and two-GPU prediction payloads**

Load all rank shards, order by dataset index, and require exact equality for indices, flow seeds, targets, masks, predictions, and metric rows. Ignore wall-time and GPU-memory fields.

- [ ] **Step 5: Mark the spec implemented only after parity passes**

Update the spec status with the verified CPU test count, one-GPU artifact path, two-GPU artifact path, and parity result. Do not mark formal evaluation complete because no trained checkpoint/full cache/formal manifest is available yet.

- [ ] **Step 6: Fix any discovered defect through a new red-green cycle**

For every defect, first add the smallest failing regression test to `tests/test_h3_action_prediction_eval.py`, verify RED, implement the minimal fix, and rerun Task 5 Step 1.

- [ ] **Step 7: Record final evidence and commit verification documentation**

Commit the verified spec status together with any source fixes:

```bash
git add src/fastwam/evaluation scripts tests/test_h3_action_prediction_eval.py docs/superpowers
git commit -m "test: verify H3 action evaluation runtime"
```
