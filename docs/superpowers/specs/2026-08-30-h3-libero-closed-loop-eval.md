# FastWAM-H3 LIBERO Closed-Loop Evaluation Design

**Date:** 2026-08-30

**Status:** Approved

## Goal and relevance

Build the production evaluation path for the Scheme-A checkpoint at training commit
`2a2a90bcbf7b9f7c9262be9b44948618f2c68005`. The evaluator must let the H3
Action Expert control the official LIBERO MuJoCo environments in a real closed
loop and report task, suite, and overall success rates. This directly measures B3
action-following and A2 interaction plausibility.

The existing 400-row offline manifest is not an input to this evaluation. It may
continue independently, but formal closed-loop evaluation must neither wait for it
nor read the schema-5/VAE training caches.

## Frozen evaluation protocol

- Suites: `libero_spatial`, `libero_object`, `libero_goal`, `libero_10`.
- Tasks: all 10 official tasks in every suite.
- Trials: 50 official initial states per task, for 2,000 episodes total.
- Initial no-op wait: 30 simulator steps.
- Replanning: infer a 32-action chunk and execute its first 10 actions.
- Episode limits: 400 task steps for spatial/object/goal and 700 for LIBERO-10.
- Gripper conversion and binarization remain identical to the existing evaluator.
- Action ensembling is disabled.
- H3 visual length is five frames, derived from 33 action frames and the 8:1
  action/video ratio.
- Online condition encoding is mandatory because each replan observes a new
  simulator frame. Static condition caches are forbidden.
- The official LIBERO success signal (`done`) is the sole success criterion.
- Rollout videos retain the existing protocol: save both successes and failures.

## Frozen artifacts

- Training code branch: `codex/fastwam-h3-scheme-a-2026-08-19`.
- Training code commit: `2a2a90bcbf7b9f7c9262be9b44948618f2c68005`.
- Checkpoint file: `step_010000.pt` from
  `scheme-a-schema5-fp32-dual-cache-b2-nogc-100k-20260824`.
- Checkpoint SHA256:
  `74e7a44d09c70837e7bbafb331640a13d5864d75b76c92cb007fe969a27f92d5`.
- Dataset statistics SHA256:
  `d0f5f91129133c49e1fc3bcf3dc4edbf72e34af6704cb6cb152bc04de8362286`.
- Base model: official MiniMax-H3 `FL2VA/` assets.

The evaluator must verify the checkpoint and statistics digests before model
loading and copy the resolved Hydra configuration plus a machine-readable run
contract into the output directory.

## Runtime architecture

Eight H20 GPUs form four fixed physical pairs:

| Pair | Qwen condition encoder | H3 VAE/video/action |
| --- | --- | --- |
| 0 | GPU 0 | GPU 1 |
| 1 | GPU 2 | GPU 3 |
| 2 | GPU 4 | GPU 5 |
| 3 | GPU 6 | GPU 7 |

Each worker process receives exactly two physical GPUs through
`CUDA_VISIBLE_DEVICES=<qwen>,<h3>`. Inside that process, Qwen is always local
`cuda:0` and the H3 VAE, Video Expert, and Action Expert are always local
`cuda:1`. `FastWAMH3.from_pretrained` already supports this split through
`text_encoder_device`; its text-conditioning path transfers the dense Qwen
embeddings to the H3 device.

Four long-lived workers run concurrently. Each worker loads Qwen and H3 once,
then evaluates its assigned tasks sequentially. A task-per-process launcher is
not acceptable because it would reload both large models 40 times.

The current evaluator's post-instantiation `model.to(model_device)` must not run
for this path: it would move the Qwen module from local `cuda:0` onto local
`cuda:1` and defeat the memory split. Instantiation is the authority for device
placement; evaluation only switches the model to eval mode afterward.

## Scheduling and restart behavior

The manager constructs the frozen 40-task list and distributes it round-robin
across four worker assignment files. This balances each suite, including the
longer LIBERO-10 suite, across all pairs.

Each task writes an atomic, GPU-independent result file at
`<output>/<suite>/task<id>_results.json`. On restart, a result is considered
complete only when it parses, matches the requested suite/task, and contains 50
episodes. Complete tasks are skipped; malformed or incomplete files are reported
and rerun. No completed result is silently overwritten.

If a worker exits non-zero, the manager exits non-zero and leaves completed task
files in place. Rerunning the same command resumes the missing work. The manager
does not automatically reinterpret a failed episode as an infrastructure retry.

## Determinism

The evaluator preserves the existing policy semantics: the configured global
seed is passed into every H3 inference call, so the same observation and prompt
produce the same sampling noise. LIBERO receives its official initial states in
their published order. The run contract records the seed, protocol values,
artifact digests, physical GPU pairs, code commit, and all Hydra overrides.

## Outputs and acceptance checks

Every task result contains its success/failure episode indices, success count,
trial count, duration, task description, physical GPU pair, local device mapping,
artifact identities, and protocol fields.

After all 40 tasks complete, the manager writes `summary.json` containing:

- all 40 task numerators, denominators, and success rates;
- four suite numerators, denominators, and success rates;
- overall numerator, denominator, and success rate;
- explicit completeness (`40/40` tasks and `2000/2000` episodes);
- checkpoint, stats, code, seed, and protocol provenance.

Formal summary generation fails closed if a suite/task is missing, duplicated,
malformed, or has a denominator other than 50.

## Verification ladder

1. CPU unit tests cover device preservation, assignment construction, resume
   validation, artifact gates, and exact summary arithmetic.
2. One physical pair runs one spatial task for two trials. It must load Qwen on
   local `cuda:0`, H3 on local `cuda:1`, execute the simulator closed loop, write
   two episode outcomes, and save videos.
3. The smoke result is inspected for device placement, action shape/range,
   official success signaling, GPU memory, and seconds per episode.
4. Only after smoke passes, launch four pairs for all 40 tasks and 50 trials.

No success-rate claim is made from unit tests, checkpoint-smoke inference, or the
offline 400-row manifest. A success rate exists only after LIBERO episodes have
executed and `summary.json` is complete.
