# H3 Action Counterfactual Evaluation Design

## Goal

Add an offline diagnostic for FastWAM-H3 Scheme A at Git commit
`2a2a90bcbf7b9f7c9262be9b44948618f2c68005`. The diagnostic measures whether
the video denoising prediction is better when it receives the matching LIBERO
action trajectory than when it receives zero or mismatched actions.

This serves B3 by testing action-to-video coupling and provides an early A2
signal. It does not claim to be a closed-loop or success/failure evaluation.

## Baseline Contract

- Runtime behavior is defined only by commit `2a2a90b`; later untracked docs and
  audit JSON are not runtime authorities.
- Native `FastWAMH3.infer()` jointly samples video and action and rejects a
  ground-truth `action` argument. The evaluator must not describe native joint
  sampling as action-conditioned rollout.
- The evaluator must not change `FastWAMH3.infer()`, the scheduler, cache schema,
  cache provenance, VAE encoding, or model checkpoint format.
- The known trainable Action RoPE `inv_freq` issue is outside this change.

## Evaluation Definition

For each selected LIBERO sample and each configured base-progress value, run
`FastWAMH3.training_loss()` three times:

1. `real`: the sample's normalized action trajectory.
2. `zero`: an all-zero action tensor with the same shape.
3. `shuffled`: the normalized action trajectory from another selected sample.

The three calls use the same first frame, full ground-truth video, state, text
condition, VAE posterior moments, keyframe latents, base progress, video noise,
action noise, keyframe noise, and RNG seed. Resetting the CPU and CUDA RNG state
before each call makes the VAE posterior sample inside `training_loss()` equal
across variants. Only the clean action trajectory changes.

The default progress values are `0.25`, `0.5`, and `0.75`. They exercise low,
middle, and high noise without adding a scheduler-specific interpretation to
the report.

The selected dataset indices are the first `N` indices, matching the existing
`max_samples=N` cache scripts. `N` must be at least two. For sample position
`i`, the shuffled action comes from position `(i + floor(N/2)) mod N`, which
avoids self-pairing while staying inside the cached subset.

## Metrics

Each sample/progress row records:

- `loss_video_real`, `loss_video_zero`, and `loss_video_shuffled`;
- `zero_margin = loss_video_zero - loss_video_real`;
- `shuffled_margin = loss_video_shuffled - loss_video_real`;
- relative margins divided by `max(loss_video_real, 1e-12)`;
- whether the real action has lower video loss than each counterfactual.

Positive margins support action-video coupling. A zero or negative aggregate
margin does not by itself identify the cause; it can reflect weak coupling, an
untrained checkpoint, sample difficulty, or insufficient evaluation coverage.

The summary reports means, medians, and win rates overall and per progress
value. It must not report PSNR, SSIM, rollout success, or causal task success,
because this design evaluates denoising targets rather than decoded rollouts.

## Components

### `scripts/eval_h3_action_counterfactual.py`

A Hydra entry point using the existing `train` configuration. It will:

- instantiate the configured LIBERO dataset and Scheme-A model;
- require schema-5 condition cache rows and FP32 VAE cache rows;
- load an optional Scheme-A schema-3 training checkpoint;
- reject a missing checkpoint unless
  `counterfactual_eval.allow_untrained_initialization=true` is explicitly set;
- evaluate the deterministic real/zero/shuffled comparisons;
- write one JSON report and one flat CSV row file.

The script keeps small, pure helper functions for variant pairing, RNG-isolated
loss evaluation, and aggregation so they can be unit tested without loading H3.

### `tests/test_h3_action_counterfactual_eval.py`

Unit tests will exercise real helper behavior with tiny tensors and a small
test double only at the full H3 model boundary. The tests will verify:

- shuffled pairing never pairs a selected sample with itself;
- real/zero/shuffled variants preserve shapes and expected values;
- RNG-dependent noise is identical across variants while action values differ;
- margins and win rates use independently hand-calculated expected values;
- formal evaluation rejects an absent trained checkpoint, while explicit smoke
  mode permits initialization-only execution.

## Cache and Model Preparation

On the current one-A800 server, create a deterministic eight-sample cache using
the scripts in commit `2a2a90b`:

- schema-3 condition cache with `max_samples=8`, batch size 1;
- schema-5 conversion with `max_files=8`, batch size 1;
- schema-5 completion with `max_samples=8`, batch size 1;
- FP32 VAE cache with `max_samples=8`;
- partial condition and VAE audits constrained to the same eight samples.

All commands run as a single process, not `torchrun --nproc_per_node=8`, because
the current Pod exposes one GPU. The official MiniMax-H3 `FL2VA/` directory is
stored under the user's HDD work root; `/root/wuqingman` is not writable on this
server. Existing schema-5 provenance checks and both FP32 VAE encodes remain
unchanged.

## Checkpoint and Report Safety

The 4.83 GB `H3ActionDiT_video_interp_1024hdim.pt` file is initialization only.
It is sufficient for a pipeline smoke test but not a scientific result.

A formal report requires a Scheme-A schema-3 training checkpoint produced by
`FastWAMH3.save_checkpoint()`. Report metadata includes the source Git commit,
checkpoint path, checkpoint size, SHA-256, schema version, training step,
backbone name, base-H3 fingerprint, seed, progress values, selected indices,
cache directories, and the explicit initialization-only flag.

Reports are written atomically through a temporary file followed by rename, so
an interrupted run does not leave a valid-looking partial report.

## Failure Handling

The evaluator fails before model execution when:

- fewer than two samples are requested;
- progress values are outside `[0, 1]`;
- a formal evaluation has no checkpoint;
- the checkpoint is missing or fails the existing schema/config/fingerprint
  validation;
- required cached tensors are absent;
- a shuffled action shape differs from the real action shape;
- a metric is non-finite.

Errors include the dataset index and variant when applicable. The script does
not silently skip invalid samples.

## Acceptance Criteria

1. New unit tests are observed failing before implementation and passing after
   implementation.
2. Existing H3 inference, training-contract, condition-cache, VAE-cache, and
   trainer-evaluation tests still pass.
3. Partial audits pass for the eight-sample schema-5 and VAE caches.
4. An initialization-only two-sample smoke run writes JSON and CSV
   outputs explicitly marked `initialization_only: true`.
5. When a trained checkpoint becomes available, the same command runs with
   initialization-only mode disabled and records validated checkpoint metadata.

## Non-Goals

- Adding ground-truth action conditioning to native H3 inference.
- Clamping action latents during a rollout.
- Decoding five-frame H3 video or computing pixel metrics.
- LIBERO simulator success evaluation or long closed-loop evaluation.
- Changing production cache generation, audit semantics, model architecture,
  optimizer membership, or training behavior.
