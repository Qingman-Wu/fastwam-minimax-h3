# FastWAM-H3 Scheme B v1 implementation audit

## Result

The Scheme B implementation passed its code, tiny-model, BF16 CUDA, official
50-layer strict-load, and full-size no-grad forward gates. The implementation
is on `codex/fastwam-h3-scheme-b-2026-08-30`, based on `5a56aac`, with
`a00fb82` as the audited implementation head. No production training was
started.

One external acceptance gap remains: the server does not contain the complete
22-frame VAE/condition cache directories named by the approved plan. It only
contains the prior eight-sample, five-frame partial audit cache. The code and
schema compatibility gates pass, and actual files from that partial cache load
strictly through Scheme B, but complete production-cache reference coverage
cannot be claimed until those cache paths are provided or mounted.

The machine-readable evidence is in
`docs/audits/2026-08-30-fastwam-h3-scheme-b.json`.

## Branch and commits

```text
b196418 docs: specify FastWAM-H3 Scheme B
dc56732 docs: disambiguate Scheme B timestep progress
e64a1d6 docs: approve FastWAM-H3 Scheme B spec
234aae7 docs: plan FastWAM-H3 Scheme B implementation
21bcb7e feat: add H3 state action segmented attention
b9b306d feat: add H3 native state and action modules
6db5892 feat: run action in the native H3 stream
c0db9f5 refactor: construct FastWAM H3 Scheme B directly
70f5d99 refactor: orchestrate Scheme B without ActionDiT
9681439 feat: add strict Scheme B checkpoints
d5fd466 test: audit Scheme B gate opening gradients
a00fb82 fix: enforce Scheme B acceptance boundaries
```

The implementation changes 24 files relative to `5a56aac`: 4,207 insertions
and 436 deletions. Production changes are confined to the H3 model/runtime and
Scheme-B config surface:

- `src/fastwam/models/minimax_h3/segmented_attention.py`
- `src/fastwam/models/minimax_h3/video_dit.py`
- `src/fastwam/models/minimax_h3/packed_sequence.py`
- `src/fastwam/models/minimax_h3/fastwam.py`
- `src/fastwam/runtime.py`
- `configs/model/fastwam_h3.yaml`
- `configs/task/libero_h3_uncond_2cam224_1e-4.yaml`
- `scripts/audit_h3_scheme_b.py`
- `scripts/diagnose_h3_joint_gradient.py`

Dataset source, processor source, and `configs/data` are unchanged from
`5a56aac`.

## Frozen-decision source map

| Contract | Implementation | Verification |
|---|---|---|
| Branch is the architecture boundary; no H3 Scheme-A/B runtime switch | `FastWAMH3` constructs only `video_expert`; `create_fastwam_h3` accepts State/Action geometry directly (`fastwam.py:37`, `runtime.py:160`) | `test_runtime_config.py`, runtime constructor tests |
| Single row order `[H3 | State | Action]` | `MiniMaxH3VideoBackbone.forward_joint()` concatenates projected H3, State, and noisy Action rows (`video_dit.py:864-1050`) | `test_scheme_b_joint_forward.py` layout/output tests |
| D08 visibility and bidirectional Action | Three independent SDPA calls with H3-only, H3+State, and all-row K/V slices (`segmented_attention.py:40`) | deterministic single-variable perturbation tests in `test_segmented_attention.py` and `test_scheme_b_joint_forward.py` |
| Shared pretrained QKV/out and MLP | One block `pre_attention_single_stream()`, segmented attention, then the stock `post_attention()` for all rows (`video_dit.py:495`, `video_dit.py:541`, `video_dit.py:1123`) | joint-forward and gradient tests |
| State neutral modulation | State shift/scale rows are zero and gate rows are one (`video_dit.py:524`) | `test_scheme_b_modules.py` |
| Full-width Action AdaLN x50, strict zero-init | `H3SingleModalityAdaLNProjection`; one sidecar on every block; zero initialization and materialization (`video_dit.py:414`, `video_dit.py:463`, `video_dit.py:780`) | exact module/count/load tests plus full-size count |
| D07 base scheduler progress vs clean H3 progress | schedulers derive both timesteps from one `base_progress` (`fastwam.py:545`); H3 receives `1-t/N` and deduplicates those clean-direction values (`video_dit.py:1069-1102`) | scheduler/training contract and explicit 0.8/0.2 progress test |
| No clean-Action leakage | `scheduler.add_noise()` produces `noisy_action`, then padding is zeroed before `forward_joint()` (`fastwam.py:565-600`) | `test_training_contract.py` captures and compares the exact projection input |
| Aligned inference without scheduler refactor | independent Video/Action schedules use equal step counts and are consumed by the same loop index (`fastwam.py:923-985`) | `test_inference_contract.py` |
| State/Action RoPE positions | State and Action position builders are routed into the full H3 RoPE; Action can be explicitly unrotated (`video_dit.py:983-1060`) | State=current-frame and Action-RoPE tests |
| D11 frozen/trainable boundary | official backbone is unconditionally frozen, then only `scheme_b_trainable_modules()` and `_h3_lora_branches()` are restored; no runtime full-backbone switch exists (`fastwam.py:117-125`, `video_dit.py:736`) | constructor-signature, exact named-parameter, and two-phase gradient tests |
| Action output only | `action_out_norm` and `action_out_head` consume only final Action rows and invalid horizon rows are re-zeroed (`video_dit.py:724`, `video_dit.py:1176-1183`) | output-shape, padding-perturbation, and loss-target tests |
| D16 official/meta lifecycle | official state is strict-loaded shard by shard with `assign=True`; only Scheme-B tensors are materialized and zero-init is reapplied (`video_dit.py:1330`) | strict loader tests and full-size zero-meta audit |
| Schema-4 independent checkpoint | save/load contains Attention LoRA plus Scheme-B state, exact config/fingerprint checks, and rejects other schemas (`fastwam.py:1060-1180`) | `test_checkpoint_contract.py` |
| D17 validation | `audit_h3_scheme_b.py` classifies exact parameter families, runs both gradient phases, strict-reads cache payloads, and requires full-size forward before reporting pass | CPU, H100, full-size, and cache evidence below |

## Parameter, dtype, and meta lifecycle

The official FL2VA transformer was strict-loaded on one H100 80GB with the
production 50-layer/5376-width architecture, LoRA rank 32, State width 8,
Action width 7, and Action horizon 32.

| Family | Parameters | Trainable | Dtype evidence |
|---|---:|---:|---|
| Total | 37,551,582,183 | 4,428,938,759 | 831 BF16 parameter tensors, 8 FP32 |
| Frozen official H3 | 33,122,643,424 | 0 | 522 BF16 tensors, 8 released FP32 tensors |
| Attention LoRA | 63,078,400 | 63,078,400 | BF16 |
| Scheme-B new | 4,365,860,359 | 4,365,860,359 | BF16 |
| Action AdaLN x50 | 4,336,819,200 | 4,336,819,200 | BF16; about 8.08 GiB weights |
| State encoder | 28,955,136 | 28,955,136 | BF16 |
| Action input projection | 43,008 | 43,008 | BF16 |
| Action output norm | 5,376 | 5,376 | BF16 |
| Action output head | 37,639 | 37,639 | BF16 |

No parameter or buffer remained on `meta`. Official H3 base parameters were
all non-trainable; every LoRA and Scheme-B parameter was trainable.

## Test and mathematical-contract evidence

The full first-party `tests/` suite passed **186/186**. The final selected
Scheme-B server suite ran all H3 model tests, the VAE precompute tests, and
robot-video sampling tests: **172 passed, 0 failed**. The dedicated strict
cache/dataset suite passed **35/35**. The focused review-fix suite passed
**78/78**.

Deterministic perturbation tests establish the information-flow contract by
observed outputs rather than mask inspection:

- changing Action leaves Video and State exactly unchanged;
- changing State leaves Video exactly unchanged and changes Action after gates
  are opened;
- changing Video changes State and Action after gates are opened;
- changing a later Action changes an earlier Action output, proving Action
  attention is not causal.
- perturbing an invalid Action row leaves every valid Action prediction exactly
  unchanged, and invalid output rows are exactly zero.

The noisy-Action test captures the exact input to `action_in_proj` and verifies
that it equals scheduler `add_noise(clean_action, noise, action_timestep)`, is
not the clean target, and has invalid entries zeroed.

## Two-phase BF16 CUDA gradient audit

The tiny real backbone used Attention LoRA, BF16, H100, and non-reentrant
gradient checkpointing.

| Quantity | Phase 1: fresh zero gate | Phase 2: after one SGD step |
|---|---:|---:|
| mean `abs(action_gate)` | 0 | 0.0046081543 |
| max `abs(action_gate)` | 0 | 0.0121459961 |
| Action AdaLN gate-row grad absolute sum | 0.33127785 | 0.03426704 |
| Action AdaLN shift/scale grad absolute sum | 0 | 0.00107051 |
| State encoder grad norm | 0 | 0.000310118 |
| Attention LoRA grad norm from Action-only loss | 0 | 0.000476771 |
| Frozen official H3 grad norm | 0 | 0 |

A separate **Video-loss-only** backward gave Attention LoRA grad norm
`0.101848267`, independently confirming the Video-loss path remains active.
Phase 1 also produced nonzero
Action input/norm/head gradients. Phase 2 produced nonzero gradients for all
Scheme-B families while official Attention base, stock AdaLN, time embedder,
and MLP remained frozen.

## Full-size load and no-grad forward

Full-size strict load passed. After load, CUDA held 75,264,077,312 allocated
bytes and 75,380,031,488 reserved bytes.

The production 22-frame latent geometry was then exercised without changing
the architecture:

```text
condition rows: 140
keyframe latent: [1,24,1,14,28]
noisy video latent: [1,24,7,14,28]
State: [1,8]
noisy Action: [1,32,7]
```

The no-grad forward passed and returned Video `[1,24,7,14,28]` and Action
`[1,32,7]`. Fresh full-width gates remained exactly zero. Peak CUDA usage was
75,610,460,672 allocated bytes and 75,858,182,144 reserved bytes. No OOM was
hidden or worked around.

## Cache and processor regression

`git diff 5a56aac -- src/fastwam/datasets configs/data` is empty. The dataset
processor signature, 22-frame sampling implementation, VAE cache schema, and
condition cache schema were not changed. Scheme B therefore requires no cache
conversion by construction.

The only discoverable server cache was the previous eight-sample, five-frame
partial audit cache. The final audit strict-read an actual payload from each
directory, including manifest identity, tensor/schema validation, and payload
checksum:

- VAE:
  `/XYAIFS00/HDD_POOL/sysu_xdliang/sysu_xdliang_3/wuqingman/h3_action_eval_cache/vae_fp32_v3/1a16586a1b040c1d33ef05d940e65f9cef741a590228dc88c0d65d01254725fc.h3-vae-v1.pt`
  with keyframe `[24,1,14,28]`, posterior mean/logvar `[24,2,14,28]`, FP32.
- Condition:
  `/XYAIFS00/HDD_POOL/sysu_xdliang/sysu_xdliang_3/wuqingman/h3_action_eval_cache/condition_schema5/09388190be84907895f2e304ef418a58da2e7092a62779248a18b258448fd710.h3-post-refiner-v5.pt`
  with embeddings `[140,5376]`, BF16, and valid tags/mask.

All eight available condition payloads also passed checksum/schema validation.
No cache file was regenerated or converted.

## Unresolved issues and stop condition

1. The complete 22-frame VAE and condition caches named in the plan were not
   present anywhere under the server project pool. This is an external
   acceptance gap, not permission to alter Scheme B. Before production
   training, provide/mount the existing directories and rerun the strict cache
   auditors over their complete reference sets.
2. A full-size optimizer/backward smoke was not attempted. This is explicitly
   non-blocking under D17 for the current 2xH100 80GB validation environment.
3. Production training remains intentionally stopped pending review of this
   audit.
