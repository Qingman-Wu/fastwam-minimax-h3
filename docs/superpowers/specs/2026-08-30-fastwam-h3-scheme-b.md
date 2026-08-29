# FastWAM-H3 Scheme B v1 Design Specification

## Status

Review pending after the D07 terminology revision on 2026-08-30. This document
is the proposed implementation baseline for the
`codex/fastwam-h3-scheme-b-2026-08-30` branch, created from Scheme A cache
commit `5a56aac`.

The branch is the architecture boundary. Scheme B directly replaces the
Scheme-A runtime topology; it does not add an in-code Scheme A/Scheme B switch.
The Scheme A branch remains the reproducible implementation of the separate
Action Expert architecture.

## Goal and north-star relevance

Scheme B makes future actions a native generative target modality inside the
pretrained MiniMax-H3 backbone. It directly serves B3 action-following and is a
foundation for A1 long-horizon consistency, A2 interaction plausibility, and A3
object consistency in closed-loop world-model rollouts.

The defining change is narrow:

```text
Scheme A:
H3 Video Expert + separate H3ActionDiT

Scheme B:
one pretrained H3 stream containing Video, Current State, and Action
```

Dataset, cache, target, scheduler, and evaluation semantics remain unchanged.

## Version-one training contract

Each sample retains the existing inputs and targets:

```text
Conditions:
Qwen text/vision rows
near-clean f0 keyframe latent
current f0-aligned robot state

Targets:
complete 22-frame video -> seven H3 video latents
32 future actions -> 32 action tokens
```

The complete video target, including its first temporal latent, is noised and
supervised exactly as in the `5a56aac` cache contract. Current State is a clean
condition with no diffusion target and no loss. Future Action enters the model
only after the action scheduler constructs noisy `x_t`; clean future Action is
never inserted into the token stream.

## Single-stream layout

The logical per-sample row layout is fixed:

```text
[ Qwen/Text | Keyframe | Noisy Video | Current State | Noisy Action x 32 ]
\___________________________________/   \__________/   \_________________/
                  H3                       State              Action
```

There is one hidden sequence and one stack of 50 pretrained H3 blocks. State
and Action are not separate Transformer experts.

The model-side projections are:

```text
Current State [B,8]
-> Linear(8,5376) -> SiLU -> Linear(5376,5376)
-> one State row

Noisy Action [B,32,7]
-> Linear(7,5376)
-> 32 Action rows
```

The State encoder follows the existing Scheme-A two-layer conditioning pattern
at H3 hidden width. The Action input projection is one linear layer, with no
temporal packing or compression.

Invalid/padded action dimensions are zeroed before Action projection, as in the
existing loss path. Invalid action time rows remain excluded as attention keys,
outputs, and loss elements. Qwen padding remains structural invalid Qwen slots
inside the batched H3 segment and is excluded by validity masks.

## D08: asymmetric segmented attention

Every H3 block first applies row-specific modulation, then calls the same
pretrained `qkv_proj` once for the entire hidden sequence. Its Q/K/V result is
split into three contiguous query/KV ranges:

```text
P = H3 segment length
S = 1 State row
A = 32 Action rows

H3 queries:
Q[0:P]       attends K/V[0:P]

State query:
Q[P:P+1]     attends K/V[0:P+1]

Action queries:
Q[P+1:P+33]  attends K/V[0:P+33]
```

The resulting visibility matrix is:

| Query / KV | H3 | State | Action |
|---|---:|---:|---:|
| H3 | yes | no | no |
| State | yes | yes | no |
| Action | yes | yes | yes |

Action-to-Action attention is full and bidirectional. In particular, an earlier
Action query can attend a later Action key; no causal submask is allowed.

The three attention results are concatenated in the original row order and
passed through the same pretrained H3 `out_proj`. All rows then use the same
pretrained H3 MLP. Three attention kernel calls do not imply three attention
modules.

Padding is handled with per-segment key/query validity, not with a full
`[S,S]` dense boolean mask. Most importantly, State and Action K/V tensors are
not arguments to the H3-query attention call. `State -> Video` and
`Action -> Video` leakage are therefore excluded by the computation graph, not
only by mask indices.

## Row-specific AdaLN routing

The released H3 block retains its exact three-modality Video/Text/Audio
`adaln_proj` shape and checkpoint names. It is never expanded from three to four
modalities.

Each block adds one independent full-width sidecar:

```text
action_adaln_proj:
Linear(time_embed_dim=2688, 6 * hidden_size=32256)
```

Its six branches retain H3 order:

```text
shift_msa, scale_msa, gate_msa,
shift_mlp, scale_mlp, gate_mlp
```

Modulation routing is:

```text
H3 rows:
pretrained three-modality H3 AdaLN

State row:
neutral modulation
shift_msa = scale_msa = shift_mlp = scale_mlp = 0
gate_msa = gate_mlp = 1

Action rows:
action_adaln_proj(action time embedding)
```

Neutral State modulation lets the State row read H3 and traverse the shared H3
Attention/MLP from the first step without adding a second multi-billion-parameter
sidecar or treating clean State as a noisy Action row.

Every `action_adaln_proj` weight and bias is strictly zero-initialized. The
State encoder, Action input projection, Action output normalization, and Action
output head use normal initialization; Action output norm weight initializes to
one.

## D07: aligned timestep scheduling

Training samples one scheduler-base noise progress `base_u` per sample:

```text
base_u in [0,1]
base_u = 0 -> clean
base_u = 1 -> noise
```

The two existing schedulers map the same `base_u` through different shifts:

```text
sigma_video  = phi(base_u, video_shift=12)
sigma_action = phi(base_u, action_shift=5)

t_video  = sigma_video  * N_video
t_action = sigma_action * N_action
```

`N_video` and `N_action` are the corresponding scheduler
`num_train_timesteps` values. Production currently configures both as 1000,
but the contract does not hard-code that value.

The scheduler-base `base_u` and H3 modulation progress have opposite
directions. The frozen H3 time embedder receives clean-direction progress:

```text
h3_progress_video = 1 - t_video / N_video
h3_progress_action = 1 - t_action / N_action

h3_progress_keyframe = max(
    h3_progress_video,
    keyframe_condition_strength,
)

h3_progress = 1 -> clean
h3_progress = 0 -> pure noise
```

The Action timestep `t_action` constructs noisy Action through the Action
scheduler. The derived clean-direction `h3_progress_action`, not `base_u`, is
then passed through the frozen H3 time embedder to drive
`action_adaln_proj`.

`unique_progress` and `inverse_indices` deduplicate and route the
clean-direction H3 modulation values:

```text
h3_progress_video
h3_progress_keyframe
h3_progress_action
```

They do not deduplicate or route `base_u`. Stock H3 rows use
`inverse_index * 3 + stock_modality_tag`; Action rows use the sidecar row for
`h3_progress_action`. State has no timestep bucket because its modulation is
neutral.

Inference has the same semantic alignment contract: Video and Action schedules
use the same number of steps from equivalent unshifted base-grid indices, then
apply their shifts separately. This does not require a new shared scheduler API.
The existing independent Video and Action `build_inference_schedule()` calls
may remain as long as both construct the same number of aligned base-grid steps
and their outputs are consumed at the same step index. The existing Video and
Action Euler updates remain unchanged.

## Position and RoPE contract

H3 Qwen, Keyframe, and Video positions remain unchanged.

State uses one robot-global position at the current-frame temporal origin:

```text
(current_frame_time, 0, 0)
```

Action uses the existing calibrated FastWAM/H3 continuous clock:

```text
(trajectory_time_action(i), 0, 0), i = 0..31
```

`action_token_rope=true` is the production default and applies the native H3
RoPE frequencies. `action_token_rope=false` makes Action Q/K unrotated while
leaving every H3 and State position unchanged. No Action-specific frequency
basis is introduced.

Trajectory time used by RoPE is independent from scheduler-base `base_u`,
shifted sigma/timestep, and clean-direction H3 modulation progress.

## Output and loss contract

The stock H3 final layer continues to consume only H3 rows and returns the full
Video flow prediction with the existing H3 sign convention.

The Action tail is decoded as:

```text
Action hidden [B,32,5376]
-> trainable H3RMSNorm(5376)
-> trainable Linear(5376,7)
-> Action flow [B,32,7]
```

State has no output head. Video and Action targets, weighting, padding masks,
and initial loss weights remain unchanged:

```text
loss = lambda_video * loss_video + lambda_action * loss_action
lambda_video = 1
lambda_action = 1
```

## D11: trainability boundary

The pretrained H3 optimization policy remains the same as Scheme A:

```text
Frozen:
Attention base QKV/out
H3 MLP
stock Video/Text/Audio AdaLN
H3 time embedder
H3 RoPE
Video patch/input path
Video final/output path
Condition projection and TokenRefiner

Trainable:
Attention QKV LoRA
Attention out LoRA
state_encoder
action_in_proj
action_out_norm
action_out_head
action_adaln_proj x 50
```

Both Video loss and Action loss may update shared Attention LoRA. The forward
visibility rule `Action -/-> Video` does not imply optimizer isolation from
shared parameters.

`trainable_modules()` returns exactly the Scheme-B new modules and named H3
Attention LoRA branches; it never returns the complete Video backbone. When
`FastWAMH3.train(mode)` keeps the frozen Video expert in eval mode, it explicitly
restores both the LoRA branches and Scheme-B new modules to `train(mode)`.

## Zero-gate two-phase gradient contract

Strict zero initialization creates an intentional cold-start boundary. For an
Action row:

```text
x'  = x  + gate_msa * Attention(...)
x'' = x' + gate_mlp * MLP(...)
```

At `gate=0`, gradients reach gate parameters but not the computation behind the
gate.

Phase 1 uses a fresh model and Action-loss-only backward. Required behavior:

```text
Non-zero gradient:
action_in_proj
action_out_norm
action_out_head
action_adaln gate_msa/gate_mlp rows

Zero or None:
action_adaln shift/scale rows
state_encoder
Attention LoRA from Action loss

No gradient by construction:
H3 Attention base
H3 MLP
stock H3 AdaLN and other frozen H3 parameters
```

The Phase-1 forward must report exactly zero mean and maximum absolute Action
gate values.

After the Phase-1 optimizer step, Phase 2 clears gradients, performs a new
forward, and runs Action-loss-only backward. Required behavior:

```text
mean/max |action_gate| > 0
state_encoder gradient != 0
Attention LoRA gradient from Action loss != 0
action_adaln shift/scale and gate gradients != 0
Action input/output gradients != 0
all frozen H3 base/MLP parameters still have no gradient
```

A separate total-loss backward verifies that Video loss also updates Attention
LoRA. Action-to-LoRA claims must not be inferred from total-loss gradients.

## Full-width parameter budget

One Action AdaLN sidecar contains:

```text
32256 * 2688 weights + 32256 biases
= 86,736,384 parameters
```

Fifty blocks contain exactly:

```text
4,336,819,200 Action AdaLN parameters
approximately 8.08 GiB of BF16 weights
```

This full-width design is fixed. The available `2 x H100 80GB` server is a
validation environment constraint, not an architecture constraint. OOM during
a full-size smoke must be recorded and must not be avoided by lowering rank,
sharing AdaLN, reducing layers, or changing H3 width.

## D16: official H3 parameter lifecycle

The official-load contract uses exact key sets, never a broad `strict=False`
escape hatch.

The complete Scheme-B model contains these exact new parameter families:

```text
state_encoder.*
action_in_proj.*
action_out_norm.*
action_out_head.*
blocks.0.action_adaln_proj.*
...
blocks.49.action_adaln_proj.*
```

Official required keys are computed as:

```text
required_official_keys =
model_keys - exact_scheme_b_new_keys - LoRA_keys_if_already_injected
```

LoRA should continue to be injected after official H3 load, matching the
current implementation. Missing required model keys, unexpected keys in an
extracted shard payload, shape mismatches, and dtype/load errors fail
immediately. Official audio-only or otherwise unused checkpoint keys remain
outside the Video-backbone required-key set and are not treated as errors.

The meta-loading lifecycle is:

```text
1. Construct H3 plus Scheme-B architecture on meta.
2. Assign-load every official H3 parameter from official shards.
3. Prove exact official required-key coverage.
4. Leave only Scheme-B new parameters on meta.
5. Selectively materialize only Scheme-B new modules on CPU in BF16.
6. Explicitly initialize each new module.
7. Assert no parameter or buffer in the complete model remains meta.
8. Inject or restore Attention LoRA outside the official-key contract.
9. Move the complete model to the target GPU.
```

Calling `to_empty()` on the complete backbone after assign-loading official
weights is forbidden because it would discard loaded storage.

## Scheme-B checkpoint schema 4

Scheme B defines an independent checkpoint family:

```text
schema_version = 4
backbone = "MiniMax-H3-FL2VA-Scheme-B-v1"

scheme_b_config
scheme_b_new_modules
h3_lora_config
h3_lora
base_h3_fingerprint
step
```

The canonical `scheme_b_config` strictly records at least:

```text
hidden_size = 5376
time_embed_dim = 2688
num_layers = 50
state_dim = 8
action_dim = 7
action_horizon = 32
action_token_rope = true
state_position_mode = current_frame
attention_layout = h3_state_action_segmented
action_scheduler_shift = 5
video_scheduler_shift = 12
action_adaln_mode = full_width_zero_init
```

`scheme_b_new_modules` saves all and only the exact Scheme-B new parameter key
set. Load requires exact keys, shapes, and finite tensor values. A missing bias
or silently re-zero-initialized row is a hard failure.

LoRA target names and rank/alpha/dropout are also exact. The checkpoint does not
repeat frozen official H3 base weights. Any non-schema-4 checkpoint, including
Scheme A schema 3, fails immediately; there is no implicit migration.

The existing `base_h3_fingerprint` is a config/index manifest fingerprint, not
a byte-level hash of every H3 shard. That semantic is retained for v1 and must
be described accurately in diagnostics.

## Data and cache invariants

Scheme B does not modify:

```text
Dataset or processor
processor signature
22-frame RGB selection
32-step Action horizon
Current State source
Qwen condition generation or cache schema
H3 VAE or VAE cache schema
Video posterior resampling
Video target or Action target
evaluation protocol
```

Existing `5a56aac` `*.h3-vae-v1.pt` files and existing H3 condition cache files
must load without conversion or regeneration.

## Runtime and inference changes

`FastWAMH3` no longer owns or constructs `H3ActionDiT`. The Scheme-B runtime
path removes `action_expert`, `action_dit_config`, ActionDiT artifact manifest,
and ActionDiT pretrained loading.

`FastWAMH3` remains responsible for scheduler construction, noise/target
construction, cache/condition preparation, losses, joint denoising, checkpoint
orchestration, and diagnostics. `MiniMaxH3VideoBackbone` owns the complete
single-stream tokenization, blocks, Action/State modules, modulation routing,
segmented attention, and output splitting.

Joint inference retains aligned Video and Action schedules. At every step the
single H3 backbone receives the current noisy Video and noisy Action together
with fixed Qwen, Keyframe, and Current State conditions, predicts both flows,
and advances both schedulers. No large-scale training starts as part of this
implementation task.

## D17: validation and server acceptance

### Tier 1: tiny-model TDD

Tests use small hidden/layer counts but real production code. They cover:

- production 32-to-32 Action packing and `[B,32,7]` output;
- exact State/H3/Action modulation routing and unchanged stock AdaLN shape;
- Action AdaLN zero initialization and trainability;
- aligned shift-12/shift-5 timesteps from one scheduler-base `base_u`;
- Action RoPE on/off and continuous H3 clock;
- noisy-Action equality with `scheduler.add_noise(...)` and inequality with
  clean future Action;
- schema-4 strict round-trip and all rejection paths;
- unchanged VAE/condition cache contracts.

Visibility tests use deterministic forward and single-variable perturbations:

```text
Change Action only:
Video output unchanged exactly
State output unchanged exactly

Change State only:
Video output unchanged exactly
Action output changes

Change Video only:
State output changes
Action output changes

Change a later Action_j:
an earlier Action_i output changes
```

Gate-open test fixtures are used for influence probes so strict cold-start gates
do not trivially hide valid attention paths.

### Tier 2: tiny CUDA smoke

Tiny CUDA tests cover BF16, gradient checkpointing, batch/padding, the two-phase
gradient contract, Action-gate mean/max statistics, and a separate total-loss
LoRA backward.

### Tier 3: full-size server audit

On `starlight-pytorch`, the audit reports:

- strict official H3 shard loading and exact required-key coverage;
- zero remaining meta tensors;
- dtype and trainable/frozen audits;
- total, frozen H3, LoRA, and Scheme-B parameter counts;
- separate counts for Action AdaLN, State encoder, Action input, Action output
  norm, and Action output head;
- direct reads of existing `5a56aac` VAE and condition cache samples;
- an attempted full-size no-grad load/forward within available resources.

If full-size forward OOMs, report GPU model, allocated/reserved memory, failure
location, sequence geometry, and dtype. The audit does not require full
optimizer or backward success on two H100s.

## Required delivery

Before any production training, deliver:

1. Git commits and diff.
2. Modified-file list and source locations for every design decision.
3. Exact parameter and dtype/meta reports.
4. Trainable/frozen audit.
5. Tiny unit-test results.
6. Tiny CUDA and two-phase gradient reports.
7. Gate mean/max, visibility, leakage, and cache regression reports.
8. Full-size load/forward result or explicit OOM evidence.
9. Every unresolved issue discovered during implementation.

## Out of scope

- Scheme A runtime compatibility inside this branch.
- Scheme A checkpoint migration.
- Low-rank, shared, or reduced Action AdaLN.
- Training H3 base Attention, MLP, stock AdaLN, time embedder, or Video paths.
- Causal Action attention.
- Action-to-Video, State-to-Video, or Action-to-State visibility.
- Dataset, processor, cache, or evaluation changes.
- Large-scale training before review of the implementation audit.
