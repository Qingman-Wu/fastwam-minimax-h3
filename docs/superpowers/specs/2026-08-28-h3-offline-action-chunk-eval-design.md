# FastWAM-H3 离线 Action Chunk 预测评测设计

> 状态：代码、强 provenance 门禁与两次单卡 GPU initialization smoke 已验证；双卡一致性和 formal 评测尚待验证。
>
> 日期：2026-08-28
>
> 训练代码基线：`2a2a90bcbf7b9f7c9262be9b44948618f2c68005`

## 1. 目标与北极星关联

本评测直接服务 **B3：action-following**。它回答的问题是：给定 LIBERO 数据中的真实当前双视角观测、当前 proprio 和任务指令，FastWAM-H3 能否生成与数据中真实未来 32 步动作一致的 action chunk。

它也为后续两项评测提供基础：

- **B2：长交互闭环生成**：先证明单次 action chunk 推理和动作反归一化正确，再接 MuJoCo 闭环。
- **A2：交互合理性**：离线动作误差不是成功率，但能排除动作头没有学到控制信号、输出越界或 gripper 决策失真的情况。

本阶段不宣称解决 B2 或 A2。LIBERO 仿真成功率必须由后续闭环评测单独给出。

## 2. 本阶段的精确定义

评测名称：**H3 Offline Action-Chunk Prediction Eval v1**。

对每个固定 LIBERO 样本：

1. 使用数据集真实的首帧双视角图像作为当前观测。
2. 使用与训练一致、经过 min/max 归一化的 f0 proprio。
3. 从 schema-5 cache 读取“该精确首帧 + 该精确指令”的 post-Refiner H3 条件。
4. 使用固定 flow seed，通过 `FastWAMH3.infer_action()` 联合去噪一次。
5. 得到 `[32, 7]` 的归一化 action chunk。
6. 与同一样本的真实 `[32, 7]` action 比较。
7. 同时在归一化空间和反归一化后的 LIBERO 原始动作空间报告指标。

这里是 **offline/open-loop action-chunk evaluation**，不是 teacher forcing，也不是 simulator rollout：模型不会接收 ground-truth action，后续观测也不会由模型或仿真器继续反馈。

## 3. 为什么先做这一阶段

### 3.1 推荐方案：独立的 cache-backed 离线 evaluator

新建独立入口，加载训练数据、schema-5 条件、VAE、MiniMax-H3 和 Scheme-A checkpoint，固定样本与随机种子后调用 `infer_action()`。

优点：

- 与训练循环解耦，可针对任意 checkpoint 重复运行。
- 精确记录 checkpoint、cache、dataset stats、代码和样本清单指纹。
- 可以扩展到一 GPU smoke 和八 GPU 正式评测。
- 可以复用 Ego-WAM 的 worker、固定 seed、结果契约和失败隔离思想。

这是本设计采用的方案。

### 3.2 未采用：直接复用 `FastWAMTrainer.evaluate()`

现有 trainer 已经包含动作推理、mask、反归一化和 L1/L2 计算，这些逻辑值得复用；但它不适合作为正式入口：

- 每个 rank 只随机评一个样本。
- 样本由 `global_step + process_index` 决定，不能表达固定评测集。
- 输出与训练状态、Accelerate 和 SwanLab 日志耦合。
- 没有样本清单、cache audit、checkpoint SHA256 和逐任务聚合契约。

因此只复用其经过验证的反归一化顺序和 mask 语义，不直接调用 trainer 的评测函数。

### 3.3 暂不采用：立即照搬 Ego-WAM 的 MuJoCo 闭环

Ego-WAM 每一步都能直接使用当前仿真观测预测动作。当前 H3 的 schema-5 cache 却按“精确图像内容 + 指令”寻址；进入闭环后，第二次观测已经不是训练数据首帧，现有 cache 不会命中。

完整闭环需要在线 Qwen3-VL 条件编码、每步 VAE keyframe encode、MuJoCo 3.3.2 和动作执行协议。这是独立的阶段 B，不应隐式塞进本阶段。

## 4. 与现有评测的关系

三类评测必须分开报告：

| 层级 | 已有/计划入口 | 回答的问题 | 能否报告任务成功率 |
|---|---|---|---|
| C0 | `eval_h3_action_counterfactual.py` | 真实/zero/shuffled action 是否改变视频 denoising loss | 否 |
| P1 | 本文设计的 offline action evaluator | 当前观测下预测的 32 步动作是否接近真实动作 | 否 |
| C1 | 后续 H3 LIBERO closed-loop evaluator | 动作进入 MuJoCo 后是否完成任务 | 是 |

C0、P1 和 C1 的数字不得放进同一字段，也不得把 P1 的 action error 描述为 LIBERO success rate。

## 5. 权威代码与非权威资料

### 5.1 权威运行时

- 训练代码必须按 commit `2a2a90bcbf7b9f7c9262be9b44948618f2c68005` 理解。
- 新 evaluator 可以位于从该 commit 创建的评测分支，但必须在报告中同时记录：
  - `training_source_commit`
  - evaluator 当前 Git HEAD
  - dirty 状态
  - evaluator 文件 SHA256
- 训练后产生的未提交 docs、audit JSON 只能作为操作资料，不能改变 commit 中的运行时行为。
- 已知 `Action RoPE inv_freq` 在该 commit 中仍是 `nn.Parameter`、会进入 AdamW。本阶段只记录，不顺带修复。

### 5.2 Ego-WAM 的使用边界

Ego-WAM Exp44 套件用于参考协议和工程结构，不作为 H3 的 Python 运行环境或模型依赖。本阶段复用的思想是：

- 一张 GPU 一个模型 worker。
- 固定样本、固定 flow seed。
- launcher 写出不可变的 `EVAL_CONTRACT.txt`。
- 逐样本结果和总体汇总分开保存。
- 任一 worker 失败都使整次正式评测失败，不静默替换样本。

以下内容本阶段不使用：

- `egowam-libero-mj332` venv
- SenseNova-U1 权重
- Ego-WAM checkpoint
- LIBERO BDDL/init states/assets
- EGL/MuJoCo 渲染
- V-JEPA 权重或 cache

下载到服务器的 Ego-WAM 套件保持为只读参考，不运行其硬编码 `/root/wuqingman` 的恢复脚本。

## 6. 输入资产与硬门禁

### 6.1 必需资产

| 资产 | 用途 | 正式门禁 |
|---|---|---|
| FastWAM-H3 代码 | evaluator 和模型实现 | 训练基线必须是 `2a2a90b...` |
| MiniMax-H3 `FL2VA/` | H3 video expert、VAE | 模型索引引用的 shard 必须完整 |
| Action 初始化权重 | 构造模型后再加载 Scheme-A checkpoint | SHA256 必须写入报告 |
| Scheme-A checkpoint | 正式动作预测 | schema 3、正确 backbone、正整数 step |
| LIBERO-fastwam LeRobot 数据 | 图像、proprio、GT action、指令 | 四个数据目录身份必须记录 |
| schema-5 condition cache | post-Refiner H3 条件 | manifest schema 5 且 payload 校验通过 |
| 训练 dataset stats | min/max 归一化与反归一化 | 必须使用文件，不允许运行时重算 |
| 固定 sample manifest | 正式样本集合 | schema、数量、内容 SHA256 必须匹配 |

### 6.2 VAE cache 的边界

本阶段调用当前 commit 的 `infer_action()`；它内部要求 `load_vae=true`，并通过 VAE 的 `encode_keyframe_condition()` 在线编码当前首帧。当前 `infer()` 不接受 `clean_keyframe_latents` cache 参数。

因此：

- schema-5 condition cache 是本阶段必需输入。
- `h3_vae_cache/libero_2cam224_fp32_v3` **不是**本阶段 action sampler 的运行时输入。
- 小批 VAE cache 仍用于已有 C0 counterfactual/training-loss diagnostic，不能假装被 P1 使用。
- 本阶段不为了“使用上 VAE cache”而改动 commit 中的 `infer()` 接口。

### 6.3 dataset stats

评测必须显式设置 `data.train.pretrained_norm_stats`。禁止让 `RobotVideoDataset` 在 evaluator 启动时重新扫描 277,713 个 reference 计算统计量。

服务器上目前存在候选文件：

```text
$HOME/HDD_POOL/wuqingman/FastWAM-H3-action-eval/runs/dataset_stats.json
SHA256=120b3ca576927ed7df367be29dee1c11323c86335c186a0fbef07189f665a7de
```

它可用于 smoke。正式报告前必须将其 SHA256 与训练 run 实际使用/写出的 `dataset_stats.json` 对照；不一致时正式模式直接拒绝运行。checkpoint 当前不内嵌 stats，因此不能从 checkpoint 猜测。

### 6.4 cache 门禁

Smoke 模式只要求选中样本的 8 个 schema-5 payload 能严格加载，且所有张量有限。

Formal 模式额外要求：

- schema-5 全量 audit 报告必须是 schema 3，并明确记录完整 file/reference audit、dataset reference audit 和 strict getter 都已启用。
- audit 的 dataset length、expected count 和 audited count 都等于 `277713`。
- replacement/fetch/orphan/missing/foreign/file/reference error 必须全部为零。
- audit 中的绝对 cache 路径、schema-5 manifest fingerprint 与当前输入一致。
- audit 后重新计算的 cache inventory fingerprint 必须与当前目录一致。该 inventory 绑定文件名、类型、size 和 `mtime_ns`；payload 的严格读取由全量 audit 本身负责。
- sample manifest 中每个样本都能通过精确首帧和指令命中 cache。
- cache manifest、cache inventory、audit 文件 SHA256 写入运行契约和最终报告。

当前 8 条小 cache 只能产生 smoke 报告，不能标记为 formal。

## 7. 样本协议

### 7.1 Smoke manifest

第一版 smoke 使用当前已生成的 8 条 schema-5 reference。请求索引为 `0..7`，每条记录同时保存：

- requested dataset index
- dataset 返回的 resolved index
- instruction
- action/image/proprio padding mask
- condition cache 文件名和 payload SHA256
- normalized target action、proprio 与全部 padding mask 的 sample fingerprint

manifest 顶层还保存四套 LIBERO 数据的 identity fingerprint。identity 绑定每套数据的稳定目录名、拼接长度以及 `info.json`、`tasks.jsonl`、`episodes.jsonl`、`episodes_stats.jsonl` 的 SHA256，不绑定服务器绝对路径。

如果 production padding remap 导致 resolved index 与 requested index 不同，报告必须显式记录。任何随机异常替换都禁止发生。

### 7.2 Formal manifest v1

正式离线评测固定为：

- 4 个 suite：`libero_spatial`、`libero_object`、`libero_goal`、`libero_10`
- 每个 suite 10 个 task
- 每个 task 10 个样本
- 合计 400 个样本
- 每个样本运行 1 个固定 flow seed

选择算法必须可复现：

1. 扫描对应 task 的候选 reference。
2. 排除任意 action、image 或 proprio padding 的 reference。
3. 排除 schema-5 精确 cache 不存在或校验失败的 reference。
4. 对每个候选计算：

   ```text
   SHA256("fastwam-h3-action-eval-v1\0" + suite + "\0" + task + "\0" + dataset_index)
   ```

5. 每个 task 按 digest 升序取前 10 条。
6. 任一 task 少于 10 条时失败，不从其他 task 补齐。

正式 sample manifest 至少包含：

```json
{
  "schema_version": 1,
  "selection_protocol": "fastwam-h3-action-eval-v1",
  "dataset_stats_sha256": "sha256:0000000000000000000000000000000000000000000000000000000000000000",
  "condition_manifest_fingerprint": "sha256:0000000000000000000000000000000000000000000000000000000000000000",
  "dataset_fingerprint": "sha256:0000000000000000000000000000000000000000000000000000000000000000",
  "samples": [
    {
      "dataset_index": 0,
      "suite": "libero_spatial",
      "task": "put the black bowl on the plate",
      "condition_cache_key": "0000000000000000000000000000000000000000000000000000000000000000",
      "condition_cache_payload_sha256": "sha256:0000000000000000000000000000000000000000000000000000000000000000",
      "sample_fingerprint": "sha256:0000000000000000000000000000000000000000000000000000000000000000",
      "flow_seed": 3600
    }
  ]
}
```

上面的 `dataset_index=0` 和文本值只是 JSON 字段形状示例，不是正式清单内容。正式清单由确定性选择器一次生成、审查并提交；其整个文件 SHA256 还必须写入 evaluator 的 `PINNED_FORMAL_MANIFEST_SHA256`。在该常量仍为 `None` 时，代码会主动拒绝所有 formal 运行，避免任意 400 行清单被误标为正式结果。

### 7.3 flow seed

每个正式样本只运行一次联合去噪，seed 只由固定清单位置决定：

```text
flow_seed = 3600 + suite_id * 1_000_000 + task_id * 10_000 + sample_id * 100
```

其中 `suite_id`、`task_id`、`sample_id` 都由 manifest 中从零开始的稳定顺序定义。seed 不得依赖 GPU、rank、worker 数或运行顺序，因此一 GPU和八 GPU结果必须一致。

## 8. 模型推理协议

### 8.1 固定超参

```text
num_video_frames=5
action_horizon=32
action_dim=7
proprio_dim=8
num_inference_steps=10
video_fps=24.0
action_fps=192.0
video_sigma_shift=12.0
action_sigma_shift=5.0
keyframe_condition_strength=0.999
mixed_precision=bf16
load_text_encoder=false
load_vae=true
decode_video=false
rand_device=cpu
```

`action_fps=192` 来自 `24 * 32 / (5 - 1)`，与训练 task 配置一致。

### 8.2 单样本数据流

```text
LeRobot reference
  ├─ video[:, 0]              [3, 224, 448]，双相机水平拼接
  ├─ proprio[0]               [8]，min/max normalized
  ├─ action                   [32, 7]，min/max normalized
  ├─ action/proprio pad mask
  └─ instruction
          │
          ├─ exact first-frame + instruction → schema-5 prompt embeds/tags/mask
          │
          └─ input image → online H3 VAE keyframe encode
                              │
                              ▼
                FastWAMH3.infer_action()
                joint video/action denoising
                              │
                              ▼
                    predicted action [32, 7]
                              │
                ┌─────────────┴─────────────┐
                ▼                           ▼
        normalized metrics          inverse normalization
                                            │
                                            ▼
                                   raw LIBERO metrics
```

调用 `infer_action()` 时传入：

- `prompt=None`
- `input_image`
- `num_video_frames=5`
- `action_horizon=32`
- `proprio`
- `proprio_dim_is_pad`
- `prompt_embeds`
- `prompt_token_tags`
- `prompt_attention_mask`
- `num_inference_steps=10`
- `seed=flow_seed`
- `rand_device="cpu"`

不得传入 ground-truth action。模型返回值必须严格为有限的 `[32, 7]` tensor。

### 8.3 反归一化

反归一化必须复用 `FastWAMProcessor` 的对象和训练 stats，顺序与现有 trainer 一致：

1. 构造 batch：normalized action + normalized proprio。
2. `processor.action_state_merger.backward(batch)`。
3. `processor.normalizer.backward(batch)`。
4. 用 `action_state_merger.forward()` 恢复稳定的 `[1, 32, 7]` 比较布局。

禁止手写另一套 min/max 公式，避免 stepwise/global、ignored dimension 或未来 transform 配置产生分叉。

## 9. 指标定义

令预测动作是 `p[t,d]`，真实动作是 `y[t,d]`。

有效 mask：

```text
M[t,d] = not action_is_pad[t] and not action_dim_is_pad[d]
N = sum(M)
```

任一正式样本 `N=0` 时整次评测失败。

### 9.1 归一化空间主指标

```text
action_mae_normalized  = sum(M * abs(p-y)) / N
action_mse_normalized  = sum(M * (p-y)^2) / N
action_rmse_normalized = sqrt(action_mse_normalized)
```

这组指标用于跨 checkpoint 主比较，因为它与 Action Expert 的训练空间一致。

### 9.2 原始 LIBERO 动作空间指标

反归一化后用同一个 mask 计算：

```text
action_mae_raw
action_mse_raw
action_rmse_raw
```

同时按语义维度报告：

- translation：维度 `0:3`
- rotation：维度 `3:6`
- gripper：维度 `6`

每组分别输出 MAE、MSE、RMSE 和 support count。

### 9.3 方向一致率

方向一致率只对 raw action 的连续控制维度 `0..5` 计算。真实动作绝对值 `<=1e-6` 的元素不进入分母：

```text
direction_match = sign(pred_raw) == sign(gt_raw)
```

必须分别报告 translation、rotation 和合并后的 direction accuracy，以及各自 support count。预测值恰好为零、真实值非零时记为不一致。

### 9.4 gripper 指标

当前 stats 显示 raw gripper 范围是 `[0, 1]`。以 `0.5` 为阈值：

```text
gripper_class = raw_gripper >= 0.5
```

报告：

- gripper accuracy
- open accuracy
- close accuracy
- open/close 各自 support count

如果正式训练 stats 的 gripper 范围不是 `[0,1]`，evaluator 必须失败，不能静默沿用阈值。

### 9.5 越界与时域诊断

- `normalized_out_of_range_rate`：有效预测元素中超出 `[-1.0001, 1.0001]` 的比例。
- `non_finite_count`：必须为 0；大于 0 时失败。
- 每个 horizon step `t=0..31` 的 normalized MAE/MSE。
- 每个 action dimension `d=0..6` 的 normalized 和 raw MAE/MSE。

### 9.6 聚合规则

最终报告同时给出：

- pooled overall：按所有有效标量元素聚合。
- per-task：每个 task 独立聚合。
- macro-task：40 个 task 指标的算术平均，每个 task 权重相等。
- per-suite：每个 suite 独立聚合。

主 checkpoint 排序字段固定为 `macro_task.action_mae_normalized`，越小越好。其他字段是诊断，不在 v1 中组合成单一加权分数。

## 10. 并行与确定性

### 10.1 多 GPU

正式运行使用：

```text
torchrun --standalone --nproc_per_node=8
```

每个 local rank：

- 只绑定一张 `cuda:LOCAL_RANK`。
- 独立加载一份 H3 + VAE + Action Expert。
- 处理 `manifest_samples[rank::world_size]`。
- 不设置或调用 `torch.cuda.manual_seed_all()`。
- 每个样本在 `torch.random.fork_rng(devices=[local_device])` 中设置 CPU 和当前 CUDA device seed。

rank 数量发生变化时，单样本预测和最终指标必须不变。

### 10.2 结果合并

每个 rank 原子写入自己的临时结果 shard。全部 rank 成功并 barrier 后，由 rank 0：

1. 检查没有重复或缺失 dataset index。
2. 按 sample manifest 顺序排序。
3. 重新从逐元素 sufficient statistics 计算聚合值。
4. 原子写最终 JSON、CSV 和 contract。

不允许简单平均 rank mean，因为每个 rank 的有效 mask/support count 可能不同。

## 11. 运行模式

### 11.1 `initialization-smoke`

用途：只验证模型构造、cache 命中、VAE encode、joint denoising、指标和输出链路。

- 允许没有 Scheme-A 训练 checkpoint。
- 必须明确写 `initialization_only=true`。
- 只跑 8 条小 cache。
- 结果不得用于论文表格或 checkpoint 排名。

### 11.2 `checkpoint-smoke`

用途：在正式 checkpoint 到位后，用 8 条小 cache 验证 checkpoint 加载和推理。

- checkpoint 门禁全部开启。
- 允许 cache 为 partial。
- 报告写 `formal=false` 和 `formal_blockers=["partial_condition_cache", "smoke_sample_manifest"]`。

### 11.3 `formal`

用途：比较训练 checkpoint。

- 必须使用 400 条 formal manifest v1。
- 必须使用训练 dataset stats。
- 必须通过完整 schema-5 audit。
- 必须使用合法 Scheme-A schema-3 checkpoint。
- Git worktree 必须 clean。
- 任一门禁失败时不生成带 `formal=true` 的报告。

## 12. 输出契约

每次运行写入独立目录：

```text
artifacts/h3_action_prediction/<checkpoint_step>/<run_id>/
  EVAL_CONTRACT.txt
  report.json
  rows.csv
  predictions_rank00.pt
  predictions_rank01.pt
  ...
  worker_rank00.json
  worker_rank01.json
  ...
  logs/
```

### 12.1 `EVAL_CONTRACT.txt`

至少固定：

```text
evaluation=h3-offline-action-chunk-v1
mode=initialization-smoke
training_source_commit=2a2a90bcbf7b9f7c9262be9b44948618f2c68005
sample_manifest_sha256=<sha256>
dataset_fingerprint=<sha256>
dataset_stats_sha256=<sha256>
condition_manifest_fingerprint=<fingerprint>
condition_inventory_fingerprint=<fingerprint>
condition_audit_sha256=<sha256-or-None>
evaluator_commit=<commit>
evaluator_dirty=<true-or-false>
evaluator_sha256=<sha256>
evaluated_weights_kind=<action-initialization-or-scheme-a-checkpoint>
evaluated_weights_sha256=<sha256>
evaluated_weights_size_bytes=<bytes>
base_h3_fingerprint=<fingerprint>
num_samples=8
num_video_frames=5
action_horizon=32
num_inference_steps=10
flow_seed_protocol=h3-action-eval-v1
mixed_precision=bf16
load_text_encoder=false
load_vae=true
decode_video=false
model_initialization_seed=42
normalization=min/max-global
```

`mode` 的另外两个合法值是 `checkpoint-smoke` 和 `formal`。
Formal contract 对应的 `num_samples` 固定为 `400`。

### 12.2 `rows.csv`

一行对应一个 sample，至少包含：

- mode、checkpoint step
- requested/resolved dataset index、suite、task、flow seed
- condition cache key、payload SHA256、sample fingerprint
- non-finite count（必须为 0）
- normalized MAE/MSE/RMSE
- raw overall/translation/rotation/gripper MAE/MSE/RMSE
- direction accuracy 及 support
- gripper accuracy 及 support
- out-of-range rate
- inference wall time
- peak allocated/reserved GPU GiB

CSV 不嵌入完整动作数组。

### 12.3 prediction shard

每个 rank 的 `.pt` 保存：

- dataset indices
- requested/resolved dataset indices
- flow seeds
- suite、task、condition cache key/payload SHA256、sample fingerprint
- predicted normalized actions `[N,32,7]`
- target normalized actions `[N,32,7]`
- action masks

它用于重算指标和定位单样本问题。最终报告的可信指标必须能只依赖这些 shard 和 dataset stats 重新计算。

### 12.4 `report.json`

顶层结构固定为：

```json
{
  "schema_version": 1,
  "evaluation": "h3-offline-action-chunk-v1",
  "formal": false,
  "formal_blockers": [
    "initialization_only",
    "partial_condition_cache",
    "smoke_sample_manifest"
  ],
  "provenance": {},
  "contract": {},
  "checkpoint": {},
  "dataset": {},
  "condition_cache": {},
  "runtime": {},
  "summary": {
    "non_finite_count": 0,
    "pooled_overall": {},
    "macro_task": {},
    "by_suite": {},
    "by_task": {},
    "by_horizon": {},
    "by_dimension": {}
  }
}
```

所有浮点结果必须有限；JSON 中不允许 `NaN` 或 `Infinity`。

## 13. 错误处理与禁止行为

以下情况必须立即失败：

- checkpoint 不存在、schema/backbone/step 不合法或配置不匹配。
- sample manifest、dataset stats、cache manifest 的 SHA/fingerprint 不匹配。
- cache miss、payload checksum 错误或 schema 不是 5。
- dataset 返回随机替代样本。
- prediction/target 不是 `[32,7]`。
- prediction 或指标包含 NaN/Inf。
- action/proprio dimension 与配置不一致。
- formal 模式使用 partial cache 或 smoke manifest。
- formal 模式 Git dirty。
- rank shard 重复、缺失或与 manifest 顺序不一致。

明确禁止：

- cache miss 后在线运行 Qwen 并继续正式评测。
- 样本加载失败后换随机 index。
- 为了让指标好看而 clip 预测动作后再算主指标。
- 把 padding 元素计入误差。
- 将不同 dataset stats 下的 checkpoint 指标直接比较。
- 将 initialization smoke 输出描述成训练 checkpoint 结果。

## 14. 预计实现边界

设计批准后，实施计划应限制在以下职责：

- 独立 evaluator：加载门禁、单样本推理、指标、分布式合并和报告。
- 薄 launcher：组装服务器路径、写 contract、调用 torchrun。
- sample manifest 生成器：确定性选择 400 条正式 reference。
- 单元测试：纯 CPU 测试指标、mask、seed、门禁、合并和原子输出。
- GPU smoke：服务器一张 A800 上跑 8 条 cache。
- 多 GPU parity：至少用 1 GPU 与 2 GPU 对同一小 manifest 验证完全相同的逐样本指标。

本阶段不修改：

- H3 训练 loss
- `FastWAMH3.infer()` 算法
- scheduler
- Action RoPE 参数定义
- cache schema/provenance
- LIBERO 仿真环境
- Ego-WAM 代码或 venv

## 15. 验收标准

实现完成必须同时满足：

1. CPU 单元测试覆盖指标公式、padding mask、反归一化接口、formal 门禁、seed 独立于 rank、结果合并和非有限数拒绝。
2. 现有 H3 contract/audit/precompute/trainer/counterfactual 测试继续通过。
3. 8 条 initialization smoke 在 A800 上完成并生成合法 contract、JSON、CSV 和 prediction shard。
4. 拿到训练 checkpoint 后，8 条 checkpoint smoke 完成，checkpoint metadata 和 SHA256 正确。
5. 同一小 manifest 的 1-GPU 与 2-GPU运行具有相同逐样本预测/指标；允许 wall time 和显存字段不同。
6. 未取得训练 checkpoint、全量 cache audit 和训练 stats 三项证据前，系统不可能写出 `formal=true`。
7. 最终报告明确标注这只是离线 action-chunk 指标，不是 LIBERO simulator success rate。

## 16. 服务器资产映射

当前服务器建议使用 HDD 池路径，不向已满的 `/HOME` 默认 cache 写数据：

```text
H3_ROOT=$HOME/HDD_POOL/wuqingman
代码工作树=$H3_ROOT/FastWAM-H3-action-eval
权威只读基线=$H3_ROOT/FastWAM-H3-scheme-a-verify
MiniMax-H3=$H3_ROOT/models/MiniMax-H3/FL2VA
Action 初始化权重=$H3_ROOT/FastWAM-H3-scheme-a-verify/checkpoints/H3ActionDiT_video_interp_1024hdim.pt
LIBERO 数据=$H3_ROOT/FastWAM/data/libero_mujoco3.3.2
schema-5 小 cache=$H3_ROOT/h3_action_eval_cache/condition_schema5
现有 VAE 小 cache=$H3_ROOT/h3_action_eval_cache/vae_fp32_v3
评测输出=$H3_ROOT/h3_action_eval_artifacts/action_prediction
Ego-WAM 参考代码=$H3_ROOT/Ego-WAM-reference/Ego-WAM-exp36-eval
```

当前 Action 初始化权重已核验：大小 `4827088347` bytes，SHA256 为
`6b0a3de516f67bc2d1c1e92712ead856c68b4cdaa067f78667dbacbc357230e6`。

运行前继续设置：

```bash
export XDG_CACHE_HOME="$H3_ROOT/.cache"
export HF_HOME="$H3_ROOT/.cache/huggingface"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
```

H3 evaluator 不使用 Ego-WAM 的 `/root/wuqingman` 固定路径，也不运行 `restore_exp44_eval.sh`。

## 17. 后续阶段 B 的明确接口

P1 通过后再设计 H3 LIBERO closed-loop evaluator。阶段 B 可以复用本文的：

- checkpoint/provenance/stats 门禁
- action 反归一化
- worker manager
- seed 与结果契约
- gripper 语义检查

阶段 B 需要新增而本文不解决的部分：

- MuJoCo 3.3.2 / LIBERO BDDL/init states/assets
- agentview + wrist observation 到 H3 双视角输入的精确图像变换
- 每次新观测的在线 Qwen3-VL 条件编码或经验证的替代条件策略
- 每次新观测的 VAE keyframe encode
- action chunk 的执行 horizon
- success、timeout、failure video 和任务级统计

只有阶段 B 才能给出正式 LIBERO task success rate。

## 18. 已实现入口与服务器运行方法

实现文件：

- `scripts/build_h3_action_eval_manifest.py`：生成 8 条 smoke 或 400 条 formal 固定样本清单。
- `scripts/eval_h3_action_prediction.py`：Hydra/torchrun evaluator；一张 GPU 一个进程。
- `scripts/eval_h3_action_prediction_libero.sh`：服务器 launcher 和输入路径门禁。
- `src/fastwam/evaluation/h3_action_prediction.py`：CPU 可测的指标、反归一化、manifest、正式门禁、shard 合并与报告逻辑。
- `tests/test_h3_action_prediction_eval.py`：对应的回归测试。

### 18.1 先生成 8 条 smoke manifest

下面命令只读取 LIBERO 的索引 `0..7` 和已经生成的 8 条 schema-5 cache，不需要全量 200G cache：

```bash
export H3_ROOT="$HOME/HDD_POOL/wuqingman"
export REPO_DIR="$H3_ROOT/FastWAM-H3-action-eval"
export PYTHON_BIN="$H3_ROOT/.venv-fastwam/bin/python"
export CONDITION_CACHE="$H3_ROOT/h3_action_eval_cache/condition_schema5"
export DATASET_STATS="$REPO_DIR/runs/dataset_stats.json"
export SAMPLE_MANIFEST="$H3_ROOT/h3_action_eval_artifacts/manifests/smoke_schema5_8_bound_20260829.json"
export LIBERO_ROOT="$H3_ROOT/FastWAM/data/libero_mujoco3.3.2"

export PYTHONPATH="$H3_ROOT/.deps-h3-test:$H3_ROOT/.deps-transformers-4.57.6:$H3_ROOT/.venv-fastwam/lib/python3.11/site-packages:$REPO_DIR/src:$REPO_DIR"
export XDG_CACHE_HOME="$H3_ROOT/.cache"
export HF_HOME="$XDG_CACHE_HOME/huggingface"
export HF_DATASETS_CACHE="$HF_HOME/datasets"

cd "$REPO_DIR"
"$PYTHON_BIN" scripts/build_h3_action_eval_manifest.py \
  task=libero_h3_uncond_2cam224_1e-4 \
  "data.train.dataset_dirs=[$LIBERO_ROOT/libero_spatial_no_noops_lerobot,$LIBERO_ROOT/libero_object_no_noops_lerobot,$LIBERO_ROOT/libero_goal_no_noops_lerobot,$LIBERO_ROOT/libero_10_no_noops_lerobot]" \
  "+data.train.pretrained_norm_stats=$DATASET_STATS" \
  "data.train.h3_condition_cache_dir=$CONDITION_CACHE" \
  +data.train.h3_vae_cache_dir=null \
  data.train.skip_padding_as_possible=false \
  +action_eval_manifest.mode=smoke \
  "+action_eval_manifest.output_path=$SAMPLE_MANIFEST"
```

生成器会写入 dataset stats SHA256、四套 LIBERO metadata/length identity、condition manifest fingerprint，以及每条 cache key、cache payload SHA256、target/proprio/padding fingerprint 和 flow seed。任一 cache miss 或 padding 都直接失败，不换随机样本。

### 18.2 跑一张卡 initialization smoke

```bash
export H3_ROOT="$HOME/HDD_POOL/wuqingman"
export SAMPLE_MANIFEST="$H3_ROOT/h3_action_eval_artifacts/manifests/smoke_schema5_8_bound_20260829.json"
export CONDITION_CACHE="$H3_ROOT/h3_action_eval_cache/condition_schema5"
export DATASET_STATS="$H3_ROOT/FastWAM-H3-action-eval/runs/dataset_stats.json"
export MODE=initialization-smoke
export GPU_IDS=0

bash "$H3_ROOT/FastWAM-H3-action-eval/scripts/eval_h3_action_prediction_libero.sh"
```

这一步使用 Action 初始化权重，不加载训练 checkpoint。输出必须带：

```text
formal=false
formal_blockers=[initialization_only, partial_condition_cache, smoke_sample_manifest]
```

它只能证明模型构造、schema-5 cache、在线 VAE keyframe encode、联合去噪、反归一化、指标和报告链路可运行，不能用于 checkpoint 排名。

### 18.3 跑两张卡并检查并行一致性

```bash
export GPU_IDS=0,1
export OUTPUT_DIR="$H3_ROOT/h3_action_eval_artifacts/action_prediction/initialization/two_gpu_$(date +%Y%m%d-%H%M%S)"
bash "$H3_ROOT/FastWAM-H3-action-eval/scripts/eval_h3_action_prediction_libero.sh"
```

必须与一张卡使用同一个 `SAMPLE_MANIFEST`。逐样本 prediction、target、mask 和 flow seed 应完全一致；wall time 和显存字段不参与一致性判断。

### 18.4 checkpoint smoke 与 formal 的额外输入

训练 checkpoint 到位后：

```bash
export MODE=checkpoint-smoke
export CHECKPOINT=/绝对路径/step_100000.pt
export GPU_IDS=0
bash "$H3_ROOT/FastWAM-H3-action-eval/scripts/eval_h3_action_prediction_libero.sh"
```

`formal` 还必须同时提供 400 条 manifest、完整 schema-5 cache、全量 audit 和训练时 stats 的明确 SHA256：

```bash
export MODE=formal
export CHECKPOINT=/绝对路径/合法的schema3-checkpoint.pt
export SAMPLE_MANIFEST=/绝对路径/formal_400.json
export CONDITION_CACHE=/绝对路径/全量schema5-cache
export CONDITION_AUDIT=/绝对路径/全量audit.json
export TRAINING_DATASET_STATS_SHA256=sha256:<训练stats的64位小写hex>
export GPU_IDS=0,1,2,3,4,5,6,7
bash "$H3_ROOT/FastWAM-H3-action-eval/scripts/eval_h3_action_prediction_libero.sh"
```

当前服务器尚缺合法的已训练 Scheme-A checkpoint、全量 cache audit 和已审查/提交/在代码中 pin SHA256 的 formal manifest，因此现在不能产生 `formal=true` 报告。代码中的 pinned SHA 当前故意为 `None`，即使临时提供任意 400 行文件也会被拒绝。

### 18.5 输出解释

`report.json` 给出 pooled、macro-task、per-suite、per-task、per-horizon 和 per-dimension 指标；主比较字段是 `summary.macro_task.action_mae_normalized`，`summary.non_finite_count` 必须为 0。`rows.csv` 是逐样本诊断，`predictions_rankXX.pt` 保存可重算指标的张量。输出目录必须是新目录或空目录，已有文件时 evaluator 拒绝运行，防止 shard/report 混写。

这些数值是离线 action chunk 误差，不是 LIBERO 仿真成功率。

### 18.6 2026-08-29 实测证据

在当前只暴露一张 `NVIDIA A800 80GB PCIe` 的 Pod 上完成：

- 最终项目测试：`256 passed, 1 warning`。warning 是已有的 `pynvml` 弃用提示。直接从仓库根运行 pytest 还会收集 vendored RoboTwin 测试，并因本环境没有与 H3 评测无关的 `sapien/gpt_agent` 在 collection 阶段失败；权威命令是 `pytest tests -q`。
- 强绑定 smoke manifest：`$H3_ROOT/h3_action_eval_artifacts/manifests/smoke_schema5_8_bound_20260829.json`。
- manifest SHA256：`sha256:a3ae14e33bf726702a25665aa57e181984462bb9d1fc5f8d42b1717bf50c0353`。
- dataset fingerprint：`sha256:68df21906ce91cc22412aa4a30426b2cdfe1119609b49f01dfd1f1aee19e7925`。
- stats SHA256：`sha256:120b3ca576927ed7df367be29dee1c11323c86335c186a0fbef07189f665a7de`。
- condition fingerprint：`sha256:0813fe0db41983a36dc4d3de1cebbca230f704acc1687c9615c6e94ec3f15bbb`。
- 强绑定单卡运行 A：`$H3_ROOT/h3_action_eval_artifacts/action_prediction/initialization/bound_a_20260829_1022`。
- 强绑定单卡运行 B：`$H3_ROOT/h3_action_eval_artifacts/action_prediction/initialization/bound_b_20260829_1028`。
- A/B 的 requested/resolved indices、flow seeds、normalized/raw prediction、target、mask、cache key、cache payload SHA 和 sample fingerprint 精确相同；`max_prediction_abs_diff=0.0`。
- A/B 的 contract fingerprint 不相同是预期行为：两轮之间 evaluator 增加了顶层 `non_finite_count`，契约中的 evaluator SHA256 正确捕获了该代码变化。
- 每次输出 8 行 CSV 和 `[8,32,7]` prediction/target/mask shard，所有数值有限。
- 报告正确写为 `formal=false`，blockers 是 `initialization_only`、`partial_condition_cache`、`smoke_sample_manifest`。

实测同时发现并修复了两个只在迁移服务器上暴露的问题：

1. venv 的 Python prefix 仍指向旧机器。launcher 现在根据 `PYTHON_BIN` 的真实目标设置 `PYTHONHOME`。
2. initialization smoke 在模型构造前未固定 RNG，随机 H3 LoRA 初值导致相同 flow seed 仍跨运行变化。evaluator 现在在模型构造前固定 `model_initialization_seed=42`，并继续为每条样本只设置 CPU 和当前 GPU seed。

TorchCodec 因当前 FFmpeg ABI 不匹配会警告并回退到 torchvision/PyAV；8 条严格样本均成功读取。当前 Pod 没有第二张可见 GPU，因此真实 `world_size=2` parity 尚未执行，不能写成已通过。
