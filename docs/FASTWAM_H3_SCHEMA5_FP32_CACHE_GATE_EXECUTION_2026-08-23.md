# FastWAM-H3 Schema-5、FP32 边界与生产 Gate 执行记录

日期：2026-08-23  
仓库：`/root/wuqingman/FastWAM-H3-scheme-a-verify`  
记录起点：2026-08-23 01:02（UTC+8）  
当前更新时间：2026-08-23 14:10（UTC+8）  
基线提交：`2ce5285 Fix H3 cache-only training lifecycle`  
状态：工作区未提交、未推送；schema-5 转换完成；严格全量 audit 正在运行；正式 100k 尚未启动

## 1. 本文范围

本文只记录用户在 2026-08-23 01:02 发出以下授权后发生的全部工作：

> 按照计划逐步执行，得到完整、正确的 cache，再做 smoke test，再启动大规模训练；执行细节由 agent 自主决定，并每隔一小时监督。

本轮工作的直接触发点是 reviewer 对 schema-4 和 BF16 边界提出的 P0
阻断项。此前的数值对齐、七类官方 parity、RMSNorm 修复及 schema-4
重建历史记录在：

- `docs/FASTWAM_H3_POST_REVIEW_REMEDIATION_PARITY_AND_CACHE_REBUILD_2026-08-23.md`

本文不把“计划执行中”写成“已经通过”。所有状态严格区分为：

- 已实现；
- 已测试；
- 已生成；
- 正在审计；
- 尚未放行。

## 2. 起点时的阻断项

### 2.1 schema-4 无法证明 payload 属于当前代码

schema-4 manifest 虽然记录了部分 checkpoint 和 Refiner 信息，但不足以把
payload 与以下内容不可分割地绑定：

- 当前 Qwen schema-3 manifest；
- 当前 Qwen encoder/presentation 实现；
- 当前 TokenRefiner 实现；
- 当前 Refiner 权重文件集合；
- payload 文件名和逻辑 cache key；
- source Qwen tensor 的真实内容；
- payload 中所有 metadata 与 tensor 的联合 checksum。

因此，RMSNorm 数值实现改变后，旧 schema-4 文件可能继续通过旧 loader。
这会让旧结果与新结果混入同一目录。该风险不能通过“只升级 manifest”
安全消除。

### 2.2 video/keyframe latent 过早转 BF16

训练与推理路径会在进入 `video_patch_proj` 之前把 video/keyframe latent
转成 `self.torch_dtype`。生产 dtype 为 BF16，因此 FP32 VAE latent 会提前
损失精度。

官方执行契约要求：

- video latent：FP32 到 video patch projection；
- keyframe latent：FP32 到 video patch projection；
- video patch projection：关闭 autocast，以 FP32 计算；
- projection 输出：再转到 transformer hidden dtype；
- Action 路径：继续 BF16。

### 2.3 VAE cache 的严格性仍不足

旧 VAE cache loader 主要验证 checksum 和少量 dtype，没有完整验证：

- channel 必须为 24；
- keyframe temporal 必须为 1；
- video posterior moments temporal 必须满足 `5 + 17k` 的 VAE 契约；
- latent spatial shape 必须与输入视频及 16 倍下采样关系一致；
- tensor 必须 finite；
- strict-skip 必须拒绝截断或不可反序列化文件。

### 2.4 生产 gate 尚未完成

启动 100k 前仍需依次完成：

1. schema-5 实现与回归测试；
2. 完整官方 video-only forward parity；
3. schema-5 单样本 direct Qwen+Refiner parity；
4. 全量 schema-3 到 schema-5 转换；
5. 全量文件与 277,713 个训练 reference 的严格 audit；
6. cache-only B=2 optimizer step；
7. 正式配置切换；
8. 文档、commit、push 和外部 AI 复审；
9. 复审通过后的 canary/正式训练。

## 3. schema-5 condition cache

### 3.1 版本与文件名

修改文件：

- `src/fastwam/datasets/h3_condition_cache.py`

新常量：

- `H3_REFINED_CACHE_SCHEMA_VERSION = 5`
- `H3_REFINED_CACHE_SUFFIX = ".h3-post-refiner-v5.pt"`
- schema-5 cache implementation signature；
- schema-5 Refiner implementation signature；
- 允许的 source mode 集合。

loader 明确接受 schema-3 Qwen cache 和 schema-5 post-Refiner cache，并拒绝
schema-4。schema-4 不再存在“兼容加载”或“原地升级”路径。

### 3.2 canonical manifest fingerprint

新增 canonical JSON SHA-256：

- key 排序；
- 紧凑 JSON 序列化；
- domain separation；
- 对输入长度显式 framing；
- 不依赖字典插入顺序或普通字符串拼接。

schema-5 manifest identity 包含：

- schema version；
- refined embedding width/dtype；
- token-tag dtype；
- source schema-3 manifest；
- source manifest fingerprint；
- Qwen checkpoint fingerprint；
- processor fingerprint；
- Qwen encoder signature；
- Qwen presentation signature；
- Qwen weight-shard stat signature；
- Refiner checkpoint fingerprint；
- Refiner artifact stat signature；
- Refiner implementation signature；
- cache implementation signature。

`h3_refined_manifest_fingerprint()` 对上述身份对象计算 canonical digest。
该 fingerprint 参与每个 cache key 和 payload checksum。

### 3.3 schema-5 cache key

schema-5 文件名不再直接复用 schema-3 key。新 key 由以下内容派生：

- source schema-3 cache key；
- schema-5 manifest fingerprint；
- 独立 domain tag 和长度 framing。

结果是：

```text
<schema5-cache-key>.h3-post-refiner-v5.pt
```

只要 Qwen、processor、Refiner、实现签名或 manifest identity 改变，目标 key
就会改变，不会与旧 payload 共用文件名。

### 3.4 source tensor digest

新增 `h3_condition_tensor_digest()`。digest 覆盖：

- tensor 名称/domain；
- dtype；
- shape；
- contiguous logical tensor bytes；
- `prompt_embeds`；
- `prompt_token_tags`。

这使 schema-5 payload 不仅绑定 source 文件名，还绑定该 source 文件中实际
Qwen rows 的内容。

### 3.5 payload checksum 与 filename binding

新增 `h3_refined_payload_digest()` 和
`save_h3_refined_condition_cache_file()`。

schema-5 payload 保存并验证：

- `schema_version`；
- `cache_key`；
- 实际 filename；
- `source_mode`；
- `source_cache_key`；
- `source_filename`；
- `source_tensor_sha256`；
- manifest fingerprint；
- Qwen fingerprints/signatures；
- Refiner fingerprint/signatures；
- cache implementation signature；
- `prompt_embeds`；
- `prompt_token_tags`；
- canonical payload SHA-256。

loader 会重新派生 expected key 和 expected filename，并重新计算 payload
digest。metadata 或 tensor 的任一位变化都会使加载失败。

### 3.6 manifest 初始化的不可变性

新增：

- `build_h3_refined_cache_manifest()`；
- `initialize_h3_refined_condition_cache()`。

初始化规则：

- rank 0 原子写 manifest；
- 其他 rank 在 barrier 后读取；
- 已存在且完全相同的 manifest 可复用；
- 已存在但 identity 不同的 manifest 直接失败；
- 目录中已有 refined payload 时禁止换 manifest；
- schema-4 payload 不允许混入 schema-5 目录。

## 4. 多卡 cache pipeline 修复

### 4.1 schema-3 converter

修改：

- `scripts/convert_h3_post_refiner_cache.py`

主要变化：

- 输出固定为 schema-5；
- source manifest 必须通过 schema-3 loader 校验；
- manifest 由统一 builder 生成；
- rank 0 原子初始化，之后同步；
- 输出路径通过 `h3_refined_cache_key()` 派生；
- source payload 使用严格 loader；
- refined payload 使用统一严格 saver；
- skip 不再只检查文件存在，而是完整加载和验证；
- payload 保存 source mode、source filename 和 source tensor digest；
- 删除脚本内重复的弱 digest/save 实现。

### 4.2 complete generator

修改：

- `scripts/precompute_h3_post_refiner_complete.py`

主要变化：

- 只允许 schema-5 输出目录；
- 初始化后同步 manifest；
- rank 0 清理 stale lock；
- 每个输出使用 O_EXCL lock，防止多个 rank 重复写；
- 已存在文件必须严格加载成功才可 skip；
- source schema-3 存在时复用 Qwen rows；
- source 不存在时才 direct Qwen encode；
- 所有输出统一调用 schema-5 saver；
- `finally` 中释放 lock；
- 不再使用会因 rank 工作量不均而超时的 final barrier。

### 4.3 audit

修改：

- `scripts/audit_h3_condition_cache.py`

新增/修复：

- schema-5 suffix；
- schema-5 manifest loader；
- 每个 unique payload 的严格校验；
- dataset reference 严格检查；
- legacy schema-4/其他 refined 文件计入 `foreign_cache_files`；
- `foreign_cache_files` 非空时 audit 失败；
- report schema 升级为 3；
- replacement、strict lower fetch error、sample count、row histogram 和 B=2
  memory gate 继续作为正式 gate。

### 4.4 禁止 manifest-only upgrade

修改：

- `scripts/upgrade_h3_post_refiner_manifest.py`

旧脚本原意是升级 schema-4 manifest 而不重写 payload。该做法无法把旧
payload 与当前实现安全绑定。

现在脚本固定抛出 `RuntimeError`，说明：

- schema-4 不能通过 manifest-only 方式升级；
- 必须从 schema-3 Qwen cache 转换到新的 schema-5 目录；
- 旧目录不能作为生产 cache。

## 5. FP32 video/keyframe 边界

### 5.1 训练路径

修改：

- `src/fastwam/models/minimax_h3/fastwam.py`

`training_loss()` 现在保证：

- sampled video posterior 转 FP32；
- keyframe latent 转 FP32；
- video noise 为 FP32；
- keyframe noise 为 FP32；
- noisy video/keyframe latent 在进入 patch projection 前保持 FP32；
- action latent/noise 继续使用模型 BF16 dtype。

测试还明确检查 noisy video tensor 不是一次 BF16 rounding 后再伪装成
FP32，从而避免只检查 dtype、但数值已损失的假阳性。

### 5.2 推理路径

`prepare_noise()` 新增显式 dtype 参数：

- keyframe noise：FP32；
- video latent noise：FP32；
- action latent noise：BF16。

这保持推理和训练的 precision boundary 一致。

### 5.3 video patch projection

修改：

- `src/fastwam/models/minimax_h3/video_dit.py`

`project_video_patches()` 在 patch projection 周围显式使用：

```python
torch.autocast(device_type=patches.device.type, enabled=False)
```

输入和 projection 计算保持 FP32。projection 结束后才转换到
`condition_proj.weight.dtype`。

`forward_joint()` 先拼接 keyframe/target video patches，再做一次统一
projection，随后按 token 数拆分。这避免两个调用之间出现不同的 autocast
或 GEMM 路径。

Action projection 路径没有改成 FP32。

## 6. VAE cache 严格性

### 6.1 implementation signature

修改：

- `src/fastwam/datasets/h3_vae_cache.py`

VAE implementation signature 升级为：

```text
fastwam-h3-vae-fp32-v3
```

因此旧实现生成的 payload 不会被当前 manifest 静默接受。

### 6.2 shape/dtype/finite contract

新增 `_expected_h3_vae_shapes()` 和 `_validate_h3_vae_tensors()`。

保存和加载都要求：

- 输入 video 维度合法；
- H/W 可满足 VAE 下采样；
- keyframe latent 为 24 channel、T=1；
- posterior mean/logvar 为 24 channel；
- posterior temporal 与输入的 `5 + 17k` 契约一致；
- latent H/W 与 16 倍空间下采样一致；
- keyframe、mean、logvar dtype 均为 FP32；
- 所有 tensor finite。

### 6.3 strict-skip

修改：

- `scripts/precompute_h3_vae_cache.py`

新增 `_existing_cache_is_valid()`：

- 文件存在不再等于有效；
- 必须通过 manifest、shape、dtype、finite 和 checksum 全部验证；
- corrupt、truncated、pickle/EOF 错误会触发重建；
- 不会把坏文件当成已完成。

同时移除 distributed process-group/barrier。VAE precompute 只依赖环境 rank
sharding 和原子文件操作，避免单 rank 异常后其余 rank 永久阻塞。

## 7. 生命周期和 cache-only 回归

修改：

- `src/fastwam/models/minimax_h3/fastwam.py`
- `tests/models/minimax_h3/test_training_contract.py`
- `tests/test_trainer_h3_eval.py`

`FastWAMH3.train()` 不再无条件执行 `self.vae.eval()`。当
`load_vae=false`、`self.vae is None` 时，cache-only 模式可正常调用：

- `model.train()`；
- `model.eval()`；
- trainer 的 DiT-only train-mode 初始化。

周期 eval 与 `load_vae=false` 的不兼容仍在 trainer 初始化期 fail-fast，
不会训练到中途才崩溃。

## 8. 新增和加强的测试

### 8.1 condition cache

修改：

- `tests/models/minimax_h3/test_condition_cache.py`

覆盖：

- schema-5 manifest fingerprint 稳定性；
- cache key 与 manifest 绑定；
- filename 与 key 绑定；
- source filename/source mode 绑定；
- source Qwen tensor digest；
- metadata tamper；
- payload tensor tamper；
- manifest mismatch；
- implementation signature mismatch；
- schema-4 拒绝；
- foreign payload 拒绝；
- 严格 round trip。

### 8.2 dtype contract

修改：

- `tests/models/minimax_h3/test_training_contract.py`
- `tests/models/minimax_h3/test_inference_contract.py`
- `tests/models/minimax_h3/test_conditioning.py`

覆盖：

- BF16 训练中 video/keyframe 仍为 FP32；
- BF16 训练中 Action 仍为 BF16；
- BF16 推理中 video/keyframe noise 为 FP32；
- BF16 推理中 Action noise 为 BF16；
- autocast 环境下 `video_patch_proj` pre-hook 实际看到 FP32；
- FP32 数值不是 BF16 round-trip 的结果。

### 8.3 VAE contract

修改/新增：

- `tests/models/minimax_h3/test_vae_cache.py`
- `tests/test_precompute_h3_vae_cache.py`

覆盖错误：

- keyframe channel；
- keyframe temporal；
- posterior channel；
- posterior temporal；
- latent spatial shape；
- non-finite tensor；
- corrupt/truncated payload；
- strict-skip 的接受与拒绝。

### 8.4 exact 50-block gate

修改：

- `scripts/verify_h3_50block_official_parity.py`

默认阈值从允许近似误差改为 exact gate：

- `max_abs_diff = 0.0`；
- `max_relative_rms = 0.0`；
- `min_cosine = 0.999999`。

任何 block 或 final velocity 出现非零 absolute/relative 差异都会失败。

## 9. 完整官方 video-only forward parity

新增：

- `scripts/verify_h3_video_forward_official_parity.py`

目的不是再次验证单个 helper，而是比较：

- pinned Diffusers `MiniMaxH3Transformer3DModel` 的 video-only forward；
- FastWAM H3 video forward；
- 相同真实 checkpoint；
- 相同 synthetic video/keyframe latent；
- 相同 timestep；
- 相同 text condition；
- 相同 RoPE/AdaLN/block/final-head 执行。

实现内容包括：

- 官方 patchify 复现；
- local checkpoint 到官方模块的完整权重映射；
- 官方 QKV fuse；
- 官方 native attention backend；
- FP32 `proj_in`、time embedder、`proj_out`；
- audio projection dtype 对齐，尽管 video-only 不使用 audio target；
- local/official patch projection 比较；
- local/official target velocity 比较。

调试中修复了两类测试脚本问题：

1. 官方模型中的 `audio_proj_in/audio_proj_out` 仍为 BF16，导致
   `Float x BFloat16` GEMM dtype 错误；已与其他 projection 一样转 FP32。
2. local final layer 错把 combined token indices 当 timestep indices，触发
   CUDA `srcIndex < srcSelectDimSize` assert；已改为正确的
   `timestep_indices.unsqueeze(0)`。

最终完整 video-only parity 通过。结合此前已经通过的：

- keyframe official helper；
- prefix posterior moments/sample；
- timestep/AdaLN；
- scheduler trajectory；
- synthetic single block；
- real-weight 50-block + final velocity；
- real-weight TokenRefiner；

官方 parity 链条已覆盖从输入 preparation 到最终 video velocity 的主要
数值路径。

## 10. 测试结果

本轮 schema-5、FP32、VAE、lifecycle 和 parity 修改后的 H3 回归集合：

```text
132 passed
```

同时完成：

- 修改脚本的 Python compile 检查；
- 修改文件 IDE lint 检查；
- 完整 video-only official parity；
- 50-block exact parity；
- 单样本 schema-5 direct Qwen+Refiner exact parity。

这里的 `132 passed` 不包含第三方 RoboTwin 因缺少 `sapien` 导致的全仓
collection 问题。该依赖问题与本轮 H3 修改无关。

## 11. schema-5 单样本 gate

### 11.1 生成命令

2026-08-23 09:07 执行：

```bash
CUDA_VISIBLE_DEVICES=0 \
PYTHONPATH="/root/wuqingman/.deps-transformers-4.57.6:src" \
"/root/wuqingman/.venv-fastwam/bin/python" \
scripts/convert_h3_post_refiner_cache.py \
  --source-dir data/h3_condition_cache/libero_2cam224 \
  --output-dir data/h3_condition_cache/libero_2cam224_post_refiner_v5 \
  --transformer-dir /root/wuqingman/models/MiniMax-H3/FL2VA/transformer \
  --batch-size 1 \
  --max-files 1
```

结果：

```text
POST_REFINER_CACHE_COMPLETE rank=0 written=1 skipped=0 assigned=1
exit_code=0
elapsed=74.461s
```

### 11.2 独立 direct parity 工具

新增：

- `scripts/verify_h3_post_refiner_cache_sample.py`

工具独立执行：

1. 严格加载 schema-3 source manifest；
2. 严格加载 schema-5 manifest；
3. 从 source key 和 schema-5 manifest 派生 refined key；
4. 严格加载 source 和 refined payload；
5. 重新计算 source tensor digest；
6. 加载真实 TokenRefiner；
7. 对 schema-3 Qwen rows 直接运行 Refiner；
8. 与 schema-5 payload 做 `atol=0, rtol=0` 比较；
9. token tags 也做 exact 比较。

结果：

```text
schema5_direct_qwen_refiner_parity=PASS
source=00014a497a8f5abb3c9e9bb3d1c437c140b7ff734970b5f3aabaf9567db0a384.h3-qwen-prenorm-layer50-v3.pt
refined=e3765df92b942c1300054bf0f2c9282dfee2dc0e82d96603be7a1bf0c4a53cae.h3-post-refiner-v5.pt
exit_code=0
elapsed=4.029s
```

## 12. schema-5 全量转换

### 12.1 命令

2026-08-23 09:09 执行：

```bash
PATH="/root/wuqingman/.venv-fastwam/bin:$PATH" \
PYTHONPATH="/root/wuqingman/.deps-transformers-4.57.6:src" \
torchrun --standalone --nproc_per_node=8 \
scripts/convert_h3_post_refiner_cache.py \
  --source-dir data/h3_condition_cache/libero_2cam224 \
  --output-dir data/h3_condition_cache/libero_2cam224_post_refiner_v5 \
  --transformer-dir /root/wuqingman/models/MiniMax-H3/FL2VA/transformer \
  --batch-size 128
```

### 12.2 结果

八个 rank 均成功退出：

```text
rank=0 written=11733 skipped=1 assigned=11734
rank=1 written=11733 skipped=0 assigned=11733
rank=2 written=11733 skipped=0 assigned=11733
rank=3 written=11733 skipped=0 assigned=11733
rank=4 written=11733 skipped=0 assigned=11733
rank=5 written=11733 skipped=0 assigned=11733
rank=6 written=11733 skipped=0 assigned=11733
rank=7 written=11733 skipped=0 assigned=11733
```

汇总：

- source schema-3 unique payload：93,865；
- 本次新写：93,864；
- 严格验证后 skip：1（上一节生成的单样本）；
- schema-5 目标总数：93,865；
- exit code：0；
- wall time：203.647 秒。

终端尾部出现的 NCCL `Abort COMPLETE` 是 process group 正常销毁日志；整体
exit code 为 0，且所有 rank 均打印 completion record。

## 13. complete-stage 扫描及主动终止

### 13.1 为什么启动

schema-3 unique payload 的全量转换只能证明“所有已有 schema-3 文件都已
转换”，不能单独证明 277,713 个训练逻辑 reference 全部能命中这些文件。

因此启动：

- `scripts/precompute_h3_post_refiner_complete.py`
- 8 GPU；
- 对训练 dataset 的每个严格 sample reference 扫描；
- 若 schema-3 存在则复用；
- 若 schema-3 缺失则 direct Qwen + Refiner 生成。

### 13.2 观察结果

前 688 个 rank-0 reference 全部是：

```text
generated=0
reused=0
skipped=688
```

也就是已有 schema-5 文件均严格加载成功，没有发现缺失项。

但当前实现对每个 reference 调用 `dataset.get_strict(index)`，即使文件已经
存在，也会：

- 读取 parquet row；
- 构造完整 33-step action/state query；
- 解码两个 camera 的完整 clip；
- 运行完整 processor；
- transform 全部帧；
- 再加载 cache。

rank-0 速度约 1.2 reference/s，预计约 8 小时。更重要的是，该扫描在确认
“文件已存在”之前就加载 8 份 Qwen 和 Refiner，占用所有 GPU。

### 13.3 处置

该任务被主动发送 SIGTERM，最终 shell exit code 1 是主动终止结果，不是：

- cache 写入失败；
- checksum 失败；
- CUDA OOM；
- schema-5 loader 失败。

主动终止时没有 pending 写入证据，已写 schema-5 文件保持原子、有效。

随后进行代码路径审查，确认当前 `RobotVideoDataset` 没有轻量 condition
reference API。exact key 依赖处理后的 first-frame pixels，因此不能只凭
metadata 猜 key。

推荐的后续优化是：

- 新增 strict condition-reference iterator；
- 只解码每个 reference 的 first frame；
- 按 episode 批量解码；
- unique 文件先严格验证一次；
- reference scan 只做 filename membership；
- 确认存在 missing key 后才加载 Qwen/Refiner。

该优化不属于生产正确性的必要修改。为了不在 audit 中引入新的未经验证
逻辑，本轮正式 gate 继续使用现有完整 `get_strict()` 路径，但改为 CPU
audit，不占用 GPU。

## 14. 正在运行的严格全量 audit

### 14.1 命令

2026-08-23 09:27 启动：

```bash
PATH="/root/wuqingman/.venv-fastwam/bin:$PATH" \
PYTHONPATH="/root/wuqingman/.deps-transformers-4.57.6:src" \
torchrun --standalone --nproc_per_node=8 \
scripts/audit_h3_condition_cache.py \
  task=libero_h3_uncond_2cam224_1e-4 \
  data.train.h3_condition_cache_dir=data/h3_condition_cache/libero_2cam224_post_refiner_v5 \
  +cache_audit.output_path=artifacts/h3_post_refiner_v5_full_audit.json \
  +cache_audit.expected_sample_count=277713 \
  +cache_audit.verify_dataset_references=true \
  +cache_audit.allow_partial=false
```

### 14.2 审计内容

该命令不是抽样审计。它要求：

- 93,865 个 unique schema-5 payload 全部严格 load；
- 每个 payload 的 filename/key/manifest/source/checksum 全部验证；
- schema-5 目录不存在 foreign legacy payload；
- 277,713 个 dataset reference 全部通过 `get_strict()`；
- 不允许 tolerant replacement；
- 不允许 strict lower-fetch error；
- 所有 reference 能映射到有效 schema-5 文件；
- expected sample count 精确等于 277,713；
- 生成 row-count histogram；
- 评估 cache integrity gate 和 B=2 memory gate。

### 14.3 每小时监督

截至 2026-08-23 14:03：

- wall time：约 4 小时 36 分；
- 8 个 worker 均为 running/runnable；
- 每个 worker 约 99.9% CPU；
- 无 traceback；
- 无 checksum/schema 错误输出；
- 无进程提前退出；
- 尚未生成最终 JSON report；
- H3 audit 不使用 GPU。

该脚本只在结束时写最终报告，因此没有中间 percentage。持续满 CPU 且八个
rank 全部存活说明任务仍在推进，不能把“暂时没有日志”误判为 hang。

## 15. 每小时监督记录

本轮启动了小时级监督 tick。人工检查记录：

- 09:03：确认测试和 parity 已通过；发现 schema-5 首样本尚未因运行审批
  启动；随后成功启动。
- 09:08：首样本生成完成。
- 09:09：direct Qwen+Refiner exact parity 通过。
- 09:13：93,865 个 schema-5 unique payload 全量转换完成。
- 09:13：启动 complete-stage reference scan。
- 约 09:24：识别扫描会占用 8 GPU 约 8 小时且当前全为 strict skip；主动
  终止并改用 CPU full audit。
- 09:27：启动 8-rank full strict audit。
- 10:03：audit 运行 36 分钟，8 rank 健康。
- 11:03：audit 运行 1 小时 36 分，8 rank 健康。
- 12:03：audit 运行 2 小时 36 分，8 rank 健康。
- 13:03：audit 运行 3 小时 36 分，8 rank 健康。
- 14:03：audit 运行 4 小时 36 分，8 rank 健康。

## 16. 当前未完成项与严格执行顺序

### 16.1 当前正在进行

- 等待 `artifacts/h3_post_refiner_v5_full_audit.json`；
- 检查 report 中所有 formal cache gate；
- 若有 missing/corrupt reference，只生成或修复明确缺失项，再重跑完整 audit。

### 16.2 audit 通过后

1. 完成全量 VAE cache；
2. 对全部 VAE dataset reference 运行 strict audit；
3. 更新生产配置同时指向 schema-5 condition cache 和 VAE cache；
4. 保持 `load_text_encoder=false`；
5. 保持 `load_vae=false`；
6. 禁止需要在线 VAE 的周期 eval；
7. 运行一条真实双 cache、cache-only B=2 optimizer step；
8. 检查 loss finite、gradient finite、无 cache miss、无在线 Qwen/VAE；
9. 更新本文档为最终结果；
10. 只提交源码、测试、脚本和文档，不提交 data/cache/smoke artifacts；
11. push 明确 commit 供外部 AI 复审；
12. 复审通过后运行短 canary；
13. canary 通过后才启动正式 100k。

### 16.3 明确禁止提前做的事

在 full audit 和 B=2 gate 通过前：

- 不启动 100k；
- 不把 schema-4 目录重新接回训练；
- 不把 schema-4 payload manifest-only 升级；
- 不因为 93,865 文件数正确就跳过 277,713 reference audit；
- 不把被主动终止的 complete-stage exit code 1 解释为 cache 数据错误；
- 不提交 `data/` 和本地 artifact。

## 17. reviewer 建议重点检查

### 17.1 schema-5

1. manifest identity 是否覆盖所有会影响 Qwen/Refiner 数值的实现和 artifact？
2. canonical digest 是否有 domain separation 和长度 framing？
3. cache key 是否同时绑定 source key 和 schema-5 manifest？
4. saver/loader 是否都验证 filename 与 cache key？
5. source tensor digest 是否覆盖 dtype、shape 和 logical bytes？
6. payload digest 是否同时覆盖 metadata 和 tensor？
7. schema-4 是否在所有生产入口永久拒绝？
8. 多 rank 初始化和输出 lock 是否有竞争窗口？

### 17.2 FP32 边界

1. training/inference 的 video 和 keyframe 是否在 patch projection 前始终
   FP32？
2. autocast 是否确实在 projection 周围关闭？
3. projection 后是否只在正确边界转 BF16？
4. Action 是否仍保持 BF16？
5. 测试是否验证真实数值没有先经 BF16 rounding？

### 17.3 VAE cache

1. temporal `5 + 17k` 检查是否与 released VAE 一致？
2. keyframe/posterior shape 是否同时在 save/load 检查？
3. corrupt/truncated 文件是否会重建？
4. distributed precompute 是否避免 barrier hang？

### 17.4 生产 gate

1. full audit report 是否确实覆盖 277,713 samples？
2. `replacement_count` 是否为 0？
3. `strict_lower_fetch_error_count` 是否为 0？
4. `missing_referenced_files` 是否为空？
5. `foreign_cache_files` 是否为空？
6. B=2 cache-only step 是否真的卸载 Qwen 和 VAE？
7. 100k 是否保持在所有 gate 之后？

## 18. 当前结论

截至本文更新时间，可以确认：

- schema-5 格式与严格 loader/saver 已实现；
- schema-4 manifest-only upgrade 已禁止；
- video/keyframe FP32、Action BF16 边界已恢复；
- VAE cache shape/dtype/strict-skip 已加强；
- cache-only lifecycle 已覆盖；
- H3 回归测试为 `132 passed`；
- 完整官方 video-only forward parity 已通过；
- 16 个代表性 schema-5 direct Qwen+Refiner exact parity 已通过；
- 93,865 个 schema-3 unique payload 已全部转换成 schema-5；
- full strict audit 正在健康运行。

当前不能确认：

- 277,713 个训练 reference 已全部通过，因为 audit 尚未结束；
- B=2 production gate 已通过，因为尚未执行；
- 正式训练可启动，因为 audit、B=2、提交和外部复审仍未完成。

因此当前正确决策仍是：

```text
继续 full strict audit
→ audit PASS
→ 全量 VAE cache
→ VAE strict full audit
→ condition + VAE 双 cache B=2 optimizer step
→ 配置/文档/commit/push
→ 外部 AI 复审
→ canary
→ 100k
```

## 19. AI-A 复审反馈后的核查与修复

更新时间：2026-08-23 14:47（UTC+8）

### 19.1 条件性 P0：Qwen shard 内容哈希

直接读取生产 manifest：

```text
qwen_weight_shards_fingerprint:
sha256:2cc2d6dd9894b56e055672fa4316835c5933b42839ed104a1b7b18ffa8263876

qwen_weight_shards_stat_signature:
sha256:ea9036148888bf80fdaf65f9f8dabae43e536905e23e07d0bf4af787475c31e8
```

`qwen_weight_shards_fingerprint` 确实存在。实现检查确认：

- 从 `text_encoder/model.safetensors.index.json` 读取全部 shard 名；
- 去重并排序；
- 对每个相对路径加入 filename/domain separator；
- 对每个 shard 的完整文件 bytes 计算 SHA-256；
- converter 显式使用 `include_weight_shards=True`；
- 该字段参与 schema-5 manifest identity 和 manifest fingerprint；
- manifest fingerprint 参与所有 schema-5 cache key。

因此无需停止当前 condition audit，也无需重建 schema-5。

同时发现 complete generator 只比较了 stat signature，没有重新比较 shard
内容 fingerprint。现已修复：

- complete generator 使用 `include_weight_shards=True`；
- 同时比较内容 fingerprint 和 stat signature；
- 两者任一不符即 fail-fast；
- Qwen/Refiner 不会在 artifact identity 不一致时启动。

### 19.2 B=2 gate 顺序纠正

AI-A 的判断正确。`load_vae=false` 的真实训练必须从 dataset 同时取得：

- `video_posterior_mean`；
- `video_posterior_logvar`；
- `clean_keyframe_latents`。

原文把 B=2 放在 VAE 全量 cache 之前是确定的 gate 顺序错误。已改为：

```text
condition full audit
→ VAE full precompute
→ VAE full strict audit
→ condition + VAE 双 cache
→ load_text_encoder=false
→ load_vae=false
→ B=2 cache-only optimizer step
```

截至本节更新时间，B=2 仍未启动。

### 19.3 VAE generator strict getter

核查确认旧代码在生成循环中使用：

```python
sample = dataset[index]
```

该路径会在非 cache-miss 异常时执行 tolerant random replacement，不适合生成
永久 cache。现已修复为：

- 初始化时强制要求 callable `dataset.get_strict(index)`；
- 缺少 strict API 时立即抛出 `TypeError`；
- 所有 VAE cache 样本只通过 strict getter 获取；
- 不允许 tolerant `__getitem__` substitution。

新增两个回归测试：

- strict getter 被真实调用，tolerant getter 若调用就失败；
- tolerant-only dataset 被拒绝。

相关 condition/VAE 测试结果：

```text
17 passed
```

### 19.4 existing-target skip 与当前 source digest

AI-A 的判断正确。旧 converter skip 流程只严格验证 target payload 自己的
metadata/checksum，没有重新读取当前 schema-3 source tensor。

现已修改 converter：

1. 无论 target 是否存在，先严格加载当前 schema-3 source；
2. 对当前 embeddings/tags 重新计算 `h3_condition_tensor_digest()`；
3. 严格加载 target；
4. 读取 target 的 `source_tensor_sha256`；
5. 当前 source digest 与 target 记录不一致时强制重建；
6. 只有两者一致才允许 skip。

用已有生产文件执行 strict-skip 实测：

```text
POST_REFINER_CACHE_COMPLETE rank=0 written=0 skipped=1 assigned=1
```

说明当前生产 payload 与当前 schema-3 source digest 一致。

### 19.5 lock 清理

AI-A 的判断正确。旧 complete generator 会由 rank 0 无条件删除目录下所有
lock。若另一个生成任务仍存活，这会允许第二个任务重新 claim 同一输出。

现已删除自动 lock 清理：

- 新任务不会删除任何已有 lock；
- O_EXCL claim 仍保证单 writer；
- lock 记录 JSON host/PID，便于人工诊断；
- 遇到已有 lock 时保守 skip；
- stale lock 只能在确认 owner 不存活后由运维明确处理；
- 最终 full audit 会暴露因 stale lock 留下的缺失 payload。

该策略优先保证不会双写，而不是自动猜测 lock 是否 stale。

### 19.6 16 样本 direct parity

原单样本工具已改为代表性多样本工具，默认 16：

- 先按 source payload 文件大小取 128 个分位候选；
- 严格加载候选；
- 再按真实 token row count 取 16 个分位样本；
- 将 16 个 schema-3 Qwen rows packed 后运行真实 Refiner；
- 每个 schema-5 payload 都重新核对当前 source digest；
- embeddings 使用 `atol=0, rtol=0`；
- token tags exact 比较。

实测结果：

```text
schema5_direct_qwen_refiner_parity=PASS
samples=16
min_rows=125
max_rows=140
unique_row_counts=10
```

这些 payload 具有不同 source keys，因此来自不同 first-frame/prompt
condition identity；同时覆盖当前生产 cache 的最短到最长 token rows。

### 19.7 checkpoint loader 独立内容核对

AI-A 正确指出原完整 forward parity 把 local model 的参数映射进 official
module，主要验证算子、布局和数值路径，不能单独发现 local loader 读错
checkpoint tensor。

新增：

- `scripts/verify_h3_checkpoint_loader_integrity.py`

该工具独立执行：

1. 从 checkpoint index 读取 key→shard 映射；
2. 通过生产 `load_h3_video_backbone()` 加载 local model；
3. 要求每个 local target key 都存在于 index；
4. 直接通过 safetensors API 从 index 指定 shard 读取 source tensor；
5. 对 531 个 target tensor 逐项比较 key、shape、dtype 和完整内容；
6. 对 source 和 loaded tensor 分别计算聚合 SHA-256；
7. 任一 tensor 非 exact equality 立即失败。

实测结果：

```text
h3_checkpoint_loader_integrity=PASS
tensors=531
elements=33122643440
sha256=6efd69e26d5b1be89ebb3af8b29984dfcf8ce39b479b1c13d02dd6e8aa23bfec
```

这补上了 local checkpoint loader 的全目标内容 gate。

### 19.8 全量 VAE cache 已启动

先用 strict getter 生成一个生产目录样本：

```text
data/h3_vae_cache/libero_2cam224_fp32_v3
exit_code=0
```

随后启动 8 GPU 全量生成。首个 rank 观察：

```text
total_per_rank=34715
skipped=1
written=8
约 1.05 秒/reference
ETA 约 10 小时
```

八个 worker 均存活，显存约 16.2 GiB/GPU，VAE encode 利用率呈 burst 模式。
该任务与 CPU condition audit 并行，condition audit 未停止。

### 19.9 VAE strict full audit 工具

新增：

- `scripts/audit_h3_vae_cache.py`

全量生成完成后，该工具将：

- 强制 dataset `get_strict()`；
- 对 277,713 个训练 reference 全部加载 VAE payload；
- 通过现有 loader 验证 video content digest；
- 验证 keyframe/posterior shape、dtype、finite 和 payload checksum；
- 收集 latent temporal histogram；
- 对比 referenced files 与实际 cache files；
- 拒绝 missing、unreferenced 和 foreign files；
- 只在 277,713 references 全部通过时写 `passed=true`。

计划输出：

```text
artifacts/h3_vae_cache_full_audit.json
```

VAE full audit 尚未启动，因为全量 VAE cache 仍在生成。

## 20. live Qwen 三路 parity

更新时间：2026-08-23 15:18（UTC+8）

### 20.1 gate 定义

AI-A 指出第 19.6 节的 16 样本检查只验证：

```text
schema-3 cached Qwen rows
→ live Refiner
→ schema-5 payload
```

它没有重新运行 Qwen，因此不能证明 schema-3 cache 仍等于当前 live Qwen。
该判断正确。

新增：

- `scripts/verify_h3_live_qwen_three_way_parity.py`

每个样本都严格执行 B=1：

```text
dataset.get_strict(index)
→ processed first frame + instruction
→ live Qwen B=1

live Qwen rows/tags == schema-3 cached rows/tags

live Refiner(live Qwen)
== live Refiner(schema-3 cached Qwen)
== schema-5 payload
```

所有比较均为：

- embeddings：`atol=0, rtol=0`；
- tags：exact；
- 当前 processor/Qwen/Refiner 权重；
- 相同 presentation signature；
- 每次只编码一个样本，避免 batch composition 变化。

### 20.2 首次运行发现真实 cache miss

前 7 个分位样本 exact PASS。第 8 个分位锚点对应的 schema-3 文件不存在：

```text
f7cd557968fb8de2b0e85d86d9c178f862ea1aa0dfe223a9f93826fedb0d713a.h3-qwen-prenorm-layer50-v3.pt
```

这不是 parity 数值失败，而是证明当前 93,865 个 unique schema-3/schema-5
文件并没有覆盖全部 277,713 个 dataset reference。

因此当前 condition audit 即使仍在运行，最终 formal gate 不可能 PASS。
保留该 audit 直到结束，以获得完整 missing-reference 报告；随后必须运行
complete generation 补齐缺失，并重新运行 full audit。

### 20.3 代表样本选择修复

为了在缺失项补齐前先完成数值 gate，脚本现在：

- 仍以 16 个全 dataset 等距分位作为 anchor；
- 每个 anchor 最多向后 probe 100 个 strict samples；
- 只选择 schema-3 和 schema-5 都存在的 pair；
- 不允许重复 source key；
- 输出实际使用的 dataset index。

这不会隐藏 full-audit cache miss：缺失项仍由 formal audit 阻断；probe 只用于
从当前已存在 payload 中选出可进行三路数值比较的代表样本。

### 20.4 最终结果

16 个真实 dataset 样本全部通过：

```text
live_qwen_three_way_parity=PASS
samples=16
min_rows=129
max_rows=140
unique_row_counts=10
indices=[
  0,
  18514,
  37028,
  55542,
  74057,
  92571,
  111085,
  129606,
  148116,
  166627,
  185184,
  203657,
  222171,
  240691,
  259200,
  277712
]
```

这闭合了：

- current live Qwen 与 schema-3 cache；
- current live Refiner 对 live/cached Qwen 的一致性；
- schema-5 payload 与 current live Qwen+Refiner；
- B=1 presentation；
- 不同数据区间、不同 first-frame/prompt identity；
- 129–140 rows、10 种 row counts。

live Qwen 三路 parity 已完成，但它不替代 full reference audit，也不解除已发现
cache miss 对 B=2 的阻断。
