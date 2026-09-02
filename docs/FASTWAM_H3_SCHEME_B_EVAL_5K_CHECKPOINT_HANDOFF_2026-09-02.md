# FastWAM-H3 Scheme B 评测代码与 5k Checkpoint 续接交接

日期：2026-09-02

本文交给运行在“已经拥有 Scheme B 5k-step checkpoint 的机器”上的 AI。目标是
从当前已完成的 Scheme B 评测基础继续实现双卡 worker、manager 和真实 LIBERO
闭环 smoke，而不是重新设计或重写已有代码。

## 1. 任务边界

这套评测直接服务 B1 多视角、B2 长闭环、B3 动作跟随，并通过真实 LIBERO
success/failure 和完整 rollout 视频为 A2 交互合理性、A3 物体一致性提供证据。

本轮只实现 Scheme-B-only evaluator。可以复用 Scheme A 的 LIBERO 外层协议、
资产、rollout、结果 contract、worker 和 manager 结构，但禁止增加 A/B 双接口、
model adapter 或运行时架构开关。

## 2. 代码坐标与转移要求

```text
仓库：/Users/wuqingman/Projects/fastwam-minimax-h3
隔离 worktree：
/Users/wuqingman/Projects/fastwam-minimax-h3/.worktrees/scheme-b-eval-2026-09-01
分支：codex/scheme-b-eval-2026-09-01
评测代码基线（不含本文档）：e59f644c242b8431d335558213a05e2d91ef96be
实现起点：c77ddae503baf89e6c3f6b1c6905d222e7802b61
```

实现 commit 链：

```text
e59f644 feat: run Scheme B joint inference in LIBERO
2be2f96 feat: validate Scheme B eval artifacts and results
79e49b2 fix: compose Scheme B eval config safely
2fa8979 feat: freeze Scheme B LIBERO eval protocol
```

重要：本文编写时 `codex/scheme-b-eval-2026-09-01` 是本地 feature branch，尚未
推送到 GitHub。仅复制本文不能自动获得代码。转移时必须采用以下一种方式：

1. 用户批准后推送 feature branch，再在权重机器 fetch；
2. 生成 `c77ddae..e59f644` 的 Git patch/bundle 并复制；
3. 复制完整隔离 worktree 的内容。

推荐推送命令（本文未执行）：

```bash
git push -u origin codex/scheme-b-eval-2026-09-01
```

不推送时可生成补丁：

```bash
git format-patch --stdout \
  c77ddae503baf89e6c3f6b1c6905d222e7802b61..e59f644c242b8431d335558213a05e2d91ef96be \
  > scheme-b-eval-through-task3.patch
```

## 3. 必须先读的资料

- `docs/superpowers/specs/2026-09-01-fastwam-h3-scheme-b-libero-evaluation-design.md`
- `docs/superpowers/plans/2026-09-01-fastwam-h3-scheme-b-libero-evaluation.md`
- `docs/FASTWAM_H3_SCHEME_A_EVAL_ASSETS_FOR_SCHEME_B_HANDOFF_2026-09-01.md`

spec 是设计权威，plan 是逐任务执行方法。不要自行恢复 Scheme A 模型假设。

## 4. 已完成内容

### 4.1 Task 1：Scheme B 配置与运行时协议

Commits：`2fa8979`、`79e49b2`

新增：

```text
configs/sim_libero_h3_scheme_b_closed_loop.yaml
experiments/libero/eval_runtime_utils.py
tests/experiments/libero/test_h3_dual_device_eval.py
```

已冻结：

- Hydra target：`fastwam.runtime.create_fastwam_h3`；
- 显式 `data.train.num_video_frames=22`；
- `data.train.action_video_freq_ratio=null`，评测不得使用它推导帧数；
- `action_horizon=32`；
- 30 步 no-op；
- 每次执行前 10 个动作后 replan；
- 10 个 inference sigma points；
- Qwen local `cuda:0`，H3/VAE local `cuda:1`；
- 当前默认一个双卡 pair：`[[0,1]]`；
- future formal checkpoint/stats SHA 默认为 `null`；
- `.eval()` 不得伴随 whole-model `.to(cuda:1)`。

最初 config 继承 `sim_libero`，Hydra compose 后会重新引入 Scheme A 字段
`skip_dit_load_from_pretrain` 和 `action_dit_pretrained_path`。当前 config 已改为
继承 `train + Scheme B task`，真实 compose 测试确认上述字段不存在。

验证：focused 9 passed；Task 1 + runtime/inference regression 34 passed；独立审查
在一次修复轮后 clean。

### 4.2 Task 2：schema-4 artifact 与结果 contract

Commit：`2be2f96`

新增：

```text
experiments/libero/h3_eval_contract.py
tests/experiments/libero/test_h3_eval_contract.py
```

提供：

- canonical run-contract SHA256；
- 大文件流式 SHA256 与 artifact digest 验证；
- `inspect_scheme_b_checkpoint()` 元数据预检；
- task result suite/task/trials/episode partition/run-contract 验证；
- missing、duplicate、unexpected task fail-closed；
- 40 tasks × 50 episodes = 2,000 episodes 的正式汇总。

checkpoint 预检严格要求：

```text
schema_version == 4
backbone == MiniMax-H3-FL2VA-Scheme-B-v1
base_h3_fingerprint 是非空字符串
scheme_b_config 是 mapping
h3_lora_config 是 mapping
scheme_b_new_modules 是 mapping
h3_lora 是 mapping
```

该预检不替代 `FastWAMH3.load_checkpoint()`。真实模型加载仍负责验证本机 official
H3 fingerprint、完整 config、tensor keys、shapes、dtype 与 finite values。

验证：contract + checkpoint tests 26 passed；独立审查无任何 finding。

### 4.3 Task 3：单任务 Scheme B joint inference evaluator

Commit：`e59f644`

修改：

```text
experiments/libero/eval_libero_single.py
tests/experiments/libero/test_h3_dual_device_eval.py
```

已经实现：

- `EvalRuntime` 长驻模型/processor/geometry/artifact 容器；
- `load_eval_runtime()`：可选 artifact SHA 验证、schema-4 preflight、Hydra
  instantiate、唯一 strict `model.load_checkpoint(path)`、`.eval()`；
- 删除 legacy `strict=False` checkpoint fallback；
- 删除 standalone path 的 whole-model `.to(model_device)`；
- 每个 `infer_action` / optional `infer_joint` 都显式传入 22 frames、32 actions；
- `run_single_task()` 在 success/exception 时都在 `finally` 关闭 environment；
- `evaluate_libero_task()` 使用 official init states，生成 task protocol，并在所有
  trials 完成后 atomic publish task JSON；
- task JSON 包含 suite、task id、episode partition、run-contract SHA、physical pair、
  checkpoint/stats 路径；
- standalone Hydra 入口复用相同 runtime/task API。

TDD/回归：

```text
RED：6 failed in 4.27s
关键 RED：KeyError: num_video_frames
Focused GREEN：15 passed in 3.20s
Task 3 + inference/checkpoint/trainer regression：44 passed in 9.74s
git diff --check：通过
```

原验证机器缺 `robosuite` 和 `action_ensembler`。测试只在 evaluator import 窗口安装
最窄 stub，随后恢复所有 `sys.modules` 项。曾出现 stub 污染真实 `fastwam` imports，
已通过 combined pytest process 复现并修复。生产代码没有加入环境 fallback。

Task 3 当前状态：实现和定向测试完成，但独立 code review 在切换到本交接请求时被
中断。下一位 AI 必须先完成 Task 3 review，再开始 Task 4。

## 5. 当前总 diff

相对 `c77ddae`：

```text
6 files changed, 1275 insertions(+), 108 deletions(-)

A configs/sim_libero_h3_scheme_b_closed_loop.yaml
M experiments/libero/eval_libero_single.py
A experiments/libero/eval_runtime_utils.py
A experiments/libero/h3_eval_contract.py
A tests/experiments/libero/test_h3_dual_device_eval.py
A tests/experiments/libero/test_h3_eval_contract.py
```

## 6. 尚未完成

按顺序继续：

1. 独立 review `2be2f96..e59f644`，完成 Task 3 gate；
2. Task 4：Scheme B long-lived dual-GPU worker；
3. Task 4 独立审查与必要修复轮；
4. Task 5：Scheme-B-only fail-closed manager；
5. Task 5 独立审查与必要修复轮；
6. Task 6：运行手册、全量测试、真实 EGL/LIBERO/5k checkpoint smoke；
7. 最终整分支 code review；
8. 决定 merge/push 策略。

尚未创建：

```text
experiments/libero/eval_h3_libero_pair_worker.py
experiments/libero/run_h3_libero_pair_manager.py
tests/experiments/libero/test_h3_pair_worker.py
tests/experiments/libero/test_h3_pair_manager.py
docs/FASTWAM_H3_SCHEME_B_LIBERO_CLOSED_LOOP_EVAL_2026-09-01.md
```

完整接口、测试与逐步 commit 要求已写在 plan Task 4–6，不要另起设计。

## 7. 5k Checkpoint 到手后的 artifact 检查

先设置真实绝对路径：

```bash
export FASTWAM_ROOT=/path/to/fastwam-minimax-h3
export H3_CKPT=/absolute/path/to/scheme-b/step_005000.pt
export H3_STATS=/absolute/path/to/the/exact-training/dataset_stats.json
cd "$FASTWAM_ROOT"
```

冻结 SHA：

```bash
sha256sum "$H3_CKPT" "$H3_STATS"
export H3_CKPT_SHA=$(sha256sum "$H3_CKPT" | awk '{print $1}')
export H3_STATS_SHA=$(sha256sum "$H3_STATS" | awk '{print $1}')
```

`dataset_stats.json` 必须是该 Scheme B 训练实际使用的文件。只有明确核对数据和
processor contract 完全一致时，方案 A stats 才可能成为候选；不得凭文件名复用。

轻量预检：

```bash
export PYTHONPATH="$FASTWAM_ROOT:$FASTWAM_ROOT/src:${PYTHONPATH:-}"
python - <<'PY'
import os
from pathlib import Path
from experiments.libero.h3_eval_contract import inspect_scheme_b_checkpoint, sha256_file

ckpt = Path(os.environ["H3_CKPT"]).resolve()
stats = Path(os.environ["H3_STATS"]).resolve()
print("checkpoint_sha256", sha256_file(ckpt))
print("stats_sha256", sha256_file(stats))
print("metadata", inspect_scheme_b_checkpoint(ckpt))
PY
```

必须看到 schema 4、Scheme-B-v1 backbone、非空 fingerprint、action horizon 32。
若是 Scheme A/schema-3/schema-5、错误 backbone 或缺 mapping，立即停止；禁止
`strict=False`。

随后组合 `sim_libero_h3_scheme_b_closed_loop`，传入：

```text
ckpt=$H3_CKPT
EVALUATION.dataset_stats_path=$H3_STATS
EVALUATION.expected_checkpoint_sha256=$H3_CKPT_SHA
EVALUATION.expected_dataset_stats_sha256=$H3_STATS_SHA
```

full strict model-load 成功标准：

1. metadata preflight 通过；
2. official MiniMax-H3 base 完整；
3. checkpoint fingerprint 与本机 base 严格一致；
4. `model.load_checkpoint()` 无 config/key/shape/dtype/finite-value 错误；
5. Qwen local `cuda:0`，H3/VAE local `cuda:1`；
6. 没有 whole-model movement。

失败时保留完整堆栈，不能降低 loader 严格性。

## 8. Task 4/5 完成后的真实 5k smoke

先跑 1 task × 2 official init states：

```bash
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export TOKENIZERS_PARALLELISM=false
export H3_SMOKE_OUTPUT=/absolute/new/output/h3_scheme_b_step005000_smoke

python experiments/libero/run_h3_libero_pair_manager.py \
  --config-name=sim_libero_h3_scheme_b_closed_loop.yaml \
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

这是目标命令。manager 完成后必须实际验证 Hydra 参数位置；若不接受该形式，记录
真实测试通过的命令，不保留未验证模板。

smoke 验收：

- schema-4 strict load；
- 真实 22-frame + 32-action joint sampler；
- 每次执行前 10 动作后读取新观测；
- 2 个不同 official init states；
- 2 个完整 rollout 视频；
- task JSON partition 完整覆盖 `[0,1]`；
- contract 含 code commit、checkpoint/stats SHA、fingerprint、geometry、GPU pair；
- 记录两张卡峰值 allocated/reserved memory；
- 连续两 episode 无持续显存增长；
- 记录每 episode 时间，估算 2,000-episode ETA。

smoke 通过前不得启动 formal。

## 9. 正式协议

```text
4 suites × 10 tasks × 50 distinct official init states = 2,000 episodes
30 no-op
32 action predictions
execute first 10 then replan
spatial/object/goal max 400 task steps
libero_10 max 700 task steps
gripper binarization on
action ensemble off
online Qwen every replan
10 sigma points
environment done is success
save every rollout video
```

GPU pair 数只影响并行度。一台 2-GPU 机器使用一个长驻 pair，顺序跑 40 tasks；
8-GPU 机器可以使用四个 disjoint pairs。只有 40 个 task result 都合法、contract
SHA 一致、episodes 恰好 2,000 时，manager 才能写 formal `summary.json`。

## 10. 禁止事项

- 不增加 Scheme A/B 双接口或 model adapter；
- 不恢复 `skip_dit_load_from_pretrain`、`action_dit_pretrained_path`；
- 不读取 Scheme A checkpoint、ActionDiT init weight 或固定 SHA；
- 不用 `strict=False` 或裸 `load_state_dict()` 绕过 schema/fingerprint；
- 不把 22 frames 改回 5 frames；
- 不用 `action_video_freq_ratio` 推导 Scheme B 视频长度；
- 不关闭 VAE 或 joint video latent sampling；
- 不用 cache/offline loss 代替真实 MuJoCo 闭环；
- 不重复 official init state；
- 不在 task result 不完整时生成 formal summary；
- 不混用不同 checkpoint、stats、commit 或协议的 task JSON；
- 不把环境/model-load smoke 说成 5k checkpoint 闭环成功率。

## 11. 已知 Minor 与裁决

Task 1 reviewer 留下一个 Minor：`select_official_initial_states()` 截取官方列表前 N
项，但没有按值检测 supplied states 是否重复。official states 常为 numpy arrays，
不能直接 `set(states)`。最终 review 应决定依赖 LIBERO official API 唯一性合同，
还是使用稳定 hash/array equality 增加检测。

已作裁决：Scheme B config 不继承 `sim_libero`，而继承 `train + Scheme B task`，避免
Hydra compose 引入 Scheme A 字段。代价是少量通用 eval 字段显式维护；compose
tests 已冻结它们。

## 12. 子代理约定

用户指定：

- 默认 implementer/reviewer：`gpt-5.6-luna`，reasoning `high`；
- Luna 不确定或持续阻塞时停止，上报控制器；
- 判断升级给 `gpt-5.6-sol`，reasoning `high`；
- 子代理不得自行派发子代理；
- 每个 Task 都需 self-review + 独立 task review；
- 不并行派发修改同一 worktree 的多个 implementer。

Task 3 曾因代理传输层中断，由 Sol 接管完成。下一位 AI 应以 commit、报告和 diff
为事实来源，不依赖旧代理对话记忆。

## 13. 下一位 AI 的第一条执行清单

```text
1. 确认当前分支包含评测代码基线 `e59f644`（本文档 commit 应是其后继），而不只是本文。
2. 确认 git status clean。
3. 阅读 spec、plan、本文。
4. 运行 Task 1–3 focused/targeted tests。
5. 独立 review 2be2f96..e59f644。
6. 修复 review findings 并 scoped re-review。
7. 执行 plan Task 4：pair worker。
8. 执行 plan Task 5：manager。
9. 对 5k checkpoint 做 SHA、schema-4、fingerprint、strict-load smoke。
10. 做 1 task × 2 init-state 真实 EGL/MuJoCo 闭环 smoke。
11. 写最终运行手册，跑全量测试和最终 review。
12. smoke 通过后才讨论 2,000-episode formal。
```

现有 commit 与测试记录可以确认：“Task 1–3 代码已实现，所列定向测试当时通过”。
不能确认：“Task 3 review、worker、manager、5k strict load、真实闭环 smoke 或正式
成功率已完成”。下一位 AI 必须在目标机器重新运行测试，不能把本文的历史测试记录
当作新机器上的验证结果。
