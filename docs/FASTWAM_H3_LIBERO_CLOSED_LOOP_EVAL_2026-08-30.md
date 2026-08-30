# FastWAM-H3 LIBERO 闭环成功率评测手册

本文只适用于 Scheme-A 训练代码提交
`2a2a90bcbf7b9f7c9262be9b44948618f2c68005` 及其闭环评测提交。
评测让 H3 Action Expert 直接控制官方 LIBERO MuJoCo 环境，最终成功率来自
LIBERO 的 `done`，不是离线 action loss、checkpoint smoke 或 400 条 manifest。

## 1. 固定协议

- 4 套：LIBERO-Spatial、Object、Goal、LIBERO-10。
- 每套 10 个任务，每任务 50 个官方 init state，共 2,000 个 episode。
- 初始等待 30 步；每次预测 32 个动作，执行前 10 个后重新规划。
- spatial/object/goal 最多 400 个任务步，LIBERO-10 最多 700 个任务步。
- gripper binarization 开启；action ensemble 关闭。
- 每次 replan 都使用当前仿真观测在线运行 Qwen 条件编码。
- 不读取 schema-5 condition cache、VAE cache 或 400 条离线名单。

## 2. 双 GPU 布局

正式评测把 8 张 H20 固定分成：

```text
物理卡 0,1 -> 进程内 Qwen cuda:0，H3 cuda:1
物理卡 2,3 -> 进程内 Qwen cuda:0，H3 cuda:1
物理卡 4,5 -> 进程内 Qwen cuda:0，H3 cuda:1
物理卡 6,7 -> 进程内 Qwen cuda:0，H3 cuda:1
```

每对卡只启动一个长驻 worker。worker 只加载一次 Qwen、H3 VAE、Video
Expert 和 Action Expert，然后连续评测分给它的任务。

## 3. 路径和环境

下面以环境包写死的恢复根目录 `/root/wuqingman` 为准。如果超算容器中的实际
持久盘是
`/HOME/sysu_xdliang/sysu_xdliang_3/HDD_POOL/wuqingman`，必须先按环境包说明
把 `/root/wuqingman` 恢复到该目录；不能直接移动 venv，因为其 shebang 和 uv
Python 绝对链接已写死。

```bash
export FASTWAM_ROOT=/root/wuqingman/FastWAM-H3-scheme-a-2026-08-19
export H3_PYTHON=/root/wuqingman/.venv-fastwam/bin/python
export H3_CKPT=/root/wuqingman/eval_ckpts/scheme-a-schema5-fp32-dual-cache-b2-nogc-100k-20260824/step_010000.pt
export H3_STATS=/root/wuqingman/eval_ckpts/scheme-a-schema5-fp32-dual-cache-b2-nogc-100k-20260824/dataset_stats.json

export PYTHONPATH="$FASTWAM_ROOT:$FASTWAM_ROOT/src:${PYTHONPATH:-}"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export TOKENIZERS_PARALLELISM=false
```

MiniMax-H3 必须位于：

```text
/root/wuqingman/models/MiniMax-H3/FL2VA/transformer
/root/wuqingman/models/MiniMax-H3/FL2VA/video_vae
/root/wuqingman/models/MiniMax-H3/FL2VA/text_encoder
/root/wuqingman/models/MiniMax-H3/FL2VA/processor
```

LIBERO 的 BDDL、init states 和 assets 必须能由 `~/.libero/config.yaml` 找到。
MuJoCo 使用 3.3.2；主机驱动必须能解析 `libEGL_nvidia.so.0`。

## 4. 运行前硬检查

```bash
cd "$FASTWAM_ROOT"

git branch --show-current
git log -1 --oneline

sha256sum "$H3_CKPT"
sha256sum "$H3_STATS"

nvidia-smi -L
ldconfig -p | grep libEGL_nvidia.so.0

"$H3_PYTHON" - <<'PY'
import mujoco
import torch
from libero.libero import benchmark

print("mujoco", mujoco.__version__)
print("cuda", torch.cuda.device_count())
print("suites", sorted(benchmark.get_benchmark_dict()))
PY
```

必须得到：

```text
checkpoint 74e7a44d09c70837e7bbafb331640a13d5864d75b76c92cb007fe969a27f92d5
stats      d0f5f91129133c49e1fc3bcf3dc4edbf72e34af6704cb6cb152bc04de8362286
CUDA device count 8
```

代码 HEAD 可以是 `2a2a90b` 之后的闭环评测提交，但训练时的模型实现必须追溯到
`2a2a90b`，不能混入 Scheme B。

## 5. 先跑 1 对卡的两条 smoke

使用全新的输出目录：

```bash
cd "$FASTWAM_ROOT"

"$H3_PYTHON" experiments/libero/run_h3_libero_pair_manager.py \
  ckpt="$H3_CKPT" \
  EVALUATION.dataset_stats_path="$H3_STATS" \
  EVALUATION.mode=smoke \
  EVALUATION.num_trials=2 \
  EVALUATION.output_dir=/root/wuqingman/evaluate_results/h3_scheme_a_step010000_smoke \
  'MULTIRUN.task_suite_names=[libero_spatial]' \
  MULTIRUN.tasks_per_suite=1 \
  'MULTIRUN.gpu_pairs=[[0,1]]'
```

smoke 通过必须同时满足：

1. `worker_logs/pair0.log` 显示 Qwen 使用 local `cuda:0`，H3 使用 local
   `cuda:1`，没有 OOM。
2. `libero_spatial/task0_results.json` 中 `total_episodes=2`，且 success 和
   failure episode 恰好覆盖 `[0,1]`。
3. `physical_gpu_pair=[0,1]`，local mapping 为 Qwen `cuda:0`、H3 `cuda:1`。
4. `videos/` 中存在两条真实仿真 rollout。
5. `summary.json` 完整度为 1/1 task、2/2 episodes。

建议同时记录：模型加载时间、每个 episode 时长、两张卡峰值显存。正式 2,000
条的 ETA 必须根据这次真实 smoke 外推，不能根据离线 8 条 checkpoint smoke
估算。

## 6. 正式 2,000 episode

smoke 全部通过后，用另一个全新输出目录：

```bash
cd "$FASTWAM_ROOT"

"$H3_PYTHON" experiments/libero/run_h3_libero_pair_manager.py \
  ckpt="$H3_CKPT" \
  EVALUATION.dataset_stats_path="$H3_STATS" \
  EVALUATION.mode=formal \
  EVALUATION.output_dir=/root/wuqingman/evaluate_results/h3_scheme_a_step010000_formal
```

formal 模式会拒绝修改以下值：4 个固定 suite、每套 10 任务、每任务 50
trial、4 个固定 GPU 对、wait 30、replan 10、action horizon 32、gripper
binarization 开启。

## 7. 断点续跑

重新执行完全相同的命令和输出目录即可。manager 会：

- 校验 `run_contract.json` 必须与当前代码、checkpoint、stats 和协议完全一致；
- 跳过可解析且完整的 task result；
- 报告并重跑损坏或不完整的 task result；
- 只把剩余任务重新分给 4 个 worker。

不要手工复制其他 run 的 task JSON 到 formal 输出目录。若需要换 checkpoint、
stats、代码提交或协议，必须使用新的输出目录。

## 8. 输出和成功率

```text
<output>/
  run_contract.json
  resolved_config.yaml
  assignments/pair0.json ... pair3.json
  worker_logs/pair0.log ... pair3.log
  libero_spatial/task0_results.json ... task9_results.json
  libero_object/task0_results.json ... task9_results.json
  libero_goal/task0_results.json ... task9_results.json
  libero_10/task0_results.json ... task9_results.json
  <suite>/videos/*.mp4
  summary.json
```

`summary.json` 只有在 40 个 task JSON 全部合法且恰好覆盖 2,000 个 episode
后才会写出。最终报告读取：

```bash
jq '.completeness, .suites, .overall' \
  /root/wuqingman/evaluate_results/h3_scheme_a_step010000_formal/summary.json
```

`overall.success_rate` 才是本次正式闭环成功率。任何未生成完整
`summary.json` 的运行都不能对外报告为 formal success rate。
