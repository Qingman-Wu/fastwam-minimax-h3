# FastWAM-H3 方案 A 评测资产复用与方案 B 改造交接

本文写给接手方案 B 闭环评测代码的 AI。它记录截至 2026-09-01 已确认的
方案 A 评测事实、资产位置、正式协议、运行方法，以及迁移到方案 B 时可以直接
继承、必须修改和禁止复用的边界。

这不是方案 B 评测已经完成的声明。当前方案 B 分支尚未包含方案 A 后续加入的
正式闭环评测文件；接手者需要在方案 B 分支上做一次有边界的移植，并使用方案 B
checkpoint 重新冻结 artifact SHA。

## 1. 代码基线与分支

| 项目 | 固定值 |
|---|---|
| GitHub | `https://github.com/Qingman-Wu/fastwam-minimax-h3.git` |
| 方案 A 分支 | `codex/fastwam-h3-scheme-a-2026-08-19` |
| 方案 A 训练代码 commit | `2a2a90bcbf7b9f7c9262be9b44948618f2c68005` |
| 方案 A 最终闭环评测 commit | `1b706655bc54aa785c671ac72b274fc140b9c91e` |
| 方案 B 分支 | `codex/fastwam-h3-scheme-b-2026-08-30` |
| 本文编写时方案 B 基线 | `4b68b47fd53471df652946b37b3b3c7c03d4016e` |

方案 A 的训练运行来自 `2a2a90b`。`1b70665` 是在该训练实现之上补齐的闭环
评测代码，不表示训练模型已经变成方案 B。已知 `2a2a90b` 中 Action RoPE 的
`inv_freq` 仍是 `nn.Parameter`，会进入 AdamW；评测必须忠实加载并评估所得
checkpoint，不能在评测时静默“修正”权重。

方案 B 是架构边界，不是在同一 runtime 中增加 A/B 开关：

```text
方案 A：MiniMax-H3 Video Expert + 独立 H3ActionDiT
方案 B：一个 MiniMax-H3 stream 内联合放置 Video、Current State、Action rows
```

接手者应在方案 B 分支继续开发，不要 merge 整个方案 A 分支。可用以下命令查看
和提取评测实现：

```bash
git fetch origin \
  refs/heads/codex/fastwam-h3-scheme-a-2026-08-19:refs/remotes/origin/codex/fastwam-h3-scheme-a-2026-08-19

git checkout codex/fastwam-h3-scheme-b-2026-08-30

git diff 2a2a90b..1b706655bc54aa785c671ac72b274fc140b9c91e -- \
  configs/sim_libero_h3_closed_loop.yaml \
  experiments/libero/eval_libero_single.py \
  experiments/libero/eval_h3_libero_pair_worker.py \
  experiments/libero/eval_runtime_utils.py \
  experiments/libero/h3_eval_contract.py \
  experiments/libero/run_h3_libero_pair_manager.py \
  tests/experiments/libero
```

优先选择逐文件移植并按方案 B 修改；不要直接 cherry-pick 或 merge 一串方案 A
commit，因为它们会把方案 A 模型假设带入方案 B runtime。

## 2. 方案 A 闭环评测代码清单

方案 A 分支 `1b70665` 中正式评测依赖以下文件：

```text
configs/sim_libero_h3_closed_loop.yaml
experiments/libero/eval_libero_single.py
experiments/libero/eval_h3_libero_pair_worker.py
experiments/libero/eval_runtime_utils.py
experiments/libero/h3_eval_contract.py
experiments/libero/run_h3_libero_pair_manager.py
tests/experiments/libero/test_h3_dual_device_eval.py
tests/experiments/libero/test_h3_eval_contract.py
tests/test_trainer_h3_eval.py
docs/FASTWAM_H3_LIBERO_CLOSED_LOOP_EVAL_2026-08-30.md
```

各文件职责：

- `eval_libero_single.py`：观测预处理、在线推理、动作反归一化、gripper 转换、
  单个 LIBERO task 的 episode rollout 和视频保存。
- `eval_h3_libero_pair_worker.py`：每个双卡进程只加载一次模型，顺序执行所分配的
  task，并支持按 task JSON 断点续跑。
- `run_h3_libero_pair_manager.py`：冻结协议与 artifact，生成 run contract，分配
  4 个双卡 worker，检查 40 个 task 结果并生成最终 summary。
- `h3_eval_contract.py`：checkpoint/stats SHA256 校验、task result 完整性校验、
  2,000 episode 汇总。
- `eval_runtime_utils.py`：双卡 local device 映射等 fail-closed 检查。
- `sim_libero_h3_closed_loop.yaml`：方案 A 的正式协议默认值和固定 SHA。

400 条离线 manifest 及其 cache 采样脚本不是闭环成功率评测的一部分。正式评测
直接让策略控制 MuJoCo，并以环境返回的 `done` 判定成功。

## 3. 资产总表

| 资产 | 已知来源或位置 | 方案 B 是否可复用 | 说明 |
|---|---|---:|---|
| 方案 A 评测代码 | GitHub 方案 A 分支 `1b70665` | 部分 | manager、contract、LIBERO rollout 可移植；模型假设和 SHA 必须改 |
| 官方 MiniMax-H3 FL2VA | `MiniMax/MiniMax-H3` ModelScope | 是 | 方案 A/B 共用同一官方 base；需要 `FL2VA/` 完整组件 |
| `.venv-fastwam` 环境包 | 私有 ModelScope dataset，见下文 | 条件复用 | 绝对路径写死为 `/root/wuqingman`；方案 B 依赖需再次核对 |
| LIBERO simulator 源码和资产 | 本机 LIBERO 安装与 `~/.libero/config.yaml` | 是 | 需要 BDDL、init states、assets；MuJoCo 3.3.2 |
| LIBERO LeRobot 训练数据 | Hugging Face `yuanty/LIBERO-fastwam` | 非评测必需 | 训练、cache、stats 重算才使用；闭环 rollout 不读取它 |
| `dataset_stats.json` | 方案 A eval checkpoint 目录 | 条件复用 | A/B 数据和 action/state processor 合同未变时可复用，但必须重新核对 SHA |
| 方案 A step 10k checkpoint | 本机 eval_ckpts 路径 | 否 | schema/架构属于方案 A，只能评方案 A |
| Action 初始化权重 | 私有 ModelScope model | 否 | 仅方案 A 训练初始化；方案 B 没有独立 ActionDiT |
| schema-5 condition cache | 未完成上传/其他机器生成 | 不需要 | 正式闭环每次 replan 在线运行 Qwen |
| FP32 VAE cache | 未完成上传/其他机器生成 | 不需要 | 正式闭环从当前仿真观测在线编码 |
| 400 行 formal manifest | 旧离线评测流程 | 不需要 | 不决定 LIBERO 闭环成功率 |
| Ego-WAM Exp44 eval kit | 私有 ModelScope dataset | 仅资产层可选 | 不能用 Ego-WAM venv/launcher/checkpoint 代替 FastWAM-H3 runtime |

### 3.1 官方 MiniMax-H3

ModelScope：

`https://www.modelscope.cn/models/MiniMax/MiniMax-H3`

恢复后应有：

```text
/root/wuqingman/models/MiniMax-H3/FL2VA/transformer
/root/wuqingman/models/MiniMax-H3/FL2VA/video_vae
/root/wuqingman/models/MiniMax-H3/FL2VA/text_encoder
/root/wuqingman/models/MiniMax-H3/FL2VA/processor
```

方案 B schema-4 checkpoint 只保存方案 B 新模块和 H3 LoRA，不复制官方 base
shards。加载时会校验 `base_h3_fingerprint`，所以不能换用另一份不匹配的 FL2VA
manifest。

### 3.2 Python 环境

私有 ModelScope dataset：

`https://www.modelscope.cn/datasets/wu578578/fastwam-h3-libero-dual-cache`

已上传文件：

```text
envs/h3_python_envs_20260826.tar.zst
```

约 7.15 GB，包含 `.venv-fastwam`，依赖基线包括
`transformers==4.57.6`。仓库当前 `pyproject.toml` 还固定了
`torch==2.7.1+cu128`、`accelerate==1.12.0`、
`deepspeed==0.18.5`、`modelscope==1.34.0` 等版本。

环境包必须恢复到 `/root/wuqingman`。venv 的 shebang 和解释器链接包含绝对
路径，不能把解压后的 venv 直接搬到另一个前缀使用。如果实际持久盘是：

```text
/HOME/sysu_xdliang/sysu_xdliang_3/HDD_POOL/wuqingman
```

应让 `/root/wuqingman` 指向该持久目录，或严格按照环境包原目录结构恢复。解压前
先用 `tar --zstd -tf` 检查顶层路径，避免多套一层目录。不要在不确认 archive
布局时盲目覆盖已有 `/root/wuqingman`。

方案 B 复用环境前必须运行下面的 import/version smoke；环境包内是否已经包含
当前机器可用的 LIBERO 安装不能靠文件名推断：

```bash
/root/wuqingman/.venv-fastwam/bin/python - <<'PY'
import mujoco
import torch
import transformers
from libero.libero import benchmark

print("torch", torch.__version__)
print("cuda", torch.cuda.device_count())
print("transformers", transformers.__version__)
print("mujoco", mujoco.__version__)
print("suites", sorted(benchmark.get_benchmark_dict()))
PY
```

若 CUDA、驱动或二进制依赖不兼容，应按方案 B 分支的 `pyproject.toml` 重建
环境，不要通过替换少数 `.so` 假装环境可用。

### 3.3 LIBERO simulator 资产

闭环评测需要的是 simulator 源码和官方评测资产，不是 LeRobot 视频数据：

```text
LIBERO Python source/installation
BDDL files
official init states
assets
~/.libero/config.yaml
MuJoCo 3.3.2
```

实际 LIBERO 根目录不在方案 A Git commit 中硬编码，必须以运行机器上的
`~/.libero/config.yaml` 为准。主机还必须有 NVIDIA driver，并能解析
`libEGL_nvidia.so.0`。无头运行需要：

```bash
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
```

Ego-WAM 的私有套件
`https://www.modelscope.cn/datasets/wu578578/exp44-eval-kit` 中据交接包含
LIBERO-src、BDDL、init states、assets、MuJoCo 3.3.2 配置和 EGL JSON。若本机
缺少 LIBERO 资产，可以只把它当作资产来源候选；不要复用其中的
`egowam-libero-mj332` venv、Exp44 launcher、SenseNova checkpoint 或 Ego-WAM
归一化统计来运行 FastWAM-H3。复用后仍必须通过本节 import、config、EGL 和
真实 environment reset smoke。

### 3.4 LIBERO LeRobot 数据

训练/cache 数据来自：

`https://huggingface.co/datasets/yuanty/LIBERO-fastwam`

解压后目录为：

```text
libero_spatial_no_noops_lerobot
libero_object_no_noops_lerobot
libero_goal_no_noops_lerobot
libero_10_no_noops_lerobot
```

它只在以下情况需要下载：重新训练、重算 cache、重新生成或核验
`dataset_stats.json`。正式闭环 2,000 episode 不从这些 LeRobot 目录取初始
观测或动作。

### 3.5 方案 A 权重和归一化统计

方案 A 已知评测文件：

```text
/root/wuqingman/eval_ckpts/
  scheme-a-schema5-fp32-dual-cache-b2-nogc-100k-20260824/
    step_010000.pt
    dataset_stats.json
```

固定 SHA256：

```text
step_010000.pt
74e7a44d09c70837e7bbafb331640a13d5864d75b76c92cb007fe969a27f92d5

dataset_stats.json
d0f5f91129133c49e1fc3bcf3dc4edbf72e34af6704cb6cb152bc04de8362286
```

这两个 SHA 只描述方案 A 正式运行。方案 B checkpoint 必须换成方案 B 训练输出，
重新计算并冻结 SHA。方案 B 当前 processor 仍为 8 维 state、7 维 action、
min/max normalization，摄像头和 action/state 数据合同与方案 A 相同，因此方案 A
`dataset_stats.json` 是可复用候选；但接手者必须验证方案 B 实际训练使用的 stats
文件和 SHA，不能仅凭文件名判断。

私有模型仓库：

`https://www.modelscope.cn/models/wu578578/fastwam-h3-scheme-a-weights`

其中：

```text
checkpoints/H3ActionDiT_video_interp_1024hdim.pt
checkpoints/H3ActionDiT_video_interp_1024hdim.pt.manifest.json
```

这是方案 A 的 Action Expert 初始化权重，不是完整训练 checkpoint。方案 A 正式
评测配置本身也设置 `skip_dit_load_from_pretrain=true`、
`action_dit_pretrained_path=null`，随后加载完整 step checkpoint。方案 B 没有独立
ActionDiT，禁止在方案 B 评测 runtime 中加载该文件。

## 4. 方案 A 正式评测协议

外层 LIBERO 成功率协议应作为方案 B 的对照基线保持不变：

- suites：`libero_spatial`、`libero_object`、`libero_goal`、`libero_10`。
- 每个 suite 10 个 task；每个 task 50 个官方 init state；总计 2,000 episode。
- 不重复 init state；任何 task 不足 50 个 init state 应 fail closed。
- 每个 episode 开始先执行 30 步 no-op。
- 每次预测 32 个 action，只执行前 10 个，然后读取新观测重新规划。
- `libero_spatial/object/goal` 最多 400 个任务步；`libero_10` 最多 700。
- gripper binarization 开启；action ensemble 关闭。
- 每次 replan 使用当前 agentview、wrist image、state 和 instruction 在线运行 Qwen。
- 以官方 LIBERO 环境返回的 `done` 作为成功；保存全部 rollout 视频。
- 方案 A 推理 sigma points 为 10；CFG-distilled 单分支，text/action CFG 都为 1，
  negative prompt 为空。

方案 A 把 8 张 H20 96 GB 固定为 4 个双卡 worker：

```text
物理卡 0,1 -> local cuda:0 跑 Qwen，local cuda:1 跑 H3
物理卡 2,3 -> local cuda:0 跑 Qwen，local cuda:1 跑 H3
物理卡 4,5 -> local cuda:0 跑 Qwen，local cuda:1 跑 H3
物理卡 6,7 -> local cuda:0 跑 Qwen，local cuda:1 跑 H3
```

每个 worker 只加载一次模型，然后顺序跑所分配 task。这个拓扑可以作为方案 B
首选，但不能未经真实 smoke 就写死为“已验证”：方案 B 每次 action 推理同时去噪
22-frame video latent 和 32 个 action rows，显存和时延不同于方案 A 的 5-frame
几何。

## 5. 方案 A 的输入、输出和在线推理路径

每次 replan 的输入处理为：

1. 取 LIBERO `agentview` 和 `wrist` 两路 RGB。
2. 每路中心裁剪/缩放到 224×224，水平拼成 224×448。
3. 像素映射到 `[-1, 1]`。
4. state 由 `eef position(3) + quaternion->axis-angle(3) + gripper qpos(2)`
   组成 8 维向量。
5. 使用训练对应的 `dataset_stats.json` 和 `FastWAMProcessor` 归一化 state。
6. prompt 使用训练相同的 `DEFAULT_PROMPT` 包装 task description。
7. 在线 Qwen 将当前双相机图像和 instruction 编成 H3 condition。
8. 模型输出 32×7 normalized action，processor 反归一化后恢复 LIBERO gripper
   符号约定并二值化。

方案 A 的 `prepare_model_for_eval()` 只调用 `.eval()`，不能对整个模型调用
`.to(cuda:1)`，否则会把原本放在 local `cuda:0` 的 Qwen 一起移动，破坏双卡布局。
方案 B 移植时也要保留这个原则。

## 6. 方案 A 原始运行方法

以下命令仅用于复现方案 A，不可把 A checkpoint 换个文件名后当作 B 评测。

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

运行前检查：

```bash
cd "$FASTWAM_ROOT"
git branch --show-current
git log -1 --oneline
sha256sum "$H3_CKPT"
sha256sum "$H3_STATS"
nvidia-smi -L
ldconfig -p | grep libEGL_nvidia.so.0
```

方案 A 两条 smoke：

```bash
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

方案 A 正式 2,000 episode：

```bash
"$H3_PYTHON" experiments/libero/run_h3_libero_pair_manager.py \
  ckpt="$H3_CKPT" \
  EVALUATION.dataset_stats_path="$H3_STATS" \
  EVALUATION.mode=formal \
  EVALUATION.output_dir=/root/wuqingman/evaluate_results/h3_scheme_a_step010000_formal
```

输出结构：

```text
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

只有 40 个 task JSON 合法且恰好覆盖 2,000 episode 时才允许写
`summary.json`。最终成功率读取：

```bash
jq '.completeness, .suites, .overall' \
  /root/wuqingman/evaluate_results/h3_scheme_a_step010000_formal/summary.json
```

## 7. 方案 B 可以直接继承的内容

以下内容与模型内部架构无关，可以保留：

- LIBERO 四 suite、10 tasks、50 init states、2,000 episodes 的成功率协议。
- official init state、BDDL、assets、MuJoCo 3.3.2 和 EGL 无头渲染设置。
- 30 no-op、32-action horizon、执行前 10 步再 replan、各 suite 最大步数。
- agentview+wrist 双相机预处理、8 维 proprio 提取。
- 使用与训练一致的 `FastWAMProcessor` 做 state normalization 和 action
  denormalization，以及 LIBERO gripper 恢复/二值化。
- 每次 replan 在线 Qwen；不使用 schema-5/VAE cache 或 400 行离线名单。
- manager/worker 的长驻双卡进程、任务分配、断点续跑和输出目录布局。
- run contract、clean worktree、artifact SHA、task result partition、40-task
  completeness 和只在完整时写 summary 的 fail-closed 机制。
- 全量 rollout 视频保存和以 `done` 统计 success rate。

## 8. 方案 B 必须修改的内容

### 8.1 模型和 checkpoint

方案 B 当前 `FastWAMH3.infer_action()` 仍提供 evaluator-compatible API，但其
内部调用联合 sampler；返回仍是：

```python
{"action": output["action"]}
```

因此 LIBERO rollout 主体可继续调用 `model.infer_action()`。但模型实例必须由
方案 B `fastwam.runtime.create_fastwam_h3` 构造，并通过
`FastWAMH3.load_checkpoint()` 加载严格 schema-4：

```text
schema_version = 4
backbone = MiniMax-H3-FL2VA-Scheme-B-v1
scheme_b_new_modules
h3_lora
base_h3_fingerprint
```

禁止为“兼容”而回退到 `strict=False`、裸 `load_state_dict()` 或方案 A
Action Expert loader。正式模式应把方案 B checkpoint SHA 和 base H3 fingerprint
写入 run contract。

### 8.2 22-frame 推理几何

这是最容易照搬出错的地方。

方案 A eval config 使用：

```text
data.train.num_frames = 33 actions/state steps
data.train.action_video_freq_ratio = 8
推导 num_video_frames = (33 - 1) / 8 + 1 = 5
```

方案 B 生产训练 config 使用：

```text
data.train.num_frames = 33
data.train.num_video_frames = 22
data.train.action_video_freq_ratio = null
action_horizon = 32
action_fps = 24 * 32 / 21 = 36.57142857142857
```

当前通用 `experiments/libero/eval_libero_single.py` 的
`_get_num_video_frames()` 仍通过 `action_video_freq_ratio` 做除法。直接在方案 B
config 上调用会因 `null` 报错。方案 B eval 应显式读取
`cfg.data.train.num_video_frames`，并向 `infer_action()` 传 `22`。不要为了复用旧
helper 把方案 B 临时改回 5 帧；这会改变训练/推理几何和 Action RoPE clock。

方案 B 的 `infer_action()` 虽然只把 action 返回给 evaluator，内部仍会联合去噪
video latents，且 `load_vae=true` 是必需的。`visualize_future_video=false` 只表示
不 decode/保存预测视频，不表示可以跳过联合 video latent sampling。

### 8.3 正式门禁常量

移植的 `sim_libero_h3_closed_loop.yaml` 和 manager 中不得保留方案 A：

```text
checkpoint SHA 74e7a44d...
num_video_frames 5
num_frames/action_video_freq_ratio 的 A-only 组合
Action Expert presence/load assertions
方案 A code commit 或 output directory 名
```

先得到准备评测的方案 B checkpoint 后执行 `sha256sum`，把新 SHA、方案 B code
commit、stats SHA、22-frame geometry、scheduler shifts、LoRA 配置和 base H3
fingerprint 固定进 Scheme-B run contract。每个不同 checkpoint/协议必须使用新的
输出目录。

### 8.4 双卡资源验证

可以沿用 Qwen local `cuda:0`、H3 local `cuda:1`，但必须先验证：

1. 方案 B schema-4 checkpoint 成功严格加载。
2. 一次真实 replan 以 22 frames、32 actions、10 sigma points 完成。
3. 两张卡峰值显存没有逼近 OOM，连续两个 episode 无显存增长。
4. smoke 的每 episode 耗时用于估算 2,000 episode ETA。
5. 如一对双卡无法容纳，不得静默降低帧数或改 sampler；应重新设计部署拓扑并把
   新拓扑写入 contract。

## 9. 建议的方案 B 改造顺序

1. 从方案 A 分支提取 manager、worker、contract、runtime-utils 及对应测试。
2. 在方案 B 新建独立 config，例如 `sim_libero_h3_scheme_b_closed_loop.yaml`，不要
   覆盖方案 A config 名称或沿用其 artifact SHA。
3. 保留 LIBERO rollout、processor、动作反归一化、gripper、结果 JSON 和视频逻辑。
4. 将模型构造固定为方案 B `create_fastwam_h3`，保留 Qwen/H3 分卡，使用严格
   schema-4 `load_checkpoint()`。
5. 将评测视频长度改为显式 `data.train.num_video_frames=22`；保留
   `action_horizon=32`、`replan_steps=10`。
6. 更新 formal protocol validator：冻结 B 的 22-frame geometry、scheduler、
   checkpoint SHA、stats SHA、base H3 fingerprint 和代码 commit。
7. 添加单元测试，至少覆盖：B config 可解析、22 frames 被传入
   `infer_action()`、`action_video_freq_ratio=null` 不再参与除法、A checkpoint 被
   拒绝、错误 B schema/fingerprint 被拒绝、双卡映射不被 whole-model `.to()`
   破坏、summary 必须恰好 2,000 episodes。
8. 先做不进 MuJoCo 的 checkpoint/model-load smoke，再做 1 task×2 init states
   的真实闭环 smoke；检查 task JSON、视频、显存和 ETA。
9. smoke 通过后冻结新 artifact SHA 和 protocol，使用全新输出目录跑 2,000
   episodes。

## 10. 方案 B 运行模板

下面是改造完成后的目标形态，不是当前分支已可直接执行的命令。文件名和方案 B
checkpoint 路径由实现者落地后确认：

```bash
export FASTWAM_ROOT=/root/wuqingman/FastWAM-H3-scheme-b-2026-08-30
export H3_PYTHON=/root/wuqingman/.venv-fastwam/bin/python
export H3_CKPT=/root/wuqingman/eval_ckpts/<scheme-b-run>/step_<N>.pt
export H3_STATS=/root/wuqingman/eval_ckpts/<scheme-b-run>/dataset_stats.json
export PYTHONPATH="$FASTWAM_ROOT:$FASTWAM_ROOT/src:${PYTHONPATH:-}"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export TOKENIZERS_PARALLELISM=false

cd "$FASTWAM_ROOT"
sha256sum "$H3_CKPT" "$H3_STATS"
```

预期 smoke 入口：

```bash
"$H3_PYTHON" experiments/libero/run_h3_libero_pair_manager.py \
  --config-name=sim_libero_h3_scheme_b_closed_loop.yaml \
  ckpt="$H3_CKPT" \
  EVALUATION.dataset_stats_path="$H3_STATS" \
  EVALUATION.mode=smoke \
  EVALUATION.num_trials=2 \
  EVALUATION.output_dir=/root/wuqingman/evaluate_results/h3_scheme_b_step<N>_smoke \
  'MULTIRUN.task_suite_names=[libero_spatial]' \
  MULTIRUN.tasks_per_suite=1 \
  'MULTIRUN.gpu_pairs=[[0,1]]'
```

预期 formal 入口：

```bash
"$H3_PYTHON" experiments/libero/run_h3_libero_pair_manager.py \
  --config-name=sim_libero_h3_scheme_b_closed_loop.yaml \
  ckpt="$H3_CKPT" \
  EVALUATION.dataset_stats_path="$H3_STATS" \
  EVALUATION.mode=formal \
  EVALUATION.output_dir=/root/wuqingman/evaluate_results/h3_scheme_b_step<N>_formal
```

如果最终 manager 不支持 Hydra `--config-name` 的放置方式，应把对应 config 设为
manager 默认值，或使用项目测试确认过的 Hydra 调用形式；不要在未实现前把本节
模板当作已验证命令。

## 11. 正式运行前验收清单

### 代码与 artifact

- [ ] 当前分支是 `codex/fastwam-h3-scheme-b-2026-08-30`，worktree clean。
- [ ] 记录完整 code commit，不只记录 7 位短 SHA。
- [ ] checkpoint 是 Scheme B schema-4 且 `backbone` 正确。
- [ ] `base_h3_fingerprint` 与本机官方 FL2VA 完全匹配。
- [ ] checkpoint 与 `dataset_stats.json` 的 SHA256 已写入 formal config/contract。
- [ ] 未加载方案 A step checkpoint 或 Action 初始化权重。

### 环境与资产

- [ ] `/root/wuqingman/.venv-fastwam/bin/python` 可执行，import/version smoke 通过。
- [ ] `~/.libero/config.yaml` 指向有效 BDDL、init states、assets。
- [ ] `mujoco.__version__ == 3.3.2`。
- [ ] 8 张 GPU 可见；`libEGL_nvidia.so.0` 可解析；EGL reset/render 通过。
- [ ] 官方 MiniMax-H3 `FL2VA/` 四个组件完整且 fingerprint 匹配。

### 推理语义

- [ ] 当前观测在线进入 Qwen，不读取训练 condition cache。
- [ ] 输入为 224×448 双相机图像和 8 维 normalized state。
- [ ] `num_video_frames=22`、`action_horizon=32`、推理 sigma points=10。
- [ ] 模型不接收 ground-truth future action。
- [ ] action 正确反归一化；gripper 恢复和 binarization 与方案 A 一致。
- [ ] 执行 10 步后重新读取仿真观测并 replan，形成真实闭环。

### smoke 与 formal

- [ ] 1 task×2 init-state smoke 产生 2 个真实 rollout 视频。
- [ ] task JSON 的 success/failure episode 集合无重叠且完整覆盖 `[0,1]`。
- [ ] 双卡 placement、峰值显存和每 episode 时间已记录。
- [ ] formal 固定为 4 suites×10 tasks×50 trials，恰好 2,000 episodes。
- [ ] 断点续跑只能复用相同 run contract 的 task JSON。
- [ ] 只有完整 `summary.json` 的 `overall.success_rate` 才可对外报告。

## 12. 禁止的捷径

- 不把 400 条离线样本、action loss、checkpoint load smoke 当作成功率。
- 不读取 schema-5/VAE cache 代替当前 MuJoCo 观测的在线条件编码。
- 不把方案 A checkpoint、Action init weight 或 SHA 写进方案 B formal 配置。
- 不通过 `strict=False` 忽略方案 B checkpoint schema/fingerprint 错误。
- 不为了让旧 helper 工作而把方案 B 的 22-frame 推理改回 5 frames。
- 不复用 Ego-WAM checkpoint、SenseNova tokenizer/stats、Exp44 launcher 或其 venv
  作为 FastWAM-H3 runtime。
- 不在缺少完整 `summary.json` 时报告“formal success rate”。
- 不用协议或 artifact 不同的旧 task JSON 拼接新结果。

方案 B 的正确迁移目标是：复用方案 A 已经验证过的 LIBERO 外层闭环协议、资产、
预处理和 fail-closed 结果管理，同时忠实加载方案 B schema-4 checkpoint，并用
方案 B 的 22-frame 联合 video/action sampler 产生动作。只有这两部分同时成立，
方案 A 与方案 B 的成功率才具有可比性。
