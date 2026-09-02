# FastWAM-H3 Scheme B：8×H20 100k 大规模训练启动手册

记录本机（`/root/wuqingman`，8×NVIDIA H20 ~96GB）在 2026-08-30 实际可用的启动方式。
代码 commit：`d6ee6c5`（分支 `codex/fastwam-h3-scheme-b-2026-08-30` / readiness 工作分支）。

正式 readiness 计划仍要求 Task 0–7 GO 后再开 100k；本机因用户明确要求，在 VAE 审计并行时用下方命令启动。

---

## 1. 目录与依赖

| 角色 | 路径 |
|------|------|
| 训练仓库 | `/root/wuqingman/FastWAM-H3-scheme-b-train-96g-2026-08-30` |
| Python venv | `/root/wuqingman/.venv-fastwam` |
| H3 权重 | `/root/wuqingman/models/MiniMax-H3/FL2VA` |
| VAE cache（22f→7 latent） | `/root/wuqingman/FastWAM/data/h3_vae_cache/libero_2cam224_f22_v1` |
| Condition cache（schema-5） | `/root/wuqingman/FastWAM/data/h3_condition_cache/libero_2cam224_post_refiner_v5_20260830_200059/libero_2cam224_post_refiner_v5` |
| LIBERO 数据 | `/root/wuqingman/FastWAM/data/libero_mujoco3.3.2` |

仓库内需已有软链（首次启动前检查）：

```bash
REPO=/root/wuqingman/FastWAM-H3-scheme-b-train-96g-2026-08-30
ln -sfn /root/wuqingman/FastWAM/data/h3_vae_cache/libero_2cam224_f22_v1 \
  "$REPO/data/h3_vae_cache/libero_2cam224_f22"
ln -sfn /root/wuqingman/FastWAM/data/h3_condition_cache/libero_2cam224_post_refiner_v5_20260830_200059/libero_2cam224_post_refiner_v5 \
  "$REPO/data/h3_condition_cache/libero_2cam224"
ln -sfn /root/wuqingman/FastWAM/data/libero_mujoco3.3.2 \
  "$REPO/data/libero_mujoco3.3.2"
```

**不要**从 `/mnt` ossfs 上直接训练；cache/数据必须在本地盘。

---

## 2. 环境变量

```bash
export FASTWAM_WORK_ROOT=/root/wuqingman
export FASTWAM_REPO=$FASTWAM_WORK_ROOT/FastWAM-H3-scheme-b-train-96g-2026-08-30
export FASTWAM_VENV=$FASTWAM_WORK_ROOT/.venv-fastwam
export H3_MODEL_PATH=/root/wuqingman/models/MiniMax-H3/FL2VA
export VAE_CACHE_DIR=$FASTWAM_REPO/data/h3_vae_cache/libero_2cam224_f22
export CONDITION_CACHE_DIR=$FASTWAM_REPO/data/h3_condition_cache/libero_2cam224
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export TOKENIZERS_PARALLELISM=false
export NCCL_ASYNC_ERROR_HANDLING=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
# 关键：必须把 venv 放在 PATH 最前，否则会误用 /usr/local/bin/accelerate
export PATH=$FASTWAM_VENV/bin:$PATH
export PYTHONPATH=$FASTWAM_REPO/src
cd "$FASTWAM_REPO"
```

也可 source 已有 env 文件后再强制修正 PATH：

```bash
source "$FASTWAM_REPO/artifacts/training_readiness_96gb/scheme_b_96gb_2026-08-30_20-21-02/shell_env.sh"
export PATH=$FASTWAM_VENV/bin:$PATH
export PYTHONPATH=$FASTWAM_REPO/src
```

版本核验（应匹配）：

```bash
python - <<'PY'
import accelerate, deepspeed, torch
print(torch.__version__, accelerate.__version__, deepspeed.__version__)
# 期望: 2.7.1+cu128  1.12.0  0.18.5
PY
which accelerate   # 必须是 .../.venv-fastwam/bin/accelerate
```

---

## 3. 为何不用 `train_experiment37.sh`

`scripts/train_experiment37.sh` **强制要求** `SWANLAB_API_KEY`。
本机当时没有该 key，因此改用同等配置的 `scripts/train_zero2.sh`，并显式 `swanlab.enabled=false`。

若已设置 `SWANLAB_API_KEY`，可改用：

```bash
export MASTER_PORT=29671
export RUN_ID="experiment37_scheme_b_96gb_$(date +%Y-%m-%d_%H-%M-%S)"
nohup bash scripts/train_experiment37.sh \
  model.model_path="$H3_MODEL_PATH" \
  data.train.h3_vae_cache_dir="$VAE_CACHE_DIR" \
  data.train.h3_condition_cache_dir="$CONDITION_CACHE_DIR" \
  model.gradient_checkpointing_blocks=40 \
  output_dir="$FASTWAM_REPO/artifacts/experiment37_runs/$RUN_ID" \
  stop_after_step=null \
  max_steps=100000 \
  batch_size=1 \
  gradient_accumulation_steps=16 \
  save_every=10000 \
  max_checkpoints=2 \
  save_final_checkpoint=true \
  eval_every=0 \
  > "$FASTWAM_REPO/experiment37_scheme_b_96gb.log" 2>&1 &
echo $! > "$FASTWAM_REPO/experiment37_scheme_b_96gb.pid"
```

---

## 4. 本机实际成功的 100k 启动命令（无 SwanLab）

```bash
export MASTER_PORT=29671
export RUN_ID="experiment37_scheme_b_96gb_parallel_$(date +%Y-%m-%d_%H-%M-%S)"
LOG=$FASTWAM_REPO/experiment37_scheme_b_96gb.log
PIDF=$FASTWAM_REPO/experiment37_scheme_b_96gb.pid
OUT=$FASTWAM_REPO/artifacts/experiment37_runs/$RUN_ID
mkdir -p "$(dirname "$OUT")"
: > "$LOG"

nohup env PATH="$FASTWAM_VENV/bin:$PATH" PYTHONPATH="$FASTWAM_REPO/src" \
  bash scripts/train_zero2.sh 8 \
  task=libero_h3_uncond_2cam224_1e-4 \
  model.model_path="$H3_MODEL_PATH" \
  data.train.h3_vae_cache_dir="$VAE_CACHE_DIR" \
  data.train.h3_condition_cache_dir="$CONDITION_CACHE_DIR" \
  model.gradient_checkpointing_blocks=40 \
  output_dir="$OUT" \
  stop_after_step=null \
  max_steps=100000 \
  batch_size=1 \
  gradient_accumulation_steps=16 \
  save_every=10000 \
  max_checkpoints=2 \
  save_final_checkpoint=true \
  eval_every=0 \
  wandb.enabled=false \
  swanlab.enabled=false \
  >> "$LOG" 2>&1 &
echo $! | tee "$PIDF"
```

### 生产几何（不要擅自改）

- ZeRO-2（`scripts/ds_configs/ds_zero2_config.json`，`stage=2`）
- `batch_size=1`，`gradient_accumulation_steps=16`（全局有效 batch = 8×1×16）
- 22 RGB frames → 7 latent，action horizon 32，BF16，前 40/50 H3 blocks 使用 gradient checkpointing
- `max_steps=100000`，`save_every=10000`，`max_checkpoints=2`

ZeRO-2 OOM / 显存余量不足时：**停止**，不要临时缩架构、也不要擅自切 ZeRO-3。

---

## 5. 启动后检查

```bash
# 进程
ps -p "$(cat $FASTWAM_REPO/experiment37_scheme_b_96gb.pid)" -o pid,etime,cmd

# 日志尾部（约 1–2 分钟内应开始占满显存；首个 step 日志约在启动后数分钟）
tail -f $FASTWAM_REPO/experiment37_scheme_b_96gb.log

# GPU
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
```

正常 step 行示例：

```text
epoch=0 step=30/100000  ...  speed=0.04 step/s, 5.01 samples/s  peak=80.69/85.66 GiB
```

原始 setting 复测稳态为 **24.95 s / optimizer step**。2026-08-31 的安全优化
setting（全有效 H3 attention mask 快路径 + 前 40/50 blocks checkpoint）为
**22.40 s / optimizer step**、**5.714 samples/s**，吞吐提升 **11.38%**。
详细测量见 `docs/2026-08-31-scheme-b-speed-optimization.md`。

本次已启动 run：

- `RUN_ID=experiment37_scheme_b_96gb_parallel_2026-08-30_22-35-26`
- PID 文件：`$FASTWAM_REPO/experiment37_scheme_b_96gb.pid`
- 日志：`$FASTWAM_REPO/experiment37_scheme_b_96gb.log`
- 输出：`$FASTWAM_REPO/artifacts/experiment37_runs/experiment37_scheme_b_96gb_parallel_2026-08-30_22-35-26`

---

## 6. 停止 / 恢复

停止（向 launcher 发信号；确认 8 卡进程退出）：

```bash
kill "$(cat $FASTWAM_REPO/experiment37_scheme_b_96gb.pid)"
# 如有残留 train.py，再按 PID 清理；确认 nvidia-smi 无训练进程
```

从 DeepSpeed state 恢复（示例；路径以实际 checkpoint 为准）：

```bash
# resume 指向 state 目录，例如 .../checkpoints/state/step_010000
bash scripts/train_zero2.sh 8 \
  task=libero_h3_uncond_2cam224_1e-4 \
  model.model_path="$H3_MODEL_PATH" \
  data.train.h3_vae_cache_dir="$VAE_CACHE_DIR" \
  data.train.h3_condition_cache_dir="$CONDITION_CACHE_DIR" \
  model.gradient_checkpointing_blocks=40 \
  output_dir="$OUT" \
  resume="$OUT/checkpoints/state/step_010000" \
  max_steps=100000 \
  batch_size=1 \
  gradient_accumulation_steps=16 \
  ...
```

---

## 7. 常见失败

| 现象 | 原因 | 处理 |
|------|------|------|
| `huggingface-hub` / transformers ImportError | 用了系统 `/usr/local/bin/accelerate` | `PATH` 把 `.venv-fastwam/bin` 放最前 |
| `SWANLAB_API_KEY is required` | 走了 `train_experiment37.sh` | 设 key，或改用 `train_zero2.sh` + `swanlab.enabled=false` |
| `HFValidationError` / 假 repo id | `data/libero_mujoco3.3.2` 未挂好 | 链到本地完整 LIBERO |
| 相对 cache 路径找不到 | 仓库内 cache 软链缺失 | 按第 1 节重建软链 |

---

## 8. 相关文档

- Readiness 全流程：`docs/superpowers/plans/2026-08-30-fastwam-h3-scheme-b-8x96gb-training-readiness.md`
- Scheme B 规格：`docs/superpowers/specs/2026-08-30-fastwam-h3-scheme-b.md`
