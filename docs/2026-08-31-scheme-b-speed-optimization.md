# FastWAM-H3 Scheme B 训练速度优化记录（8×H20 96GB）

日期：2026-08-31
代码基线：`d6ee6c5f247048fd5aab5cef0bd6a11f00885531` 加本文记录的本地性能改动
硬件：8×NVIDIA H20，单卡 `97871 MiB`

## 1. 固定测量口径

Baseline、Opt-01、Opt-02 正式对照均保持以下训练几何不变：

- ZeRO-2，8 GPUs，BF16；
- micro batch `1/GPU`，gradient accumulation `16`，global batch `128`；
- 22 RGB frames → 7 video latents，action horizon 32；
- `max_steps=100000`，原生 5000-step warmup scheduler horizon；
- seed、数据、cache、模型权重和 optimizer 配置不变；
- `log_every=10`，W&B/SwanLab 关闭，评估关闭；
- 每轮从 step 0 启动，采满 step 30 后向 launcher 发送 SIGINT，不触发 checkpoint 保存。

Opt-03 只把 gradient accumulation 从 `16` 改为 `8`，global batch 相应从
`128` 改为 `64`，用于区分 optimizer-step 延迟与固定样本吞吐；其 samples/s 按
global batch `64` 计算，不能把 step/s 与前三轮直接当作同等训练预算比较。

不用 `stop_after_step=30`，因为当前 canary 路径结束时会强制写约 166 GiB
DeepSpeed state。训练速度以日志时间戳计算，`start→10` 作为首段，正式稳态比较使用
`10→30`。同时用 `nvidia-smi` 每秒采集逐卡利用率、显存、功耗和时钟。

统一解析命令：

```bash
python scripts/analyze_scheme_b_benchmark.py \
  artifacts/performance_benchmarks/<RUN_ID>
```

## 2. 总结果

| 版本 | 变更 | 稳态窗口 | s/step | step/s | samples/s | 相对基准吞吐 | Trainer peak alloc/reserved | nvidia-smi 最大占用 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 原始 setting | 10→30 | 24.950 | 0.04008 | 5.130 | — | 80.69/85.66 GiB | 87.73 GiB |
| Opt-01 | 全有效 H3 key 不传冗余 bool mask | 10→30 | 23.850 | 0.04193 | 5.367 | +4.61% | 80.69/85.99 GiB | 88.06 GiB |
| Opt-02 | Opt-01 + 仅 checkpoint 前 40/50 blocks | 10→30 | 22.400 | 0.04464 | 5.714 | **+11.38%** | 82.38/88.00 GiB | 90.07 GiB |
| Opt-03 | Opt-02 + accumulation 8（global batch 64） | 10→30 | 11.250 | 0.08889 | 5.689 | +10.90% | 82.38/87.62 GiB | 89.69 GiB |

按稳态线性外推，100k optimizer steps 从约 `693.1 h`（28.88 天）降到
`622.2 h`（25.93 天），节省约 `70.8 h`（2.95 天）。该估算不含启动和
10k-step checkpoint I/O。

## 3. Baseline：原始 setting

Run：`scheme_b_baseline_2026-08-31_12-03-53`
训练循环开始：`2026-08-31 12:07:04 +08:00`

| 窗口 | 总秒数 | s/step | step/s | samples/s |
|---|---:|---:|---:|---:|
| start→10 | 253 | 25.300 | 0.03953 | 5.059 |
| 10→20 | 249 | 24.900 | 0.04016 | 5.141 |
| 20→30 | 250 | 25.000 | 0.04000 | 5.120 |
| **10→30** | **499** | **24.950** | **0.04008** | **5.130** |

训练窗口内各卡平均利用率为 `95.4%–96.9%`，p50 为 `98%–99%`，SM clock
稳定为 `1980 MHz`。这排除了 data loader 空转作为主要瓶颈，优化方向应是减少
模型计算或激活重算。

原始文件：

- `artifacts/performance_benchmarks/scheme_b_baseline_2026-08-31_12-03-53/train.log`
- `artifacts/performance_benchmarks/scheme_b_baseline_2026-08-31_12-03-53/gpu.csv`

## 4. Opt-01：省略全 True H3 key mask

当前 `B=1` collate 不会在单样本 Qwen rows 上产生 padding，因此 H3 key validity
在进入 50-block loop 前已知为全 True。原实现仍向每层 H3 主 SDPA 和 state SDPA
传 bool mask；优化后只有确定全有效时传 `attn_mask=None`，混合长度 batch 继续走
原 masked path，action padding mask 也保持不变。

在一张 H20 上按实际主注意力几何 `[B=1,S=916,H=56,D=128]` 做 BF16
forward+backward 微基准：

| SDPA 输入 | median | mean | p90 |
|---|---:|---:|---:|
| 全 True bool mask | 2.462 ms | 2.466 ms | 2.482 ms |
| `attn_mask=None` | 1.392 ms | 1.394 ms | 1.395 ms |

单次主注意力快 `43.4%`。两种合法等价路径的 BF16 输出最大绝对差为
`0.001953125`、平均绝对差为 `8.52e-5`，属于不同 fused kernel 的 BF16
舍入差异。

Run：`scheme_b_opt01_unmasked_h3_2026-08-31_12-26-02`
训练循环开始：`2026-08-31 14:45:21 +08:00`

| 窗口 | 总秒数 | s/step | step/s | samples/s |
|---|---:|---:|---:|---:|
| start→10 | 241 | 24.100 | 0.04149 | 5.311 |
| 10→20 | 237 | 23.700 | 0.04219 | 5.401 |
| 20→30 | 240 | 24.000 | 0.04167 | 5.333 |
| **10→30** | **477** | **23.850** | **0.04193** | **5.367** |

原始文件：

- `artifacts/performance_benchmarks/scheme_b_opt01_unmasked_h3_2026-08-31_12-26-02/train.log`
- `artifacts/performance_benchmarks/scheme_b_opt01_unmasked_h3_2026-08-31_12-26-02/gpu.csv`

## 5. Opt-02：只 checkpoint 前 40/50 blocks

增加 `model.gradient_checkpointing_blocks` 配置。`null` 保持旧行为（所有 blocks
checkpoint）；生产 task 固定为 `40`，即最后 10 个 blocks 保存激活，避免 backward
时重复一次 forward。

正式采用 40 前先做了两个完整 optimizer-step smoke：

| checkpoint blocks | 1→2 s/step | Trainer peak alloc/reserved | nvidia-smi 最大占用 | 决策 |
|---:|---:|---:|---:|---|
| 40/50 | 22.0 | 82.38/87.95 GiB | 90.01 GiB | 采用；余量约 5.57 GiB |
| 30/50 | 21.0 | 85.75/91.89 GiB | 93.96 GiB | 拒绝；余量仅约 1.62 GiB |

30/50 虽更快且短测未 OOM，但不足以覆盖样本长度变化和 allocator 抖动，不作为
100k 生产 setting。

正式 Run：`scheme_b_opt02_unmasked_h3_ckpt40_2026-08-31_15-15-16`
训练循环开始：`2026-08-31 15:28:14 +08:00`

| 窗口 | 总秒数 | s/step | step/s | samples/s |
|---|---:|---:|---:|---:|
| start→10 | 228 | 22.800 | 0.04386 | 5.614 |
| 10→20 | 225 | 22.500 | 0.04444 | 5.689 |
| 20→30 | 223 | 22.300 | 0.04484 | 5.740 |
| **10→30** | **448** | **22.400** | **0.04464** | **5.714** |

训练窗口逐卡平均利用率为 `95.4%–96.9%`，p50 为 `98%–99%`，实际最大占用
`90.07/95.58 GiB`。

原始文件：

- `artifacts/performance_benchmarks/scheme_b_opt02_unmasked_h3_ckpt40_2026-08-31_15-15-16/train.log`
- `artifacts/performance_benchmarks/scheme_b_opt02_unmasked_h3_ckpt40_2026-08-31_15-15-16/gpu.csv`

## 6. Opt-03：gradient accumulation 16 → 8

Run：`scheme_b_opt03_ga8_2026-08-31_17-01-06`
训练循环开始：`2026-08-31 17:02:08 +08:00`

除 `gradient_accumulation_steps=8` 外完全复用 Opt-02。每卡 micro batch 仍为 `1`，
因此 global batch 从 `128` 降到 `64`。

| 窗口 | 总秒数 | s/step | step/s | samples/s |
|---|---:|---:|---:|---:|
| start→10 | 116 | 11.600 | 0.08621 | 5.517 |
| 10→20 | 113 | 11.300 | 0.08850 | 5.664 |
| 20→30 | 112 | 11.200 | 0.08929 | 5.714 |
| **10→30** | **225** | **11.250** | **0.08889** | **5.689** |

与 Opt-02 的 GA=16 相比，optimizer step 时间下降 `49.78%`，但 samples/s 从
`5.714` 降到 `5.689`（`-0.44%`）。也就是说 accumulation 是 optimizer-step
延迟的主要组成部分，却不是固定样本训练速度的瓶颈；减少 accumulation 主要是减少
每次更新看到的样本数。

两种训练预算的含义不同：

| 口径 | GA=16 | GA=8 | 结论 |
|---|---:|---:|---|
| 固定 100k optimizer updates | 12.8M samples，约 25.93 天 | 6.4M samples，约 13.02 天 | 墙钟减半，但样本预算也减半 |
| 固定 12.8M samples | 100k updates，约 25.93 天 | 200k updates，约 26.04 天 | GA=8 略慢约 0.44% |

固定样本预算时，GA=8 应同时使用 `max_steps=200000`，使 5% warmup 自动变为
`10000` updates；若要保持 checkpoint 的样本间隔，还应使用 `save_every=20000`。
固定 100k updates 时，warmup 覆盖样本会从 `640k` 减到 `320k`，且 global batch
减半可能需要重新验证学习率和最终质量。

原始文件：

- `artifacts/performance_benchmarks/scheme_b_opt03_ga8_2026-08-31_17-01-06/train.log`
- `artifacts/performance_benchmarks/scheme_b_opt03_ga8_2026-08-31_17-01-06/gpu.csv`

## 7. 生产配置与验证

Scheme-B task 已默认包含：

```yaml
model:
  use_gradient_checkpointing: true
  gradient_checkpointing_blocks: 40
```

为避免依赖默认值，生产命令也可显式加入：

```bash
model.gradient_checkpointing_blocks=40
```

全有效 attention mask 快路径自动判断，不需要额外 override。padding batch 会自动
回退到原 masked path。

代码验证：

```text
tests/models/minimax_h3: 164 passed
tests/: 188 passed
repo-root pytest collection: blocked only by optional third_party/RoboTwin
dependencies `openai` and `sapien`, before running any test
```

正式 100k 启动前仍应确认 8 卡为空闲；若后续数据几何、batch size、prompt cache
schema 或模型宽度发生变化，必须重新做显存 smoke 和 30-step 速度基准，不能直接
沿用 `gradient_checkpointing_blocks=40`。
