# H3 动作反事实评测设计

## 目标

为 Git commit `2a2a90bcbf7b9f7c9262be9b44948618f2c68005` 对应的
FastWAM-H3 Scheme A 增加离线诊断评测。该评测判断：与全零动作或不匹配动作相比，
输入与 LIBERO 样本匹配的动作轨迹时，模型的视频去噪预测是否更准确。

这项评测主要服务 B3，用于检查动作到视频的耦合；同时也为 A2 提供早期信号。
它不等同于闭环评测，也不衡量任务成功或失败。

## 基线约束

- 运行时行为只以 commit `2a2a90b` 为准；之后新增但未提交的文档和 audit JSON
  不能作为运行时依据。
- 原生 `FastWAMH3.infer()` 会同时采样视频和动作，并拒绝传入真实 `action`。
  评测代码不得把这种联合采样描述成动作条件视频生成。
- 评测不得修改 `FastWAMH3.infer()`、scheduler、cache schema、cache provenance、
  VAE 编码过程或模型 checkpoint 格式。
- Action RoPE `inv_freq` 仍可训练的已知问题不属于本次改动范围。

## 评测定义

对每个选中的 LIBERO 样本和每个指定的 `base_progress`，分别调用三次
`FastWAMH3.training_loss()`：

1. `real`：当前样本真实的归一化动作轨迹。
2. `zero`：与真实动作形状相同的全零张量。
3. `shuffled`：来自另一个已选样本的归一化动作轨迹。

三次调用必须使用完全相同的首帧、完整真实视频、状态、文本条件、VAE posterior
moments、keyframe latents、`base_progress`、video noise、action noise、keyframe noise
和随机种子。每次调用前恢复相同的 CPU 和 CUDA RNG 状态，确保
`training_loss()` 内部采样出的 VAE posterior noise 也完全一致。三次调用中只有
clean action trajectory 不同。

默认使用 `0.25`、`0.5`、`0.75` 三个 progress，分别覆盖低、中、高噪声区间，
报告中不额外赋予它们超出 scheduler 定义的物理含义。

评测使用前 `N` 个 dataset index，与现有缓存脚本的 `max_samples=N` 行为一致。
`N` 至少为 2。对于位置 `i` 的样本，shuffled action 来自
`(i + floor(N/2)) mod N`，从而避免样本与自身配对，并保证所有动作都来自已缓存
的小样本集合。

## 指标

每个 sample/progress 组合记录：

- `loss_video_real`、`loss_video_zero`、`loss_video_shuffled`；
- `zero_margin = loss_video_zero - loss_video_real`；
- `shuffled_margin = loss_video_shuffled - loss_video_real`；
- margin 除以 `max(loss_video_real, 1e-12)` 得到的相对 margin；
- real action 的视频 loss 是否分别低于 zero 和 shuffled action。

正 margin 支持模型中存在动作到视频的有效耦合。总 margin 为零或负数时，不能仅凭
这一项确定原因；可能原因包括动作耦合较弱、checkpoint 尚未训练、样本本身较难，
或评测覆盖不足。

汇总结果需要在全部样本和每个 progress 分组内分别报告均值、中位数和胜率。
本评测不报告 PSNR、SSIM、rollout success 或因果意义上的任务成功率，因为它评估的
是去噪目标，而不是解码后的 rollout。

## 组件

### `scripts/eval_h3_action_counterfactual.py`

这是一个复用现有 `train` 配置的 Hydra 入口，负责：

- 实例化配置指定的 LIBERO dataset 和 Scheme-A 模型；
- 要求样本具有 schema-5 condition cache 和 FP32 VAE cache；
- 可加载 Scheme-A schema-3 训练 checkpoint；
- 默认拒绝在没有训练 checkpoint 的情况下评测；只有显式设置
  `counterfactual_eval.allow_untrained_initialization=true` 才允许使用初始化权重；
- 执行确定性的 real/zero/shuffled 对比；
- 输出一份 JSON 报告和一份扁平的 CSV 明细。

脚本内部保留少量纯函数，分别处理动作配对、RNG 隔离的 loss 计算和结果汇总，
从而可以在不加载完整 H3 的情况下进行单元测试。

### `tests/test_h3_action_counterfactual_eval.py`

单元测试使用小张量验证真实 helper 行为；只有完整 H3 模型边界使用轻量 test double。
测试覆盖：

- shuffled 配对不会把任何已选样本与自身配对；
- real/zero/shuffled 三种 action 的形状和值符合定义；
- 三种 action 不同，但依赖 RNG 的 noise 完全一致；
- margin 和胜率符合独立手工计算的期望值；
- 正式评测在缺少训练 checkpoint 时失败，显式 smoke 模式允许只使用初始化权重。

## Cache 与模型准备

在当前单张 A800 服务器上，使用 commit `2a2a90b` 内的脚本生成确定性的 8 条
小样本 cache：

- schema-3 condition cache：`max_samples=8`，batch size 1；
- schema-5 转换：`max_files=8`，batch size 1；
- schema-5 补齐：`max_samples=8`，batch size 1；
- FP32 VAE cache：`max_samples=8`；
- 对同样的 8 条样本执行 condition cache 和 VAE cache partial audit。

当前 Pod 只有一张 GPU，因此所有命令使用单进程启动，不使用
`torchrun --nproc_per_node=8`。官方 MiniMax-H3 的 `FL2VA/` 存放在用户 HDD 工作
目录下；当前服务器不能写入 `/root/wuqingman`。现有 schema-5 provenance 检查和
VAE 两次 FP32 encode 均保持不变。

## Checkpoint 与报告安全约束

4.83 GB 的 `H3ActionDiT_video_interp_1024hdim.pt` 只是初始化权重。它可以用于
验证评测管线是否跑通，但不能作为科研评测结果。

正式报告必须使用 `FastWAMH3.save_checkpoint()` 生成的 Scheme-A schema-3
训练 checkpoint。报告 metadata 包含：源 Git commit、checkpoint 路径、文件大小、
SHA-256、schema version、训练 step、backbone 名称、base-H3 fingerprint、随机种子、
progress 列表、样本 index、cache 目录和明确的 initialization-only 标记。

JSON 和 CSV 均先写入临时文件，再通过 rename 原子替换目标文件，防止中断的任务
留下看起来完整但实际不完整的报告。

## 失败处理

遇到以下情况时，评测必须在模型计算前失败：

- 请求的样本少于 2 条；
- progress 不在 `[0, 1]` 范围内；
- 正式评测没有提供 checkpoint；
- checkpoint 不存在，或未通过现有 schema/config/fingerprint 校验；
- 缺少必要的 cached tensor；
- shuffled action 与 real action 形状不同；
- 任一指标不是有限数值。

如果错误与特定样本或 action variant 有关，错误信息需要包含 dataset index 和
variant。脚本不得静默跳过无效样本。

## 验收标准

1. 新单元测试必须先因功能缺失而失败，再在实现后通过。
2. 现有 H3 inference、training-contract、condition-cache、VAE-cache 和 trainer-eval
   测试仍然通过。
3. 8 条 schema-5 和 VAE 小缓存通过 partial audit。
4. initialization-only 的两样本 smoke run 能生成 JSON 和 CSV，并明确记录
   `initialization_only: true`。
5. 获得训练 checkpoint 后，同一命令能在关闭 initialization-only 模式的情况下
   运行，并记录通过校验的 checkpoint metadata。

## 非目标

- 为原生 H3 inference 增加真实动作条件。
- 在 rollout 过程中强制固定 action latent。
- 解码五帧 H3 视频或计算像素指标。
- LIBERO simulator 成功率或长时闭环评测。
- 修改生产 cache 生成、audit 语义、模型结构、optimizer 参数归属或训练行为。
