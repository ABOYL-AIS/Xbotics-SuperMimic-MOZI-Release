## Stage-3 微调起点核验

原 Stage-1b 的 `train/checkpoints/` 归档了第 1,024、2,048、3,072、4,096 次的 ONNX。上游 `SuperMimicRunner.save_checkpoint` 每次覆写顶层三个训练文件。现存 `actor.pt`、`critic.pt`、`world_model.pt` 的 SHA-256 全部吻合 Stage-1b 最终清单，`status.json` 记录迭代 4,096。项目输出目录与原交付附件中均未找到第 2,048 次的三份训练权重。

从经校验的 Stage-1 B 训练权重重放 Stage-1b，沿用冻结动作、原训练源和奖励补丁、GPU 1、种子 42、512 个并行环境与原 4,096 次训练配置，在第 2,048 次保存后停止。两份导出的图结构相同，6 个参考动作张量逐值相等，28 个策略与归一化张量逐个出现差异。32 个固定伪随机观测探针的动作最大绝对差为 3.00346。原始训练与重放在该次记录的策略奖励分别为 27.23465 与 24.70521。逐张量差值、文件 SHA-256 和 32 次训练日志采样见 `origin_comparison.json` 与 `replay_curve.csv`。重放未通过起点核验，Stage-3 续训及微调后指标待原训练归档。

## 冻结策略复跑

评测使用 `policy_iter2048.onnx`（SHA-256 `38b3fe2a3b79d6835bead11407aa747df81925229a9db48e21559b5a885fa9ca`）和 Stage-2 的 5 动作 × 3 延迟。两端各存活 15/15、成功 12/15。8 份复跑数据逐字节吻合已审基线（gzip 按解压内容比较）。逐工况配对表、两端步末原始帧、双足接触与误差表复用 `eval/records/stage2-2bc2d70/`，完整复跑输出在 `$LAB_OUT_ROOT/xbotics-supermimic/stage3-baseline-1a27c36/`。

- `interface_bam.csv.gz` 记录左转在 3 种延迟 × 前 5 个控制区间 × 5 个子步 × 19 轴的干摩擦预算。每行包含 MuJoCo 设置值、MotrixSim 请求值和原生回读值。全部 1,425 行回读均等于请求的 float32 值。两端预算最大差为 0.094477 Nm，两端各自保留上一物理步的负载反馈。
- `mx_limits.csv.gz` 逐物理终点按原生关节范围统计，单步多轴越限计一次。15,000 个物理终点中 345 个越限，3,000 个控制终点中 70 个越限。最大超量为 0.001075745 rad，在左转 24 ms 第 69 个物理步的左踝 roll。各工况统计见 `diagnostics.json`。

冻结版本 `motrixsim-core 1.0.1.dev143439+nightly` 的连杆报告返回合接触扳手，低层 `get_debug_constraints()` 返回约束计数。该 Python 接口未暴露逐关节限位反力。在一次 BAM 更新中固定状态、历史、电机目标及其他负载。若该轴漏掉的限位力矩绝对值至多为 L Nm，则电机指令差为 0，干摩擦预算绝对差至多为 `0.185863 × L + 0.02318` Nm。此处采用冻结 BAM 的摩擦倍率 1。两个线性绝对值项的敏感度总和至多为 0.04335301 + 0.14250973，Stribeck 因子至多为 1。非负的二次项由较小的力矩幅值决定，两个预算中该项均在 0 与 `0.00999996 × 1.522344²` Nm 之间。实际 L 和多步闭环 RMSE 的影响仍待测量。

## 复现

在已配置的实验环境中运行。每次使用新的输出标签。

```bash
bash scripts/run_stage3_baseline.sh
STAGE1_GPU_INDEX=1 bash scripts/run_stage1b.sh "stage3-origin-$(date -u +%Y%m%dT%H%M%SZ)" --recover-origin
```

第二条命令校验原 Stage-1 B 权重及动作后重放。若与冻结策略有差异，会保存 `origin_comparison.json` 并返回非零。每次 GPU 重放的数值需单独核验。
