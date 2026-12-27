# Stage-1b · 固定动作集的 MuJoCo 回放

第 2,048 次迭代的 ONNX 在固定 15 个工况上 **全程存活 15/15、跟踪成功 12/15**。起点 Checkpoint B 在同一协议下两项均为 0/15。证据等级为 **L3 单引擎配对可执行**。测试复用训练的 5 条动作，每条动作从首帧独立起步，在 16、24、32 ms 延迟下各执行 200 个控制区间。

| 4 秒动作 | 成功 | 全程存活 | 关节 RMSE（rad） | 根位置 RMSE（m） | 根姿态 RMSE（rad） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 站立平衡 | 3/3 | 3/3 | 0.21672 | 0.01529 | 0.23614 |
| 慢走 | 0/3 | 3/3 | 0.26488 | 0.09205 | 0.80477 |
| 左转 | 3/3 | 3/3 | 0.24353 | 0.06900 | 0.42627 |
| 小幅手臂动作 | 3/3 | 3/3 | 0.21076 | 0.01112 | 0.23006 |
| 上半身舞动 | 3/3 | 3/3 | 0.29163 | 0.00742 | 0.22464 |

三个慢走工况均满足关节 RMSE ≤ 0.30 rad，根位置 RMSE 分别为 0.09271、0.09032、0.09310 m，均超过 0.08 m。误差主要来自水平面，三种延迟的水平 RMSE 为 0.09019–0.09296 m，竖直 RMSE 为 0.00494–0.00506 m。训练端的根位置终止条件只检查高度偏差，世界模型目标包含相对位置，策略目标只包含参考关节和相对朝向。B 与本次 ONNX 的关节顺序、观测项、速度来源、历史长度、控制周期、动作缩放和两组电机增益逐项相符。

## 训练预算与选取依据

沿用 B 的 5 个 NPZ 和模型权重，种子为 42。冻结源动作库 SHA-256 为 `d122696b527c212f2b7db466ab51d190dd9e5f1d6520d22d6863cd13b6e75589`。以 512 个环境续训 4,096 次迭代，新增 2,097,152 条转移。每 1,024 次迭代保存一次 ONNX。

| 新增迭代 | 跟踪成功 | 全程存活 | 训练日志 Policy/reward | 训练平均 episode 长度 |
| ---: | ---: | ---: | ---: | ---: |
| 1,024 | 6/15 | 15/15 | 24.27 | 63.73 |
| 2,048 | 12/15 | 15/15 | 27.23 | 166.75 |
| 3,072 | 0/15 | 0/15 | 28.76 | 129.76 |
| 4,096 | 2/15 | 5/15 | 24.54 | 107.58 |

看过四个定期快照的固定集结果后，按成功数、存活数、较早迭代依次选取。第 3,072 次的世界模型预测策略奖励高于第 2,048 次，而原生 MuJoCo 回放全部跌倒。后期退化限制了对训练稳定性的判断。后续配对请加载 `train/checkpoints/policy_iter2048.onnx`，SHA-256 为 `38b3fe2a3b79d6835bead11407aa747df81925229a9db48e21559b5a885fa9ca`。`train/policy.onnx` 和根目录下 `checkpoints.sha256` 对应末次导出。上游按间隔保存 ONNX，`train/*.pt` 为末次训练权重。

## CUDA Graph 与误差日志

上游奖励函数使用 Python 列表在 CUDA 张量上索引双足和手臂。该写法在捕获区触发主机索引向设备的转换。补丁在预热时缓存同设备、同顺序的整型索引，随后执行原奖励公式。固定环境完成世界模型及策略图更新。对 32 组输入比对原实现与补丁，普通 CUDA 前向和图回放奖励的最大绝对差均为 0，三类输入导数的最大绝对差为 2.61e-8。

`eval/stage1_tracking.py` 每次回放自动从完整步末帧生成 `errors.csv.gz`。用 B 的归档帧重新生成后，解压内容与原证据逐字节一致。四份 Stage-1b 快照各回放两次，两次原始帧、逐步误差和各工况摘要一致。已用 12,000 条原始步末记录复算 60 次跌倒与跟踪判定。

## 复现

使用 [Checkpoint B 的冻结环境](stage1.md)，加载实验室 NFS 环境并进入 tmux。脚本校验 B 的权重、五个 NPZ 和固定清单。按实时显存选择 GPU，从干净工作树运行以下命令。

```bash
STAGE1_GPU_INDEX=1 bash scripts/run_stage1b.sh
```

本次训练提交为 `f0c1250`，全快照回放提交为 `1317c58`。运行目录为 `$LAB_OUT_ROOT/xbotics-supermimic/stage1b-f0c1250/`。全部权重、训练日志、原始实际与参考轨迹均在该目录。下面的只回放命令会新建输出目录，并写入每个快照的完整帧、步末误差、逐工况结论以及最终选择。

```bash
run="$LAB_OUT_ROOT/xbotics-supermimic/stage1b-f0c1250"
ven="$LAB_ENV_ROOT/xbotics-supermimic"
refs="$LAB_DATA_ROOT/xbotics-supermimic/stage1-fdc2717"
export PYTHONDONTWRITEBYTECODE=1 MUJOCO_GL=egl TMPDIR="$ven/tmp" XDG_CACHE_HOME="$ven/cache"
export PYTHONPATH="$run/source"
(cd "$run" && sha256sum -c evaluation/snapshot_weights.sha256)
"$ven/baseline/bin/python" eval/evaluate_stage1b.py "$run" configs/stage1.json "$refs" \
    "$run/review-$(date -u +%Y%m%dT%H%M%SZ)"
```

各延迟的原始判定、快照 SHA-256 与末次训练摘要见 [Stage-1b 运行记录](../eval/records/stage1b-f0c1250/)。
