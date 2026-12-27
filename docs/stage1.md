# Checkpoint B · MuJoCo SuperMimic Baseline

## 实测结果

运行 `fdc2717` 完成 131,072 条环境转移，导出 ONNX。训练与回放复用了相同 5 条参考动作，每条动作分别评测 16、24、32 ms 三种控制延迟。15 次回放全部跌倒。下表的误差计入跌倒后直至 4 秒终点的全部步。

| 4 秒参考动作 | 跟踪成功 | 全程存活 | 关节 RMSE（rad） | 根位置 RMSE（m） | 首次跌倒时间（s，依延迟顺序） |
| --- | ---: | ---: | ---: | ---: | --- |
| 站立平衡 | 0/3 | 0/3 | 0.26786 | 0.27754 | 0.88 / 0.94 / 0.94 |
| 慢走 | 0/3 | 0/3 | 0.37383 | 0.29475 | 1.48 / 1.56 / 1.36 |
| 左转 | 0/3 | 0/3 | 0.32838 | 0.24978 | 0.74 / 0.70 / 1.00 |
| 小幅手臂动作 | 0/3 | 0/3 | 0.28760 | 0.27546 | 0.86 / 0.98 / 1.04 |
| 上半身舞动 | 0/3 | 0/3 | 0.31467 | 0.28198 | 1.04 / 1.04 / 1.06 |

上游导出器在 20 组输入上报告 PyTorch 与 ONNX 动作输出最大绝对差为 `5.96e-7`。同一权重从新进程再回放一次，两次解压后的 3,000 行步末数据逐字节一致。原始实际与参考位姿保存在本次 NFS 实验目录的 `eval/frames.csv.gz`。PR 中的 [运行记录](../eval/records/stage1-fdc2717/) 包含权重 SHA-256、32 条训练日志、逐工况结论和按步计算的误差平方、根高度与竖直方向余弦，供复算跌倒及成功判定。

## 复现

在 Linux x86_64 的 NFS 环境加载 `LAB_REPO_ROOT`、`LAB_ENV_ROOT`、`LAB_DATA_ROOT`、`LAB_OUT_ROOT`，进入 tmux。在干净的本仓工作树中，按当时 `nvidia-smi` 的可用显存选卡。以下示例使用 GPU 1。

```bash
STAGE1_GPU_INDEX=1 bash scripts/run_stage1.sh
```

首次运行需要 GitHub、PyPI、PyTorch cu128 wheel 源的读取权限。脚本在 NFS 上构建 Python 3.12.16 环境，固定 mozi_rl、BAM、依赖和动作源摘要。可用第一个参数自定新实验目录名。共享数据区保存 BVH 输入压缩包及每次运行的重定向 NPZ。实验位于 `$LAB_OUT_ROOT/xbotics-supermimic/<run_id>/`。`git_commit.txt` 记录版本，`checkpoints.sha256` 可在该实验的 `train/` 目录中用 `sha256sum -c ../checkpoints.sha256` 验证。`train.log`、`train/metrics.jsonl` 和 `train/status.json` 保留训练过程与导出状态。

## 固定动作与越界检查

`configs/stage1.json` 固定 5 个 30 Hz 真人 BVH 窗口、时间缩放、上下肢幅度和根运动缩放。每段取 2 秒源动作，以半速采样为 201 帧（50 Hz、4 秒）。窗口在基线训练前按骨盆位移、转向、手腕相对肩部的活动幅度筛选，覆盖站立、慢走、左转、小幅上肢动作、较大幅上半身舞动。源为 Ubisoft La Forge 的 LAFAN1 数据集；仓库保存窗口配置和复现代码。[LAFAN1 数据与使用条款](https://github.com/ubisoft/ubisoft-laforge-animation-dataset/tree/94084601bacdf9cc3764b5c73daaeccae6035fac)

`scripts/retarget_stage1.py` 调用上游 BVH 加载与变速采样，以躯干坐标系中的双侧肢段方向为 IK 目标，按关节名在 MOZI 的软限位内求解 19 轴姿态。目标包含足底朝上、头部相对转角、姿态与帧间正则项；按足底最低角点设定根高度。上游导出器以 MOZI 的 MuJoCo FK 求出全部连杆姿态和速度。导出前后分别校验机械硬限位、有限值和四元数范数。`quality.json` 记录每段越界数、峰值关节速度、根平移路程、转角和 NPZ 摘要。

## 训练与逐动作回放

使用上游 `gencoord-moziv1` 配方、BAM HD1910M 和非循环多动作库，从头训练世界模型和策略。短基线预算为种子 42、128 个环境、1,024 次采样迭代，世界模型和策略的 batch size 均为 256。重放比为 12，每轮世界模型取 2 个 batch。策略导出为 `policy.onnx`，训练权重为 `actor.pt` 与 `world_model.pt`。训练端使用 MuJoCo Warp，回放端使用原生 MuJoCo 与上游 ONNX 播放器。

在这套冻结环境中，上游足部奖励的列表索引会使策略更新的 CUDA Graph 捕获报错 `operation not permitted when stream is capturing`。`scripts/train_stage1.py` 调用同一训练入口，使用普通 CUDA 执行上游 BPTT 更新，世界模型更新仍使用 CUDA Graph。训练启用配方默认的动力学随机化。

评测为 **L3 单引擎闭环回放**。5 个训练动作也作为固定配对集供下一阶段复用。每条动作从参考首帧状态独立起步，在固定 16、24、32 ms 三种延迟下各回放一次。每次运行 200 个控制区间，实际关节和根位姿与同一积分终点的参考帧比较；跌倒后继续记录到结尾。每行 `frames.csv.gz` 含延迟、步号、实际与参考根位姿、按同名 C-order 排列的 19 对关节角。

- **存活率**为全程未触发跌倒的工况数除以 3。任一步根高低于 0.12 m，或根局部竖轴与世界竖轴夹角的余弦低于 0.5，即记该工况跌倒。
- **成功率**为全程存活且整段关节角 RMSE ≤ 0.30 rad、根位置 RMSE ≤ 0.08 m 的工况数除以 3。三个延迟为确定性测试条件。
- **误差**覆盖完整时间段和三种延迟。关节误差在 19 个轴上等权。根位置误差取三维欧氏距离，根姿态误差取单位四元数间的最短转角。`tracking.json` 提供每动作与每延迟明细，包括首次跌倒步号。

若已具备该次运行的训练产物，可在相同 NFS 环境中只回放导出的策略。在本仓根目录运行下列命令，输出目录须为新目录。

```bash
run_id=stage1-fdc2717
run="$LAB_OUT_ROOT/xbotics-supermimic/$run_id"
ven="$LAB_ENV_ROOT/xbotics-supermimic"
export PYTHONDONTWRITEBYTECODE=1 MUJOCO_GL=egl
export XDG_CACHE_HOME="$ven/cache" TMPDIR="$ven/tmp"
export PYTHONPATH="$LAB_REPO_ROOT/xbotics-supermimic-upstream/mozi-stage1"
(cd "$run/train" && sha256sum -c ../checkpoints.sha256)
"$ven/baseline/bin/python" eval/stage1_tracking.py configs/stage1.json \
    "$run/train/policy.onnx" "$LAB_DATA_ROOT/xbotics-supermimic/$run_id" \
    "$run/replay-$(date -u +%Y%m%dT%H%M%SZ)"
```
