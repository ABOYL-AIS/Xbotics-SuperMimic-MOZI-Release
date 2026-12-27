## Stage-4 留出动作评测

**冻结策略在两个引擎各存活 9/12（75%）、跟踪成功 3/12（25%）。** 四条留出参考各跑 16、24、32 ms 延迟，12 对工况的生存与成功判定逐项相同。固定集每项只取一条确定性轨迹，证据级别为 **L4 未见录制序列双引擎闭环**。成功需要整段存活、19 轴合计 RMSE ≤ 0.30 rad 且三维根位置 RMSE ≤ 0.08 m。

| 留出动作 | 动态特征 | 两端各存活 / 成功（各 3 个延迟） | 边界 |
| --- | --- | --- | --- |
| h01_walk_pose | 低幅步态，参考根路径 0.030 m | 3 / 3 | 六条轨迹的根位置 RMSE 均低于 0.027 m |
| h02_walk | 行走，参考根路径 0.162 m | 3 / 0 | 关节达标，根位置 RMSE 为 0.1160–0.1263 m |
| h03_dance | 舞蹈，峰值关节速度 13.09 rad/s | 3 / 0 | 根位置达标，关节 RMSE 为 0.5405–0.5507 rad |
| h04_run | 跑步转向，参考根路径 1.002 m | 0 / 0 | MuJoCo 首次跌倒在 1.04–1.18 s，MotrixSim 在 0.86–0.88 s |

### 留出门禁

源为 Ubisoft LAFAN1 的同一冻结归档。训练与选权使用 subject 1、2、5 的五条参考。留出使用 subject 3、4，涵盖训练中也出现过的步行、舞蹈动作类别。四条原始序列、固定窗口、速度和幅度在策略运行前登记于提交 `cc9fb5b` 的 `configs/stage4.json`。全部从原序列第 300 帧取窗。三条慢放，一条原速，分别生成 201 帧、50 Hz 的 MOZI 参考。LAFAN1 的原始人体运动经过同一有界 IK 和幅度缩放，根高仍由足底几何决定。舞蹈窗口第 107 帧触及原 IK 的 45 次函数求值上限，提交 `ecea032` 将该数据集的预算提高至 400。动作和窗口均按原清单保留，四条参考的关节硬限位违规合计为 0。

`configs/stage4-lock.json` 锁定配置及逐文件 SHA-256。`eval/stage4_split.py` 从实际训练 NPZ 按上游顺序重算动作库摘要，并将六个运动数组与冻结 ONNX 内嵌参考逐项对照。训练库为 `d122696b527c212f2b7db466ab51d190dd9e5f1d6520d22d6863cd13b6e75589`，留出库为 `7cbdcf682aba865805ee5b092519a46d352c4e4feaebfa239a5c3d8edfe8304e`。两个库在表演者、BVH 文件名、BVH 内容、NPZ 内容及排除元数据后六个运动数组的内容摘要上均为零重叠。评测启动时另将播放器实际装载的六个数组与每条外部留出 NPZ 逐元素比较。

### 执行与原始记录

在已加载实验室 NFS 环境的 Linux 工作树运行下列命令。渲染设备可按上机巡检结果调整。

```bash
MUJOCO_EGL_DEVICE_ID=3 bash scripts/run_stage4.sh
```

策略仅使用 `policy_iter2048.onnx`，SHA-256 为 `38b3fe2a3b79d6835bead11407aa747df81925229a9db48e21559b5a885fa9ca`。两端沿用 Stage-2 的按名称关节映射、BAM 控制器、延迟队列和步末采样。每工况为 200 个控制步，跌倒判定为根高 < 0.12 m 或竖直方向余弦 < 0.5。跌倒后继续记录至 4 s，计算全段 RMSE。独立 MuJoCo 回放的 2,400 个控制终点通过配对器的基准一致性校验。两端合计 4,800 个控制终点和 24,000 个物理终点。逐足接触取 4 ms 物理步末，首次跌倒取 20 ms 控制步末。12,000 对物理终点中，右足接触判定分歧 2,156 次，左足分歧 2,655 次。

PR #7–#12 的六笔合入回执见 `docs/stage4-merges.json`。合入后的 `main` 与 NFS 主工作树同为 `ceef57abf325ac091a26725870c470a914ddcd03`。

实证文件在 `eval/records/stage4-1ae55bd/`。`paired.csv` 列出 12 对工况及逐足接触分歧，`joint_rmse_rad.csv` 给出逐引擎、逐关节误差，`split.json` 记录动作来源与防泄漏核验。原始帧、误差、4 ms 接触日志及 `git_commit.txt` 随表归档。提交 `1ae55bd` 的两次完整运行的 15 份数值和来源记录逐字节相同，gzip 按解压内容校验，摘要见 `replay.json`。

### 仿真录屏与真人视频输入

参考 NPZ 与独立回放归档于 `$LAB_OUT_ROOT/xbotics-supermimic/stage4-1ae55bd/`。最终展示原片与预览分别为 `$LAB_OUT_ROOT/xbotics-supermimic/stage4-caption-ad6fba3/paired.mp4`、同目录的 `paired-preview.mp4`。视频 SHA-256 见 `eval/records/stage4-caption-ad6fba3/video.json`。录屏展示四个动作在 24 ms 的全部控制终点，按引擎名、动作、延迟、仿真时间、首次跌倒和全程判定标注。左右窗分别取两端实际闭环的步末根位姿与 19 轴角，使用同一 MuJoCo 网格、相机与正运动学渲染。青色标记表示参考根的水平位置。片段为 L1 可视化，相应的配对统计为 L4。

逐帧解码 24 ms 跑步片段，50 fps 原片中 MuJoCo 在第 56 步仍显示 `No fall so far`，第 57 步（1.14 s）切换为 `FALL @ 1.14 s`，第 58 步延续该字幕。MotrixSim 在第 44 步（0.88 s）切换。25 fps 预览保留奇数控制步，左窗在 1.14 s 切换，右窗在 0.90 s 首次显示 `FALL @ 0.88 s`。

冻结上游的 `tools/sample_motion/` 列有真人 MP4 示例。项目环境导入 `tools.retarget_core.motion_loader` 实测报 `ModuleNotFoundError: No module named 'cv2'`，且项目缓存与已配置目录中缺少 GVHMR、HMR2、ViTPose 权重。具体探针见 `video_input_probe.json`。本轮真人视频输入的重定向与闭环工况数为 0，以上结果均来自 BVH 动捕留出集。
