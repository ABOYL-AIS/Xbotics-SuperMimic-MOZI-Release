# MOZI 19-DoF · SuperMimic 双引擎复现

**MuJoCo → MotrixSim** · Xbotics 仿真挑战赛 · 2026 年 12 月

[S7 五臂全长评测](README.md#s7-五臂全长评测) · [12 月 27 日一页说明](docs/ONE_PAGE_SUMMARY.md) · [固定工况逐场成绩](eval/records/e7/trials.csv) · [全长基准协议与结果](science/README.md) · [离线复核脚本](verify_release.sh)

## 先复算，再读成绩

在仓库根目录用 Bash、Python 3.12 和 NumPy 运行。验证环境为 Python 3.12.14、NumPy 2.5.5。已有依赖时，复核全程离线，无需 GPU、调度器或其他 Git 提交。

```bash
bash verify_release.sh
```

脚本校验展示成片的时间表和元数据，从冻结的逐步误差重算 V1，复查 E1–E7 的选择记录与配对成绩，并用逐条记录重建 S1–S7 汇总表，最后从逐条记录核对下方五臂表。它没有重新训练策略、执行物理仿真或解码母片。原始 BVH、视频、检查点、ONNX 和全长状态轨迹未随仓分发。在线实验说明中的路径是自备环境的目录约定，Drive 路径是示例。请在独立输出目录准备所需资产。

## 两套评测回答不同问题

**展示**用 4 秒短窗和成对达标条件。E7-PGA 使用全位姿反馈，两个种子各通过 36/36 对。**全长评测**分别记录两端的首次跌倒、生存时间和跟踪误差。即使未跌倒，动作也可能严重偏离。以下按 MuJoCo / MotrixSim 排列。

| 阶段 | 评测范围和主要限制 | 数据入口 |
|---|---|---|
| S1 | E7 回溯锚点。旧训练包含 Subject-5 的短窗，存在受试者重叠 | [130 对明细](science/evidence/trials.csv) · [汇总](science/evidence/paired.csv) |
| S2 | 64 条训练、13 条跨受试者测试。SM、PPO、目标端微调各 3 种子 | [训练锁](science/locks/train.json) · [测试锁](science/locks/test.json) · [种子汇总](science/evidence/s2/seed_summary.csv) |
| S3 | 沿用测试锁，探索强化随机化、短展开和 KL 锚定 | [种子汇总](science/evidence/s3/seed_summary.csv) |
| S4 | 39 个评测键，2,685 对。含类别扣留、限幅单目参考、反向训练与预算对照 | [总表](science/evidence/s4/scores.csv) · [24 个学习曲线节点](science/evidence/s4/scaling_curve.csv) · [迁移矩阵](science/evidence/s4/transfer.csv) · [求解器](science/evidence/s4/diagnosis.csv) |
| S5 | 课程微调和反向训练。课程微调在四扰动下减少 7 次失败，标称增加 2 次 | [同端配对](science/evidence/s5/pairs.csv) · [双向迁移](science/evidence/s5/transfer.csv) |
| S6 | 部署校准和混训。混训使 MX 低摩擦失败从 15/39 降至 0/39，但共同存活的 24 对全局误差增加 68 mm | [配对](science/evidence/s6/pairs.csv) · [三源迁移](science/evidence/s6/transfer.csv) |
| S7 | 100STYLE 单演员，按风格名划分。579 段训练，131 段测试 | [预登记与主对照](science/S7.md) · [Uni 与 B2](science/S7_EXTERNAL.md) · [数据锁](science/s7locks/plan.json) |

S4 标称下，重训 SM 在 50,331,648 步时失败 1 / 8 次，全局误差 79.84 / 151.80 mm。PPO 在 201,326,592 步时失败 26 / 30 次，全局误差 593.65 / 699.19 mm。每端 39 次回放复用同一组 13 条动作，四倍指交互数。反向原生 PPO 的源端已经全部失败，无法单独估计迁移损失。

按类别名扣留 28 条动作的 UA-SM 标称两端均 0/84 失败。其中种子 42 的 `jumps1_subject1` 在 MotrixSim 存活 244.44 秒，水平路程却仅 1.47 m，参考为 48.66 m，全局误差 1,099.90 mm。该例保留在均值里。详见 [逐条记录](science/evidence/s4/ua-sm-42-50331648/trials.csv)。

## S7 五臂全长评测

**全程站稳的机器人走够了路吗？** 我们对存活轨迹检查两个条件。参考水平路程超过 1 m 而实际不足一半，或全局 MPJPE 超过 500 mm，任一成立就告警。重叠只计一次。未告警仍可能有跟踪误差，不能等同于达标。

每个种子在两端各回放 131 段 × 5 工况（标称、低摩擦、负载、冲击、延迟）。前四臂用 42、123、456，B2 只有 42。共 **8,515 对、17,030 条轨迹**，不重复计入汇总行、跨臂配对或另表的旧策略迁移。下表均按 **MJ / MX** 排列。

| 策略 | 种子数 | 每端轨迹数 | 首跌数 | 存活且未告警数 |
|---|---:|---:|---:|---:|
| PPO-512 | 3 | 1,965 | 1,849 / 1,609 | 116 / 166 |
| SM-512 | 3 | 1,965 | 306 / 168 | 1,644 / 1,778 |
| SM-768 | 3 | 1,965 | 262 / 298 | 1,675 / 1,639 |
| Uni | 3 | 1,965 | 57 / 55 | 216 / 225 |
| B2 | 1 | 655 | 168 / 192 | 134 / 97 |

- **SM-512** 零样本迁移到 MX 后，1,778/1,965（90.48%）存活且未告警。两端合计为 3,422/3,930（87.07%）。[逐种子结果](science/evidence/s7/sm512/scores.csv)和[同条件配对](science/evidence/s7/sm512/paired.csv)可分开查看。
- **Uni** 两端只跌 112 次，但 3,818 条存活中有 3,377 条告警。其中 3,376 条路程不足，另 1 条仅触发大误差。[告警明细](science/evidence/s7/uni/deviations.csv)保留了参考与实际路程。
- **可比范围**　PPO-512 和两种 SM 每种子各 100,663,296 次交互。Uni 为 41,000,960 次（含预热），B2 为 2,949,120,000 次。B2 是基于 mjlab 的 MOZI 多动作扩展。Uni 和 B2 训练用 PD 位置驱动，回放用 BAM。观测、训练后端和预算有差别，不能单独归因于算法。五臂直接对照请用[共同种子 42](science/evidence/s7/b2/scores.csv)。
- **外推限制**　测试片段在不同工况和引擎间复用，33 段在训练侧有左右对应风格。没有跨演员或真机验证。MX 忽略 MJCF 的 `integrator` 和 `ls_iterations`。PPO 种子 456 的 MJ 日志有 80 条 QACC 警告，17 条轨迹出现首跌后跳变。保留这些记录，[全长误差](science/evidence/s7/ppo-numerics.json)仅作诊断。

只核对本表可在仓库根执行 `python3 -B science/release_counts.py`。它逐项匹配[测试锁](science/s7locks/test.json)、`trials.csv` 与 `survivors.json`。完整复核请用 `bash verify_release.sh`。

## 版本映射

本次从公开版 `72c740c` 增补 S5–S7，实验来源 `e250857`，整合版 `bb9d7f0`。历史展示基线 `db3a208`、S1–S4 记录 `d9c5c66` 和整合版 `842e983` 仅用于溯源。实验修订号不能在本仓直接检出。

[发布清单](RELEASE.json)列出原始与发布文件摘要。部署路径改用环境变量，主机、容器和租约用代号表示。早期 S2/S3 也同步替换了机器标识和关联摘要。数据划分、策略摘要及逐条评测数值保持不变。历史报告中的原件回读、训练和调度命令依赖未分发资产，代号不能用于连接原环境。

## 12 月 27 日展示｜从 18/36 到两个独立的 36/36

[S7 五臂全长评测](README.md#s7-五臂全长评测) · [12 月 27 日一页说明](docs/ONE_PAGE_SUMMARY.md) · [逐镜讲稿与答辩](docs/PRESENTATION_SCRIPT_3MIN.md) · [成片时间表和 SHA-256](eval/records/final-e7/video.json) · [版本](eval/records/final-e7/git_commit.txt) · [逐场数据](eval/records/e7/trials.csv)

**现场讲解**用无声母片 `showcase_e7.mp4`。**独立播放**用 `showcase_e7_voiced.mp4`，在播放器中选择中文字幕，或加载[外置 SRT](eval/records/final-e7/showcase_e7_voiced.srt)。两版均为 152 秒、1600×900、50 fps。02:04–02:16 展示缩幅单腿参考的跟踪误差，未验证持续单脚支撑。

**E7-PGA-42 和 E7-PGA-123 各自通过 36/36 对固定工况。** 各用一份在基础集选定的 ONNX，从 MuJoCo 直接迁往 MotrixSim。每个动作在两端使用相同参考和延迟，两端均全程站稳且跟踪达标才记一对。V1 两端各过 18、21 场，交集 18 对。下表按反馈需求分档，无法仅用机载 IMU 获得第三档成绩。

| 档位与策略 | 反馈要求 | 种子 42 | 种子 123 | 选模迭代 42 / 123 |
|---|---|---:|---:|---|
| 1 · E2-C | 944 维，机载 IMU 与关节 | 30/36 | 33/36 | 8k / 9k |
| 2 · E4-YL | 944 维，另需可靠相对偏航，无水平位置 | 33/36 | 30/36 | 6k / 5k |
| **3 · E7-PGA** | **946 维，全位姿** | **36/36** | **36/36** | **8k / 9k** |
| 3 · E7-PGAH 对照 | 946 维，全位姿 | 36/36 | 36/36 | 11k / 8k |

[开环对拍](docs/stage0.md)先消除关节次序歧义。V1 慢走落后、跑转首跌。E2-C 能站住却倒跑，E4-YL 转向正确仍跑不够远，E5-PG 用位置差反馈并经 E6 重选达到 34/36、33/36。E7-PGA 将上肢关节奖励权重从 0.22 提到 0.55，补齐跑转、舞蹈、单腿共五对。PGAH 还调整了位置核宽度。[逐种子对照](eval/records/e7/comparison.csv)的跑转投影是两端 × 三档均值，成片显示单场分端实测值。

**证据边界**　L1 是展示回放，L2 是末端投影等诊断量，L3 核对单端执行，L4 才是同一测试集的双端闭环判定。基础 5 条入训，历史留出 4 条已用于诊断，[真人视频](docs/wp1.md) 3 条只测缩幅后参考。每条测 16/24/32 ms，合计 36 对。4 秒内根高低于 0.12 m 或竖直余弦低于 0.5 判跌。每端需全程存活，200 步整场三维根 RMSE ≤ 80 mm，19 轴关节 RMSE ≤ 0.30 rad。四个 E7 策略的整场最小余量为 11.164 mm 和 0.02268 rad。瞬时根误差有 1,583/57,600 帧超过 80 mm，峰值 112.975 mm。946 维需完整姿态和三维位置差或等效机体系投影，持续漂移及真机均未验证。

<a id="replay"></a>
### 离线复核｜Python 3.12 标准库、Git

从完整仓库根目录运行。首条命令从仓内冻结的逐步误差复算 V1，随后重算 E1–E7，最后核对终版时间表、统计、讲稿与 23 段字幕。视频和音轨未入库。

```bash
set -eo pipefail
python3.12 -B eval/wp3_table.py | diff - eval/records/wp3-df3f1fd/v1.csv
for check in eval/e1_checks.py eval/e1_evidence.py eval/e2_report.py eval/records/e{3..7}/verify.py eval/records/final-e7/verify.py
do
    python3.12 -B "$check"
done
# 可选，MEDIA 指向含双母片、M4A 和 SRT 的目录。若有无声预览，一并验摘要。
# python3.12 -B eval/records/final-e7/verify.py --media "$MEDIA"
# 加 FFmpeg 复核音视频流、逐帧像素及内嵌字幕
# python3.12 -B eval/records/final-e7/verify.py --media "$MEDIA" --ffmpeg ffmpeg
```

### 复现 02:32 展示片｜实验室 NFS

00:00 正弦开环与 V1，00:24 同一跑转 24 ms 三档对照，01:12 六个动作，02:16 分种子成绩与边界。左 MuJoCo、右 MotrixSim 各自计算，按步末浮动根和 19 轴角在同一 MuJoCo 网格重绘。相机框住两端全段，青点为参考。慢放重复原帧，原速与慢放不重复计分。真人部分仅呈现机器人追踪 [DVIDS 缩幅参考](docs/wp1.md)。旧 [WP3 影片](eval/records/wp3-df3f1fd/video.json) 作为 V1 归档。

Linux x86_64，加载实验室环境后在 tmux 内执行。需干净工作树、冻结上游 `$LAB_REPO_ROOT/xbotics-supermimic-upstream/mozi-stage1`、`$LAB_ENV_ROOT/xbotics-supermimic/baseline`、Noto Sans CJK 字体。需 `$LAB_DATA_ROOT/xbotics-supermimic/stage1-fdc2717`，输出根下的 `stage4-1ae55bd/refs` 和 `{e2,e4,e7}/evaluation` 原始逐帧日志、配对报告及 NPZ。仅凭策略冷备包无法直接重绘。

```bash
nvidia-smi && df -h / .
O="$LAB_OUT_ROOT/xbotics-supermimic"
py="$LAB_ENV_ROOT/xbotics-supermimic/baseline/bin/python"
"$py" -B eval/records/e7/frames.py "$O/e7"
"$py" -B eval/records/final-e7/verify.py --raw "$O"
MUJOCO_EGL_DEVICE_ID="${IDLE_GPU:?select idle EGL device}" bash scripts/run_final.sh
```

默认创建独立 `final-e7-<提交>-<UTC时间>` 目录，生成无声母片和 1024×576、25 fps 的 `preview_e7.mp4`，保留实测帧、版本和 `video.json`。重绘不保证编码字节一致。原始训练和模型锁按以下报告逐阶段复现，训练须另设空输出，避免覆盖归档。

### 封装有声版

双母片、混音 `showcase_e7_audio.m4a` 和字幕归档在 `$O/final-e7/`，冷备路径仅作示例，母片未随仓发布。AI 仅用于中文配音（gemini-3.8-flash-tts Charon）和配乐（lyria-3.5）。封装直接复制视频和 AAC 音轨，字幕可关闭。两版 7,600 帧逐帧一致，仿真画面未改动。

在独立目录放入归档的无声母片、混音和 SRT 后运行。不同 FFmpeg 版本可能改变容器摘要，归档文件的 SHA-256 以仓内清单为准。

```bash
ffmpeg -n -i showcase_e7.mp4 -i showcase_e7_audio.m4a -i showcase_e7_voiced.srt \
  -map 0:v:0 -map 1:a:0 -map 2:s:0 -c:v copy -c:a copy -c:s mov_text \
  -metadata:s:a:0 language=zho -metadata:s:s:0 language=zho -movflags +faststart showcase_e7_voiced.mp4
```

| 阶段与实验室命令说明 | 检查重点 |
|---|---|
| [E1](docs/E1_MOZI.md) · [E2](docs/E2_MOZI.md) | 位置反馈、速度奖励与动作库 |
| [E3](docs/E3_MOZI.md) · [E4](docs/E4_MOZI.md) | 探针、偏航消融与网络容量 |
| [E5](docs/E5_MOZI.md) · [E6](docs/E6_MOZI.md) | 推进、位置闭环、重选与双肘误差 |
| [E7](docs/E7_MOZI.md) | 946 维、预算截断、锁定与 GNU tar 复核 |

### 分阶段复跑

下列命令在对应的干净工作树根目录执行。基础环境、上游固定版本与缓存设置见 [Stage-0](docs/stage0.md)、[Stage-1](docs/stage1.md) 和 [Stage-1b](docs/stage1b.md)。设置 `LAB_REPO_ROOT`、`LAB_ENV_ROOT`、`LAB_DATA_ROOT`、`LAB_OUT_ROOT`。各阶段使用存档中的固定输入，重新训练产生的新目录不会自动替代原快照。

| 阶段 | 工作树与入口 |
| --- | --- |
| Stage-0 开环与消融 | 按 Stage-0 说明激活环境和导出两个上游根目录变量后运行 `bash scripts/run_stage0.sh "$LAB_OUT_ROOT/xbotics-supermimic/check-$(date +%s)" --diagnose-shoulder` |
| Stage-1 基线 | `STAGE1_GPU_INDEX=0 bash scripts/run_stage1.sh` |
| Stage-1b 扩训 | `STAGE1_GPU_INDEX=0 bash scripts/run_stage1b.sh` |
| Stage-2 零样本配对 | `bash scripts/run_stage2.sh` |
| Stage-3 微调对照 | `STAGE1_GPU_INDEX=0 bash scripts/run_stage3.sh` |
| Stage-4 留出测试 | `MUJOCO_EGL_DEVICE_ID=0 bash scripts/run_stage4.sh` |
| [WP2](docs/wp2.md) | `feat/wp2-v2` 的 `1d79720`，执行 `MUJOCO_EGL_DEVICE_ID=0 bash scripts/run_wp2.sh --replay` |
| [WP1](docs/wp1.md) | `feat/wp1-video` 的 `264ae30`，执行 `MUJOCO_EGL_DEVICE_ID=0 bash scripts/run_wp1.sh` |

---

## 1. 任务目标与验收口径

依据官方《MotrixLab 挑战任务清单》与《仿真挑战赛说明文档》，本队三周核心目标如下：

1. **MOZI 19-DoF 构型引入与双引擎适配**：基于开源 `mozi_rl` 获取 MOZI V1.1（19 关节）MuJoCo MJCF 模型与执行器参数，完成参考动作重定向适配，并同步导入 MotrixLab（MotrixSim）。
2. **SuperMimic 端到端训练链路**：在 MOZI 构型上跑通「参考动作数据准备 → 可微世界模型与策略训练 → Checkpoint 导出」完整流程。
3. **基准回放与未见动作泛化评估**：回放训练集参考动作及训练中未见过的真人视频动作，量化跟踪精度、稳定性、泛化表现与典型失败模式。
4. **跨引擎 Sim2Sim 迁移（MuJoCo → MotrixSim）**：核对关节名称映射、观测布局、动作缩放、执行器动力学与控制频率，完成零样本迁移对照。
5. **差异诊断与策略微调**：定位 Sim2Sim 过程中暴露的动力学/接触差异，针对性微调策略，在同一测试动作集上验证改进效果。

> 如某子环节受限未完全跑通，须严格按官方规则保留可复现失败复盘（已完成步骤、卡点定位、复现命令、下一步建议）；**缺少复现步骤将不予验收**。

---

## 2. 上游依赖与核实基线

以下上游仓库与核心依赖已核实（基准核对日期：`2026-12-12`）：

| 模块 | 官方仓库 | 许可证 | Python / 包管理 | 核心依赖与关键说明 |
| --- | --- | --- | --- | --- |
| **MOZI 构型与基准任务** | [`ZhibanpandaRobot/mozi_rl`](https://github.com/ZhibanpandaRobot/mozi_rl) | GPL-3.0 | Python `>=3.12,<3.13` · `uv` | `mujoco>=3.8.1`、`better-actuator-models`、`placo>=0.9.23`、`onnxruntime>=1.26.0`；含 `model/mjcf/robot_moziv1.1.xml`、`bam/hd1910M.json` 及 MuJoCo 侧 `rl/tasks/supermimic/` 参考实现 |
| **SuperMimic 原版实现** | [`HybridRobotics/supermimic`](https://github.com/HybridRobotics/supermimic) + [`HybridRobotics/mjlab_research`](https://github.com/HybridRobotics/mjlab_research) | Apache-2.0 | Python `>=3.13,<3.14` · `uv` | 原论文 [arXiv:2610.28480](https://arxiv.org/abs/2610.28480) / [项目页](https://supermimic.github.io)；基于 `mjlab`（需同级克隆 `mjlab_research`）与 `viser>=1.0.24`，内置 `SuperMimic-GenCoord-G1` / `SuperMimic-MaxCoord-G1` |
| **MotrixLab & MotrixSim** | [`Motphys/MotrixLab`](https://github.com/Motphys/MotrixLab) · [`Motphys/motrixsim`](https://github.com/Motphys/motrixsim) · [`Motphys/motrixsim-agent-docs`](https://github.com/Motphys/motrixsim-agent-docs) | Apache-2.0 / 见各仓 | Python `>=3.10,<3.14` · `uv` + Git LFS | MotrixLab `v0.5.0` 已内置 `motrix_env_mujoco`、`motrix_env_motrixsim`、`motrix_deploy_{mujoco,motrixsim}` 及 `motrix_rl_supermimic`；`motrixsim-core` 走显式索引 `https://pypi.motphys.com/simple` |
| **Uni-SuperMimic（多后端参考）** | [`Motphys/Uni-SuperMimic`](https://github.com/Motphys/Uni-SuperMimic) + [`Motphys/UniLab`](https://github.com/Motphys/UniLab) | Apache-2.0 | Python `>=3.11,<3.14` · `uv` | `unisupermimic` `v0.2.0`（`torch>=2.9,<2.15`），原生支持 `mjwarp` / `MuJoCo` / `Motrix` 三物理后端切换，单张 RTX 4090 可高速完成 SuperMimic 训练，适合作为跨引擎协议与对齐参考 |
| **挑战营社区参考** | [`Xbotics-Embodied-AI-club/Motphys-Xbotics-Robot-Rl-Sim-Training-Camp`](https://github.com/Xbotics-Embodied-AI-club/Motphys-Xbotics-Robot-Rl-Sim-Training-Camp) | 见原仓 | — | 谋先飞 × Xbotics 第五期实训营公共资料与环境搭建参考 |

### MOZI V1.1（19-DoF）关键契约速查（摘自 `mozi_rl/model/README.md`）

- **模型资产**：`model/mjcf/robot_moziv1.1.xml`（`19` 个铰链关节，整机质量 `1.111 kg`）、`model/mjcf/scene_moziv1.1.xml`、执行器配置 `bam/hd1910M.json`。
- **仿真与控制频率**：物理步长 `dt = 0.004 s`（`250 Hz`），`decimation = 5`，策略频率 `50 Hz`（`policy_dt = 0.02 s`）。
- **HOME 位姿与动作限幅**：SuperMimic 基准采用全零 HOME 位姿（`0.0 rad`），策略动作空间裁剪 `[-3.0, +3.0]`，`target_q = HOME + action * action_scale`。
- **强提醒 — 必须按关节名映射（严禁硬编码索引）**：`mozi_rl` 中 **Policy A-order** 与 **MuJoCo MJCF Tree C-order** 在双腿髋关节顺序上存在交错（例如 `right_hip_yaw/roll/pitch` 在 Policy 顺序为 `4, 5, 6`，在 MJCF 树顺序为 `6, 5, 4`；左侧 `left_hip_yaw/roll/pitch` 为 `13, 14, 15` vs `15, 14, 13`）。所有 MuJoCo ↔ MotrixSim ↔ ONNX 边界均须按**关节名称**显式重排。
