# SuperMimic 论文精读笔记模板

> **提交要求（全员必做）**
> 1. 复制本模板为 `notes/<你的GitHub用户名>_supermimic_note.md`（配套图片放 `notes/assets/<你的GitHub用户名>/`）；
> 2. 内容须**图文并茂**（至少包含 2 张有效图表：论文关键架构/实验图或自绘 Mermaid 机制图 + 核心公式推导/符号表）；
> 3. 完成 Markdown 后导出清晰可读的 PDF（推荐 Typora / VS Code Markdown PDF / Pandoc，命名为 `notes/<你的GitHub用户名>_supermimic_note.pdf`，或在 PR 中说明导出方式），随 PR 提交并填写个人署名。

---

## 元信息

- **精读论文**：*SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model*（Qiayuan Liao, Yiyang Shao, Junfeng Long, Kevin Zakka, Roberto Horowitz, Pieter Abbeel, Koushil Sreenath）
- **官方链接**：[arXiv:2610.28480](https://arxiv.org/abs/2610.28480) ｜ [Project Page](https://supermimic.github.io) ｜ [HybridRobotics/supermimic](https://github.com/HybridRobotics/supermimic) ｜ [Motphys/Uni-SuperMimic](https://github.com/Motphys/Uni-SuperMimic)
- **作者 / 队员**：`<填写姓名或 GitHub Handle>`
- **完成日期**：`2026-12-XX`

---

## 1. 一句话定位与核心动机

> 用 3–5 句话回答：传统 Model-Free RL（如大规模 PPO）在人形机器人海量全身动作跟踪上的核心瓶颈是什么？SuperMimic 提出「单个可微世界模型（One Differentiable World Model）」的本质直觉是什么？

- **问题瓶颈**：
  - （例如：样本复杂度极高、需要百卡数天训练、对海量动作库覆盖慢……）
- **核心解法**：
  - （例如：利用共享可微动力学世界模型在短视界想象轨迹中通过 BPTT 反向传播解析梯度优化策略……）
- **关键量化突破**：
  - （对照原文记录数据集规模、单卡训练耗时、相对于 Model-Free 基线的加速倍率与跟踪指标）

---

## 2. 系统架构与训练闭环（图文核心）

> 请保留或完善下方的 Mermaid 流程图，并补充 **1–2 张** 论文关键原图或自绘示意图（如 World Model 架构、Imagination Rollout 梯度回传路径、GenCoord vs MaxCoord 差异图）。

```mermaid
flowchart LR
    A["真实仿真环境 (MuJoCo / mjlab / MotrixSim)"] -->|"采集转移 (s_t, a_t, s_{t+1}) 写入 Replay Buffer"| B["可微世界模型 f_theta(s_t, a_t)"]
    B -->|"监督动力学预测损失更新世界模型"| B
    B -->|"短视界想象展开 (Horizon H)"| C["可微观测 / 奖励 / 软终止计算"]
    C -->|"BPTT 解析梯度 + Critic 价值估计"| D["全身控制策略 pi_phi (Actor & EMA)"]
    D -->|"交互采样与部署"| A
```

- **插图占位（请替换为实际本地图片路径）**：
  - `![SuperMimic 框架概览](assets/<handle>/fig1_overview.png)`
  - 图注说明：用自己的话解释图中每个模块输入输出维度与梯度截断位置。

---

## 3. 核心算法细节与公式拆解

### 3.1 状态表示对比：`GenCoord` vs `MaxCoord`

| 维度 | Generalized Coordinates (`GenCoord`) | Maximal Coordinates (`MaxCoord`) | 对 MOZI 19-DoF 的利弊分析 |
| --- | --- | --- | --- |
| 状态构成 | 根部姿态/速度 + 关节位置/速度 | 刚体全局/局部位置、姿态、线/角速度等 | `<填写>` |
| 积分/差分方式 | `<填写>` | `<填写>` | `<填写>` |
| 误差累积与稳定性 | `<填写>` | `<填写>` | `<填写>` |

### 3.2 关键损失函数与符号对照

> 列出世界模型预测损失、策略优化目标（含短视界想象回报与 Critic bootstrap）、软终止（Soft Termination）与 EMA 策略更新公式，并逐一解释每个符号物理含义：

| 符号 | 物理/数学含义 | 维度（以 G1 或 MOZI 19-DoF 为例） |
| --- | --- | --- |
| $s_t$ | 物理状态编码 | `<填写>` |
| $a_t$ | 策略动作输出（目标关节偏移） | `19`（MOZI V1.1） |
| $H$ | 想象展开视界（Imagination Horizon） | `<填写>` |
| $\hat{f}_\theta$ | 可微世界模型 | `<填写>` |

*(在此插入公式与推导笔记)*

---

## 4. 实验设计与关键发现

> 整理论文中最有说服力的 2–3 组主实验或消融实验（可截论文关键表格/曲线图并配解读）：

1. **吞吐与收敛效率对比**：`<单卡耗时、动作库规模（如 BONES-SEED ~129K clips）、与 PPO 等基线对比>`
2. **关键消融实验**：`<哪些设计对性能影响最大？例如 horizon 长度、世界模型结构、状态编码、EMA、域随机化等>`
3. **未见动作泛化与 Sim2Real 表现**：`<在 G1 真机或未见真人视频上的成功案例与失败条件>`

---

## 5. 批判性思考与潜在局限

> 至少提出 **3 条** 独立思考（禁止复述摘要）：

1. **动力学建模边界**：例如高频刚性碰撞、足底滑动/接触切换在可微神经网络世界模型中是否容易被平滑失真？
2. **奖励与终止函数可微性约束**：为什么要求从预测状态重算观测/奖励/软终止必须全可微？这在工程适配新机器人时会带来什么限制？
3. **跨引擎迁移风险**：在 MuJoCo 训练的世界模型和策略迁移到 MotrixSim 时，哪些环节（接触求解器、执行器 PD/BAM 建模、控制延迟、步长积分）最容易放大误差？

---

## 6. 对本队 MOZI 19-DoF 赛道的工程启发

> 直接把论文读懂的内容转化为本队可执行的工程检查点：

- **MOZI 19-DoF 差异点**：MOZI 整机仅 `1.111 kg`、采用总线舵机（HD1910M BAM 模型）、`250 Hz` 仿真 / `50 Hz` 策略，与 Unitree G1（29-DoF 准直驱关节）在惯量比、舵机迟滞与动作缩放上有何差异？
- **重定向与状态编码建议**：`<写下你认为 MOZI 上最值得先验证的配置或风险点>`
- **计划认领的自选代码卡片**：`<例如 Card-1 / Card-3，以及你准备如何验证它>`

---

## 7. 参考文献与扩展阅读

- [1] Qiayuan Liao et al., *SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model*, arXiv:2610.28480.
- [2] `ZhibanpandaRobot/mozi_rl` (`model/README.md` & `rl/tasks/supermimic/`).
- [3] `Motphys/MotrixLab` (`motrix_rl_supermimic`) & `Motphys/Uni-SuperMimic`.
