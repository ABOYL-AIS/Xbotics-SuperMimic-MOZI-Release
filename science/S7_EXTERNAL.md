# S7 外部基线独立预登记草案

> 实验档案，按当时的进度记录。机器、容器和租约已用代号替换。文中的调度、原始数据和云端操作依赖未分发的环境与资产。离线复核请用[仓库入口](../README.md)。

> 2026-12-29 路线更新。下表保留最初登记。Uni 仅放行指定版本的三种子连续训练，末步 EMA 导出验收与 131 段评测另设门禁。BeyondMimic 的 Isaac Sim 4.5.0 路线暂停封存。现有环境未确认可用授权，nodeA100 A100 缺少 RT Core，未代签许可。成员选择后续改走 mjlab / MuJoCo-Warp。待 Uni 稳定运行且 SM-512 预检就绪，另锁上游提交、原生跟踪任务和预算，用种子 42 记录完整曲线。固定节点只作描述，禁止按测试成绩选模或调参。原 Isaac 预算不自动移植，未放行新训练。

两项原始记录均为 `proposal_only`。它们不改变 S7 预登记，不授权训练，也没有测试成绩。已有九份跨库结果在拟定本增补方案时已可见，后续对照只能按新增协议汇报。两项使用相同的已锁定参考和评价指标，各自保留上游训练任务与预算，不能与 S7-A 等交互试验合并排名。

| 任务 | 训练环境 | 每种子真实交互计划 | 固定端点 |
|---|---|---:|---|
| S7 受控 SM / PPO | MOZI PGA，MuJoCo | 各 100,663,296 | 末步 |
| BeyondMimic Stage 1 | Isaac Lab 2.1.0，Isaac Sim 4.5.0 | 2,949,120,000 | 第 30,000 轮确定性均值 |
| Uni-SuperMimic Joint Attention | UniLab 1.6.4，mjwarp | 41,000,960，含预热 | 第 4,000 轮 models.policy，EMA |

`s7_beyond.json`、`s7_uni.json` 分别锁定上游提交、文件 Git 对象、接口、预算和测试锁。执行 `python3 -B science/s7_external.py` 本地复核，Mac 加 `--upstream` 对照两仓的提交树。此检查不导入第三方代码，不代表原生运行时已安装或实现通过。现有 baseline 环境为 mjlab 1.3.0、MuJoCo 3.10.0、RSL-RL 5.0.1。须另建隔离环境，记录依赖、驱动、机器人资产、运行时与补丁摘要。禁止升级共享环境。

## 一、BeyondMimic 运动跟踪

依据 [HybridRobotics 官方任务](https://github.com/HybridRobotics/whole_body_tracking/tree/9db915838b17785c6fec90c91fe80b95b147e1bd/source/whole_body_tracking/whole_body_tracking/tasks/tracking) 与 [G1 原生 runner](https://github.com/HybridRobotics/whole_body_tracking/blob/9db915838b17785c6fec90c91fe80b95b147e1bd/source/whole_body_tracking/whole_body_tracking/tasks/tracking/config/g1/agents/rsl_rl_ppo_cfg.py)。使用 `Tracking-Flat-G1-v0`，不选低频或去状态估计版。保留 Isaac Lab 的训练入口、观测噪声、特权 critic、动作回路、随机化、奖励、失败采样与原始超时处理。每秒 50 次控制，每次 4 个 5 ms 物理子步。4,096 环境 × 24 步 × 30,000 次更新，3 种子为 8,847,360,000 次交互。actor 与 critic 隐层 512/256/128，ELU，经验归一化，初始标准差 1。原生 PPO 5 轮 4 小批、值权重 1、价值剪裁、clip 0.2、熵系数 0.005、初始学习率 0.001、KL 0.01 自适应、γ 0.99、λ 0.95、最大梯度范数 1。S7 受控臂即使更新超参相同，也不能替代此协议。

- 策略读取本帧参考关节角与速度、相对锚点位置与旋转前两列、基座线速度与角速度、相对关节位置和速度、上次动作。19 轴合计 110 维。critic 按原顺序另加 11 个跟踪体的相对位置与旋转，合计 209 维。保留噪声开关和原分组顺序。不得套用 946 维 PGA 输入。
- 保留锚点位置与朝向两项权重 0.5、标准差 0.3/0.4。体位置、朝向、线速度、角速度四项各权重 1，标准差 0.3/0.4/1.0/3.14。保留动作变化 −0.1、软限位 −10、非预期接触 −0.1 及时间缩放。保留 10 秒超时、锚点高度 0.25 m、朝向 0.8 和末端高度 0.25 m 终止条件，训练阈值与评分阈值分列。
- **存在独立的多动作协议问题。** [上游 MotionLoader](https://github.com/HybridRobotics/whole_body_tracking/blob/9db915838b17785c6fec90c91fe80b95b147e1bd/source/whole_body_tracking/whole_body_tracking/tasks/tracking/mdp/commands.py) 一次读一份文件，在单轴时间线上按失败分箱。直接拼接 579 段会产生跨段假转移。拟为各段保留独立时钟和边界，按段长分配基础抽样质量，按原时间分箱、失败计数、平滑和均匀混合进行自适应采样。段尾只调用原重采样路径，禁止在不同参考之间插值；不额外奖励或惩罚。须先以单段逐步复现原采样，再测多段边界和所有段可达性。该扩展由数据规模引入，超出纯本体改动。此项未获独立认可前，不以“标准 BeyondMimic”名义运行多动作版；不得降低训练预算换取可跑性。

## 二、Uni-SuperMimic Joint Attention

依据 [任务配置](https://github.com/Motphys/Uni-SuperMimic/blob/5d88ec57bbb85d3e79ac2f1fb3cbdbbd5e6f6e79/tasks/src/unisupermimic_g1/conf/supermimic/joint_attention.yaml)、[继承配置](https://github.com/Motphys/Uni-SuperMimic/blob/5d88ec57bbb85d3e79ac2f1fb3cbdbbd5e6f6e79/tasks/src/unisupermimic_g1/conf/supermimic/config.yaml)、[训练循环](https://github.com/Motphys/Uni-SuperMimic/blob/5d88ec57bbb85d3e79ac2f1fb3cbdbbd5e6f6e79/src/unisupermimic/training/learner.py)。使用官方 `unisupermimic-train joint-attention` 预设，训练后端为 mjwarp。保留原 UniLab、结构化世界模型、192 维关节 token、4 头、384 维前馈、学习率 0.00105、BF16、编译和 no-sync。策略与世界模型选 Muon，保留上游的逐参数分组及 Adam 分支。critic 为 256/128，世界模型为 1024/1024/1024，想象时域 32，模型时间窗 8，保留原训练图、奖励、软硬终止和域随机化。验收检查实际解析后的配置、参数分组与 EMA，不能只看 README。

- `learner.py` 第 2098、2377–2381 行决定真实步数。空缓冲从 max(0,10,8) 预热，UTD 0.4 下每轮累加 2.5，依次采 2、3 步。每种子 (10 + 10,000) × 4,096。想象步数不计入。三种子总计 123,002,880 次。最终只取 EMA 0.995 的部署策略，不按表现切换在线策略。官方 `checkpoint_replay=false`，禁止把缺失缓冲的恢复称为无缝续训。
- [紧凑参考与目标窗口](https://github.com/Motphys/Uni-SuperMimic/blob/5d88ec57bbb85d3e79ac2f1fb3cbdbbd5e6f6e79/tasks/src/unisupermimic_g1/motion.py) 内有 G1 固定切片。MOZI 紧凑帧按位置 3、四元数 4、关节角 19、根线速度 3、根角速度 3、关节速度 19 排列，共 51 维，保留上游精度和 clip 边界。帧率已为 50 Hz，禁止再次按 CSV 默认 30 Hz 拉伸。10 帧本体历史每帧 63 维，未来第 1 至 10 帧按参考当前航向编码位置差、6D 旋转、局部线角速度、角度和 0.1 倍角速度，每帧 53 维，在段尾钳住。保留原网络分支、特权 critic 与结构化编码，逐项检查硬编码的 29/71/73 维和身体索引，不对缺失关节补零。

## 本体适配与共同门槛

1. 用冻结 MOZI v1.1 XML 的质量、惯量、碰撞与关节轴构建各自资产。保留头关节，按名称从 A 序到 C 序，髋 yaw/roll/pitch 映射至 pitch/roll/yaw。控制范围、零位、增益、力矩上限及动作缩放均由本体参数和各自原生公式生成。训练保留各自原生执行器接口。部署转为 MOZI 目标角，显式记录饱和、单位及延迟，禁止暗中二次缩放。
2. 两个 G1 任务均用 14 个跟踪体。MOZI 的骨盆和躯干合并成 trunk，左右踝映射到 foot_2、foot。无独立腕体，使用左右前臂末级刚体 elbow 表示相应末端，跟踪集合去重后 11 体。保留末端终止、接触排除与所有跟踪项，报告远端点相对腕位置差异，验收前需核对 FK 与碰撞几何。不得将头当腕或重复躯干加权。
3. 仅用训练侧 579 段做资产和导出验收。逐关节比较状态、观测排列、目标窗口、FK、回报分项、终止掩码与重置，原生推理对 ONNX 在 MJ/MX 各跑至少 64 步，同输入最大动作绝对误差 ≤10⁻⁴，控制目标按实测缩放逐轴核验。记录冷启动、热循环秒数、峰值、断点及独立进程恢复。先交红队核实实现、导出和资源可行性。
4. 通过后固定 42、123、456 三个随机种子，完整运行各自官方预算。每种子只取最后一步，按同一测试清单、相同初态、两引擎和五工况，每臂 3,930 条全长轨迹。各自使用原生观测适配器，仅复用冻结的物理扰动、评分、FK 和配对规则。另列原生特权信息、执行器、训练后端、预算和架构差异。按同种子同片比较 SM 与各外部臂的标称、四扰动、挽回与新增失败、均存活全局误差和偏离。无测试集选参、补考或模型替换。

## BeyondMimic 多动作扩展的实现前锁定

本增补仅适用于训练清单 `0bc19c27560fc04f7b2819b6629b82152b94bf8492d21295e06ba1c7fe4b4ff6`。使用清单顺序、各段独立的整数帧钟。设第 i 段有 Tᵢ = steps + 1 帧，N = ΣTᵢ = 2,528,373，Bᵢ = floor(Tᵢ / 50) + 1。段内帧 t 的失败归入 min(Bᵢ − 1, floor(t Bᵢ / Tᵢ))，只有原生 terminated 计失败。各段按清单顺序连续编号的是箱，轨迹独立存放。

- 旧失败 EMA 为 F（初值零），权重 Wᵢⱼ = Fᵢⱼ + 0.1 (Tᵢ / N) / Bᵢ。每段独立沿用右侧复制卷积，核大小 1、衰减 0.8，归一化后为恒等。所有箱共同除以 ΣW。无失败时段先验按帧数分配，段内等箱。保留 float32、放回抽样，先抽箱，再取 t = floor((j + U[0,1)) / Bᵢ × (Tᵢ − 1))。
- 本次失败计数与采样概率分开。沿用上游的非空失败批次写入和每控制步命令更新次序，抽样后按 F ← 0.001 count + 0.999 F 更新，随即清零 count。时钟到 Tᵢ 时先重采样并重置物理状态，再取新参考。禁止跨段插值、拼帧及追加奖惩。
- 用已锁上游原函数、相同随机状态和输入逐帧核对单段抽样与失败计数。多段检查正概率、各段首末箱、每个末帧触发原重置路径。独立核验后仍须 Isaac Lab 真机集成和吞吐验收。

## B 实现预检的复核路径

预检种子 20261229 仅在训练侧运行。Uni 原包与 BeyondMimic 原包分别解到本人上游目录的 `uni-s7` 和 `beyond-s7`，沿用已登记 Git 对象。UniLab 1.6.4、unisim-core 2.9.0、mjbatch-uni 0.3.3、motrixsim-core 1.0.0、MuJoCo 与 mjwarp 4.0.1、warp-lang 1.16.0 在独立依赖目录，与评分解释器隔离。学习器用 PyTorch 2.9.1+cu128。leaseB 的只读镜像缺少开发工具，个人 NFS 另备 Ubuntu 22.04 GCC 11、OpenMP 和 OpenSSL。未修改系统工具。

- `s7_uni.py pack` 只读 579 个已锁训练 NPZ，逐个复核 SHA-256、关节名与 50 Hz，生成 2,528,373 × 51 float32。原件 `external/train.pt` 的 SHA-256 为 `e6800437a14fdc712e1f0d0c31d830785abb2eab8f7849d674b58d75429d2c7d`。只在空目录生成一次。
- 仅替换任务包工作副本中的 G1 字段、切片和末端索引。策略按名称用 A 序，部署将目标还原到 C 序。19 轴零位均为 0。训练采用原生 PD，以 MOZI 的 HD1910M 反射惯量计算上游增益。静态力矩限幅取 8 V 堵转值，动作乘 0.25 × 堵转力矩 / kp，即每单位约 0.0511722 rad。这是本体接口假设，未拟合测试表现。部署用 BAM、24 ms 延迟、原始仿真速度、动作截断 ±20 和逐轴硬限位。训练的 PD 与部署的动态执行器有差异，肘体代替腕体也有差异。
- `cpu` 使用 4 个 MuJoCo 环境且关闭编译，限于接口验收。专用 GPU 脚本 `s7_uni_probe.sh` 使用 4,096 个 mjwarp 环境、BF16、compile 和 no-sync。两者均只做 10 步预热加两轮 2、3 步采样，检查实际 Muon / Adam 参数清单、EMA 更新次数及第二轮逐张量递推。导出取 `models.policy`，绝不按分数挑权重。与 4,000 轮正式端点区分。
- 在下述命令中，`F` 为已有原件目录。CPU 原件为 `$D/external/cpu-f90c7a10ba540cd00c739cce33fd9008cf8b5a0a`。复核仅在全新 NFS 工作目录重建环境，载入 `last.pt`，对照第 2 轮权重、空回放池、局部重置、前 64 帧本体和目标、11 体 FK、动作变化惩罚与硬终止。导出对拍在评分环境逐帧对比已追踪的 EMA 和 ONNX。MX 解析器仍忽略 integrator 与 ls_iterations。

```bash
# source 个人环境后，在隔离科研树执行，F 取已完成的预检目录
D="$LAB_OUT_ROOT/xbotics-supermimic/sci-bench/s7"
E="$LAB_ENV_ROOT/xbotics-supermimic"
U="$LAB_REPO_ROOT/xbotics-supermimic-upstream"
export HOME="$D/home" TMPDIR="$D/tmp" TMP="$D/tmp" TEMP="$D/tmp"
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
P="$E/baseline/bin/python"
R="$PWD/science"
"$P" -B science/s7_beyond_probe.py science/s7locks/train.json \
  "$U/beyond-s7/source/whole_body_tracking/whole_body_tracking/tasks/tracking/mdp/commands.py"
(cd "$F" && sha256sum -c done.sha256)
(cd "$(mktemp -d "$D/external/restore.XXXXXX")" &&
  PYTHONPATH="$E/uni-s7:$U/uni-s7/src:$U/uni-s7/tasks/src" MUJOCO_GL=disable \
  "$P" -B "$R/s7_uni_restore.py" "$F")
bash science/s7_cpu.sh science/s7_uni_parity.py "$F"
```

BeyondMimic 的离线检查以原件 Git blob 摘要绑定采样函数，仅提供所需张量、随机数与终止标记。三种段长各 16 次 × 4,096 路，共 196,608 次。多段合计 50,859 箱。该检查不加载 Isaac Lab，尚未覆盖仿真物理重置或真实 GPU 吞吐。

GPU 复核取 `F` 为 S7 的 `lease/*/uni-d`，作业 `j731a7ebe04114ad7`，提交 `fa8243e`，退出 0。Torch 峰值分配 13,895,383,552 字节，不含全部驱动开销。复用了同租约预编译的 Warp 内核。初始化 50.61 秒，含编译至两次更新 318.14 秒。策略 Muon/Adam 参数张量数 15/21，世界模型 2/12，清单见 `evidence/s7/uni-gpu.json`。EMA 与在线策略有 42 个不同浮点张量。GPU 导出的 EMA 对拍在两个引擎的最大动作差均为 8.39×10⁻⁹ 以内，最大目标差均为 4.30×10⁻¹⁰ rad 以内。独立进程读入 GPU 末步，回放池为空，前 64 帧 FK 最大分量差 2.99×10⁻⁸ m 以内。前面三个编译器探针分别因编译目标、缺少 OpenMP 头文件和缺少 OpenSSL 退出 1，ID 与原始摘要均附在同一回执。未在测试集做任何预检。

**leaseB 冷恢复失败记录。** 从同一 `uni-d/last.pt` 在 leaseB 独占 16 GiB 卡上另启 `uni-e` 和 `uni-f` 两个独立探针。两次均通过加载后的第 2 轮、61,440 交互和空回放检查，进入原生采样后在 Warp CUDA Graph 启动时 OOM，退出 1。后者仅为该进程启用可扩展显存段。均无第 6 轮断点，未完成计划计时，不推定实际废弃步数。原日志、ID 与父断点摘要由 `python3 -B science/s7_uni_receipt.py --cold` 复核。两份旧日志没有打印加载计数。复核把原入口文件摘要、加载后 (2, 61440, 0) 断言、进入 train 后的采样调用栈（2381 → 911）、Warp 图启动 OOM 和未产出断点同时绑定。初始化 OOM 无法通过此检查。


### A100 冷恢复预检

作业 `j7a73e08eac6f4475` 使用 `859e7de`，在 nodeA100 的独占 A100 80GB 上从相同的 `uni-d/last.pt` 冷恢复。保留 4,096 环境、原生 Joint Attention、Muon、BF16、compile 与 no-sync，使用新的编译缓存。两次启动前检查均显示显存占用 4 MiB，无计算进程。预检只读训练数据，退出码为 0。

| 计数 | 轮次 | 累计交互 | 累计用时（秒） |
|---|---:|---:|---:|
| 加载后空回放池 | 2 | 61,440 | — |
| 冷启动至首次保存 | 6 | 143,360 | 353.125 |
| 下次保存 | 12 | 204,800 | 355.956 |

续段增加 143,360 次交互，其中重新预热 10 × 4,096 = 40,960 次，十轮采样 102,400 次。相较不中断的 12 轮，额外预热须单独记账。第 6 到 12 轮含保存耗时 2.831 秒，短窗口吞吐 21,704 次交互/秒。作业墙钟 367.59 秒，调度器按任务 PID 采样峰值 21.26 GiB，Torch 峰值分配 13,921,679,872 字节，两种口径均未覆盖整卡所有开销。不得据此推断长训速度或数值等价。

在 node4090 隔离树用 `python3 -B science/s7_uni_receipt.py --a100` 比对 `science/evidence/s7/uni-a100.json`。调度原件在 `D/lease/*/jobs/uni-g/`，产物在 `D/lease/*/uni-g/`。第 6、12 轮的编号权重均匹配交互与 EMA 更新数。第 12 轮的编号权重与含优化器的末步断点逐张量一致（EMA 和在线策略分别比对）。原始双端导出对拍仍只覆盖第 2 轮。本次未启动 4,000 轮正式训练。

### S7-B1 连续训练入口与 CPU 计数验收

入口版本 `6cab11f5f195e9a27cb5b3b1541cd4664c6394f4`。只允许 42、123、456 各自从零开始。node4090 上使用本任务的 NFS 归档，入口逐文件对照 Git 提交，复核原生 Joint Attention 配置、上游 19 个对象、计划、579 段训练清单及紧凑包。三条回执在 `science/evidence/s7/uni-dry.jsonl`，顺序与下列命令一致。先在最新分支归档根目录运行本地测试。node4090 上已加载个人环境且 HOME、TMPDIR 指向 S7 的 home、tmp 时，可在同一版本下复算。

```bash
set -eo pipefail
python3 -B -m unittest discover -s science -p test_s7_uni_train.py
D="$LAB_OUT_ROOT/xbotics-supermimic/sci-bench/s7"
rev=6cab11f5f195e9a27cb5b3b1541cd4664c6394f4
entry="$D/external/$rev/science/s7_uni_train.sh"
for seed in 42 123 456; do
    bash "$entry" "$rev" "$seed" --dry-run
done | cmp - science/evidence/s7/uni-dry.jsonl
```

CPU 入口屏蔽 CUDA。每个种子在独立空临时目录运行原生 Hydra 组装、训练循环及保存逻辑。环境、学习器构造参数与随机源均核对种子。用计数器替代物理环境和优化更新，回执中的摘要只对应模拟状态。三份回执的保存摘要相同，真实交互均为零。4,096 个环境预热 10 步后每轮交替采 2、3 步。逐轮检查序号与累计量，在第 2,000 和 4,000 轮同时读回带优化器的 last.pt 和不带优化器的编号文件，累计分别为 20,520,960 与 41,000,960。要求 EMA 更新数与轮次相同。仅接受 `ckpt_004000.pt` 的 `models.policy`。调度回执、失败和中断的测试使用临时合成样例。

**正式作业须另行放行。** 复查调度队列、意图、回执、进程与空卡后，才可在独占 nodeA100 A100 80GB 作业内以 `--run` 代替 `--dry-run`。调度键固定为 `uni-<seed>`，工作目录为本任务的 `D/lease/<批次>`。入口对单卡显存、利用率和计算进程查两次，独占创建 `D/jobs/uni-<seed>`。历史目录、已返回的调度作业或父权重均不可复用。无续接选项。可捕获异常就地写 stopped.json 并退出，硬中断即使来不及写标记也会留下占位目录。确认进程已退出后才可用同入口 `--seal 失败ID` 核非零退出码，补封存摘要和失败回执，保留原件。终态不明时停止，禁止重派。

完赛后从 Mac 对应入队回执取得 ID，以 `--verify 成功ID` 复核唯一 job_meta、退出码 0、run.log、七文件清单、完整轮次和两次保存。归档核验输出，单有 done.sha256 不计完赛。三份实际末步 EMA 仍须逐份做训练侧原生与 ONNX 同输入、MJ/MX 各至少 64 步动作及逐轴目标核验，动作最大绝对差须 ≤10⁻⁴。通过前不得进入 131 段评测。

## S7-B2 单种子预登记与 CPU 接口验收（2026-12-29）

**范围。** `s7_mjlab.json` 锁定 [mjlab 1.3.0](https://github.com/mujocolab/mjlab/tree/19d6c06c17572dafcb31ad5110a902006b58d944/src/mjlab/tasks/tracking) 的
`Mjlab-Tracking-Flat-Unitree-G1`，含状态估计。称为 BeyondMimic Stage 1 跟踪配方的
mjlab/MOZI 多动作扩展。保留 [HybridRobotics 原始实现](https://github.com/HybridRobotics/whole_body_tracking/tree/9db915838b17785c6fec90c91fe80b95b147e1bd)
作为配方来源。两套独立代码，原 Isaac Sim 路线继续封存。此处只申请协议与离线接口预审。

### 单种子与固定曲线

- 固定 42，从零连续训练。按 [官方跟踪示例](https://github.com/mujocolab/mjlab/blob/19d6c06c17572dafcb31ad5110a902006b58d944/README.md)
  显式指定 4,096 环境，按 [G1 runner](https://github.com/mujocolab/mjlab/blob/19d6c06c17572dafcb31ad5110a902006b58d944/src/mjlab/tasks/tracking/config/g1/rl_cfg.py)
  取每轮 24 步、30,000 轮，共 2,949,120,000 次交互。每轮记录交互、训练回报及各项分量、
  回合长度、终止构成、跟踪误差、KL、熵、价值损失、学习率、吞吐及用时。
  不按成绩早停。硬中断或非有限值停下并封存，单列实际进度，另审处理。
- 保留本地日志写入器和每 500 轮保存。RSL-RL 5.0.1 在更新后以零起始编号保存。
  预定曲线文件编号为 0、5,000、10,000、15,000、20,000、25,000、29,999。
  首点已更新 1 轮，末点已更新 30,000 轮。精确横坐标见回执 `curve_interactions`。
  只以 `model_29999.pt` 的确定性均值策略和同期归一化状态作为正式终点。
  逐点封存权重和日志摘要。完整预算不保证已经收敛，单种子不能估计种子间方差。
- **评测关闭。** 仅在训练结束、全部指定检查点封存并通过导出与评测另审后，
  才可各一次跑锁内 131 段 × MJ/MX × 五工况。末点在曲线和对照中只用同一份成绩。
  按段、引擎和工况报告首跌、生存、偏离、无偏离挽回、新增失败和均存活配对误差，
  沿用 S7 数值诊断。只与种子 42 同锁配对，单列交互与算力差异。
  禁止按节点成绩选模、调参、补训或重考。

### 原生设置和适配边界

- 直接用 G1 配置的 actor 和 critic，均为 512/256/128、ELU、独立观测归一化。
  保留高斯策略初始标准差 1、原生 PPO 参数、动作无额外裁剪、超时处理及训练噪声。
  控制 50 Hz，每步四个 5 ms 子步。保留原命令随机化、推力、基座质心、关节偏置和足底摩擦事件。
- 沿用上文六项跟踪奖励、动作变化和关节限位项。**接触项采用 mjlab 自碰撞代价**，
  每个子步在传感器实际返回的接触槽中，任一力的模大于 10 N 则计 1。四个子步合计后乘 −10，保留原生时间缩放。
  保留原生 `reduce="none", num_slots=1`。同时存在多个接触时，返回的接触不确定，不能保证捕获最大力。
  不沿用 Isaac 非预期接触项。保留 10 秒超时、锚点高度差 0.25 m、投影重力竖直分量差
  0.8、末端高度差 0.25 m 的训练终止条件。
- 复用 `s7_beyond.json` 中 MOZI 19 轴、11 体与四末端名单。按名将 C 序参考角度和速度转为
  A 序，执行前按名逆映射。躯干用 trunk，足端用 foot 和 foot_2，缺腕以肘代替。
  观测顺序由原生配置给定，actor 110 维，critic 另加 11 × 9 维体姿态，共 209 维。
  上机前须锁定 MOZI 的驱动器参数、HOME 偏置与按 G1 公式计算的逐轴动作尺度
  (0.25 × 力矩限值 / 刚度)，实核 IMU 坐标、足底几何、自碰撞、重置和动作目标。
- 579 段训练集使用上文独立帧钟、段长先验、50,859 个失败箱与 EMA 公式。
  这是另列的数据协议扩展。单段参照改用 mjlab 的 `MotionCommand._adaptive_sampling`。
  131 段测试集仅锁清单，禁止用于预检。单演员、未见风格名，33 段存在训练侧左右对应风格。

### 复核命令与证据

```bash
# Mac 核对两份固定提交的文件树、锁和离线回执
python3 -B science/s7_mjlab.py --upstream
bash science/s7_check.sh
# node4090 隔离树，加载个人环境并设置 S7 的 HOME、TMPDIR 后执行
set -o pipefail
MPLCONFIGDIR="$TMPDIR/mpl" bash science/s7_cpu.sh science/s7_mjlab.py --collect |
    cmp - science/evidence/s7/mjlab-cpu.json
```

`s7_cpu.sh` 屏蔽 GPU。实际混合导入路径的 CPU 版本见回执，MuJoCo 3.9.0、
MuJoCo-Warp 3.8.1、Warp 1.12.0、Torch 2.15.0+cpu。此处不推断训练环境版本。
对照 31 个 mjlab Git 对象和 3 个 RSL-RL 源文件。核验 579 份训练 NPZ 摘要、
首段与最短、最长段共 196,608 次同随机状态抽样，以及全部段尾的离线重采样边界。

三个示例各取前 64 帧，通过原生 MotionLoader。用参考体姿态与合成的 IMU、接触、
关节状态和上次动作调用观测、九项奖励、四项终止函数，注入阈值反例。
验证随机初始化 MLP 的前向和 actor 原生与 ONNX 同输入输出。64 帧互相独立，
没有闭环仿真、优化更新或策略成绩。真实多段物理重置、训练入口和保存计数、
无头 GPU 吞吐与墙钟估计、真实权重及 MJ/MX 逐轴导出对拍均待验。
须单独通过开训审查，不能挤占 Uni 或 SM-512。

### B2 物理接口与更新后的 CPU 权重（仅训练侧）

上节的离线回执保留。另在 `c4aa0732111dbc39108b7f6dfff1e237a6927e69`
用 mjlab 的 MuJoCo-Warp CPU 后端搭建实际场景。训练锁与单种子 42 不变。
证据为 `science/evidence/s7/b2-physics.json`。以下结果未使用测试段。

- `s7_b2_env.py` 绑定 MOZI XML 和网格的联合摘要，按关节名核对 HOME、
  目标和逆映射。采用 HD1910M 转动惯量 0.0018273861 和 8 V 堵转假设，
  19 轴均按 G1 10 Hz、阻尼比 2 设置 PD。刚度 7.214231，阻尼 0.459272，
  力矩限幅 ±1.476673 N·m，动作尺度 0.0511722 rad，软限位系数 0.9。
  训练用位置驱动，部署沿用 BAM、4 ms × 5、24 ms 延迟和关节硬限位。
  部署对拍不验证训练和部署动力学等价，MX 忽略两项求解器设置的限制仍在。
  MOZI 初始化出现过 51 个接触，将 nconmax/njmax 从 35/250 提到 128/768。
- 线速度和角速度取躯干原点坐标系，避开硬件 IMU 的偏置和旋转。
  `s7_b2_probe.py` 在 8 路实景比对惯性传感器、两足碰撞体、执行器和
  11 体 FK，位置分量最大差 2.67×10⁻⁷ m。多接触用例中标量 MJ 有 4 个
  接触，Warp 仍只按返回的 1 个槽计罚，4 个子步中实测 1 次超阈值。
  接触选择非确定，复跑不要求该次数相同。
- 579 段逐段注入异步段尾，核实到尾路写入新根位姿，未到尾路继续当前段。
  重采样前索引停在最后有效帧，跨段读取直接报错，写入后刷新派生量。
  段中真终止、仅超时、两者同拍及均未发生四例，分别核对 50,859 箱的
  失败 EMA、9 项奖励时间缩放和 RSL-RL 自举。两者同拍同时记失败和自举。
  注入用环境随即销毁，更新探针从全新环境开始。
- CPU 实际完成 8 × 24 × 2 = 384 次交互，两次更新均写入本地 TensorBoard，
  各保存一份权重和 ONNX。独立进程读回两份模型、归一化计数与 Adam 步数。
  第二份在训练参考 `Aeroplane_BR.bvh` 同输入对拍，MJ/MX 各 64 步，
  最大动作差 2.39×10⁻⁷ / 2.54×10⁻⁷，逐轴目标最大差
  1.15×10⁻⁸ / 1.30×10⁻⁸ rad。完整 A 序动作与 C 序目标分轴误差见回执。
- 原生 RSL-RL 5.0.1 训练循环以计数器
  代替耗时计算，核实 30,000 轮命中 0、500、…、29,500、29,999 共 61 次保存，
  对应模拟计数 2,949,120,000。每个保存点有独立 `step_<i>/model_<i>.{pt,onnx}`
  和摘要回执。导出后必须重新载入并比对 64 组输入，动作最大差不超过 10⁻⁴。
  空文件、同名覆盖、静默导出失败、计数漂移或非有限损失均中止。
  已存在任务目录拒绝复用。可捕获异常写 `stopped.json`，硬中断先核实终态，
  再用 `s7_b2_audit.py --seal KEY FAILED_ID` 对非零回执、日志和遗留文件封存摘要。
  全程禁止自动续接。

在已加载个人环境且 HOME、TMPDIR 指向 S7 共享输出的干净隔离树执行。
第一条在入口提交上产生独立临时目录。后两条在含回执的版本上核验原件，
原始日志和权重位于 `D/tmp/b2-cpu.eTzCgRbo/{run.log,parity.log,probe/}`。

```bash
bash science/s7_b2.sh c4aa0732111dbc39108b7f6dfff1e237a6927e69 cpu
python3 -B science/s7_b2_audit.py --collect | cmp - science/evidence/s7/b2-physics.json
bash science/s7_check.sh
```

### B2 单次 GPU 预检（2026-12-29 增补）

本次授权仅将 `gpu-probe` 指向 node4090 的一张独占空卡，设备名为
`NVIDIA GeForce RTX 4090`。入口隔两秒复查两次，要求显存占用低于 320 MiB、
利用率为零且无计算进程。Uni 和 B2 正式训练的 A100 检查不变。仅使用训练集，
种子 42 从零做 6 轮 4,096 × 24，共 589,824 次交互。第 1、6 轮各自保存
权重、ONNX 和绑定摘要。预检目录 `jobs/b2-probe-42` 不可复用，禁止自动续接。

回执 `metrics.json` 中 `wall` 记录从 Python 入口到首次同步更新并记账的冷启动时间
（含导入和空卡复查），后五轮按同步记账的墙钟间隔计热吞吐，单独扣出首次保存。
30,000 轮估算为一次冷启动、29,999 个热间隔及 61 次平均保存与导出验收用时之和。
另以最短和最长热间隔给出敏感性范围。该估计不含排队时间，也不外推 A100 速度。
顶层 `hot_sps` 仅计 RSL-RL 采样和学习，峰值分配及保留量取 PyTorch 统计，
任务进程的显存峰值另查调度回执。正式开训、曲线与 131 段评测均待另审。

### B2 第二次空卡准入（2026-12-29）

初次作业 `b2-probe-42`（`j2aa2e3b8250e4cac`，入口 `6c65107`）在第二次
空卡检查退出，返回码 1，未创建训练目录，完成 0/6 轮。首次记录 16 MiB、
0% 和 0 个计算进程，第二次采样值缺失，无法推断超限项。原始日志和回执保留。

仅另授权一次 `gpu-probe`，固定新键 `b2-probe2-42`、新目录
`D/jobs/b2-probe2-42`。六轮规格及两次独占检查不变。拒绝时
`B2 IDLE_REJECT` 仅记录显存 MiB、利用率百分数和计算进程数。确认非零终态后，
以 `python3 -B science/s7_b2_audit.py --seal b2-probe2-42 "$id"` 一次性封存。
训练目录尚未创建时在本次调度回执旁写入 `failure.json`，保留采样值与两份原件
的 SHA-256。禁止重派、续训、正式训练和 131 段评测。

### Colab 离线备选

[输入清单、单键入口与回收核验](S7_COLAB.md)。独立回执不替代直连调度记录。本次未授权云端传输或启动，既有直连规则不变。

### B1 三种子末步 EMA 交付（2026-12-29）

直连 nodeA100 的三个原始作业均以 `6cab11f` 从零连续运行 4,000 轮，含预热各
41,000,960 次交互，退出码均为 0。入口逐键 `--verify` 复核七文件、计数、
日志、调度 ID 和末步张量。每键只导出 `ckpt_004000.pt` 的 `models.policy`，
严格加载 42 个张量，均与对应的 live 张量有差异。下表给出各引擎 64 步、
19 轴上原生与 ONNX 的最大绝对差，目标取延迟队列最新写入的 C 序控制值。

| 种子 | 作业 | MJ 动作 | MJ 目标 | MX 动作 | MX 目标 |
|---|---|---:|---:|---:|---:|
| 42 | `j30b956d95ebe4b72` | 1.14441e-5 | 5.85620e-7 | 1.04904e-5 | 5.36818e-7 |
| 123 | `j2660495140104aed` | 7.62939e-6 | 3.90413e-7 | 7.62939e-6 | 3.90413e-7 |
| 456 | `j8c354ca5b4c246d6` | 1.14441e-5 | 5.85620e-7 | 1.14441e-5 | 5.85620e-7 |

仅使用训练集首段 `Aeroplane_BR.bvh`。两个引擎分别由 CPU ONNX 驱动，
独立进程保存真实历史观测、动作和控制目标，原生 PyTorch 复用对应观测和相同
的 530 维目标逐帧推理。动作阈值为 1e-4，目标阈值为 scale × 1e-4 + 1e-7。
MX 导入器提示忽略 integrator 和 ls_iterations。结果只验证各引擎内的同输入部署
一致性，不说明两套动力学相同，也不包含 131 段评测。

三键准入各两次均为 4 MiB、0% 利用率。种子 42 的额外观测（06:23:35 和
06:23:41 UTC）均记录任务占用 20,772 MiB，另有一个进程占用 15,596 MiB。
本地脱敏观测文件 SHA-256 为 `171507745e1b8644f237999e13606d484d7845927caa42cd561f6401c3f65b18`。
不推断其他进程的持续时间或身份，三键墙钟均不作为全程独占基准。

原件在 `D/jobs/uni-<seed>/` 和 `D/lease/*/jobs/uni-<seed>/{run.log,job_meta-<ID>.json}`。
首次采集采用 `d68f79d` 的两个 Uni 脚本与 `d046830` 的 CPU 运行环境，
脚本、git_commit.txt 和 collect3.log 在 `D/uni-code-d68f79dee7af9dacc1e094c061db49d8313d1498/`。
导出及逐键 run.log 在 `D/uni-final-d68f79d/<seed>/`。仓内仅收脱敏摘要
`science/evidence/s7/uni-final.json`，SHA-256 为 `7b68f058e9b1a4f1047211c1926bbeb7fa731fd4a89061c7765190b7c7679381`。

在 node4090 专用 tmux 中加载实验室 env.sh，进入本 PR 的仓库根目录。第一条 Python
命令只读回查，第二条为可选的 CPU 重放，输出目录须全新。

```bash
D="$LAB_OUT_ROOT/xbotics-supermimic/sci-bench/s7"
export HOME="$D/home" TMPDIR="$D/tmp" TMP="$D/tmp" TEMP="$D/tmp" MPLCONFIGDIR="$D/tmp/mpl"
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=disabled
python3 -B science/s7_uni_final.py --raw
python3 -B science/s7_uni_final.py --collect "$D/uni-final-recheck"
```

### B2 直连 node4090 六轮预检回读（2026-12-29）

唯一成功作业 `b2-probe2-42` / `j0c6b34c14f4148bd`，入口 `78f1cc3`，
种子 42 从零连续运行 6 × 4,096 × 24 = 589,824 次交互，退出码 0。
旧键 `b2-probe-42` 的失败回执与日志原样保留。没有重派或续训。

**部署核对**　独立 CPU 进程逐份加载权重。actor、critic 归一化计数分别与
各保存点的累计交互相等，方差和标准差一致，Adam 各状态步数一致。每份 ONNX
与权重的 SHA-256 绑定到同一保存点，各用固定的 64 组 110 维输入对照原生 actor。

| 保存点 | 归一化计数 | Adam 步数 | 最大动作绝对差 |
|---|---:|---:|---:|
| step_0 | 98,304 | 20 | 3.57628e-7 |
| step_5 | 589,824 | 120 | 2.38419e-7 |

末轮仅回放训练首段 `Aeroplane_BR.bvh`。每个引擎各 64 步，以原生网络和 ONNX
同输入检查 19 轴 A 序动作及写入延迟队列的 C 序目标。MJ 最大绝对差分别为
1.93715e-7 和 9.91283e-9 rad，MX 为 2.38419e-7 和 1.22004e-8 rad
（仅目标以 rad 计）。动作阈值 1e-4，目标阈值 scale × 1e-4 + 1e-7。
MX 忽略 integrator 与 ls_iterations。仅证明同输入部署一致性，不衡量收敛或泛化。

**资源与外推**　设备报 NVIDIA GeForce RTX 4090，卡号 4。两次准入间隔 2 秒，
均为 16 MiB、0% 利用率、0 个计算进程。末次整卡采样为 11,056 MiB、77%、
1 个计算进程。仅有离散采样，无法确认全程独占。调度器的任务进程树采样峰值
10.037 GiB，可能漏峰。PyTorch 分配和保留峰值为 2.335 和 2.584 GiB。
调度器平均利用率字段为 0%，与末次非零采样并存，不用它推断负载。

- 调度回执跨度 118.927 秒。Python 入口到首次同步记账 110.220 秒，含导入及准入。
  仅计运行函数的冷启动为 94.439 秒。后五轮同步墙钟平均 1.06417 秒，
  92,376 交互/秒。仅计 RSL-RL 采样和学习为 94,337 交互/秒。
- 按一次冷启动、29,999 个热间隔及 61 次保存导出（合计估计 23.633 秒）
  推算为 32,058 秒，约 **8.90 小时**。取最快和最慢热间隔得到 8.69–9.19 小时，
  仅作敏感性分析。未计排队，五个热间隔无法覆盖长跑波动、资源竞争或故障。
  不外推到 4080 或 A100，也不证明 16 GiB 满程可用。
- 正式入口 `s7_b2_train.py` 仍调用 `s7_uni_train.exclusive`，限定独占 A100 80GB PCIe。
  本次没有更改准入。改用其他卡型须另审。未执行正式训练或 131 段评测。

**原件与复核**　沿用上节 node4090 的 D 和 CPU 环境。原始权重、计步与 git_commit.txt
位于 `D/jobs/b2-probe2-42/`，run.log 和 job_meta 位于
`D/lease/archive-f59c6195/jobs/b2-probe2-42/`。
首次回读使用 `d046830`，日志及版本在 `D/b2-audit-j0c6b34c14f4148bd/`。
归档 `science/evidence/s7/b2-gpu.json` 仅含数值、轴序、ID 与摘要，
SHA-256 为 `e5d0d453781b954cb19b597e095df84476ae15bbe2547f3106db3693a177b078`。在 PR 根目录运行以下命令。

```bash
bash science/s7_check.sh
# 仅 node4090 NFS，CPU 独立回读
set -o pipefail
python3 -B science/s7_b2_gpu_audit.py --collect | cmp - science/evidence/s7/b2-gpu.json
```

### B2 正式入口逐轮 KL 留档（纯 CPU 验证）

原始六轮预检未记录 KL，保留原件，不从学习率推测或回填。仅正式训练路径在
RSL-RL 5.0.1 的单设备 adaptive 更新中读出 actor 原有的 `get_kl_divergence`
返回张量，返回原对象。用同一 `torch.mean` 归约其脱离梯度的视图，逐轮一次性
读回 5 × 4 个小批标量。没有第二次策略前向、独立 KL 公式或学习率修改。
`updates.jsonl` 每轮的 `kl` 对象保存按更新顺序排列的 `minibatches`、`count`
及等权算术 `mean`，纳入 `complete.json` 中的更新日志 SHA-256。正式写入与离线
审计都拒绝缺项、数量不为 20、非有限值或均值不符。

CPU 合成观测取 actor 110 维、critic 209 维，源自预检观测契约。固定种子
20261229，8 个合成环境、每轮 24 步、2 轮。基准在 optimizer 步后只读原生
`PPO.update` 局部的 `kl_mean`，另一组使用正式采集器。两组 40 个小批值逐一
相等，两轮均值分别为 0.138919329393 和 0.015237901930。每轮学习率及损失
完全相等。每次更新后的 actor、critic、Adam、学习率和 PyTorch CPU 随机数
状态合并摘要均相同。此检验只覆盖固定 CPU 样例，不是 MOZI 收敛数据。
原始结果 `D/uni-score-code-abf0895/kl2.json`，脱敏归档 `science/evidence/s7/b2-kl.json`。

在上节 CPU 环境中从 PR 根目录复核。正式训练仍待独立审查和成员确认。

```bash
python3 -B science/s7_b2_kl_check.py
set -o pipefail
bash science/s7_cpu.sh science/s7_b2_kl_check.py --collect | cmp - science/evidence/s7/b2-kl.json
```

### B1 末步一次性测试与配对方法

本次使用 `abf0895` 签收的三份 EMA，执行版本
`8dd0468175026d39ed2e57f7dd70a902c05b04d0`。唯一批次入口为
`bash science/s7_uni_batch.sh`，已占用，禁止再次执行。仅 node4090 CPU，CUDA 屏蔽。
批次启动前及每个子进程均核对 3 个完整 ONNX 摘要和测试清单
`3ab897713584f445add71734b9552231a4ed09e6116d5be0dae955133dccccd2`。
原始日志、返回码、版本及逐条状态在 `D/eval-uni-<seed>{.log,.rc,.git_commit.txt,/}`。
先拒绝既有 `eval-uni*`，再排他创建 `D/eval-uni.once` 及各键占位。中断不重考。
预检仅在训练首段验证窗口与原生保存的前 64 帧逐值一致，复用三份 MJ/MX 实际
观测检查动作，并用 42 在训练首段走两端适配器。无测试侧预跑。

- 沿用锁定的 `benchmark.py`、`metrics.py`、参考初态、BAM 和五工况。仅在独立
  评测进程中替换策略加载、接口检查和观测构造。每段按 50 Hz 构造 A 序 51 维
  紧凑参考，按本段末帧钳位未来 1–10 帧，调用固定版本的 Uni 几何算子。
  本体历史为 10 × 63，目标为 10 × 53，无测试侧拟合。动作先限幅 ±20，
  乘 0.051172214688845225 rad，再按关节硬限位转到 C 序。
- 131 段 × 3 种子 × 5 工况 × 2 引擎。每端每键 531,826 × 5 个积分后状态，
  不删首跌后缀。独立进程只读回查轨迹 SHA、帧数、时延与刚体顺序，重做 FK、
  首跌及全部指标。每个存活片段另核 XY 路程、均值及峰值偏离。参考路程超过
  1 m 且实际不足一半，或全局 MPJPE 超过 500 mm 时标记偏离。
- `science/evidence/s7/uni/` 的 `matches.csv` 按种子、段、工况、引擎一行列齐四臂。
  `paired.csv` 按每个种子及三种子合计，逐工况、四扰动合并、五工况合并。
  前臂为各 S7-A 对照，后臂为 Uni，另列 Uni 的 MJ → MX。挽回是前臂跌倒而后臂
  存活，新增失败反之。全局误差差值为后减前，只在两臂均存活上配对，并另列双方
  均无偏离告警的子集。无样本时留空。各行分母独立，不能据误差列跨行直接排名。
- `scores.csv` 含首跌失败数、存活时间及全长位置、速度和加速度误差，
  `transfer.csv` 单列跨引擎汇总，`deviations.csv` 列全部告警。每键 `numerics.json`
  核验全长有限值及相邻根位置跳变大于 1 m 的终点，`numerics.csv` 区分跳变条数、
  次数及截至首跌（含）或全程的次数。QACC 取 MJ 日志警告条数，不能反推受影响
  的轨迹数。包含跌倒后缀的全长误差只用于诊断。
- 三个对照每种子各 100,663,296 次交互，Uni 为 41,000,960 次（含预热）。
  Uni 的 mjwarp、世界模型、训练 PD、关节注意力、观测及原生目标编码区别于 S7-A。
  此处只作同测试锁下的末步对照，不能把差值单独归因于算法或训练预算。
  种子 42 训练曾共卡。MX 忽略 integrator 和 ls_iterations。测试为单演员，
  131 段中 33 段具有训练侧左右对应风格，不能推论跨演员泛化。

### B1 评测结果（2026-12-30）

**Uni 首跌较少，但大部分存活轨迹没有走足参考路程。** 五工况合计，MJ 存活
1,908 条、MX 存活 1,910 条。其中分别有 1,692 条和 1,684 条满足短路程告警，
另有 1 条 MX 轨迹只触发全局误差告警。两类告警重合的 MJ 158 条、MX 123 条
各计一次。`deviations.csv` 列参考和实际 XY 路程、平均及最大偏离与两个告警位。
存活且无告警的 Uni 轨迹仅 MJ 216 条、MX 225 条，不能把存活率解释成跟踪成功率。

下表四臂列均为首跌条数。最后两列以同一行 Uni 存活数为基础。四扰动合并每段
计四次。跨引擎和跨工况重复观测同一段，不作为独立样本。

| 工况 | 引擎 | 每臂条数 | PPO-512 | SM-512 | SM-768 | Uni | Uni 存活有告警 | Uni 存活无告警 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 标称 | MJ | 393 | 359 | 23 | 12 | 6 | 344 | 43 |
| 标称 | MX | 393 | 292 | 9 | 34 | 8 | 340 | 45 |
| 四扰动 | MJ | 1,572 | 1,490 | 283 | 250 | 51 | 1,348 | 173 |
| 四扰动 | MX | 1,572 | 1,317 | 159 | 264 | 47 | 1,345 | 180 |

五工况按同种子、同片段、同工况匹配，每行 1,965 对。Δ 为 Uni 减前臂的
全局 MPJPE 均差，单位 mm。仅在对应子集计算，正值表示 Uni 误差更大。

| 前臂 | 引擎 | 挽回（其中无告警） | 新增失败 | 共同存活 n | Δ | 双方均无告警 n | 子集 Δ |
|---|---|---:|---:|---:|---:|---:|---:|
| PPO-512 | MJ | 1,792（100） | 0 | 116 | −1.76 | 116 | −1.76 |
| PPO-512 | MX | 1,556（57） | 2 | 354 | +23.28 | 164 | +8.89 |
| SM-512 | MJ | 272（14） | 23 | 1,636 | +265.99 | 202 | +32.30 |
| SM-512 | MX | 149（2） | 36 | 1,761 | +259.96 | 223 | +37.59 |
| SM-768 | MJ | 232（14） | 27 | 1,676 | +252.34 | 202 | +18.39 |
| SM-768 | MX | 271（8） | 28 | 1,639 | +240.05 | 217 | +27.54 |

Uni 从 MJ 到 MX 挽回 27 条（无告警 1 条），新增失败 25 条。共同存活
1,883 对的 MX 减 MJ 均差 −15.82 mm，双方无告警 208 对为 −6.94 mm。
三种子各 655 对，独立回读共 15,954,780 个积分后状态。Uni 全程 qpos、xyz
有限，MJ 日志 QACC 警告 0，两端根位置单步超过 1 m 均为 0。旧对照 PPO-512
种子 456 的 MJ 日志保留 80 条 QACC 警告与 17 条轨迹共 27 次首跌后跳变。

三键合并归档 SHA-256 为
`ecbb0c06ca87df3662d74a60de5cc9c94328252cd1fd2b37f2b0f600015f7f99`。
以下检查只读已有结果，均从项目根目录执行。原始状态留在 node4090 的 D。

```bash
python3 -B science/s7_uni_tables.py
bash science/s7_check.sh
# node4090 NFS，使用上文 CPU 环境
bash science/s7_cpu.sh science/s7_uni_tables.py --raw
```

### B2 正式作业首次准入失败与新键（2026-12-30，待审）

`b2-42` / `jd5bb8ba3d63d4c6d`，入口 `7be36ed`，在直连 nodeA100 物理卡 4
上于北京时间 05:24:27–05:24:42 退出（15.580 s，rc=1）。首次检查抛出
`not an idle exclusive A100`，没有 `UNI IDLE`，未创建训练目录，0 轮、0 次交互。
原件保留在 `D/lease/archive-b4b7a4f4/jobs/b2-42/`。

| 原件 | SHA-256 |
|---|---|
| `run.log` | `2dfd708fa527a9d2fbd05f379ac2c0c65f898a33afd352b71d97676fa04378fe` |
| `job_meta-jd5bb8ba3d63d4c6d.json` | `9eea64caf601b105ada22b6c708b0ad8258f219c39dc5b47f1cf13ff9e32ef62` |
| `failure.json` | `0e8693096244bbb8409bc22eb7c8a96f8321eb3be329a0593a321e573150a445` |

入口前快照中卡名与锁一致，4 MiB、0%。调度器导出物理索引，入口按
`PCI_BUS_ID` 排序，直接向 `nvidia-smi -i` 传该索引。报错位于三列解析成功后，
早于 Ledger、环境创建和显式 CUDA 训练。旧入口在检查前导入依赖并执行
`sources(PLAN)`。在 nodeA100 同版本环境以 bwrap 私有 `--dev /dev` 和
`CUDA_VISIBLE_DEVICES=""` 仅回放这两步，`torch.cuda.is_initialized()` 为假，
`warp._src.context.runtime` 为空。CPU 回放无法排除有卡时的条件初始化。
原日志没有拒绝瞬间采样，无法区分自占、瞬时外部占用或其他不满足项。
保留检查时点，避免将导入耗时放到最后一次独占检查之后。

正式入口只接受新键 `b2-run2-42`，目录 `D/jobs/b2-run2-42`。已有目录、软链
或同键调度回执均拒绝。间隔 2 秒的两次采样都须为 `NVIDIA A100 80GB PCIe`、
显存低于 320 MiB、利用率 0%、计算进程数 0。成功仍打印两行 `UNI IDLE`。
首个不合格样本立即打印一行 `UNI IDLE_REJECT`，仅有 `name`、`used_mib`、
`utilization`、`processes` 和从 1 开始的 `sample`，随即退出。确认非零终态后
才可执行一次 `python3 -B science/s7_b2_audit.py --seal b2-run2-42 "$id"`。
若尚未创建训练目录，在该次调度回执旁独占写入摘要，保持训练目录缺席。

离线复核使用 `bash science/s7_check.sh`。仅测试替身模拟设备查询。
新键尚未派发，须先通过独立准入审核并收到队长单次入队指令。禁止续训及提前评测。

### 路径 A 准入增量（取代上节派发说明，2026-12-30）

原键 `b2-run2-42` / `jd4bd9058506a4140` 在 pending、无进程、无 tmux、无训练目录时撤队。
已关闭该键巡检，独立队列清空、服务自然退出后卸载。未开始训练，不记为失败样本。
`b2-42` 的封存与 `b2-probe2-42` 的六轮实测原件保持不变。
后者来自直连 RTX 4090，任务峰值 10.037 GiB，不能证明 4080 的容量或速度。

| 模式 | 唯一新键及 D/jobs 下同名目录 | 允许设备 | 预算 |
|---|---|---|---|
| train | `b2-run3-42` | 直连 nodeA100 A100 80GB PCIe 或直连 node4090 RTX 4090 / 4090 D 24 GiB | 30,000 轮、2,949,120,000 交互 |
| gpu-probe | `b2-probe4080-42` | 本人已租 leaseA / leaseB 容器的单张 RTX 4080 / 4080 SUPER 16 GiB | 6 轮、589,824 交互 |

须准入快审通过并收到队长单次指令。派前重查直连，两机均无空卡才考虑探针，
只派一键一张。禁用租借 A100、Colab，禁止重派、续训或提前评测。
4080 正式训练仍锁定，须探针无 OOM、验收实测吞吐和权重、另审后再定。
仅比较同卡型实测耗时。探针首轮含冷启动，五个热间隔与两次保存成本分列，
30,000 轮外推值只适用于该次配置。正式训练固定 seed 42、4096×24、逐轮 20 批 KL、
61 对保存点，唯一终点 `step_29999/model_29999.pt`。

- 调度命令仍为 `bash science/s7_b2.sh "$rev" "$mode"`。须提供精确的
  `AIS242_B2_APPROVED=$mode@$rev` 和单个物理索引。直连保持 bwrap。
  4080 仅允许经本人单租约核验的 Docker 容器、独立 tmux，派发端须按当时租约
  传入 `AIS242_B2_SERVER` 与 `AIS242_B2_CONTAINER`（短主机名）。
  这两项为派发端绑定，不能代替租约确权。先验证 NFS 可写、git、tmux、python3、
  上游提交与运行环境。跨 UID 仅进程内授权两个具体 Git 工作树。缓存用独立 NFS 目录。
- 新键在采样前独占创建 `D/jobs/.<key>.claim`，已有标记、目录、软链或同键回执均拒绝。
  即便准入失败也不删除标记。两次采样间隔 2 秒，均须匹配卡型和容量、显存低于
  320 MiB、利用率 0%、计算进程数 0。仅在内存将设备 UUID 与 CUDA 逻辑 0 比对。
  `B2 DEVICE` 记录节点及总 MiB，`UNI IDLE_REJECT` 保持上节五字段。双采样只证明
  准入时点。`start.json` 的 admission 记录节点、物理序号、两次实际采样，受完成摘要绑定。
- 调度回执与 `run.log` 保留在 `D/lease/<批次>/jobs/<key>/`，直连使用
  `job_meta-<id>.json`，手动预约复用使用该目录下 `gpuq-<20位十六进制>/result.json`。
  仅确认唯一非零终态后执行一次 `python3 -B science/s7_b2_audit.py --seal "$key" "$id"`。
  未建训练目录时在回执旁封存。离线复核用 `bash science/s7_check.sh`，所有设备采样均用测试替身。

### 路径 A 实测与 leaseA 正式候选（2026-12-30，开训前记录）

北京时间 09:33:07–11，直连 nodeA100 0/5、node4090 0/8 满足独占条件。
确认本人 leaseA 预约与绑定容器，单卡复查后只派 `b2-probe4080-42` /
`j0f9d3adb5e5944c3`，未派 `b2-run3-42`。入口
`82e970c38b58fbe9c969a79d48a6bbb2b66325da`，`bash science/s7_b2.sh "$rev" gpu-probe`。
专用队列按本人单租约复核，使用 gpu-sched 单卡监督脚本和独立 tmux。
09:33:18–09:35:42 运行 143.139 s，退出 0，子任务登记清空，原预约保留。

- 训练原件在 `D/jobs/b2-probe4080-42/`，含 `git_commit.txt`、逐轮记录、
  两对断点与 ONNX 和完成摘要。调度原件在
  `D/lease/archive-9d08d8b5/jobs/b2-probe4080-42/gpuq-archive-9a67b144/`，
  含 `run.log`、`result.json`、`board.csv` 与 `process-mib.csv`。
- 4080 SUPER 16,376 MiB。两次准入均 15 MiB、0%、0 进程。整卡采样峰值
  10,859 MiB（62 次），计算进程合计采样峰值 10,836 MiB（155 次，最多 1 个）。
  采样分别约从启动后 16 s 和 64 s 开始，间隔约 2.06 s 与 0.51 s，可漏瞬态。
  宿主 PID 在容器内不可见，调度器任务 PID 峰值为 null。PyTorch 分配/保留峰值
  2,507,168,256 / 2,736,783,360 字节，不含 Warp 等分配。
- 6 轮 4096×24 共 589,824 次交互，无 OOM。首轮冷启动 132.207 s，
  五个热间隔平均 1.4946 s（65,774.53 交互/s，含日志和同步）。按冷启动一次、
  热间隔均值乘 29,999、两次保存均值乘 61，预估 44,985.53 s（12:29:46）。
  热间隔极值代入为 12:21:49–12:40:54。只有五个热样本，未覆盖长时争用、
  每轮正式 KL 留档开销或显存漂移，不能据此保证完赛时间。
- **KL 证据边界**。该版本仅 train 启用 observe_kl。探针原生自适应 LR 配置
  5×4、desired_kl 0.01，TensorBoard 有 6 个学习率点，无 KL 标签。
  第 0/5 轮断点 Adam 实读 20/120 步，归一化计数 98,304/589,824。
  这些只支持优化步数核账，无法核验 120 个 KL 值或其有限性。未回填、未重跑。
- CPU 读回两对断点与 ONNX，同输入最大误差 3.58e-7。仅训练首段
  `Aeroplane_BR.bvh`，MJ/MX 各 64 步。动作最大差 2.38e-7 / 1.79e-7，
  19 轴目标最大差 1.22e-8 / 9.15e-9。MX 忽略 XML 的 integrator、ls_iterations；
  对拍验证同输入动作与目标，不证明两引擎动力学等价。未评测测试集。

node4090 复核（加载实验环境，HOME、临时目录在任务 NFS，CUDA 不可见）与离线回归：

```sh
set -o pipefail
python3 -B science/s7_b2_capacity.py --collect | cmp - science/evidence/s7/b2-4080.json
bash science/s7_check.sh
```

**待审入口**为 `train4080` / `b2-run4080-42`。仅允许 leaseA 已绑定四卡容器中
一张独占 4080 SUPER，派前应重新核验实际预约、空卡、NFS、依赖与剩余租期
（至少覆盖保守估时和保护余量）。须另获红队与队长明确放行，按新提交同时绑定
`AIS242_B2_APPROVED` 和 `AIS242_FORMAL_RELEASE`，核对容量归档与 NFS 原件。
两条正式路线共用一次性占位，另有各自固定目录。固定从零 seed 42，30,000 轮、
2,949,120,000 交互、逐轮 20 个有限 KL 与均值、61 次保存和唯一末步
`model_29999.pt`。禁重派、续训和提前评测。失败封存按键区分来源，租约键
只收同 ID 唯一非零 `gpuq-<20位十六进制>/result.json` 与同目录日志，
直连键只收同 ID 唯一非零 `job_meta-<id>.json` 与同目录日志。

### S7-B2 正式训练完成，末步权重另审通过（2026-12-30）

开训资格获 YES_WITH_NITS 后，队长授权单次派发。当时直连 nodeA100、node4090 均无合格空卡。
唯一作业 `train4080 / b2-run4080-42 / j2fc868630ff44d50` 使用
`93bc7800b45037ae4df61af06883f34d89ec8817`，入口为
`bash science/s7_b2.sh "$rev" train4080`（仅记录，禁止重派）。
未派直连正式键。单张 leaseA RTX 4080 SUPER 两次准入均为 15/16,376 MiB、
0% 利用率、0 计算进程。采样只覆盖准入时点，不能证明全程独占。

- 北京时间 09:47:58 至 22:04:21，退出码 0。实际墙钟 44,182.850 秒，
  含启动、日志、保存和退出，平均 66,748.07 交互/秒。调度平均利用率 63.9%。
  任务 PID 峰值未知。PyTorch 分配和保留峰值分别为 2.335、2.549 GiB，
  不含 Warp 等分配。上节整卡峰值只适用于探针。
- seed 42 从零连续完成第 0–29,999 轮，每轮 4,096 × 24，共 2,949,120,000 次交互。
  每轮 20 批 KL 均有限且实值复算均值一致。共 600,000 个值，范围
  0.0000043253–0.07534393，总均值 0.01466334。首六轮摘要与起跑回执一致。
  `science/evidence/s7/b2-final.json` 中 `kl.curve` 按连续 500 轮汇总
  KL 和损失，共 60 个窗口。旧探针仍缺逐批 KL。
- 审计全部 61 对文件摘要和保存回执，仅独立加载 `step_29999`。
  Actor、critic 归一化计数均为 2,949,120,000，17 项 Adam 状态均为 600,000 步。
  独立 CPU 进程用 64 组固定输入比对原生与 ONNX，最大绝对差 2.027e-6。

| 唯一末步 | SHA-256 |
|---|---|
| `model_29999.pt` | `ca5c0d8d7460328338fa3f7759bc6cb68991ff9b731dc00cef78a3f504d1798a` |
| `model_29999.onnx` | `d741693591b72add2e3558f38b2011a4eae4c4a1b54ba75880a2d2e3399671ff` |

训练首段 `Aeroplane_BR.bvh` 上，各引擎逐步用同一观测比较原生与 ONNX。
动作阈值 1e-4，19 轴目标阈值为 `min(1e-4, scale × 1e-4 + 1e-7)`，约 5.2172e-6 rad。

| 引擎 | 步数 | A 序动作最大绝对差 | C 序目标最大绝对差（rad） |
|---|---:|---:|---:|
| MJ | 64 | 7.6294e-6 | 3.9041e-7 |
| MX | 64 | 9.5367e-6 | 4.8802e-7 |

MX 忽略 XML 的 `integrator` 和 `ls_iterations`。以上仅验证部署一致性，
不能据此推断跨引擎动力学或测试集表现。权重另审通过后，按下节执行一次评测。

训练原件含 `git_commit.txt`、`start.json`、`updates.jsonl`、`complete.json`
与保存点，位于 `D/jobs/b2-run4080-42/`。调度原件 `run.log`、
`result.json.progress`、`result.json` 位于
`D/lease/archive-d73b62e5/jobs/b2-run4080-42/gpuq-archive-b56f5e00/`。
从 PR 分支在 node4090 只读复核，固定训练树为 `$D/external/$rev`。Mac 离线执行 `bash science/s7_check.sh`。

```sh
source "${LAB_ENV_FILE:?export LAB_ENV_FILE before verification}" || exit 1
set -eo pipefail
D=$LAB_OUT_ROOT/xbotics-supermimic/sci-bench/s7
export HOME="$D/home" TMPDIR="$D/tmp" TMP="$D/tmp" TEMP="$D/tmp" MPLCONFIGDIR="$D/tmp/mpl"
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 GIT_OPTIONAL_LOCKS=0
python3 -B science/s7_b2_final.py --collect | cmp - science/evidence/s7/b2-final.json
bwrap --ro-bind / / --dev-bind /dev /dev --proc /proc --bind "$D/tmp" /tmp \
  --setenv TMPDIR /tmp --setenv TMP /tmp --setenv TEMP /tmp -- bash science/s7_check.sh
```

### S7-B2 单种子双引擎评测（2026-12-30）

评测代码 `a1553b407a4b1f00ae90c0f502d0bceedcc27c75`，仅 seed 42。
历史入口 `bash science/s7_b2_batch.sh` 已执行一次，禁止重跑或删除占位。
启动前按字节核对上表 ONNX 与训练末步回执、仓库和 NFS 两份测试清单
`3ab897713584f445add71734b9552231a4ed09e6116d5be0dae955133dccccd2`
及 131 份参考数组。推理进程再次核对送入 ONNX Runtime 的模型字节。
预检仅在训练首段走两端各 64 步。拒绝已有的 `eval-b2*`，排他创建
`D/eval-b2.once`、键占位及 `D/eval-b2-42/`，保留相邻的
`.git_commit.txt`、`.log`、`.rc`。`b2-42` 在本节只作评测标签。
唯一模型取自 `D/jobs/b2-run4080-42/step_29999/model_29999.onnx`。

- node4090 使用隔离的 CPU 环境，隐藏 GPU 设备，仅启用 `CPUExecutionProvider`。
  复用训练侧对拍的 B2 观测、动作尺度与 A/C 序转换，沿用锁定的初态、时延、
  物理参数、工况和指标。并发上限为 64 个 CPU 进程。独立读回保存状态，
  复核轨迹摘要、帧数、刚体顺序与时延，重算 FK、首次失效及跟踪指标。
- `science/evidence/s7/b2/matches.csv` 逐行对齐种子、段、工况、引擎和步数。
  四个对照臂均取原封存评测的 seed 42。`scores.csv` 逐工况及合并列首跌、
  存活时间、全局及局部位置误差、速度及加速度误差。各轨迹等权，全长误差
  含首跌后缀，仅用于诊断。`paired.csv` 和 `transfer.csv` 另列共同存活、
  双方存活且均无告警两个子集，各自用本行分母，空集留空。
- `deviations.csv` 仅标记存活轨迹。参考 XY 路程超过 1 m 且实际不足一半
  记为短路程，全局 MPJPE 超过 500 mm 记为大误差，两者重叠只计一次。
  `numerics.csv` 区分全长与截至首跌（含）的根位置单步超过 1 m 跳变。
  QACC 仅计 MJ 日志警告条数。
- 单演员的 131 段在工况与引擎间重复观测，33 段在训练侧有左右对应风格。
  不能据此推断跨演员或跨种子泛化。B2 训练 2,949,120,000 次交互，三个
  S7-A 对照各 100,663,296 次，Uni 为 41,000,960 次（含预热），Uni 42
  训练曾共卡。预算、策略输入和训练环境均有差别，不能将差值单独归因于算法。
  MX 忽略 XML 的 `integrator` 和 `ls_iterations`。

#### 五臂同种子结果

**B2 存活轨迹中，MJ 有 353/487 条、MX 有 366/463 条没走足参考路程的一半。**
其中分别有 2 条和 1 条同时触发大误差告警，无单独触发大误差的存活轨迹。
以存活且无告警计，B2 在两端均多于 Uni、少于两个 SM 对照。
此口径仅作敏感性检查，不能据此认定动作跟踪成功。

每臂每端 655 条。首跌按 50 Hz 积分后状态首次满足躯干高度与参考相差超过
0.25 m 或竖直方向余弦与参考相差超过 0.8 计。存活时间取首次失效端点
（从 1 计，无失效取总步数）乘 0.02 秒。

| 训练臂 | MJ 首跌 | MJ 存活无告警 | MX 首跌 | MX 存活无告警 |
|---|---:|---:|---:|---:|
| PPO-512 | 618 | 37 | 559 | 54 |
| SM-512 | 189 | 466 | 127 | 528 |
| SM-768 | 94 | 561 | 222 | 433 |
| Uni-SuperMimic | 36 | 64 | 26 | 67 |
| B2 | 168 | 134 | 192 | 97 |

B2 各工况中低摩擦的首跌最多。标称、低摩擦、负载、推扰、时延抖动各 131 条，
MJ 首跌依次为 6、89、21、28、24，MX 为 15、84、31、37、25。合并四扰动后
MJ 首跌 162/524，MX 首跌 177/524。

下表每行 655 对。挽回指前臂跌倒而 B2 存活，新增失败反之。
Δ 为同一子集中 B2 减前臂的全局 MPJPE 均差（mm），正值表示 B2 误差更大。

| 前臂 | 引擎 | 挽回（其中无告警） | 新增失败 | 共同存活 n | Δ | 双方均无告警 n | 子集 Δ |
|---|---|---:|---:|---:|---:|---:|---:|
| PPO-512 | MJ | 450（97） | 0 | 37 | −0.22 | 37 | −0.22 |
| PPO-512 | MX | 371（40） | 4 | 92 | +9.41 | 54 | +5.12 |
| SM-512 | MJ | 108（14） | 87 | 379 | +213.07 | 120 | +123.62 |
| SM-512 | MX | 65（9） | 130 | 398 | +213.81 | 88 | +65.83 |
| SM-768 | MJ | 39（5） | 113 | 448 | +166.69 | 129 | +80.77 |
| SM-768 | MX | 144（13） | 114 | 319 | +151.74 | 84 | +24.67 |
| Uni | MJ | 9（3） | 141 | 478 | −40.89 | 63 | −0.86 |
| Uni | MX | 3（0） | 169 | 460 | −24.47 | 66 | −3.98 |

B2 从 MJ 到 MX 挽回 48 条（其中无告警 3 条），新增失败 72 条。
MX 减 MJ 的全局 MPJPE 均差在共同存活 415 对上为 +2.05 mm，
在双方均无告警 88 对上为 −7.50 mm。差值方向随子集变化，不能据此判断哪一端更准。

#### 只读复核

批次退出码 0，评测 257.288 秒，独立回读 75.211 秒。655 对、1,310 条、
5,318,260 个积分后状态均通过核验。含首跌后缀的 qpos、xyz 非有限值均为 0，
MJ 日志 QACC 警告 0，两端全长单步跳变超过 1 m 均为 0。截至首跌（含）或
全程结束，最大单步根位移分别为 MJ 0.031676 m、MX 0.032734 m。
规范化归档 SHA-256 为
`b65a431aaf274bf465296a4b94d2a8e6d901227a9b38819f49bd413b80bdc809`。
每条轨迹摘要见 `b2/b2-42/trials.csv`，原始日志和表摘要见同目录 `receipt.json`。

Mac 与 node4090 均执行 `bash science/s7_check.sh` 离线复算归档。
node4090 沿用上节环境变量，在本节归档版本的仓库根目录执行下列命令。
第二条命令只读核对 NFS 原件，不启动仿真或推理。

```sh
readonly_cpu=(bwrap --ro-bind / / --dev /dev --proc /proc --bind "$D/tmp" /tmp
  --setenv TMPDIR /tmp --setenv TMP /tmp --setenv TEMP /tmp --)
"${readonly_cpu[@]}" bash science/s7_check.sh
"${readonly_cpu[@]}" python3 -B science/s7_b2_tables.py --raw
```
