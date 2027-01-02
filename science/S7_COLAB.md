# S7 Colab 离线准备与回执核验

> 实验档案，按当时的进度记录。机器、容器和租约已用代号替换。文中的调度、原始数据和云端操作依赖未分发的环境与资产。离线复核请用[仓库入口](../README.md)。

**2026-12-29 23:21 更新 · 当前候选为空，禁止外传或派发。** Uni 123、456 已在直连 nodeA100 启动，全部撤下。node4090 的 `b2-probe2-42`（`j0c6b34c14f4148bd`）已通过两次空卡检查，和云端 `b2-probe-42` 对应同一逻辑任务。三个键都在 `LAB_JOBS` 中锁定，启动器和工作进程均在设备查询前拒绝启动。调度器与 Colab 没有共享锁。即使任务已结束，也不能在云端重派。保留离线检查与回包校验，不访问租约、Drive 或调度器。

## 准备清单

NFS 根为 `$LAB_OUT_ROOT/xbotics-supermimic/sci-bench/s7`。下列实物留在 `colab-input-v1/`，原版启动脚本在 `colab-cpu-v1/`，仅作历史记录。回包校验以本 PR 的 `science/s7_colab.py` 为准。数据、上游代码与权重均未随 PR 提交。SHA-256 同时固化在启动脚本，解压前核对整包，解压时核对内层每个文件，拒绝重复、越界路径及覆盖。

| 文件 | ZIP 字节 | SHA-256 |
|---|---:|---|
| uni-data.zip | 449,834,830 | `f75460f973976ab1ba266203dc512d164232c87e05135bdb8542a4e8e3716142` |
| uni-src.zip | 11,522,398 | `4664a16a64a0de299fa36367ec0d60b20f481cd8854375d4cc531e011b501c42` |
| b2-data.zip | 2,826,054,531 | `8c4af97bcb7f804ba24971ed145f92d21d639af3da7e098167f3ece0b6b8f142` |
| b2-src.zip | 11,358,009 | `c20e99519aa28da884effb53e9a95ea6899e983b66e76eb85febb26806d5691c` |

- **Uni 合计 461,357,228 字节**。两个键共用 515,808,617 字节的原始 train.pt（579 段，2,528,373 × 51），源码取 `6cab11f` 的六个训练输入、Uni `5d88ec5` 源码和配置、MOZI `db66e77` 控制器和实际引用的 XML、网格与许可证。保留原始模型结构、4096 环境、BF16、编译、预热及优化器。
- **B2 合计 2,837,412,540 字节**。轻量入口保留 `d046830` 的 mjlab 接口，数据仍需 579 个完整训练 NPZ 及 train.json，ZIP 以 STORE 保存原字节。含协议校验必需的 test.json 元数据，无测试轨迹、评测器或预训练权重。不可用 Uni 的 51 列替代 11 个身体的参考姿态与速度。
- 单独核对 `s7_colab.py` 的 SHA-256 为 `737bc484d564232a6e5938b2e939ae3c1584cb5694bf22aed2067f9da452833a`。训练输入由 Git 对象或已锁定的上游快照生成，重包若压缩库或源文件变化导致哈希不同，先查明差异。

## 卡型与时间

原始 `lease/*/jobs/uni-42/job_meta-j30b956d95ebe4b72.json` 记录任务进程树峰值 22,324 MiB（21.80078125 GiB），采样可能漏峰。nodeA100 期间有其他进程进入同卡，墙钟不可作为独占卡或 Colab 预测。

| 卡型 | 放行条件 |
|---|---|
| Colab A100 40G / 80G | 显存容量适合 Uni。B2 只定义 6 轮预检。两者均未在云端运行。 |
| Colab L4 24G | 默认拒绝。单独批准后加 `--allow-l4`，实际可用至少 22,836 MiB（历史峰值加 512 MiB），仍有 OOM 风险。B2 没有已验证的同卡峰值。 |
| T4 16G | 拒绝。Uni 历史峰值已超过容量。 |

两次空闲采样间隔 2 秒，均要求单卡、占用低于 320 MiB、利用率与计算进程数为零。独立 Python 3.12 环境，共用 Torch 2.9.1+cu128、Triton 3.5.1 和 SciPy 1.16.3。Uni 使用 UniLab 1.6.4、MuJoCo / mujoco-warp 4.0.1、Warp 1.16.0。B2 使用 mjlab 1.3.0、RSL-RL 5.0.1、MuJoCo 3.10.0、mujoco-warp 3.8.1、Warp 1.12.0。先装 cu128 的 Torch 和 torchvision，再由 PyPI 解析其余锁定项，避免 CUDA 索引遮蔽 NumPy。检查 OpenMP 头文件、OpenSSL、依赖版本、驱动 CUDA API ≥ 12.8、BF16 和实际 mjwarp 单步。兼容性或空闲检查失败即停。

**Colab 冷安装和 JIT 用时未测。** NFS 离线缓存、符号链接安装仅供排查。Torch 层 8.780 s，B2 其余依赖 7.790 s，补 SciPy 1.320 s。单跑依赖检查遗漏了 mjlab 地形模块对 SciPy 的导入。补齐后 141 包检查通过。Uni 在该底座上另装 18 个缓存包（跳过传递解析）1.029 s。以上均不含网络、Colab 虚机准备和真实 GPU 编译。获准运行后，`receipt.json` 的 install_seconds 含环境创建、下载和检查，setup_seconds 另含兼容性预检，训练进程内的首次编译计入运行时。

## 离线验包与来源隔离

打包前和独立验包时都检查文件白名单。保留根目录的 `receipt.json` 和 B2 的 `job/step_0/receipt.json`、`job/step_5/receipt.json`，分别校验字段。拒绝其余调度回执、额外日志、跨臂文件或失败包冒充成功。安装日志不得含作业标记，训练日志必须按顺序恰有两次 `COLAB IDLE` 和一条对应终态（Uni 的 `UNI DONE` 或 B2 的 `B2 PASS`）。任意混入直连采样、重复或跨臂终态均拒绝。负例包含重新计算 ZIP 与逐件摘要后的混合回包。

在 NFS 全新离线目录，用本 PR 检出的脚本和已有 baseline Python，按控制台独立记录的返回摘要核验，例：

```bash
"$PY" -B "$PR/science/s7_colab.py" "$KEY" --verify "$RETURN_ZIP" --sha256 "$RETURN_SHA"
```

仅解到 `offline-<key>/job`，不写实验室的 jobs 或 lease。原 `s7_uni_train.sh --verify JOB` 绑定真实调度器 ID 和 nodeA100 A100 80GB PCIe。Colab 使用上述独立 `--verify`，按真实设备、进程退出码、双采样、启动器 SHA 和输入锁验证来源，调用原 `validate_start / verify_files / saved / checkpoint`。不生成假调度回执。哈希保障传输一致性，无法单独证明云端执行身份。

- Uni 必须从零连续 4,000 行、预热 40,960、2/3 步交替，终点 41,000,960。七文件为 git_commit.txt、start.json、train.jsonl、两次编号权重、last.pt、endpoint.json。保留 done.sha256，核验第 4,000 轮 models.policy EMA 与 last.pt 逐张量相等且区别于 live。回收后仍需独立红队和双引擎导出审核。
- B2 只接受 seed 42 的 6 × 4,096 × 24 = 589,824 交互，核对 step_0 / step_5 权重、ONNX、计时与显存。五个热区间仅能外推 30,000 轮估值和敏感范围。MJ/MX 对拍留给回收后的 CPU 阶段。没有正式训练选项。

## 离线复核

在已加载 env.sh 的 node4090 NFS 专用 tmux 内，`PR` 指向这次提交，`D=$LAB_OUT_ROOT/xbotics-supermimic/sci-bench/s7`，`E=$LAB_ENV_ROOT/xbotics-supermimic`，`PY=$E/baseline/bin/python`。设置 HOME、TMPDIR、缓存到 D 下独立目录，使用空工作目录。重包目的目录必须尚不存在。

```bash
export CUDA_VISIBLE_DEVICES="" MUJOCO_GL=disable WANDB_MODE=disabled
"$PY" -B "$PR/science/s7_colab_pack.py" "$D/colab-repack"
for key in uni-123 uni-456; do
  PYTHONPATH="$E/uni-s7" "$PY" -B "$PR/science/s7_colab.py" "$key" --check "$D/colab-input-v1"
done
"$PY" -B "$PR/science/s7_colab.py" b2-probe-42 --check "$D/colab-input-v1"
(cd "$PR/science" && "$PY" -B -m unittest test_s7_colab test_s7_uni_train test_s7_uni_receipt test_s7_b2 test_s7_mjlab)
```

留档 `$D/colab-cpu-v1/` 下 pack1.log、check1.log、dep1–4.log、check2.log 和 verify42.json。CPU 计数器与 B2 dry_loop 均为零真实交互，不能计为训练或 L4 结果。
