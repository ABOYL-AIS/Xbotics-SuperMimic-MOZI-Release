# Checkpoint A · MOZI Stage-0 开环对拍

用同一份场景、同一初态，在 MuJoCo 和 MotrixLab 的 MotrixSim 后端运行 19 关节 MOZI。入口调用上游 `robot.robot_spec()`，保留其足底碰撞、关节摩擦和相邻连杆排除配置，加入同一地面，然后让两个引擎读取同一 MJCF。MotrixLab 通过 `build_scene_model` 编译。CPU 单实例，无策略、无域随机化。

## 复现

在 Linux x86_64 的项目 NFS 会话中运行。先检查 `nvidia-smi` 与磁盘，加载实验室环境并进入 tmux。以下命令从本项目仓库顶层执行，使用空的输出目录和专用环境。已验证 Python 3.12.16、uv 0.13.14。

```bash
set -eu
pkg=xbotics-supermimic
ven="$LAB_ENV_ROOT/$pkg"
deps="$LAB_REPO_ROOT/$pkg-upstream"
export MOZI_ROOT="$deps/mozi-stage0" MOTRIXLAB_ROOT="$deps/MotrixLab-stage0"
export UV_CACHE_DIR="$ven/cache/uv" PIP_CACHE_DIR="$ven/cache/pip"
export HF_HOME="$ven/cache/hf" TORCH_HOME="$ven/cache/torch" TMPDIR="$ven/tmp"
export UV_PYTHON_INSTALL_DIR="$ven/python" UV_PYTHON_BIN_DIR="$ven/bin"
export XDG_CACHE_HOME="$ven/cache" XDG_CONFIG_HOME="$ven/config"
export XDG_DATA_HOME="$ven/data" XDG_STATE_HOME="$ven/state"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 UV_LINK_MODE=copy
mkdir -p "$TMPDIR" "$deps" "$ven/bin"
# On first setup only
python3 -m pip --isolated install --disable-pip-version-check --no-cache-dir \
    --target "$ven/uv-tool" uv==0.13.14
uv="$ven/uv-tool/bin/uv"
"$uv" python install 3.12.16
"$uv" venv --python 3.12.16 "$ven/stage0"
source "$ven/stage0/bin/activate"
export GIT_LFS_SKIP_SMUDGE=1
git clone --filter=blob:none --no-checkout https://github.com/ZhibanpandaRobot/mozi_rl.git "$MOZI_ROOT"
git -C "$MOZI_ROOT" sparse-checkout set model/mjcf model/meshes bam rl/tasks/supermimic/configs
git -C "$MOZI_ROOT" checkout --detach db66e771ed8fef0f0d43f0baf0d59b09a45539a8
git clone --filter=blob:none --no-checkout https://github.com/Motphys/MotrixLab.git "$MOTRIXLAB_ROOT"
git -C "$MOTRIXLAB_ROOT" sparse-checkout set motrix_env_core motrix_env_motrixsim
git -C "$MOTRIXLAB_ROOT" checkout --detach d72338a0da1c877b754a4688b49d59917bd8a731
"$uv" pip install --index https://download.pytorch.org/whl/cpu 'torch==2.15.0+cpu'
"$uv" pip install --index https://pypi.motphys.com/simple \
    'motrixsim-core==1.0.1.dev143439+nightly' mujoco==3.9.0 numpy==2.2.6
"$uv" pip install --no-deps "$MOTRIXLAB_ROOT/motrix_env_core" "$MOTRIXLAB_ROOT/motrix_env_motrixsim"
"$uv" pip install array-api-compat==1.15.0 gymnasium==1.1.1 omegaconf==2.3.1
"$uv" pip check
```

已有上述环境时，只需激活环境、导出上述路径并运行以下命令。输出目录须位于源码树外。记录中的 `project` 为实际运行的代码提交。

```bash
bash scripts/run_stage0.sh "$LAB_OUT_ROOT/xbotics-supermimic/stage0-$(date -u +%Y%m%dT%H%M%SZ)"
```

## 对拍协议

- 以 `robot.JOINTS` 为 A-order，独立按名称查询两个引擎的关节、执行器、位置与速度地址。检验 MuJoCo 编译后的 C-order、两端轴向和关节限位，并对每个关节做独立的有符号姿态探针和正负力矩脉冲。姿态探针使用非零根旋转，按同名子连杆比较正运动学。根四元数统一输出为世界系 xyzw，角误差按最短旋转角计算。
- 每项试验单独从零 HOME、零速度、上游 `home_height()` 重置。物理步长 4 ms，连续 250 步。命令每 5 步更新并保持，频率为 50 Hz。正弦为 1 Hz，按 A-order 给 19 个关节分配从 0 到 π 的不同初相。
- `zero_torque` 全程施加 0 Nm。`sine_torque` 给两端施加相同的 0.08 Nm 幅值正弦力矩。`sine_pd` 给两端相同的 0.25 rad 幅值正弦位置目标，经各关节限位裁剪。每个物理步根据本引擎当前关节状态计算 PD 力矩，Kp = 1 Nm/rad，Kd = 0.03 Nm·s/rad，裁剪到 ±0.12 Nm。这组诊断增益用于隔离映射、力矩限幅与接触差异。训练侧 BAM 的电机、延迟和电压模型留到下一阶段。
- 两端在每步积分后的 `t_s = step × 0.004` 查询足底与地面的几何接触。MuJoCo 调用 `mj_forward`；MotrixSim 把终点的完整 `dof_pos` 复制到独立的 `SceneData`，调用 `forward_kinematic` 后在该副本中读取 `GeomPairCollision`。查询覆盖浮动基座与全部关节。

## 原始记录及读法

`summary.json` 的 `foot_contact_mismatch_steps_RL` 记录两端在同一步接触标记不同的步数，顺序为右、左。可从 `*-base.csv` 逐行异或复算。正弦力矩第 3 步（0.012 s）的回归检查点是 MuJoCo 和 MotrixSim 的右、左接触标记均为 1。旧目录 `stage0-62417f6` 的 MotrixSim 接触标记采于步初，仅供追溯修正。

在新运行的输出目录执行以下检查：

```bash
python - <<'PY'
import csv
import json
from pathlib import Path

summary = json.loads(Path("summary.json").read_text())
for case, metrics in summary["results"].items():
    with open(f"{case}-base.csv", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == summary["steps"]
    mismatches = [sum(r[f"mj_{s}_contact"] != r[f"mx_{s}_contact"] for r in rows)
                  for s in ("right", "left")]
    assert mismatches == metrics["foot_contact_mismatch_steps_RL"]
    if case == "sine_torque":
        r = rows[2]
        assert int(r["step"]) == 3 and float(r["t_s"]) == 0.012
        assert all(r[f"{e}_{s}_contact"] == "1" for e in ("mj", "mx") for s in ("right", "left"))
    print(case, mismatches)
PY
```

每个 `*.csv.gz` 有 4,750 行数据，可用 `gzip -dc` 读取。每行含输入、两端实际发送的力矩、关节位置和速度，以及 MotrixSim 减 MuJoCo 的有符号位置差。配套 `*-base.csv` 每项 250 行，记录双端基座位置、四元数、足地接触和旋转差。`mapping.json` 可核对每个关节的名称、各后端地址、轴向、单关节正运动学误差与脉冲响应。`summary.json` 含协议参数、包版本、场景哈希及跨全部步和关节的 RMSE。一次试验只有一条初态轨迹，统计口径为 Stage-0 开环诊断。
