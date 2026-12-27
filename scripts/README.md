# Scripts Directory Contract

本目录存放可复现的工程入口脚本与非阻塞工具卡片实现：

- `check_mozi_contract.py`（`Card-1`）：MOZI 19-DoF 关节映射校验与静态健检；
- `inspect_motion_clips.py`（`Card-2`）：参考动作可视化与运动学越界质检；
- `prepare_unseen_video_motion.py`（`Card-5`）：未见真人视频动作前处理与重定向适配；
- `render_sim2sim_comparison.py`（`Card-6`）：MuJoCo vs MotrixSim 并排对比录屏与展示合成；
- Phase 2/3 主干训练、导出与微调启动脚本。

所有脚本应支持 `--help` 并附带最小复现命令。

Stage-3 两轮微调的 `tune/runner.yaml` 都记录 `policy.lr: 0.0002`。创建 Actor 优化器时实际传入 `lr=5e-6`，复现应以 `scripts/patches/stage3-finetune.patch:64` 为准。
