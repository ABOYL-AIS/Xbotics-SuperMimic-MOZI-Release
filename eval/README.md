# Eval Directory Contract

本目录存放跨引擎对齐评测脚本与轻量实验结果报表（Markdown / CSV / 精简曲线图）：

- `open_loop_parity.py`（`Card-3`）：MuJoCo vs MotrixSim 确定性开环一致性对拍；
- `summarize_tracking_metrics.py`（`Card-4`）：参考动作与未见真人视频动作跟踪指标汇总、迁移前后微调对比及失败模式归因报表；
- `records/`（按需新增）：结构化实验日志与可复现运行记录（含 Git Commit SHA、环境版本与随机种子）。
