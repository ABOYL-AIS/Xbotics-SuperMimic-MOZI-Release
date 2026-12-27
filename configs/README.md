# Configs Directory Contract

本目录存放结构化配置文件（YAML / JSON）：

- MOZI 19-DoF 关节名称映射表（Policy A-order ↔ MuJoCo MJCF Tree C-order ↔ MotrixSim joint order）；
- SuperMimic 训练与微调超参数配方（参考动作子集、horizon、EMA、域随机化区间）；
- Sim2Sim 对齐参数对照表（`dt`、`decimation`、PD/BAM 执行器增益、动作缩放与限幅）。
