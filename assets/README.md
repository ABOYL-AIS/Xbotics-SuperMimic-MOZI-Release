# Assets Directory Contract

本目录用于存放轻量级的资产说明、MOZI 19-DoF 关节与执行器映射清单以及适配补丁。

- **上游原始模型来源**：[`ZhibanpandaRobot/mozi_rl`](https://github.com/ZhibanpandaRobot/mozi_rl)
  - `model/mjcf/robot_moziv1.1.xml`（19-DoF MJCF 主模型）
  - `model/mjcf/scene_moziv1.1.xml`（预览/回放场景）
  - `model/meshes/*.STL`（约 35 MB，建议通过脚本从上游拉取或软链，避免无谓膨胀本仓体积）
  - `bam/hd1910M.json`（HD1910M 执行器动力学参数）
- **体积约定**：请勿将大体积原始动作库、模型 Checkpoint 或高清视频直接提交至此目录。
