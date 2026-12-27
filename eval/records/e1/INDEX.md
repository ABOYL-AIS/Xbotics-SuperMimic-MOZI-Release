# E1 实验索引

[实验说明与结论](../../../docs/E1_MOZI.md) · [版本清单](git_commit.txt)

## 4090 双种子训练与回放

- [汇总](summary.csv)、[逐对记录](trials.csv)和[对照图](matrix.png)报告八组同卷结果。慢走是基础集的子集，每组仅计 36 对。
- [精简证据](matrix.json.gz)保存选模原文、锁、配对报告、参考首尾坐标及末端 XY。用 `python3 -B eval/e1_evidence.py` 离线复算。逐帧轨迹留在 NFS。
- 版本清单中 `training_and_pairing` 是实际训练和配对提交，`project` 是备用 Notebook 的训练包提交，`evaluation` 是早期 CPU 预验提交。仅 `outputs_4090/` 对应本表的八份归档。

## CPU 预验

- [奖励总账](ledger.csv)、[逐步记录](steps.csv.gz)和[原图](ledger.png)覆盖慢走、站立各七种轨迹，共 2,800 步。
- [接口汇总](interfaces.csv)对应 [A 与 V1](cpu_A.json)、[B](cpu_B.json)、[C](cpu_C.json)、[D](cpu_D.json) 的强制同状态检查。
- [实验说明与复验命令](../../../docs/E1_MOZI.md)包含历史 NFS 原档位置、[Notebook](../../../notebooks/e1_colab.ipynb) 的离线校验和回收步骤。
