# 上游参考源码

[下载清单](../../scripts/setup/clone_repos.sh) 记录上游地址和本地目录。每个快照的 `.upstream-source` 记录来源和提交。

| 目录 | 用途 |
| --- | --- |
| `vision/` | 人体姿态与全局运动恢复 |
| `retargeting/` | 运动重定向，包括 [Leju-GMR](../../src/video_to_movement/retargeting/leju_gmr_analysis.md) |
| `dynamics_and_opt/` | 动力学与轨迹优化 |
| `control_and_rl/` | 控制与强化学习跟踪 |

临时浅克隆后导出工作树，去掉 `.git`、Git 配置、GitHub Actions 与 Dependabot 配置。默认跳过 Git LFS 文件，`leju-gmr` 优先拉取 LFS 资产。

快照排除在默认搜索外。审阅指定副本时，对该目录使用 `rg --no-ignore`。
