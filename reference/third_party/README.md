# 上游参考源码

[下载清单](../../scripts/resources.json) 的 `repositories` 记录上游地址、本地目录与 LFS 选项。每个快照的 `.upstream-source` 记录来源和提交。

| 目录 | 用途 |
| --- | --- |
| `vision/` | 人体姿态与全局运动恢复 |
| `retargeting/` | 运动重定向 |
| `dynamics_and_opt/` | 动力学与轨迹优化 |
| `control_and_rl/` | 控制与强化学习跟踪 |

临时浅克隆后导出工作树，去掉 `.git`、Git 配置、GitHub Actions 与 Dependabot 配置。默认跳过 Git LFS 文件，`leju-gmr` 优先拉取 LFS 资产。

旧检出的 Git 元数据按原相对路径迁移至 `reference/.git-metadata-backup/`，其中 `git-metadata` 对应原 `.git`。

上游用法见各快照的 README。快照排除在默认搜索外，审阅指定副本时使用 `rg --no-ignore`。
