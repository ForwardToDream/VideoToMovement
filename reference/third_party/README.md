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

## RGB MoCap

源码快照位于 `vision/toyxyz_RGBMocap/`，从上游 [README](https://github.com/toyxyz/toyxyz_RGBMocap) 和 [操作指南](https://github.com/toyxyz/toyxyz_RGBMocap/blob/main/docs/USER_GUIDE.md) 开始。

流程是从模型管理器准备模型，载入视频并选人，重建 3D 动作，在时间线上检查脚、手和身体接触并应用修正，再重定向到目标角色或导出 BVH、FBX、VMD。可重点参考接触修正、时间线回看和目标骨架映射。

上游 README 提供 Windows 安装步骤，另有[实验性 Linux 指南](https://github.com/toyxyz/toyxyz_RGBMocap/blob/linux_support/docs/LINUX.md)。
