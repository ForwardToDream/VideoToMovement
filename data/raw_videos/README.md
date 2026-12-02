# AIST 舞蹈视频

单人正面固定机位 `c01`，每组各 6 个舞种。源视频为 1080p、约 59.94 fps。[视觉配置](../../config/robots/roban_s17/vision.yaml) 使用固定机位模式并降采样至 30 fps。

| 目录 | 片段 | 用途 |
| --- | --- | --- |
| `short/` | `sBM`，约 12 秒 | 快速验证动作提取与重定向 |
| `long/` | `sFM`，至少 30 秒 | 验证节奏保持、连续性与稳定性 |

文件名采用 `<舞种>-short.mp4` 或 `<舞种>-long.mp4`，例如 `short/pop-short.mp4`。每个名称绑定一个原始 AIST 序列，见[清单](aist_catalog.json)。

长片段可用 Pop 检查站姿与顿点、Lock 检查单脚支撑、Waack 检查高速挥臂。Street Jazz 包含俯身和手撑地动作。

[下载方法](../../scripts/setup/README.md) · [AIST 使用条款](https://aistdancedb.ongaaccel.jp/terms_of_use/)
