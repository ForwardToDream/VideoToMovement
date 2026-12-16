# 首次克隆后下载资源

需要联网、Bash、Git 和 Python 3.10+。视频校验另需 FFmpeg 提供的 `ffprobe`。建议安装 Git LFS 以获取 `leju-gmr` 的 LFS 资产。

```bash
bash scripts/setup/bootstrap.sh
```

[资源清单](../resources.json) 管理论文、源码仓库和 AIST 下载参数。视频条目见[视频目录](../../data/raw_videos/catalog.json)。仓库默认并发下载 4 项，可用 `CLONE_MAX_JOBS` 调整。

也可从仓库根目录单独运行任一项。

| 命令 | 下载位置 |
| --- | --- |
| `python3 scripts/setup/download_papers.py` | `reference/papers/` |
| `bash scripts/setup/clone_repos.sh` | [reference/third_party/](../../reference/third_party/README.md)、[reference/robots/](../../reference/robots/README.md) |
| `python3 scripts/setup/download_dance_videos.py --situation all` | `data/raw_videos/aistpp/`，可选短序列 `sBM` 或长序列 `sFM` |

重跑时复用已有的有效资源。完整脚本会尝试各项下载，任一项失败时返回非零状态。视频使用条款见[数据说明](../../data/raw_videos/README.md)，模型权重见[数据目录](../../data/README.md)。
