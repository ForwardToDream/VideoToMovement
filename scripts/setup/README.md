# 首次克隆后下载资源

需要联网、Bash、Git 和 Python 3.10+。视频校验另需 FFmpeg 提供的 `ffprobe`。建议安装 Git LFS 以获取 `leju-gmr` 的 LFS 资产。

```bash
bash scripts/setup/bootstrap.sh
```

也可从仓库根目录单独运行任一项。

| 命令 | 下载位置 |
| --- | --- |
| `python3 scripts/setup/download_papers.py` | `reference/papers/` |
| `bash scripts/setup/clone_repos.sh` | `reference/third_party/` |
| `python3 scripts/setup/download_dance_videos.py --situation sBM` | `data/raw_videos/short/` |
| `python3 scripts/setup/download_dance_videos.py --situation sFM` | `data/raw_videos/long/` |

重跑时复用已有的有效资源。完整脚本会尝试各项下载，任一项失败时返回非零状态。视频使用条款见[数据说明](../../data/raw_videos/README.md)，模型权重见[数据目录](../../data/README.md)。

参考项目以源码快照保存。旧检出的 Git 元数据会迁移到本地 `reference/.git-metadata-backup/`。备份保留原来的相对路径，`git-metadata` 对应原 `.git`。

RGB MoCap 的本地路径和上游使用流程见[参考索引](../../reference/third_party/README.md#rgb-mocap)。

SAM3DBody 的源码由初始化脚本下载，模型和可执行文件按[视觉后端说明](../../src/video_to_movement/vision/README.md)准备。
