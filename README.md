# VideoToMovement

从单目 RGB 舞蹈视频生成 Roban S17 人形机器人的原地舞蹈轨迹。当前已整理参考资料、机型配置与共享数据结构，端到端流程仍在开发。

## 首次克隆

```bash
bash scripts/setup/bootstrap.sh
```

下载论文、开源参考仓库与 AIST 舞蹈视频。环境要求与分项命令见[资源下载](scripts/setup/README.md)。

## 项目导航

- [模块依赖与数据流](src/video_to_movement/architecture.md) · [实施计划](ROADMAP.md)
- [Python 源码](src/video_to_movement/README.md) · [测试](tests/)
- [机器人配置](config/README.md) · [数据](data/README.md) · [实验](experiments/README.md)
- [论文与上游源码](reference/README.md)
