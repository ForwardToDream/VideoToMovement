# 流式实时模仿包 (`streaming_movement`)

面向“人在机器人面前实时做动作，机器人低延迟模仿”的**因果流式推理**正式包（与离线包 [video_to_movement](../video_to_movement/README.md) 职责分离）。

## 规划边界

- **输入**：实时视觉 3D 关键点流（摄像头 / 虚拟流回放）与机型配置（复用 [config/robots/](../../config/README.md)）。
- **核心**：严格因果状态机（标定 / 跟踪 / 遮挡保持 / 安全退出）→ 自适应低延迟滤波与单帧运动动力学重定向 → 对齐 OpenLET `LiveSonicReferenceProvider` 契约的 50 Hz 实时参考流。
- **输出**：MuJoCo 实时闭环仿真或真机 DDS `/rt/pico/sonic_reference`。
- **演进方式**：算法探索与基准评测先在 [experiments/streaming_lab/](../../experiments/streaming_lab/README.md) 验证，收敛后再沉淀为本包正式模块。
