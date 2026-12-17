# MiniMax H3 因果分块流式改造实验

[English](README.md)

本项目验证视频和音频生成过程中，怎样通过在线文字指令改变尚未输出的内容。实验采用 [MiniMax H3 FL2VA](https://github.com/MiniMax-AI/MiniMax-H3)，基于 [RAVEN 的 H3 因果实现](https://github.com/mvp-ai-lab/RAVEN) 和 [ComfyUI RAVEN 流式封装](https://github.com/YanzuoLu/ComfyUI-MiniMax-H3-RAVEN-Streaming)。本项目新增的是围绕因果生成器的在线控制与分块提交机制。

## 实测结果

R2 实验采用 1344×768、四步去噪和 17 帧因果块。

| 实验 | 提交块数 | 已采用的文本版本 | 已发布历史检查 |
|---|---:|---|---|
| 三次预置动作更新 | 12 | 1 至 3 | 通过 |
| 词库外文本在线输入 | 12 | 0 至 1 | 通过 |

[历史运行代码](research/h3_duplex_v1.py) 支持用环境变量指定运行目录。完整 GPU 路径依赖外置模型环境、实验所用的缓存适配器和预编码条件，因此单独检出本仓库无法端到端复现历史 GPU 结果。本次公开同时提供独立的文本事件发送工具、上游版本记录及可运行的脱敏日志核验。

## 相对上游做了哪些改造

- 在生成过程中接收带版本号的文本事件。新指令可以更新尚未提交的块，系统采用最新版本，对重算次数设上限。
- 区分正在生成的块与已提交的音画，记录已发布前缀的哈希，核验后续指令是否保持已发布内容不变。
- 维护有界历史缓存和人物、场景锚点，将已提交音画块解码并增量输出 fMP4。
- 对比预置动作指令与词库外文本。预置动作实验还验证了首个受影响块提交后，由动作过渡词切换到完成状态词的机制。

## 快速开始

```bash
python tools/audit_trace.py evidence/r2-summary.json
python research/h3_duplex_v1.py --help
python tools/send_prompt.py --help
```

兼容的运行进程开始等待 JSONL 输入后，可通过以下命令提交一条文本事件。每个运行使用一个事件写入者。

```bash
python tools/send_prompt.py /path/to/run/raw-events.jsonl --version 1 --event-id lower-hand "请放下右手。"
```

上游来源、所需实验材料与验证范围见 [实验说明](docs/experiment.md)。

## 已知限制

R2 样例出现了人脸和光照漂移、物体重影以及复合指令失败。后续拟先验证 H3 FL2VA 的完整窗口滚动方案，每次只提交窗口前段，再向前续写。

## 许可

自有代码和文档采用 [Apache-2.0](LICENSE)。RAVEN、ComfyUI 流式封装、MiniMax H3 和 LoRA 权重遵循各自上游条款。请从上游获取相应组件和权重。
