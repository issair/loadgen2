# Changelog

本项目遵循 [Semantic Versioning](https://semver.org/)，记录格式参考 [Keep a Changelog](https://keepachangelog.com/)。

## [Unreleased]

### Added
- GLM-5.1 参考实现支持 replay 模式与 reasoning 输出解析。
- 长连接 TCP keepalive 支持。

### Fixed
- 修正 DeepSeek-R1 的 warmup 流程与响应解析。

## [2.0.0] - 2026-06-01

### Added
- 首个开源版本。
- 会话级状态保持（Stateful Turn-based）压测模型，以多轮对话 Trace 为最小压测单元。
- 泊松到达模型，支持虚拟用户到达间隔的随机化。
- 混沌负载与上下文膨胀（Context Ballooning）仿真。
- TTFT、TPOT、吞吐量与延迟分布的采集与汇总。
- GLM-5.1 模型端 MLPerf 参考实现。
- Docker 构建与运行支持。
