[English](README.md) | [简体中文](README.zh-CN.md)

# CARD：面向立场检测的反事实增强推理与去偏

**代码、配置、评测工具和复现说明即将发布（Coming soon）。**

本仓库将提供论文 *Target-Specific Stance Detection with Counterfactual Rewrites and Audited Rationales* 的代码、配置、评测工具与复现说明。

CARD 从情感倾向和文本复杂度两个维度改写训练帖子，同时尽量保持原始立场；随后审查生成的理由是否存在偏见与事实不一致问题，并通过监督微调和直接偏好优化训练立场检测模型。

本仓库目前正在整理中，计划包含：

- 数据准备与预处理相关代码；
- 提示词模板；
- 基于 LLaMA-Factory 的模型训练配置；
- 模型评测与分析相关代码；
- 复现说明，包括 外部模型API/GPU 依赖与复现限制。

**复现说明。** 原始数据构建流程使用外部模型，包括 GPT-5-mini（改写生成与推理链修订）、GPT-5（情感过滤与伪标签）以及 Gemini-3-flash-preview（审核法官）。GPT-5 和 GPT-5-mini 已停止服务（2026-12-11）。使用其他模型模拟这些环节可能无法完全复刻原始数据或结果。

请稍后回来查看更新。
