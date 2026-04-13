# A Survey of On-Policy Distillation for Large Language Models

> 大语言模型的在线策略蒸馏综述——首个全面综述 OPD for LLMs
> 原文链接: [arXiv](https://arxiv.org/abs/2604.00626) | [HuggingFace](https://huggingface.co/papers/2604.00626)

## 阅读摘要

本文是首个全面综述**在线策略蒸馏(On-Policy Distillation, OPD)**的论文。核心观点：当前主流的蒸馏范式是**离线策略(off-policy)**的——学生在静态教师生成的数据上训练，永远不会在学习过程中遇到自己的错误，这种**暴露偏差(exposure bias)**导致推理时错误累积。

**核心贡献**：
1. **统一理论框架**：通过f-divergence框架描述从离线到在线蒸馏的转变
2. **三维分类法**：按反馈信号、Teacher访问方式、损失粒度组织方法
3. **系统性分析**：涵盖代表性方法、工业部署、开放问题

**三个正交维度**：
- **反馈信号**：logit-based、outcome-based、self-play
- **Teacher访问**：white-box、black-box、teacher-free
- **损失粒度**：token-level、sequence-level、hybrid

**一句话总结**：在线策略蒸馏让模型"从自己的错误中学习"，是解决暴露偏差的关键范式。

---

## 详尽内容

### 一、背景：离线蒸馏的问题

**暴露偏差(Exposure Bias)**：
- 训练时：学生从教师生成的样本学习
- 推理时：学生自回归生成自己的输出
- 不匹配导致错误在自回归过程中累积

### 二、统一理论框架

通过f-divergence框架描述OPD：

$$D_f(p_{\text{teacher}} || p_{\text{student}}) \text{ over on-policy samples}$$

这个框架揭示了：
- GKD (Agarwal et al., 2024)
- MiniLLM (Gu et al., 2024)
- DistiLLM (Ko et al., 2024)

等方法如何统一在OPD框架下。

### 三、White-Box OPD方法对比

| 方法 | 年份 | 粒度 | Divergence | 关键创新 |
|------|------|------|------------|----------|
| GKD | 2024 | Token | F-KL/R-KL/JSD | 统一OPD框架 |
| G-OPD | 2026 | Token | KL-Constrained RL | Reward外推 |
| MiniLLM | 2024 | Seq | Reverse KL | 序列级奖励 |
| DistiLLM | 2024 | Token | Skew KL | 插值α平滑 |
| DistiLLM-2 | 2025 | Token | Contrastive SKL | 批量在线 |
| DSKD | 2025 | Token | Dual-Space KL | 跨空间投影 |
| Fast OPD | 2026 | Hybrid | R-KL on Prefix | 前缀重用 |
| REOPOLD | 2026 | Token | Reward-clipped R-KL | 策略优化 |
| TSD-KD | 2026 | Token | Dual KD | Token选择性 |
| Veto | 2026 | Token | Geometric Bridge KL | 几何桥接 |

### 四、反馈信号类型

1. **Logit-based**：基于教师logits（KL散度等）
2. **Outcome-based**：基于最终结果（奖励模型）
3. **Self-play**：学生与自身或教师对弈

### 五、Teacher访问方式

1. **White-box**：可访问教师模型参数和logits
2. **Black-box**：只能通过API调用获取输出
3. **Teacher-free**：无需教师，学生自我改进

### 六、损失粒度

1. **Token-level**：逐token优化
2. **Sequence-level**：序列级优化
3. **Hybrid**：混合粒度

### 七、开放问题

1. **蒸馏Scaling Laws**：数据、模型规模与性能关系
2. **不确定性感知反馈**：如何处理学生不确定的情况
3. **Agent级蒸馏**：多轮交互中的蒸馏
4. **推理时扩展**：蒸馏与测试时计算的关系

---

## 归档分类

**建议标签**：
- #AI/机器学习
- #LLM
- #知识蒸馏
- #在线学习
- #综述

**归档路径**：`阅读归档/技术博客/LLM蒸馏/Survey - On Policy Distillation for Large Language Models.md`

---

## 相关资源

- [arXiv论文](https://arxiv.org/abs/2604.00626)
- [HuggingFace](https://huggingface.co/papers/2604.00626)
- GKD (Agarwal et al., 2024)
- MiniLLM (Gu et al., 2024)
- DistiLLM (Ko et al., 2024)