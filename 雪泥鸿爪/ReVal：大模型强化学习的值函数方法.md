[(19 封私信 / 72 条消息) ReVal：大模型强化学习的值函数方法 - 知乎](https://zhuanlan.zhihu.com/p/2023936811148276410?share_code=WV78PPJWw9Ov&utm_psn=2024499724313534808)
### 背景：
在长推理场景下，这种训练方式会受到明显限制。高成本生成出来的轨迹往往只能使用一次，而训练系统又需要不断等待新的 on-policy 样本，强行采取异步采样会导致性能折损。这使得**异步化和历史数据复用**逐渐成为新的核心诉求：这些昂贵得到的推理轨迹能不能进入 [replay buffer](https://zhida.zhihu.com/search?content_id=272576192&content_type=Article&match_order=1&q=replay+buffer&zhida_source=entity)，被持续使用；采样和学习能不能解耦；训练能不能从严格同步的 on-policy 过程，发展为更高吞吐、更高数据利用率的方式。
==这样的述求，其实很好满足：**基于值模型的强化学习算法天然具备==**。


### 方案
ReVal 是一个基于 Bellman 更新的方法，它同时结合了两类信号：一类是来自推理过程的 stepwise signal，用来刻画中间步骤上的内部一致性；另一类是来自整条轨迹结果的 trajectory-level signal，用来反映最终 outcome verification。
![[ReVal.png]]

![[ReVal exp result.png]]

### 观点：
于是我们提出了[ReVal](https://zhida.zhihu.com/search?content_id=272576192&content_type=Article&match_order=1&q=ReVal&zhida_source=entity) （[https://arxiv.org/abs/2603.23355](https://link.zhihu.com/?target=https%3A//arxiv.org/abs/2603.23355)），并**发现ReVal是第一个能work（在大模型训练上超越策略梯度性能）的值函数强化学习方法**。