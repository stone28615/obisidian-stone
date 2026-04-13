[paper reading - Self-Distilled RLVR分析](https://chatgpt.com/g/g-p-6979b8b23050819186c878518083f4d0-paper-reading/c/69d63d1d-31e4-832c-9788-d60aaf6f1668)
# TL; DR
今天解读来自京东的一篇论文[Self-Distilled RLVR](https://arxiv.org/pdf/2604.03128)（RLSD）。在大语言模型（LLM）的后训练阶段，基于可验证奖励的强化学习（RLVR，如 GRPO）仅能提供序列级别的稀疏奖励信号，而同策略自蒸馏（OPSD）通过引入特权信息（Privileged Information）生成 Token 级别的密集监督信号。然而，**OPSD 存在信息不对称问题，导致特权信息泄露以及训练后期的性能退化。**

RLSD 提出将自我蒸馏提取的信号从“优化方向”解耦为“信用分配幅度调节器”，在保持环境奖励决定优化方向的前提下，利用教师模型的密集信号调节每个 Token 的更新幅度。该方法在理论上消除了信息泄露路径，并在多个多模态推理基准测试中展现出较高的准确率与训练稳定性。
![[Pasted image 20260410000018.png]]
**OPSD 的问题在于，它把 privileged self-teacher 的条件分布当成 student 的 imitation target；RLSD 的修复在于，不再让 privileged signal 决定“往哪儿更新”，只让它决定“在已经确定方向后，更新多大”。**
![[Pasted image 20260410001316.png]]

| 方法                    | teacher / 信息来源                                                                    | dense 信号具体怎么用                                                                                                                  | 更新方向锚定到哪里                                                                                             | 典型适用场景                                                                                                   | 论文自述优势                                                                                                         | reviewer 级主要风险                                                                                                                                                    |
| --------------------- | --------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **OPSD** ([arXiv][1]) | 同一模型；teacher 看到 privileged traces / answers，student 只看问题                          | 直接最小化 teacher-student 的 per-token divergence，属于 distribution matching ([arXiv][1])                                             | **teacher**，不是 environment；teacher 的 token preference 直接进目标 ([arXiv][1])                              | 有 ground-truth reasoning traces 或 privileged answer，可做高 token-efficiency reasoning training ([arXiv][1]) | 比 GRPO 更高 token efficiency，且不需要外部大 teacher ([arXiv][1])                                                        | RLSD 论文认为它在 information asymmetry 下有不可约 mutual-information gap，长期会 leakage + instability；但这目前仍是强批判立场，不是领域共识 ([arXiv][2])                                          |
| **SDPO** ([arXiv][3]) | 同一模型；teacher 看到 rich textual feedback，或把 successful rollout 当 implicit feedback   | 把 feedback-conditioned self-teacher 的 next-token 分布蒸馏回 policy，本质仍是 self-distillation with richer feedback ([arXiv][3])         | 主要由 **feedback-conditioned teacher** 决定 dense target，不是 verifier-grounded sign anchoring ([arXiv][3]) | code、tool use、scientific reasoning 等有 rich feedback 的环境；也可在 scalar-only RLVR 中用成功样本做隐式反馈 ([arXiv][3])    | 提升 sample efficiency 和 final accuracy，甚至能在 test-time discovery 上减少尝试次数 ([arXiv][3])                            | 若 feedback 本身 noisy / ambiguous，teacher target 可靠性会下降；SRPO 明确把 SDPO 的晚期 collapse 归因于“correct samples 上的优化歧义 + self-teacher 可靠性衰减” ([arXiv][4])                    |
| **SRPO** ([arXiv][4]) | 不是单一路线，而是 routing：correct samples 走 GRPO，failed samples 走 SDPO                    | 用 sample routing 把 reward-aligned reinforcement 和 targeted logit correction 分开，再加 entropy-aware dynamic weighting ([arXiv][4]) | 正确样本锚到 **GRPO/environment**；失败样本锚到 **SDPO dense correction** ([arXiv][4])                             | 认为 GRPO 与 SDPO 互补，希望同时拿到 SDPO 的快启动和 GRPO 的长稳态 ([arXiv][4])                                               | 报告同时优于 GRPO 和 SDPO，且 step compute 更低、response length 更温和 ([arXiv][4])                                          | 它本质上承认 SDPO 只应该在样本子集上用，而不是全局使用；但它没有像 RLSD 那样从“方向/幅度解耦”上处理 privileged signal，仍然是路由层面的工程修补 ([arXiv][4])                                                             |
| **HDPO** ([arXiv][5]) | 同一模型；只在 “cliff prompts” 上给 ground-truth information，生成 privileged rollouts 并过滤正确解 | privileged self-distillation 只在“所有 rollout 都失败”的 prompt 上触发，作为 RL 的补丁模块 ([arXiv][5])                                           | 平时是 RL；在 cliff prompts 上显式引入 privileged distillation ([arXiv][5])                                     | 数学推理里梯度完全消失、靠普通 RL 学不到的 failure modes ([arXiv][5])                                                       | 声称在 hard-threshold limit 下可恢复 optimal KL-regularized RL policy，并提升 coverage 指标而保持 greedy accuracy ([arXiv][5]) | 这条路线与 RLSD 的核心判断正面冲突：HDPO 认为 privileged self-distillation 在特定 failure regime 下恰好是必要补丁；代价是触发逻辑更复杂，而且只解决“全失败 prompt”而非全局 token-level credit assignment ([arXiv][5]) |
| **RLSD** ([arXiv][2]) | 同一模型；teacher 看到 privileged information，但只输出 posterior-vs-prior evidence ratio     | 不做 distribution matching；只用 (w_t=P_T/P_S) 调制 token credit 的 **magnitude**，而方向由 environment reward 的 sign 决定 ([arXiv][2])       | **environment/verifier**；teacher 不进方向，只进幅度 ([arXiv][2])                                               | 想保留 RLVR 的稳态收敛，同时补足细粒度 credit assignment，尤其是多模态 reasoning post-training ([arXiv][2])                     | 报告比 GRPO / OPSD / SDPO / GRPO+OPSD 更高平均精度，并继承 GRPO 的稳定性 ([arXiv][2])                                           | 理论主张很锋利，但数学写作有硬伤：Prop. 1(ii) 正文强于附录证明；Eq. (16) 与算法 1 对 PPO/GRPO surrogate 的写法明显不一致，而且疑似漏掉 (\rho_t) ([arXiv][2])                                                   |
|                       |                                                                                   |                                                                                                                                |                                                                                                       |                                                                                                          |                                                                                                                |                                                                                                                                                                   |

[1]: https://arxiv.org/abs/2601.18734 "[2601.18734] Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models"
[2]: https://arxiv.org/pdf/2604.03128 "Self-Distilled RLVR"
[3]: https://arxiv.org/abs/2601.20802 "[2601.20802] Reinforcement Learning via Self-Distillation"
[4]: https://arxiv.org/abs/2604.02288 "[2604.02288] Unifying Group-Relative and Self-Distillation Policy Optimization via Sample Routing"
[5]: https://arxiv.org/abs/2603.23871 "[2603.23871] HDPO: Hybrid Distillation Policy Optimization via Privileged Self-Distillation"



# RLSD 学习笔记：Self-Distilled RLVR 的理论、方法、实验、边界与批判性解读

## 0. 这份笔记在讲什么

这份笔记围绕论文 **Self-Distilled RLVR**（简称 RLSD）展开，目标是把以下问题串成一条完整的学习链：

1. RLSD 想解决什么问题  
2. 为什么作者认为 OPSD / SDPO 一类 privileged self-distillation 会有结构性问题  
3. 公式 (7) 到公式 (10) 到底在说什么  
4. RLSD 的核心构造是什么，和 GRPO / OPSD 的本质差异是什么  
5. verifier 与 privileged information 分别扮演什么角色  
6. RLSD 的优点、适用边界、潜在失败模式是什么  
7. 如何把这篇论文放到当前 RLVR / self-distillation / credit assignment 的学术脉络中理解  

---

## 1. 一句话总结 RLSD

RLSD 的核心思想可以压缩成一句话：

**environment/verifier 只决定更新方向，privileged self-teacher 只决定 token-level 更新幅度。**

换句话说：

- “该奖还是该罚”由 verifier 决定  
- “奖谁更多、罚谁更多”由 privileged information 决定  

作者认为，这样可以同时保留 RLVR 的稳定方向信号与 self-distillation 的细粒度 token credit assignment，而避免 OPSD 那种“让 student 直接模仿 privileged teacher 条件分布”所带来的信息不对称问题。

---

## 2. 背景：RLSD 要解决的到底是什么问题

### 2.1 RLVR / GRPO 的优点与瓶颈

RLVR / GRPO 的优点很明确：

- reward 来源清晰，可验证  
- 不依赖额外大 teacher  
- 训练目标和最终 correctness 强相关  

但它有一个长期问题：

- verifier 只在**整条序列结束**后给一个 sequence-level reward  
- 于是所有 token 常常共享同一个 advantage  
- 这会导致 **credit assignment 很粗糙**

直觉上说：

- 正确答案里真正关键的 token 和铺垫 token 被“一视同仁”  
- 错误答案里真正导致错误的 token 和无关 token 也被“一视同仁”

这就是 RLSD 试图解决的核心工程问题。

### 2.2 OPSD / SDPO 为什么看起来有吸引力

OPSD / SDPO 这一类方法想做的是：

- 让同一个模型在看到 privileged information 时充当 teacher  
- 再让 student 去蒸馏 teacher 的 token-level 分布  
- 从而获得更稠密、更细粒度的训练信号

它们的吸引力在于：

- 不需要外部更大的 teacher  
- 不再完全依赖 sequence-level 稀疏 reward  
- 早期训练常常更快

### 2.3 RLSD 对 OPSD 的核心反驳

RLSD 论文认为，OPSD 的结构问题不只是“工程上不稳定”，而是：

- teacher 看到 privileged variable $R$
- student 看不到 $R$
- 但训练却要求 student 去匹配 teacher 在每个具体 $R=r$ 下的条件分布

于是作者说：这在建模上是 ill-posed 的，因为 student 不能表达 teacher 的条件依赖。

---

## 3. 基本符号与问题设定

设：

- $X$：问题 / 输入
- $Y_{<t}$：当前已生成前缀
- $Y_t$：当前 token
- $R$：privileged information，例如参考解、标准答案、成功 rollout、额外反馈
- $P_T(Y_t \mid X,R,Y_{<t})$：teacher 分布
- $P_S(Y_t \mid X,Y_{<t})$：student 分布

要点：

- teacher 知道 $R$
- student 不知道 $R$
- 但 student 在训练中仍会接触到 teacher 基于 $R$ 的评分

---

## 4. 为什么公式 (7) 是整篇论文最关键的一步

论文公式 (7) 写的是“理想 student”的定义：

$$
P_S^*(y_t \mid x, y_{<t})
=
\mathbb{E}_{r \sim P(r \mid x, y_{<t})}
\big[
P_T(y_t \mid x, r, y_{<t})
\big]
$$

这句话的真实含义是：

**既然 student 看不到真实的 $r$，那它理论上最应该学到的，不是 teacher 在某个具体 $r$ 下的条件分布，而是 teacher 对所有可能 $r$ 做边缘化之后的分布。**

也就是说：

- teacher 能表达的是“知道参考答案之后，下一个 token 应该长什么样”
- student 只能表达“在不知道参考答案时，对所有可能参考答案平均后，下一个 token 应该长什么样”

因此，公式 (7) 不是训练技巧，而是一个**规范性定义**：

- 它定义了 student **真正合理的目标**
- 后面的理论都从这个定义出发

---

## 5. 从公式 (7) 到公式 (10)：为什么自然会出现条件互信息

这一段是全篇最核心的理论主线。

### 5.1 先定义边缘 teacher

令：

$$
\bar P_T(y_t \mid x, y_{<t})
=
\mathbb{E}_{r \sim P(r \mid x, y_{<t})}
\big[
P_T(y_t \mid x, r, y_{<t})
\big]
$$

这就是公式 (7) 右边的对象，也就是 student 真正能追的目标。

### 5.2 理想 distillation objective

因此理想 student 的目标应是：

$$
\mathcal L^*(\theta)
=
\mathbb E_x
\Big[
D_{\mathrm{KL}}
\big(
\bar P_T(\cdot \mid x, y_{<t})
\;\|\;
P_S(\cdot \mid x, y_{<t})
\big)
\Big]
$$

解释：

- student 应当匹配的是 teacher 的**边缘行为**
- 而不是 teacher 在具体 $r$ 下的条件行为

### 5.3 OPSD 实际在优化什么

OPSD 实际做的是：

$$
\mathcal L_{\mathrm{OPSD}}(\theta)
=
\mathbb E_x
\mathbb E_{r \sim P(r \mid x)}
\Big[
D_{\mathrm{KL}}
\big(
P_T(\cdot \mid x, r, y_{<t})
\;\|\;
P_S(\cdot \mid x, y_{<t})
\big)
\Big]
$$

这意味着：

- 对每个具体样本 $(x,r)$
- 都要求 student 去拟合 teacher 的条件分布

问题在于：

- teacher 依赖 $r$
- student 不依赖 $r$

所以 student 被要求拟合一个它本身无法条件化的目标。

### 5.4 核心 KL 分解

把上式展开并插入 $\bar P_T$，可以分解出：

$$
\mathcal L_{\mathrm{OPSD}}
=
\mathcal L^*
+
I(Y_t;R \mid X,Y_{<t})
$$

这就是论文 Theorem 1 的结论。

### 5.5 这一步到底在说什么

上式表示：

- OPSD 的目标
- 等于 student 真正应该追的理想目标
- 再加上一个额外的不可约项

而这个不可约项恰好是条件互信息：

$$
I(Y_t;R \mid X,Y_{<t})
$$

其意义是：

**在题目 $X$ 和当前前缀 $Y_{<t}$ 已经固定的条件下，privileged information $R$ 对“下一个 token 是什么”还能额外提供多少信息。**

因此：

- 如果 $R$ 对下一个 token 几乎没帮助，那么这项接近 0
- 如果 $R$ 明显改变 teacher 的 token 分布，那么这项就大于 0

作者据此说：

**OPSD 在信息不对称下存在结构性 gap。**

---

## 6. 自信息、点态 conditional PMI 与条件互信息

这是理解 $\Delta_t$ 的关键背景。

### 6.1 自信息

单个事件 $a$ 的自信息：

$$
i(a)=-\log p(a)
$$

含义：

- 概率越小，自信息越大
- 表示“这个事件有多意外”

对 token 来说：

$$
i(y_t \mid x,y_{<t})
=
-\log p(y_t \mid x,y_{<t})
$$

这就是该 token 的 surprisal。

### 6.2 条件互信息

条件互信息定义为：

$$
I(X;Y \mid Z)
=
\mathbb E
\Big[
\log
\frac{p(x,y \mid z)}
{p(x \mid z)p(y \mid z)}
\Big]
$$

也可写成：

$$
I(X;Y \mid Z)
=
\mathbb E
\Big[
\log
\frac{p(x \mid y,z)}
{p(x \mid z)}
\Big]
$$

### 6.3 点态 conditional PMI

点态 conditional PMI 是条件互信息的单样本版本：

$$
i(x;y \mid z)
=
\log
\frac{p(x,y \mid z)}
{p(x \mid z)p(y \mid z)}
$$

也可写成：

$$
i(x;y \mid z)
=
\log
\frac{p(x \mid y,z)}
{p(x \mid z)}
$$

### 6.4 映射到 RLSD 论文

令：

- $x \leftarrow Y_t$
- $y \leftarrow R$
- $z \leftarrow (X,Y_{<t})$

则有：

$$
i(Y_t;R \mid X,Y_{<t})
=
\log
\frac
{p(y_t \mid x,r,y_{<t})}
{p(y_t \mid x,y_{<t})}
$$

这表示：

**在固定题目和当前前缀后，知道 privileged information $R$，会把当前 token 的概率放大多少。**

对这个点态量在真实联合分布下取期望，就得到：

$$
I(Y_t;R \mid X,Y_{<t})
=
\mathbb E
\big[
i(Y_t;R \mid X,Y_{<t})
\big]
$$

---

## 7. 为什么论文里的 $\Delta_t$ 和这个结构长得一模一样

RLSD 里定义：

$$
\Delta_t
=
\log P_T(y_t \mid x,r,y_{<t})
-
\log P_S(y_t \mid x,y_{<t})
$$

这其实就是一个**模型化的点态 conditional PMI**。

更严格地说：

- 真正的点态 conditional PMI 用的是数据生成分布 $p(\cdot)$
- RLSD 的 $\Delta_t$ 用的是模型的 teacher/student 分布 $P_T, P_S$

如果模型拟合得足够好，那么：

$$
\Delta_t
\approx
i(Y_t;R \mid X,Y_{<t})
$$

所以：

- $\Delta_t$ 是单 token、单样本、单 realization 上的信息增益
- 条件互信息是这个信息增益的总体平均

### 7.1 用自信息角度看 $\Delta_t$

还可以写成：

$$
\Delta_t
=
-\log P_S(y_t \mid x,y_{<t})
-
\big(
-\log P_T(y_t \mid x,r,y_{<t})
\big)
$$

解释：

- 不看 privileged info 时，这个 token 有多意外
- 看了 privileged info 之后，这个 token 还剩多意外
- 两者差值，就是 privileged information 对该 token 的“意外度下降量”

因此：

- $\Delta_t > 0$：给了 privilege 后，这个 token 更合理
- $\Delta_t < 0$：给了 privilege 后，这个 token 更不合理

---

## 8. RLSD 的真正算法：不是蒸馏方向，而是蒸馏幅度

### 8.1 sequence-level advantage 仍来自 verifier

RLSD 先像 GRPO 一样：

- 对同一个问题采样多条 response
- 用 verifier 给每条 response 一个 correctness reward
- 再做组内标准化得到 sequence-level advantage $A$

因此：

- $A > 0$：这条 rollout 应该被强化
- $A < 0$：这条 rollout 应该被惩罚

### 8.2 用 privileged teacher 计算 token-level information gain

对每个 token，计算：

$$
\Delta_t
=
\log P_T(y_t \mid x,r,y_{<t})
-
\log P_S(y_t \mid x,y_{<t})
$$

### 8.3 构造 direction-aware 的权重

论文进一步构造：

$$
w_t
=
\exp
\big(
\operatorname{sign}(A)\cdot \Delta_t
\big)
$$

理解：

- 当 $A>0$ 时  
  teacher 越支持的 token，权重越大  
- 当 $A<0$ 时  
  teacher 越不支持的 token，权重越大  

### 8.4 构造 token-level advantage

再做 clipping 和 mixing，形成 token-level advantage：

$$
\hat A_t
=
A
\cdot
\Big(
(1-\lambda)
+
\lambda \cdot \operatorname{clip}(w_t,1-\epsilon_w,1+\epsilon_w)
\Big)
$$

这意味着：

- verifier 决定正负号
- teacher 只调幅
- teacher 无法翻转方向

### 8.5 RLSD 最重要的结构约束

RLSD 的精髓就在于两点：

1. 方向约束  
   $$\operatorname{sign}(\hat A_t)=\operatorname{sign}(A)$$

2. support 约束  
   teacher 不直接引入新 token，只对 student 已采样到的 token 做重加权

因此 RLSD 不是“让 student 追 teacher 的条件分布”，而是：

**让 privileged teacher 做一个 bounded, stop-gradient 的 token-level credit reweighter。**

---

## 9. verifier 与 privileged information 的职责分工

这是理解 RLSD 最重要的一张图景。

### 9.1 verifier 干什么

verifier 只回答：

- 这条 rollout 最终对不对？

形式上就是：

$$
\text{verifier}(x,y) \to r \in \{0,1\}
$$

它提供：

- 稀疏
- 可靠
- sequence-level 的方向信号

### 9.2 privileged information 干什么

privileged information 只回答：

- 如果我知道最终标准答案 / 参考解，这条 rollout 里哪些 token 更支持正确结果，哪些 token 更像偏离点？

它提供：

- 稠密
- token-level
- 幅度信息

### 9.3 RLSD 的一句话结构

**verifier 管“该不该更新”，privilege 管“该更新多大”。**

---

## 10. 这篇工作中 verifier 与 privilege 的具体实现

### 10.1 RLSD 训练中 verifier 的角色

论文本身对训练时 verifier 的工程细节披露并不充分，能确定的是：

- 它是 correctness-based verifier
- 输出的是 response-level 二元 reward
- 它不是 process-level verifier

也就是说，RLSD 用的是：

- 最终答案正确性
- 而不是逐步推理步骤正确性

### 10.2 RLSD 训练中 privilege 的具体形式

在这篇 RLSD 中，作者强调：

- RLSD 只需要 **final ground-truth answer**
- 不需要完整 reasoning trace

因此 teacher 的上下文是：

- 题目 $x$
- 当前前缀 $y_{<t}$
- final answer $a^*$

而 student 的上下文只有：

- 题目 $x$
- 当前前缀 $y_{<t}$

所以 RLSD 的 privilege 是：

**final answer 级的额外信息，而不是 full CoT。**

### 10.3 baseline 中 privilege 的形式

- OPSD：verified reasoning traces  
- SDPO：successful previous rollout  
- RLSD：final ground-truth answer  

这也是 RLSD 作者强调自己更“轻量”的地方。

---

## 11. MMFineReason 数据集中的 verify：非数学题是怎么做的

这部分需要区分：

1. **数据集构建阶段的 correctness verification**
2. **RLSD 训练阶段的 verifier**

公开资料能确认得最清楚的是前者。

### 11.1 MMFineReason 公布的 correctness verification 流程

公开实现更像一个统一的答案比对器：

1. 提取 `<answer>`
2. 标准化：小写、去标点、压缩空白
3. exact match
4. substring match
5. 如果前两步失败，则调用 LLM judge 做语义一致性 / 事实一致性判定

因此对非数学题，公开并没有看到：

- 专门的 Science verifier
- 专门的 Puzzle verifier
- 专门的 OCR verifier

更准确地说，它是：

**统一答案级比较器 + 必要时的 LLM 语义裁判。**

### 11.2 对不同类型题目，它通常怎样工作

#### Science

更像：

- 术语名词比对
- 失败时做语义等价判断

例如：

- ground truth: `evaporation`
- generated answer: `water turns into vapor because of heat`

这时可能会落到 LLM judge。

#### Puzzle

更像：

- 选项判断
- 关系描述判断

例如：

- ground truth: `C`
- generated answer: `Option C`

substring 可能就足够。

#### OCR

更像：

- 文本读取结果判等
- 对轻微表述差异容忍
- 对字符级错误敏感

例如：

- ground truth: `$12.54`
- generated answer: `12.54 dollars`

可能依赖 LLM judge 做事实一致性判断。

---

## 12. RLSD 的 case study：它到底把 credit 分给了谁

论文给出的可视化 case 表明：
![[RLSD 的 case study.png]]
### 12.1 正确例子

在一个立方体计数的正确例子里：

- “识别黄色立方体”
- “做减法得到最终数量”

这些真正决定正确性的 token 获得更大 credit。

而像：

- “我先看图”
- “图中有几个方块”

这种铺垫性文本 credit 较小。

### 12.2 错误例子

在一个错误的 bar-model 例子里：

- 真正导致错误结论的关系式
- 由错误关系式推出的错误答案 token

获得更大 blame。

而一些中性 setup token 惩罚较小。

### 12.3 这说明什么

RLSD 的确在做：

- 正样本里“关键 token 放大奖励”
- 负样本里“关键错误 token 放大惩罚”

这比 vanilla GRPO 的“一刀切所有 token 共享同一个 advantage”更细粒度。

---

## 13. verifier 误判时，会怎样污染 RLSD

这一部分特别重要，因为它直接暴露 RLSD 的脆弱点。

### 13.1 误判传播链

如果 verifier 误判，污染链条是：

1. sequence-level reward 错
2. advantage 符号错
3. RLSD 在错误方向上做 token-level credit redistribution
4. 关键 token 被“精确地错误更新”

也就是说，RLSD 不只是“拿错一个 reward”，而是会把错误方向进一步细粒度地执行下去。

### 13.2 Science 类型的污染

如果一个语义正确但表述不同的答案被误判为错：

- 整条正确 trajectory 会被负向更新
- teacher 无法改写方向，只能调节惩罚幅度
- 结果是模型可能学到：
  - 只用 canonical phrase
  - 尽量少做自然语言解释

这会造成 **answer-style overfitting**。

### 13.3 Puzzle 类型的污染

如果一个依赖 shortcut 的错误推理被误判为对：

- 错误 trajectory 会被正向强化
- RLSD 还会把其中“最像支持正确答案”的局部 token 奖得更多
- 于是伪规律 / shortcut 会被更牢固地写入模型

### 13.4 OCR 类型的污染

OCR 最怕字符级假阳性：

- 一个数字位读错
- verifier 却判成对
- RLSD 就会高强度强化这些关键数字 token

这会造成 **高精度错误强化**。

### 13.5 总结

如果 verifier 错误是随机噪声：

- RLSD 主要增加训练方差

如果 verifier 错误是系统偏差：

- RLSD 会把这种偏差变成系统性的 token credit 偏差

因此 RLSD 的前提其实很强：

**directional signal 可以稀疏，但必须可靠。**

---

## 14. RLSD 与 OPSD / SDPO / SRPO / HDPO 的 reviewer 级定位

## 14.1 OPSD

- 直接做 privileged self-distillation
- teacher 条件分布直接作为 target
- 优点是 token-efficient
- 问题是 information asymmetry 下存在结构性 gap

## 14.2 SDPO

- 用 richer feedback 条件化 self-teacher
- 本质仍是 feedback-conditioned distillation
- 适合 code / tool-use / rich feedback setting
- 晚期稳定性和 target reliability 是风险点

## 14.3 SRPO

- 不是彻底推翻 SDPO
- 而是做 sample routing
- 正确样本走 GRPO
- 错误样本走 SDPO
- 是更工程化、更折中的修补方案

## 14.4 HDPO

- 不认为 privileged self-distillation 应被彻底否定
- 而是认为在 cliff prompts 上，它恰好可以修复 RL 梯度消失
- 代表一种“条件触发的 privileged distillation”思路

## 14.5 RLSD 的定位

RLSD 的学术定位更像：

- 对主流 RLVR 的结构性增强
- 对 privileged self-distillation 的强批判回应
- 同时提出一个新原则：
  - privileged signal 最适合调幅，不适合定向

---

## 15. RLSD 的理论贡献：真正站得住的部分

### 15.1 强项 1：Eq. (7) 到 Eq. (10) 的理论主线很清晰

这条线确实把“为什么 student 应该匹配边缘 teacher，而不是条件 teacher”讲明白了。

### 15.2 强项 2：把问题从“用不用 privileged signal”改成“privileged signal 用来做什么”

RLSD 的最大思想价值并不是提出一个新损失，而是提出：

- teacher 不该决定更新方向
- teacher 只能做 credit magnitude evaluator

### 15.3 强项 3：贝叶斯解释很漂亮

论文附录给出：

$$
\frac{P_T(y_t \mid x,r,y_{<t})}
{P_S(y_t \mid x,y_{<t})}
\approx
\frac{P(r \mid x,y_{\le t})}
{P(r \mid x,y_{<t})}
$$

于是：

$$
\Delta_t
\approx
\log
\frac{P(r \mid x,y_{\le t})}
{P(r \mid x,y_{<t})}
$$

这意味着：

- 一个 token 出现后
- 它让当前轨迹与 privileged information 的相容性提高了多少

这是一个非常直观的 sequential Bayesian evidence interpretation。

---

## 16. RLSD 的理论短板与需要批判的地方

### 16.1 公式陈述与证明之间有张力

论文关于 per-sample gradient variance 的表述，在正文和附录之间存在强度不一致的问题。正文里的写法容易让人以为 variance 项完全等于若干对角方差项之和，但附录其实表明一般还存在 cross terms。

### 16.2 Eq. (16) 与实际 surrogate 写法存在可疑之处

正文里给出的最终目标函数写法，与标准 PPO / GRPO surrogate 的形式存在记号上的不一致，尤其是 policy ratio 的位置不够清楚。这一部分在严格 reviewer 视角下是应该被作者修正的。

### 16.3 “leakage-free” 这个表述容易写强

更准确地说，Theorem 5 支持的是：

- privileged information 不进入梯度方向
- 不扩展梯度 support
- 只调节已有 token 的有界幅度

这更像是：

- directional isolation
- support isolation

而不应过强地写成“全意义上绝不学到 privileged correlation”。

### ==16.4 RLSD 的成功高度依赖工程护栏==

它并不是“只要按公式写出来就稳”的方法，它依赖：

- **stop-gradient**
- **clipping**
- **$\lambda$ schedule**
- **teacher refresh/freeze 设计**
- **verifier 可靠性**

换句话说：

**RLSD 更像是一个理论驱动的稳健重加权方案，而不是一个无需护栏的普适原理。**

---

## 17. 这篇论文最重要的阅读结论

如果只保留 5 个结论，我会保留下面这 5 条。

### 17.1 结论 1

RLVR / GRPO 的核心瓶颈不是 reward 没用，而是 token-level credit 太粗。

### 17.2 结论 2

OPSD 类方法的问题，不只是“实现不好”，而是 teacher 和 student 对 privileged variable 的可见性不一致，导致目标存在结构性 gap。

### 17.3 结论 3

Eq. (7) 到 Eq. (10) 的关键思想是：

- student 应该追 teacher 的边缘分布
- OPSD 却在追 teacher 的条件分布
- 这两者差出的正是条件互信息

### 17.4 结论 4

RLSD 的新意不在“再做一次蒸馏”，而在：

**把 privileged signal 从“方向生成器”降级为“幅度调节器”。**

### 17.5 结论 5

RLSD 的优点和风险是同源的：

- verifier 正确时，它能更精准地奖惩关键 token
- verifier 错误时，它也会更精准地错误更新关键 token

---

## 18. 我会如何向别人解释 RLSD

可以用下面这段话：

RLSD 不是在问“要不要用 privileged self-distillation”，而是在问“privileged self-distillation 应该被放在优化链路的哪一层”。  
OPSD 把 privileged teacher 直接当成 imitation target，所以 student 被迫拟合一个自己看不到条件变量的分布。  
RLSD 则认为 privileged signal 不适合决定梯度方向，只适合评估当前 rollout 里每个 token 的证据强弱。  
因此 verifier 继续决定整条序列该奖还是该罚，而 privileged teacher 只在这个方向内部重分配 token-level credit。  
这让 RLSD 更像是“GRPO 的结构化 advantage reshaping”，而不是“又一个蒸馏目标”。

---

## 19. 适合继续深挖的几个问题

### 19.1 如果把 verifier 换成更 noisy 的 judge，RLSD 会不会显著退化？

大概率会，因为方向完全锚定在 verifier 上。

### 19.2 如果 privilege 不是 final answer，而是 richer process feedback，会不会更强？

有可能，但也更容易回到 OPSD / SDPO 那种 information asymmetry 与 leakage 风险。

### 19.3 RLSD 是否适合开放式、非唯一答案的任务？

这是一个明显未被充分验证的边界。  
因为 final answer 作为 privilege 的 token-level shaping 能力，很可能强依赖于任务是否有单一、明确、短形式的目标答案。

### 19.4 RLSD 是否真正解释了“token importance”？

它更准确地解释的是：

- token 对 privileged consistency 的证据强弱

而不是严格意义上的 causal token importance。

---

## 20. 学习这篇论文时的推荐阅读顺序

### 第一步：先读主问题

先理解：

- RLVR 的稀疏 reward 问题
- OPSD 为什么想做 privileged self-distillation
- RLSD 为什么不接受“让 teacher 决方向”

### 第二步：重点看公式 (7) 到 (10)

这是整篇论文最硬的理论主线。

读法：

1. student 的理想目标是什么  
2. OPSD 实际优化的是什么  
3. 两者为什么差出条件互信息

### 第三步：看 $\Delta_t$ 和 $w_t$

这里是方法与理论真正接上的地方。

关注：

- $\Delta_t$ 为什么像点态 conditional PMI
- $w_t$ 为什么是 direction-aware evidence ratio

### 第四步：看 case study

看它究竟有没有做到：

- 正确样本中强化关键 token
- 错误样本中惩罚关键错误 token

### 第五步：带着批判性读实验

重点看：

- verifier 是否足够可靠
- baseline 是否公平
- token-level credit 的 gain 是否来自结构设计还是来自工程护栏
- 是否做了充分 ablation

---

## 21. 参考资源与延伸阅读

### 21.1 RLSD 直接相关

- Self-Distilled RLVR（本文）
- Self-Distilled Reasoner（OPSD）
- Self-Distillation Policy Optimization（SDPO）
- SRPO
- HDPO

### 21.2 RLVR / PPO / credit assignment 背景

- PPO
- DeepSeekMath（GRPO）
- DeepSeek-R1
- Let’s Verify Step by Step
- Math-Shepherd
- PRIME
- OAR

### 21.3 信息论与数学背景

#### 信息论基础
建议补：
- 自信息
- 熵、条件熵
- KL 散度
- 互信息、条件互信息
- 点态 mutual information / conditional PMI
- information density

#### 推荐教材 / 笔记类型
- 信息论课程讲义（MIT / Stanford 风格）
- 深度学习中的信息论入门笔记
- 概率图模型或贝叶斯推断中的 posterior odds / evidence ratio 解释

### 21.4 读这篇论文最有帮助的数学知识点

1. 全概率公式  
2. KL 分解  
3. 条件互信息的多种等价形式  
4. score-function gradient  
5. PPO / GRPO 的 clipping 逻辑  
6. 贝叶斯更新中的 posterior / prior ratio  

---

## 22. 最后给自己的一页速记版

### 22.1 论文主张

- OPSD：让 student 直接追 privileged teacher 条件分布  
- RLSD：让 verifier 决方向，让 privileged teacher 调幅度  

### 22.2 最重要的理论式子

$$
P_S^*(y_t \mid x,y_{<t})
=
\mathbb E_{r \sim P(r \mid x,y_{<t})}
\big[
P_T(y_t \mid x,r,y_{<t})
\big]
$$

$$
\mathcal L_{\mathrm{OPSD}}
=
\mathcal L^*
+
I(Y_t;R \mid X,Y_{<t})
$$

$$
\Delta_t
=
\log P_T(y_t \mid x,r,y_{<t})
-
\log P_S(y_t \mid x,y_{<t})
$$

$$
w_t
=
\exp\big(\operatorname{sign}(A)\cdot \Delta_t\big)
$$

$$
\hat A_t
=
A
\cdot
\Big(
(1-\lambda)
+
\lambda \cdot \operatorname{clip}(w_t,1-\epsilon_w,1+\epsilon_w)
\Big)
$$

### 22.3 一句最短总结

**RLSD = verifier 给方向 + privileged teacher 给 token-level 幅度。**

### 22.4 一句批判性总结

**RLSD 的优势与风险来自同一结构：方向一旦错，它会把错误更新做得更精细。**

---