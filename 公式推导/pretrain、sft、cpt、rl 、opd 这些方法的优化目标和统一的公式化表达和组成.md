[方法优化目标与公式分析](https://chatgpt.com/c/69db5a4e-9310-832e-9087-986e8fed92ba)
# pretrain、sft、cpt、rl 、opd 这些方法的优化目标和统一的公式化表达和组成

## 1\. 先给一个统一视角（\*）

设输入为 $x$，模型策略为

$$
\pi_\theta(y\mid x)=\prod_{t=1}^{T}\pi_\theta(y_t\mid x,y_{<t}),
$$
把任一种训练都写成“**在哪些状态上训练**”加“**用什么反馈信号更新**”：

$$
\mathcal{J}(\theta) = \mathbb{E}_{x\sim \mathcal{D},\; y\sim \mu(\cdot\mid x)} \left[ \sum_{t=1}^{T} g_t\!\big(x,y_{\le t};\pi_\theta,\mathcal{S}\big) \right] -\beta\,\Omega(\pi_\theta,\pi_{\text{ref}}).
$$
这里有 5 个核心组成：
-   $\mathcal D$：输入分布，来自通用语料、领域语料、指令数据、题目分布等
-   $\mu(\cdot\mid x)$：**轨迹分布**，也就是你在什么轨迹上算损失
    -   固定数据轨迹：off-policy / teacher-forcing
    -   当前模型自己采样：on-policy
-   $g_t$：每个位置的学习信号
    -   真实 token 的对数似然
    -   教师分布的蒸馏损失
    -   奖励加权的策略梯度
-   $\Omega(\pi_\theta,\pi_{\text{ref}})$：稳定训练的约束项，常见是对参考策略的 KL 惩罚
-   $\mathcal S$：外部监督源，可能是“真实文本”“人工偏好/奖励模型”“教师模型 logits” 

这个统一式里，**真正区分 pretrain / CPT / SFT / RL / OPD 的，不是模型结构，而是 $\mu$ 和 $g_t$ 的选择**。这也是它们最本质的统一表达。RLHF 类方法通常还会显式加入对参考模型的 KL 约束；而近年的理论工作进一步表明，标准 OPD 可以看成一种 **dense、KL-constrained RL** 的特例。[arXiv+2arXiv+2](https://arxiv.org/html/2604.02507v1)

---

## 2\. 五类方法分别在这个框架里是什么

### A. Pretrain（预训练）

典型目标就是自回归下一 token 预测：

$$
\mathcal{L}_{\text{PT}}(\theta) = - \mathbb{E}_{x_{1:T}\sim \mathcal C} \sum_{t=1}^{T} \log \pi_\theta(x_t\mid x_{<t}).
$$

对应到统一框架：

-   $\mathcal D$：大规模通用文本语料
-   $\mu$：固定语料本身，off-policy
-   $g_t = \log \pi_\theta(x_t\mid x_{<t})$
-   通常没有显式 teacher、reward model，也通常没有额外 KL 参考项

本质上，pretrain 学的是 **语言分布 + 世界知识 + 通用模式压缩**。GPT-3 这类基础模型就是典型的 autoregressive LM 预训练。[arXiv](https://arxiv.org/abs/2005.14165)

### B. CPT（continued / continual pretraining，继续预训练）

目标函数和 pretrain **同族、几乎同式**，通常仍是 causal LM：

$$
\mathcal{L}_{\text{CPT}}(\theta) = - \mathbb{E}_{x_{1:T}\sim \mathcal C_{\text{new}}} \sum_{t=1}^{T} \log \pi_\theta(x_t\mid x_{<t}).
$$

很多时候还会用语料混合来缓解遗忘：

$$
\mathcal C_{\text{mix}} = \lambda \mathcal C_{\text{new}} + (1-\lambda)\mathcal C_{\text{old}}.
$$

对应到统一框架：

-   和 pretrain 的差别**不在目标形式**，而在
    
    1.  初始化不是随机，而是已有基座模型
        
    2.  数据分布从通用语料切到新领域/新时效数据/能力增强数据
        
-   本质任务是 **在不从零训练的前提下，继续注入知识或适配新分布**
    

所以从数学上讲，**pretrain 和 CPT 几乎是同一个优化问题，只是起点和训练分布不同**。近期关于 continued pretraining 的工作也是按这个定义来讨论的。[arXiv+2arXiv+2](https://arxiv.org/html/2407.07263v1)

### C. SFT（监督微调 / instruction tuning）

SFT 通常使用 $(p, y^\*)$ 这样的“提示—理想回答”对：

$$
\mathcal{L}_{\text{SFT}}(\theta) = - \mathbb{E}_{(p,y^\*)\sim \mathcal S} \sum_{t=1}^{|y^\*|} m_t \log \pi_\theta(y_t^\*\mid p,y_{<t}^\*).
$$

其中 $m_t$ 是 mask，工程上常常只对 answer tokens 计 loss。

对应统一框架：

-   $\mathcal D$：指令/任务输入分布
    
-   $\mu$：固定示范答案轨迹 $y^\*$，off-policy
    
-   $g_t = \log \pi_\theta(y_t^\*\mid p,y_{<t}^\*)$
    
-   监督源 $\mathcal S$：人工或高质量合成 demonstrations
    

SFT 和 instruction tuning 在文献里常被当作同义；它的核心是让模型在“给定指令时，模仿理想回答分布”。Flan 和 InstructGPT 都属于这一范式。[arXiv+2arXiv+2](https://arxiv.org/html/2308.10792v9)

### D. RL（这里统称 reward-driven post-training：RLHF / RLAIF / RLVR 等）

抽象写法是最大化当前策略生成的期望奖励，并约束不要偏离参考模型太远：

$$
\max_\theta\; \mathbb{E}_{x\sim \mathcal D,\; y\sim \pi_\theta(\cdot\mid x)} \big[ R_\phi(x,y) \big] - \beta\, \mathbb{E}\!\left[ \sum_t \mathrm{KL}\!\left( \pi_\theta(\cdot\mid h_t)\,\|\,\pi_{\text{ref}}(\cdot\mid h_t) \right) \right].
$$

如果写成策略梯度视角，就是：

$$
\nabla_\theta \mathcal J \approx \mathbb E\left[ \sum_t A_t \nabla_\theta \log \pi_\theta(y_t\mid h_t) \right] - \beta \nabla_\theta \Omega.
$$

对应统一框架：

-   $\mu = \pi_\theta$：**on-policy**
    
-   学习信号来自 reward / advantage，而不是固定正确 token
    
-   $\pi_{\text{ref}}$ 常取 SFT 模型，KL 用来防止策略漂移和 reward hacking
    

InstructGPT 的标准三阶段就是：先 SFT，再训练 reward model，再用 PPO 优化策略；后续很多 RLHF/RLVR 变体本质都还是这个“奖励最大化 + 参考约束”的框架。[arXiv+2arXiv+2](https://arxiv.org/pdf/2203.02155?utm_source=chatgpt.com)

### E. OPD（On-Policy Distillation）

标准写法是：让学生先按自己当前策略生成 $y\sim \pi_\theta$，再在这些学生轨迹上最小化教师与学生的逐 token 分布差异：

$$
\mathcal{L}_{\text{OPD}}(\theta) = \mathbb{E}_{x\sim \mathcal D,\; y\sim \pi_\theta(\cdot\mid x)} \left[ \sum_{t=1}^{T} d\!\left( \pi_T(\cdot\mid h_t),\; \pi_\theta(\cdot\mid h_t) \right) \right],
$$

其中 $d$ 可以是 forward KL、reverse KL、JSD 等。

对应统一框架：

-   $\mu = \pi_\theta$：也是 **on-policy**
    
-   但学习信号不是标量 reward，而是教师给的 **dense token-level supervision**
    
-   目标更像“在自己会实际走到的状态上模仿教师”
    

这类工作就是为了解决普通 off-policy 蒸馏/SFT 的 train-test mismatch：训练时总在“正确轨迹”上，推理时却会落到自己犯错后的前缀。OPD 直接在学生真实会访问到的前缀上蒸馏教师，因此特别适合长链路推理和 agentic setting。更进一步，近年的理论结果表明：**标准 OPD 是 dense KL-constrained RL 的一个特例**。[arXiv+2arXiv+2](https://arxiv.org/html/2601.18734v3)

---

## 3\. 一句话抓住它们的核心差别

### 第一条主线：它们拿什么当“正确答案”

-   **Pretrain / CPT**：真实文本里的下一个 token
    
-   **SFT**：示范回答里的下一个 token
    
-   **RL**：不是固定 token，而是整段输出的 reward
    
-   **OPD**：不是固定 token，也不是单个 reward，而是教师在每一步给出的分布级反馈 [arXiv+3arXiv+3arXiv+3](https://arxiv.org/abs/2005.14165)
    

### 第二条主线：它们在谁的轨迹上训练

-   **Pretrain / CPT / SFT**：都主要是 **off-policy / teacher-forcing**，在固定数据轨迹上训练
    
-   **RL / OPD**：都是 **on-policy**，在模型自己当前会生成出来的轨迹上训练 [arXiv+1](https://arxiv.org/html/2601.18734v3)
    

### 第三条主线：反馈是稠密还是稀疏

-   **Pretrain / CPT / SFT**：逐 token 稠密监督
    
-   **RL**：常常是序列级或轨迹级奖励，更稀疏
    
-   **OPD**：也是 on-policy，但保留了逐 token 的稠密信号，所以通常比纯 RL 更“信号充足” [arXiv+1](https://arxiv.org/html/2601.18734v3)
    

---

## 4\. 更深入地看：谁和谁“本质上最像”

### 4.1 Pretrain 和 CPT 最像

这俩从优化目标看几乎是同一个东西：都是 causal LM 的极大似然。  
真正不同的是：

-   pretrain：从零开始，追求通用能力
    
-   CPT：从已有 checkpoint 继续训，追求领域适配、知识更新或能力增强
    

所以 **CPT 不是“另一种目标函数”，而是“同一个目标函数在不同初始化和不同数据分布上的继续优化”**。[arXiv+1](https://arxiv.org/html/2407.07263v1)

### 4.2 SFT 和 Pretrain/CPT 也很像，但语义层次变了

它们都还是交叉熵/最大似然，只不过：

-   pretrain/CPT 的标签来自“自然文本继续写下去”
    
-   SFT 的标签来自“人类或强模型示范：遇到这种指令应该怎么答”
    

所以 **SFT 在形式上仍是 MLE，实质上却是在塑造行为策略，而不是单纯拟合自然语料分布**。[arXiv+1](https://arxiv.org/html/2308.10792v9)

### 4.3 RL 和 OPD 最像

两者都：

-   在模型自己的当前轨迹上训练
    
-   处理“推理时会遇到自己造成的新前缀”这个问题
    
-   常配合 reference / KL 约束保持稳定
    

但差异非常关键：

-   **RL**：反馈是 reward，优势是能直接优化最终目标，不必模仿教师；缺点是信号稀疏、方差大、容易 reward hacking
    
-   **OPD**：反馈是教师分布，优势是信号稠密、样本效率高、训练更稳定；缺点是容易受教师上限与教师偏差约束，更像“高质量 imitation on-policy” [arXiv+2arXiv+2](https://arxiv.org/html/2604.02507v1)
    

---

## 5\. 用一个更统一的“监督源”表达来概括(\*)

其实可以把这五种方法写成同一个母式：

$$
\mathcal{L}(\theta) = \mathbb{E} \left[ \sum_t \ell\big( \pi_\theta(\cdot\mid h_t),\; \mathcal T(h_t) \big) \right] +\beta\,\Omega(\pi_\theta,\pi_{\text{ref}}),
$$

其中 $\mathcal T(h_t)$ 是“老师”。

不同方法只是“老师”不同：

-   **Pretrain / CPT**：老师是数据里的真实下一个 token
    
-   **SFT**：老师是示范回答 token
    
-   **OPD**：老师是教师模型给出的 token 分布
    
-   **RL**：老师不是 token 分布，而是 reward/advantage；此时 $\ell$ 不再是简单交叉熵，而变成策略梯度型目标
    

所以从这个角度看：

-   **Pretrain / CPT / SFT** 都是“固定老师”的监督学习
    
-   **OPD** 是“动态老师 + on-policy 轨迹”的蒸馏学习
    
-   **RL** 是“没有逐 token 老师，只有结果导向评价”的控制问题
    

这也是我觉得最干净的一种统一表述。

---

## 6\. 这几个方案的优缺点对照

### Pretrain

优点：最能学通用语言规律和广泛知识。  
缺点：贵，且对“听指令”“偏好对齐”不直接。[arXiv+1](https://arxiv.org/abs/2005.14165)

### CPT

优点：便宜得多，适合知识更新、领域迁移。  
缺点：容易遗忘旧能力，数据配比和学习率很关键。[arXiv+1](https://arxiv.org/html/2407.07263v1)

### SFT

优点：最直接地把模型拉向“会按要求回答”。  
缺点：仍然训练在示范轨迹上，模型真正生成时的偏移没有被显式建模。[arXiv+1](https://arxiv.org/html/2308.10792v9)

### RL

优点：能直接优化“最终想要什么”，包括正确率、偏好、可验证奖励、长程行为。  
缺点：奖励稀疏、方差大、稳定性依赖 KL/算法细节。[arXiv+1](https://arxiv.org/pdf/2203.02155?utm_source=chatgpt.com)

### OPD

优点：既 on-policy，又有 dense signal，通常比纯 RL 更高效。  
缺点：依赖教师质量；标准形式更偏“追老师”，天然创新空间小于纯 reward optimization。[arXiv+2arXiv+2](https://arxiv.org/html/2601.18734v3)

---

## 7\. 如果把它们排成一条训练流水线

一个很常见的思路可以概括成：

$$
\text{Pretrain} \rightarrow \text{CPT（可选）} \rightarrow \text{SFT} \rightarrow \text{RL 或 OPD}
$$

含义是：

-   **Pretrain** 打底座
    
-   **CPT** 注入新领域/新时效知识
    
-   **SFT** 学会按任务和指令回答
    
-   **RL / OPD** 解决“最终目标优化”和“推理时真实轨迹上的学习”
    

其中 RL 和 OPD 不是互斥的：从统一理论上看，OPD 已经可以被放进 KL-regularized RL 的大框架里，只是它的 reward 不是外部 verifier/human preference，而是来自教师分布的 dense shaping。[arXiv+2arXiv+2](https://arxiv.org/abs/2203.02155)

---

## 8\. 最后给一个最简结论

最短的记忆法是：

-   **Pretrain / CPT / SFT**：本质上都是 **MLE/交叉熵**
    
-   **RL / OPD**：本质上都是 **on-policy**
    
-   **Pretrain vs CPT**：目标一样，数据分布和初始化不同
    
-   **CPT vs SFT**：前者学“领域分布/知识”，后者学“行为格式/指令遵循”
    
-   **SFT vs OPD**：前者在老师轨迹上学，后者在自己轨迹上学
    
-   **RL vs OPD**：前者拿 scalar reward，后者拿 teacher dense signal
    
-   **统一表达**：都是在优化
    
    1.  训练分布上访问到的状态
        
    2.  这些状态上的反馈信号
        
    3.  与参考策略的偏离程度
        

如果你愿意，我下一条可以直接给你整理成一张“**公式 + 数据 + 反馈 + 采样方式 + 优缺点**”的面试式速查表。


# ppo如何能够保证off policy情况下仍然能够训练出结果


我把范围再往下压一层：这次不只讲“方法定义”，而是按任务类型看哪种训练更合适，再重点拆开 **PPO 为什么明明不是严格 off-policy，却还能在一定程度上吃到‘旧数据/重放数据’**。关键结论先放前面：**PPO 并不真正保证强 off-policy 场景下仍然正确，它能工作的前提是“轻度陈旧数据 + 小步更新 + 重要性比率裁剪/ KL 约束”**。

我已经把重点卡住了：**标准 PPO 只能算“近似 off-policy 可用”，不是“严格 off-policy 也有保证”**。下面我会把这个结论拆成两层：先按任务类型说明为什么有的任务更适合 SFT/蒸馏，有的更适合 RL；再专门解释 PPO 里“importance ratio + clipping + KL”各自到底在补什么漏洞。

Thought for 1m 41s

可以。你这次问得更深了，关键已经不是“这些方法分别是什么”，而是：

1.  **不同任务到底对应什么样的监督结构**
    
2.  **PPO 为什么明明是 on-policy 方法，却还能在“有点 off-policy”的情况下训练出结果**
    

我先给结论：

**标准 PPO 并不保证“强 off-policy”下仍然成立。**  
它真正能处理的是一种 **轻度 off-policy / 近端 off-policy**：数据来自刚刚那一版或最近几版策略，当前策略和采样策略差得不大，于是可以靠 **重要性比率** 做一阶修正，再用 **clipping / KL 约束** 把更新幅度压住，所以在实践里还能稳定工作。只要数据太旧，标准 PPO 往往就会明显退化；真正面向 off-policy 的修正通常要换成更明确的校正方法，比如 V-trace 一类方法。[arXiv+3arXiv+3arXiv+3](https://arxiv.org/pdf/1707.06347)

---

## 1\. 先按“任务结构”来拆，而不是按方法名字来拆

我觉得最有用的划分，不是 pretrain / SFT / RL 这种“训练阶段”划分，而是下面这四类任务。

### 第一类：目标本身就是“逼近文本分布”

例如通用语言建模、知识吸收、领域语料适配、风格语料迁移。

这类任务最自然的目标就是最大似然：

$$
\max_\theta \mathbb E_{x_{1:T}\sim \mathcal D}\sum_t \log \pi_\theta(x_t\mid x_{<t})
$$

这对应的就是 **pretrain / CPT**。  
因为这里“正确答案”已经直接写在语料里了，不需要奖励模型，也不需要 on-policy 采样。Pretrain 和 CPT 在目标函数上几乎一样，差别主要只是初始化和数据分布不同：前者从头拟合广泛文本分布，后者从已有模型继续在新分布上做同样的 next-token 学习。[arXiv+2arXiv+2](https://arxiv.org/pdf/2203.02155)

这类任务的特点是：

-   **监督最稠密**：每个 token 都有标签
    
-   **样本效率最高**：因为没有 credit assignment 问题
    
-   **不直接优化“有用/安全/符合偏好”**：因为语料里出现什么就学什么
    

所以它特别适合“吸收知识”和“补充领域分布”，但不适合直接做“让模型更听话”或“让最终答案更符合偏好”。[arXiv+1](https://arxiv.org/pdf/2203.02155?utm_source=chatgpt.com)

---

### 第二类：目标是“学会按任务格式回答”

例如 instruction following、工具调用格式、摘要格式、翻译格式、固定输出 schema、客服语气等。

这类任务最适合 **SFT**：

$$
\max_\theta \mathbb E_{(x,y^\*)\sim \mathcal S}\sum_t \log \pi_\theta(y_t^\*\mid x,y_{<t}^\*)
$$

它和 pretrain 的数学形式仍然是交叉熵，只是标签不再来自“自然文本后续”，而是来自“这个输入下你希望模型给出的示范答案”。InstructGPT 也是先做 SFT，再进入 RL 阶段。[arXiv+1](https://arxiv.org/pdf/2203.02155)

这类任务的特点是：

-   **监督依然稠密**
    
-   **适合学行为模板**
    
-   **不擅长直接优化最终序列级目标**
    

比如“回答要礼貌”或“函数调用 JSON 要合法”，SFT 往往特别有效；但如果你真正关心的是“最后用户更喜欢哪个回答”，那就已经不是单纯 token-level 模仿能完全覆盖的了。[arXiv+1](https://arxiv.org/pdf/2203.02155)

---

### 第三类：目标是“最终结果好不好”，而不是“每个 token 像不像示范”

例如偏好对齐、帮助性/安全性、数学题最终是否答对、代码是否通过测试、长推理是否成功。

这类任务更接近 **RL**。  
原因是“正确性”常常只在完整输出以后才知道，奖励天然是 **sequence-level** 的，而不是每个 token 都有一个标准标签。InstructGPT 的 RLHF 阶段就是：给定 prompt，模型生成 response，由奖励模型打分，然后 PPO 去优化这个分数，同时加一个针对 SFT 参考模型的 KL 惩罚。论文里明确把这个过程建模成一个 **bandit environment**，并在每个 token 上加入 KL 惩罚来避免过度优化奖励模型。[arXiv+1](https://arxiv.org/pdf/2203.02155)

统一写法可以是：

$$
\max_\theta \; \mathbb E_{x\sim \mathcal D,\; y\sim \pi_\theta(\cdot\mid x)} \big[R(x,y)\big] - \beta\,\mathrm{KL}(\pi_\theta\|\pi_{\text{ref}})
$$

这类任务的特点是：

-   能直接对最终目标下手
    
-   但信用分配更难，方差更大
    
-   很容易出现 reward hacking，所以通常要有参考策略约束
    

InstructGPT 的经验也说明了，光靠 PPO + KL 还不够稳，实践里他们又把一部分预训练梯度混回 PPO，缓解公共 NLP 能力回退；而且 KL 系数过大或过小都不好。[arXiv+2arXiv+2](https://arxiv.org/pdf/2203.02155)

---

### 第四类：任务有很强的“推理时分布偏移”

例如长链路推理、agent、多轮决策、模型一旦走偏就进入训练时没见过的状态。

这类任务里，单纯 SFT 的最大问题是：训练时总在老师给的“正确轨迹”上，推理时却要走模型自己生成出来的轨迹。  
这时候 **on-policy RL** 或 **OPD（on-policy distillation）** 更有优势，因为它们都在“模型真实会访问到的状态”上训练。近年的 OPD 工作就是明确把重点放在：先按学生当前策略采样，再在学生自己到达的前缀上蒸馏教师。[arXiv+1](https://arxiv.org/html/2406.03894v1?utm_source=chatgpt.com)

所以如果任务的核心难点是：

-   **知识不够**：优先 CPT
    
-   **格式不对、不会听指令**：优先 SFT
    
-   **最终结果导向、偏好导向**：优先 RL
    
-   **推理时分布偏移很严重**：优先 on-policy 的 RL / OPD
    

这比单纯背诵“先 pretrain 再 SFT 再 RL”更接近实际建模逻辑。[arXiv+2arXiv+2](https://arxiv.org/pdf/1707.06347)

---

## 2\. 现在专门回答你问的：PPO 为什么“有点 off-policy”也能训

先把最容易混淆的话说死：

### 标准 PPO 不是严格 off-policy 算法

PPO 论文自己的叙述就是：**先用当前策略采样，再在这批采样上做若干个 epoch 的优化**。同时它还明确指出，直接对同一条轨迹反复做普通 policy gradient 更新，“理论上并不充分成立，而且经验上常导致破坏性的大更新”。PPO 正是为了修补这一点才引入 clipped surrogate。[arXiv+1](https://arxiv.org/pdf/1707.06347)

也就是说，PPO 的本体是：

-   数据由 $\pi_{\text{old}}$ 采样
    
-   更新得到 $\pi_\theta$
    
-   只允许 $\pi_\theta$ 离 $\pi_{\text{old}}$ 不太远
    

它能忍受的是“**同一批新鲜数据上做几轮更新**”，不是“拿很久以前 replay buffer 里的老数据随便训”。[arXiv+1](https://arxiv.org/pdf/1707.06347)

---

## 3\. PPO 里真正起作用的是哪三件事

### 3.1 第一件：importance ratio 在做一阶分布修正

PPO 的 surrogate 里有这个比率：

$$
r_t(\theta)=\frac{\pi_\theta(a_t\mid s_t)}{\pi_{\text{old}}(a_t\mid s_t)}
$$

如果数据是由旧策略 $\pi_{\text{old}}$ 采样出来的，那么这个比率是在做典型的 **importance sampling correction**：把“旧策略下采到的数据”换算成“当前策略下这个动作有多合理”。TRPO 和 PPO 都是围绕这个 surrogate 来做的。[arXiv+1](https://arxiv.org/pdf/1707.06347)

直觉上讲：

-   若某个动作在旧策略下概率小、在新策略下概率大，$r_t$ 就大于 1
    
-   反过来就小于 1
    

于是旧数据还能对新策略产生一点可用梯度，而不是完全作废。  
这就是 PPO 为什么能在“**一个 rollout 批次内做多个 minibatch/epoch**”——因为虽然已经不是完全同一策略了，但差得不远，importance ratio 还能补一点。[arXiv+1](https://arxiv.org/pdf/1707.06347)

---

### 3.2 第二件：clipping 把“比率太离谱”的地方直接截掉

PPO 的核心目标是：

$$
L^{\text{CLIP}}(\theta) = \mathbb E_t\Big[ \min\big(r_t(\theta)\hat A_t,\; \operatorname{clip}(r_t(\theta),1-\epsilon,1+\epsilon)\hat A_t \big) \Big]
$$

论文明确说，这个 clipped 目标是对未裁剪目标的一个 **pessimistic lower bound**；当比率跑到 $[1-\epsilon,1+\epsilon]$ 外面时，就不再鼓励继续往那个方向走。[arXiv+1](https://arxiv.org/pdf/1707.06347)

这一步的意义是：

-   importance ratio 负责“校正旧数据和新策略不一致”
    
-   clipping 负责“别因为校正比率太大，把一步更新做炸了”
    

所以 PPO 不是在说“旧数据永远没问题”，而是在说“**只要当前策略没离旧策略太远，我允许你重复利用这批数据几次**”。[arXiv+1](https://arxiv.org/pdf/1707.06347)

---

### 3.3 第三件：KL / trust region 把“策略漂移速度”压住

TRPO 的理论基础是：优化 surrogate 的同时，约束新旧策略的 KL 距离，可以得到 **monotonic improvement** 的性能改进保证。PPO 本质上是在用更便宜的方式近似这个思想。TRPO 的约束写成：

$$
\max_\theta \; \mathbb E_t\!\left[ \frac{\pi_\theta(a_t\mid s_t)}{\pi_{\text{old}}(a_t\mid s_t)}\hat A_t \right] \quad \text{s.t.}\quad \mathbb E_t[\mathrm{KL}(\pi_{\text{old}},\pi_\theta)]\le \delta
$$

TRPO 论文给出了基于 KL 约束的改进界；PPO 则用 clipping，或者显式 KL penalty，来近似这种 trust-region 思路。[arXiv+2arXiv+2](https://arxiv.org/pdf/1502.05477)

所以从更底层看，PPO “能扛一点 off-policy”的真正原因不是它 magically 变成了 off-policy 算法，而是：

-   有一个对旧策略的比率修正
    
-   有一个对更新幅度的限制
    
-   因而多个 epoch 之后，新策略通常还没离采样策略太远
    

---

## 4\. 那为什么它**不能**保证强 off-policy 也成立

因为一旦数据太旧，就会同时出三个问题。

### 第一，importance ratio 方差会暴涨

如果行为策略和当前策略差很多，$\pi_\theta/\pi_{\text{behav}}$ 就可能极端大或极端小，importance sampling 会非常不稳定。PPO 的 clipping 虽然能稳住训练，但它也把原本的校正截断了，所以会引入偏差。[arXiv+1](https://arxiv.org/pdf/1707.06347)

### 第二，优势函数本身也会变陈旧

你用旧策略轨迹算出来的 $\hat A_t$，本来就更贴近旧策略。策略一旦改动很多，这个 advantage 对当前策略的指导意义会下降。GAE 本来就是用 value function 来 **降方差、换一点偏差** 的估计；一旦再叠加策略陈旧，偏差会进一步放大。[arXiv+1](https://arxiv.org/abs/1506.02438)

### 第三，PPO 的 trust region 是“局部”的，不是“跨很多轮 replay”的

PPO 论文里的实践设定本来就是“采一批、训几轮、再采新的”。后来的分析也明确显示：如果用多轮之前采的 stale data，标准 PPO 的性能会很快恶化；只有把 **behavior policy** 和 **proximal policy** 解耦，才会更耐陈旧数据。那篇工作甚至直接指出：一旦拿多轮以前的数据，性能会明显掉，除非重新设计目标。[arXiv+1](https://arxiv.org/pdf/1707.06347)

所以标准 PPO 的真实状态是：

-   **可容忍轻度 off-policy**
    
-   **不保证强 off-policy**
    
-   **越 stale 越危险**
    

---

## 5\. 更准确地说，PPO 能训出来靠的是“近端 off-policy”

你可以把 PPO 看成下面这个区间里的算法：

$$
\text{严格 on-policy} \quad \longrightarrow \quad \text{轻度 off-policy（同一批样本多轮复用）} \quad \longrightarrow \quad \text{强 off-policy replay}
$$

标准 PPO 只稳在中间这一段。  
它利用 importance ratio 和 clipped objective，允许你对**刚采出来的那一批数据**做多轮 SGD；但如果你把 replay buffer 拉得很长、行为策略和当前策略差很多，它就不再是它最擅长的工作区了。[arXiv+2arXiv+2](https://arxiv.org/pdf/1707.06347)

这也是为什么分布式 RL 里，如果 actor 和 learner 不同步、天然会出现 policy lag，很多系统会引入 **V-trace** 这类更明确的 off-policy correction；IMPALA 就是典型例子。[arXiv+1](https://arxiv.org/abs/1802.01561)

---

## 6\. 放到 LLM/RLHF 里，这个问题怎么理解

在 LLM 的 PPO/RLHF 里，一个 episode 常常就是：

-   输入 prompt $x$
    
-   模型采样整段 completion $y$
    
-   reward model 给一个标量奖励
    
-   再加一个相对 SFT 参考模型的 token-level KL 惩罚
    

InstructGPT 论文明确是这样做的，并且把环境视作一个 **bandit environment**。它又做了两件工程上很关键的事：

1.  **每个 token 加 KL 惩罚，限制策略偏离 SFT 太远**
    
2.  **把一部分 pretraining 梯度混回 PPO，减轻模型能力回退**
    

而且他们还观察到：  
单纯把 KL 系数调大，并不能完全修复公共 NLP 数据集上的退化；混入预训练分布更有效。[arXiv+3arXiv+3arXiv+3](https://arxiv.org/pdf/2203.02155)

这说明在 LLM 里，PPO 的“能训出来”其实依赖四个条件同时成立：

-   rollout 足够新鲜
    
-   更新足够小
    
-   有参考模型 KL 约束
    
-   有额外的语言能力保持机制
    

否则 reward 会涨，但语言能力、知识性或稳定性可能掉。[arXiv+1](https://arxiv.org/pdf/2203.02155)

---

## 7\. 所以对不同任务，应该怎么选训练方案

我给你一个更“建模导向”的判断方式。

### 任务 1：知识注入、领域适配、时效更新

首选 **CPT**。  
因为你要优化的是文本分布本身，而不是偏好或最终成败。RL 在这里通常不是第一选择。[arXiv](https://arxiv.org/pdf/2203.02155)

### 任务 2：格式、指令跟随、工具使用模板

首选 **SFT**。  
因为监督天然是 token-level 的，“正确示范”比“奖励”更直接。[arXiv+1](https://arxiv.org/pdf/2203.02155)

### 任务 3：开放式偏好、帮助性、安全性

首选 **SFT 打底 + RLHF**。  
因为这里最终目标是“整体回答更受偏好”，不是某个唯一正确 token 序列。[arXiv+1](https://arxiv.org/pdf/2203.02155)

### 任务 4：数学、代码、可验证推理

如果有明确 verifier 或测试信号，**RL 的价值会上升**。  
因为最终奖励可客观计算，而单纯模仿示范未必能把最终正确率推高。这个时候 PPO 或其它 RL 变体才真正能体现“直接优化最终目标”的优势。这个结论是从 RLHF / verifier-based 后训练框架的一般性质推出的；InstructGPT 也正是利用“最终输出打分”而不是逐 token 标签来训练策略。[arXiv+1](https://arxiv.org/pdf/2203.02155)

### 任务 5：长链路推理、agent、多轮交互

更需要 **on-policy 训练**，因为状态分布偏移大。  
SFT 最大的问题是 train-test mismatch；PPO/OPD 这类在模型自己真实访问的轨迹上训练的方法更适合。[arXiv+1](https://arxiv.org/html/2406.03894v1)

---

## 8\. 把 PPO 的问题压成一句最准确的话

最准确的表述不是：

> “PPO 保证 off-policy 还能训练出结果”

而是：

> **PPO 通过 importance ratio 对轻度策略失配做修正，再通过 clipping 或 KL 约束把更新限制在 trust region 附近，所以它可以在“最近策略产生的数据”上做多轮复用；但对强 off-policy/stale replay，标准 PPO 没有一般保证，性能通常会明显下降。** [arXiv+3arXiv+3arXiv+3](https://arxiv.org/pdf/1707.06347)

---

## 9\. 一个很实用的判断标准

你以后看到某个任务，先问三个问题：

1.  **监督是不是逐 token 可写出来？**  
    能的话优先 SFT / CPT。
    
2.  **目标是不是只在完整输出后才能知道？**  
    是的话更像 RL。
    
3.  **推理时会不会走到训练数据没覆盖的前缀/状态？**  
    会的话需要 on-policy 成分，PPO/OPD 比纯 SFT 更合理。
    

---

如果你愿意，我下一条可以继续往下展开成两部分中的任意一种：  
**一是把 PPO 在 LLM 中的 token-level 公式完整推出来；二是按“数学 / 代码 / 对话 / agent”四类任务分别分析为什么 SFT、PPO、OPD 的效果会不同。**


作为一名深度学习、大模型、多模态大模型领域的顶级专家，帮我进一步分析这个统一框架下的，或者说梯度的形式无法统一导致的各类方法之前的深刻区别又是什么
# 梯度如何求解

我会把这次重点放在“**统一目标函数下梯度到底怎么写**”以及“**哪些差别不是换个损失就能抹平的**”。先给你一个判断：**表面上很多方法都能写成某种期望风险最小化，但梯度估计器的来源不同——路径导数、打分函数、重要性采样、bootstrap、教师分布投影——这才是它们之间真正深刻的分界线。**

我先把最关键的一刀切开：**所谓“统一框架”，真正能统一的是目标的“测度表达”，不一定能统一成同一种低方差、可直接反传的梯度形式。** 一旦训练分布本身依赖参数 $\theta$，梯度里就会多出“分布移动项”；而这项恰好就是 RL / on-policy distillation 和 pretrain / SFT 之间最深的分界线。

可以把它看成两层问题：

1.  **目标函数能不能统一写成一个母式？**
    
2.  **梯度估计器能不能也统一成“同一种东西”？**
    

我的结论是：

**目标函数层面可以高度统一；梯度层面只能统一到“测度求导”这一层。**  
再往下，梯度就会分裂成几类本质不同的对象：  
**固定分布上的直接反传梯度、由参数化采样分布引出的 score-function 梯度、带重要性采样修正的 off-policy 梯度、以及带 KL/Fisher 几何约束的自然梯度/信赖域梯度。**  
这些差别不是“损失函数换个符号”而已，而是对应着**不同的学习问题本体**。[arXiv+2arXiv+2](https://arxiv.org/pdf/1502.05477)

---

## 1\. 最一般的统一母式：先统一“谁在取期望”

设输入 $x\sim \rho(x)$，序列轨迹 $\tau=(y_1,\dots,y_T)$，前缀状态 $h_t=(x,y_{<t})$。  
把几乎所有方法都写成：

$$
J(\theta) = \mathbb E_{x\sim \rho} \mathbb E_{\tau\sim \mu_\theta(\cdot\mid x)} \big[ C_\theta(x,\tau) \big].
$$

这里：

-   $\mu_\theta(\tau\mid x)$ 是“**训练时实际落在哪些轨迹上**”的分布；
-   $C_\theta(x,\tau)$ 是“**这条轨迹上的代价/收益**”。

对这个式子直接求导，得到最核心的一条统一公式：

$$
\nabla_\theta J(\theta) = \underbrace{ \mathbb E_{\mu_\theta}\big[\nabla_\theta C_\theta(x,\tau)\big] }_{\text{直接项 / prediction term}} + \underbrace{ \mathbb E_{\mu_\theta}\big[ C_\theta(x,\tau)\,\nabla_\theta \log \mu_\theta(\tau\mid x) \big] }_{\text{分布移动项 / control term}}.
$$

如果 $\tau$ 来自自回归策略，

$$
\mu_\theta(\tau\mid x)=\prod_{t=1}^T \pi_\theta(y_t\mid h_t),
$$

那么

$$
\nabla_\theta \log \mu_\theta(\tau\mid x) = \sum_{t=1}^{T}\nabla_\theta \log \pi_\theta(y_t\mid h_t).
$$

所以统一梯度又可以写成：

$$
\nabla_\theta J = \mathbb E\big[\nabla_\theta C_\theta\big] + \mathbb E\!\left[ C_\theta \sum_{t=1}^{T}\nabla_\theta \log \pi_\theta(y_t\mid h_t) \right].
$$

这条式子几乎就是你要的“总公式”。  
它说明：**所有方法的真正分界线，在于第二项是否存在、是否可忽略、以及如何估计。**

---

## 2\. pretrain / CPT / SFT：第二项直接消失

对 pretrain、CPT、SFT 来说，训练轨迹通常来自**固定数据分布**：

-   pretrain/CPT：真实语料轨迹；
    
-   SFT：示范答案轨迹。
    

此时 $\mu_\theta$ 与 $\theta$ 无关，因此

$$
\nabla_\theta \log \mu_\theta(\tau\mid x)=0.
$$

于是统一式退化成：

$$
\nabla_\theta J(\theta) = \mathbb E\big[\nabla_\theta C_\theta(x,\tau)\big].
$$

比如 SFT 的交叉熵：

$$
J_{\text{SFT}}(\theta) = - \mathbb E_{(x,y^\*)} \sum_t \log \pi_\theta(y_t^\*\mid h_t^\*),
$$

梯度就是熟悉的

$$
\nabla_\theta J_{\text{SFT}} = - \mathbb E_{(x,y^\*)} \sum_t \nabla_\theta \log \pi_\theta(y_t^\*\mid h_t^\*).
$$

这里没有 credit assignment，没有 exploration，没有 importance sampling，也没有 occupancy measure 漂移。  
**它本质上是在一个冻结的前缀分布上做条件密度拟合。**  
所以它低方差、样本效率高、可以完全靠标准反向传播精确计算。InstructGPT 的 SFT 阶段就是这样，而 pretrain/CPT 只是把数据分布从指令示范换成通用/领域语料。[arXiv+1](https://arxiv.org/pdf/2203.02155)

### ==这里最深的本质==(\*)

这类方法优化的是：

> “在**给定前缀分布**下，我的条件分布要更像标签/教师。”

它们**不优化模型将来会访问哪些前缀**。  
也就是说，它们学的是 **conditional fitting**，不是 **occupancy control**。

这就是它和 RL 的第一道深渊。

---

## 3\. RL：第二项成为主角

对 RL 而言，轨迹本身就是模型当前策略采出来的：

$$
\tau \sim \pi_\theta(\cdot\mid x).
$$

如果回报 $R(x,\tau)$ 本身不显含 $\theta$，那直接项基本消失，梯度主要来自：

$$
\nabla_\theta J_{\text{RL}} = \mathbb E_{\tau\sim\pi_\theta} \left[ R(x,\tau)\sum_t \nabla_\theta \log \pi_\theta(y_t\mid h_t) \right].
$$

减去 baseline 后得到 REINFORCE / policy gradient 形式：

$$
\nabla_\theta J_{\text{RL}} = \mathbb E \left[ \sum_t A_t \nabla_\theta \log \pi_\theta(y_t\mid h_t) \right].
$$

如果再用 value function 来构造 advantage，就得到 actor-critic；GAE 则进一步用指数加权的方式在偏差和方差之间折中。GAE 论文明确强调它用 value function 来显著降低方差，但代价是引入可控偏差。[arXiv+2arXiv+2](https://arxiv.org/pdf/1506.02438)

更“政策优化”一点的写法是：

$$
\nabla_\theta J = \sum_t \mathbb E_{h_t\sim d_\theta,\; a_t\sim \pi_\theta} \big[ A^{\pi_\theta}(h_t,a_t)\nabla_\theta \log \pi_\theta(a_t\mid h_t) \big].
$$

这里的 $d_\theta(h_t)$ 是当前策略诱导出来的前缀/状态占据分布。  
这揭示了 RL 和 SFT 的真正区别：

-   SFT 在**固定前缀分布**上拟合；
    
-   RL 在**可变前缀分布**上优化，并且梯度本身就在推动这个分布改变。
    

这也是为什么 RL 一定绕不开 exploration、credit assignment、value estimation 和 distribution shift。相关理论工作也把 policy gradient 的难点直接表述为 approximation、exploration 与 distribution shift 的耦合。[arXiv+1](https://arxiv.org/pdf/1908.00261)

---

## 4\. PPO 再往下并不是“真梯度”，而是**局部代理梯度**

PPO 更进一步：它甚至**不直接优化原始 $J(\theta)$**，而是优化一个局部 surrogate：

$$
L^{\text{CLIP}}(\theta) = \mathbb E_t\Big[ \min\big( r_t(\theta)\hat A_t,\; \operatorname{clip}(r_t(\theta),1-\epsilon,1+\epsilon)\hat A_t \big) \Big],
$$

其中

$$
r_t(\theta)=\frac{\pi_\theta(a_t\mid s_t)}{\pi_{\theta_{\text{old}}}(a_t\mid s_t)}.
$$

PPO 论文明确写出 clipped surrogate，并说明它用同一批新鲜数据做多轮 minibatch 更新；TRPO 则从 KL 约束出发，给出 monotonic improvement 的信赖域思路。PPO 本质上是用 clipping 近似 trust region。[arXiv+4arXiv+4arXiv+4](https://arxiv.org/pdf/1707.06347)

所以 PPO 的“梯度”有两个层面的不统一：

第一，它已经不是原始 reward 目标的精确梯度，而是**代理目标的梯度**。  
第二，它不是普通欧氏几何下“放手走一步”，而是在 **KL / Fisher 几何** 下做“近端”更新。TRPO 甚至显式把平均 KL 约束写成优化问题，并把 Fisher 信息矩阵用于步长方向的近似。[arXiv](https://arxiv.org/pdf/1502.05477)

这说明 RL 与 supervised learning 的深层差别不只是“有奖励没标签”，而是：

> RL 的更新方向本质上受到**策略几何**和**占据分布稳定性**约束。

---

## 5\. OPD / GKD：最有意思，因为它同时带着“两种世界的血统”

On-policy distillation 的统一目标可以写成：

$$
J_{\text{OPD}}(\theta) = \mathbb E_{x\sim\rho} \mathbb E_{\tau\sim \pi_\theta(\cdot\mid x)} \left[ \sum_t D\big( p_T(\cdot\mid h_t)\,\|\,\pi_\theta(\cdot\mid h_t) \big) \right].
$$

对这个**精确目标**求导，会得到两部分：

$$
\nabla_\theta J_{\text{OPD}} = \underbrace{ \mathbb E\left[\sum_t \nabla_\theta D_t\right] }_{\text{教师分布投影项}} + \underbrace{ \mathbb E\left[ \left(\sum_t D_t\right) \sum_s \nabla_\theta \log \pi_\theta(y_s\mid h_s) \right] }_{\text{轨迹分布移动项}}
$$

这很关键。  
它说明 OPD 在数学上**不是纯监督学习**；只要采样来自学生自己，严格地讲就会有一个和 RL 类似的 score-function 项。

但是，GKD 论文在算法上又明确写了：  
**“we do not backpropagate gradients through the student’s sampling process”**，也就是对学生采样过程不反传。论文还把它的 on-policy 部分写成

$$
\mathbb E_{x}\mathbb E_{y\sim p_S(\cdot|x)}[D(p_T\|p_S)(y|x)]
$$

并强调 on-policy student-generated outputs 由 teacher probabilities 提供标签。[arXiv+1](https://arxiv.org/pdf/2306.13649)

这意味着实际 GKD/OPD 常用的是一种**on-policy 数据 + supervised / semi-gradient 更新**：

-   数据分布是 on-policy 的；
    
-   但更新时主要吃的是第一项，**不显式优化“如何改变采样前缀分布”**。
    

所以 OPD 的深刻位置恰好在 RL 和 SFT 之间：

-   它不像 SFT，因为它训练在学生真实会访问的前缀上；
    
-   它也不像 RL，因为它通常不把“采样分布对目标的影响”完整地用 REINFORCE 式梯度打回来。
    

这就是为什么 OPD 往往比 RL 稳、比 SFT 更抗 exposure bias，但又没有纯 RL 那么强的“直接优化长期回报”的能力。

---

## 6\. DPO 为什么看起来像监督学习，却又“秘密地”属于 RL 家族

DPO 是个很好的反例。  
DPO 论文明确说：它隐式优化的是与现有 RLHF 相同的 **KL-constrained reward maximization** 目标，但通过一个理论化偏好模型，把对应最优策略写成闭式，从而把原来的 RL 问题化成一个简单分类损失。论文原话就是：它优化“the same objective as existing RLHF algorithms”，并且最优策略可“extracted in closed form”。[arXiv+2arXiv+2](https://arxiv.org/pdf/2305.18290)

这件事非常有启发性：

-   **有些 RL 风格目标，在强假设下可以塌缩成 supervised-style 梯度。**
    
-   但这不是因为 RL 和 SFT 本来一样；
    
-   而是因为你对 reward 结构、参考策略和最优性条件做了足够强的解析假设，把 control 问题“解掉了”。
    

所以更准确地说：

> 不是所有方法的梯度都天然统一；而是有些特殊结构允许你把“控制项”解析吸收，退化成某种加权监督学习。

---

## 7\. 真正深刻的差别，到底是哪几条

### 第一条：你是在优化**条件分布**，还是在优化**占据分布**

-   pretrain/CPT/SFT：固定前缀分布上的 conditional fitting
    
-   RL：连“将来会遇到哪些前缀/状态”一起优化
    
-   OPD：数据上进入占据分布问题，更新上常只做条件投影
    

这是最根本的一刀。

### 第二条：梯度估计器是**直接反传**还是**score-function**

-   supervised：低方差、精确 backprop
    
-   RL：高方差、需要 baseline / advantage / critic
    
-   off-policy：还要再乘重要性权重，方差更糟  
    Off-policy actor-critic 一类工作正是因为普通 on-policy policy gradient 不能直接拿行为策略数据来更新目标策略，所以必须重写理论和估计器。[arXiv](https://arxiv.org/pdf/1205.4839)
    

### 第三条：你优化的是**真实目标**还是**局部代理目标**

-   SFT/CE：基本就是在优化自己写下的 empirical risk
    
-   PPO：优化的是 clipped surrogate，不是原始 return 本身
    
-   TRPO：优化的是带 KL 约束的局部近似问题  
    这决定了“梯度方向”本身是不是一个全局势函数的真实梯度场。[arXiv+1](https://arxiv.org/pdf/1707.06347)
    

### 第四条：优化几何是欧氏的，还是 KL/Fisher 的

-   交叉熵训练通常默认参数空间梯度
    
-   TRPO/PPO 更关心策略分布空间中的“别走太远”  
    TRPO 里平均 KL 约束和 Fisher 近似不是实现细节，而是**几何层面的不同问题定义**。[arXiv](https://arxiv.org/pdf/1502.05477)
    

---

## 8\. 最后压成一句最硬的总结

如果只从“目标函数长什么样”看，这些方法都能写成某种

$$
\mathbb E_{\tau\sim \mu_\theta}[C_\theta(\tau)]
$$

的形式。

但如果看“梯度到底是什么”，真正的分野是：

$$
\boxed{ \nabla J = \underbrace{\mathbb E[\nabla C_\theta]}_{\text{拟合/投影}} + \underbrace{\mathbb E[C_\theta \nabla \log \mu_\theta]}_{\text{控制/分布移动}} }
$$

-   **pretrain/CPT/SFT**：几乎只有第一项
    
-   **RL**：核心是第二项
    
-   **OPD**：理论上两项都有，工程上常偏第一项
    
-   **PPO/TRPO**：第二项还要放进 trust-region / KL 几何里做近端近似
    
-   **DPO**：在强结构假设下，把第二项“解析消掉”，回落成第一项主导的 supervised-like 更新
    

所以这些方法之间最深刻的区别，不是“监督 vs 强化”这么浅的一句话，而是：

> **它们是否在显式优化由模型自己诱导出来的数据分布，以及为此付出了怎样的梯度估计代价。**

你要的话，我下一条可以继续把这套分析再往前推一步，直接给你写成一份 **“大模型后训练统一梯度讲义”**：从 **MLE、policy gradient、PPO surrogate、DPO closed form、OPD semi-gradient** 一路推到同一张图里。

![](https://www.google.com/s2/favicons?domain=https://arxiv.org&sz=32)

来源

You: 

写成一份 “大模型后训练统一梯度讲义”：从 MLE、policy gradient、PPO surrogate、DPO closed form、OPD semi-gradient 一路推到同一张图里。

ChatGPT: 

我会把它整理成一份可直接拿去讲的讲义：先给统一母式，再分别推 MLE、policy gradient、PPO、DPO、OPD，最后收成一张“梯度来源对照图”。我会尽量只用原始论文/官方材料做依据，把哪些地方是精确梯度、哪些地方是 surrogate 或 semi-gradient 标清楚。

我已经把需要的主论文钉住了：TRPO、GAE、PPO、DPO、GKD/On-policy Distillation。接下来我会少讲“概念史”，多做“推导史”——把每种方法到底是在对哪一项求梯度、忽略了哪一项、近似了哪一项，完整摊开。

Thought for 1m 36s

下面我把它写成一份可直接讲的“统一梯度讲义”。核心目标不是把几种方法机械地并列，而是抓住一条主线：

$$
\boxed{ \text{所有后训练方法，都在回答两件事：} \quad \text{(1) 训练轨迹从哪来？} \quad \text{(2) 梯度是对轨迹内损失求导，还是对轨迹分布求导？} }
$$

PPO、DPO、GKD/OPD 的深刻差别，最终都落在这条线上。PPO 明确是优化一个局部 surrogate；DPO 把 KL-约束 RL 的最优策略闭式解代回去，变成一个静态偏好分类问题；GKD/On-policy Distillation 则使用学生 on-policy 生成的数据，但训练时不对采样过程反传，因此是典型的 semi-gradient。TRPO 提供了 trust-region 的几何背景，GAE 则提供了 advantage 估计这一层的偏差-方差折中。[arXiv+4arXiv+4arXiv+4](https://arxiv.org/pdf/1502.05477)

---

# 附录：大模型后训练统一梯度讲义

## 0\. 记号与总目标

设输入为 $x\sim \rho(x)$，输出序列为 $y=(y_1,\dots,y_T)$，模型策略为

$$
\pi_\theta(y\mid x)=\prod_{t=1}^{T}\pi_\theta(y_t\mid h_t), \qquad h_t=(x,y_{<t}).
$$

把所有方法统一写成：

$$
J(\theta) = \mathbb E_{x\sim \rho} \mathbb E_{\tau\sim \mu_\theta(\cdot\mid x)} \big[ C_\theta(x,\tau) \big],
$$

其中：

-   $\tau$ 是训练时真正落到的轨迹，通常就是输出序列 $y$；
    
-   $\mu_\theta(\tau\mid x)$ 是“训练轨迹分布”；
    
-   $C_\theta(x,\tau)$ 是“这条轨迹上的局部代价或收益”。
    

这个式子足够大，可以装下 MLE、policy gradient、PPO surrogate、DPO、OPD。后面所有区别都来自 $\mu_\theta$ 和 $C_\theta$ 的不同。

---

## 1\. 统一梯度母式：一切从“测度求导”开始

对

$$
J(\theta)=\int \mu_\theta(\tau\mid x)\,C_\theta(x,\tau)\,d\tau
$$

求导：

$$
\nabla_\theta J(\theta) = \int \nabla_\theta \mu_\theta(\tau\mid x)\,C_\theta(x,\tau)\,d\tau + \int \mu_\theta(\tau\mid x)\,\nabla_\theta C_\theta(x,\tau)\,d\tau.
$$

利用

$$
\nabla_\theta \mu_\theta = \mu_\theta \nabla_\theta \log \mu_\theta,
$$

得到最关键的统一式：

$$
\boxed{ \nabla_\theta J(\theta) = \underbrace{ \mathbb E_{\mu_\theta}\big[\nabla_\theta C_\theta(x,\tau)\big] }_{\text{轨迹内损失项 / prediction term}} + \underbrace{ \mathbb E_{\mu_\theta}\big[ C_\theta(x,\tau)\nabla_\theta \log \mu_\theta(\tau\mid x) \big] }_{\text{轨迹分布项 / distribution-move term}} }
$$

如果 $\mu_\theta$ 是自回归策略诱导的轨迹分布：

$$
\mu_\theta(\tau\mid x)=\prod_{t=1}^T \pi_\theta(y_t\mid h_t),
$$

那么

$$
\nabla_\theta \log \mu_\theta(\tau\mid x) = \sum_{t=1}^T \nabla_\theta \log \pi_\theta(y_t\mid h_t).
$$

于是

$$
\boxed{ \nabla_\theta J = \mathbb E[\nabla_\theta C_\theta] + \mathbb E\left[ C_\theta \sum_{t=1}^T \nabla_\theta \log \pi_\theta(y_t\mid h_t) \right] }
$$

这条式子就是整份讲义的“总图”。  
后面所有方法，本质上都可以理解成：**到底保留哪一项，忽略哪一项，近似哪一项，或者把哪一项解析掉。**

---

## 2\. MLE：只有“轨迹内损失项”，没有“轨迹分布项”

### 2.1 目标

给定固定数据分布 $(x,y^\*)\sim \mathcal D$，MLE/交叉熵目标：

$$
J_{\text{MLE}}(\theta) = - \mathbb E_{(x,y^\*)\sim \mathcal D} \sum_{t=1}^{T} \log \pi_\theta(y_t^\*\mid h_t^\*).
$$

这里训练轨迹来自数据，不来自模型，所以

$$
\mu_\theta(\tau\mid x)=\mathcal D(\tau\mid x), \qquad \nabla_\theta \log \mu_\theta(\tau\mid x)=0.
$$

于是统一梯度母式直接退化成

$$
\nabla_\theta J_{\text{MLE}} = - \mathbb E_{(x,y^\*)\sim \mathcal D} \sum_t \nabla_\theta \log \pi_\theta(y_t^\*\mid h_t^\*).
$$

### 2.2 解释

这说明 MLE 的本质不是“控制”，而是“拟合”：

-   你不改变训练会遇到哪些前缀；
    
-   你只在一个**固定前缀分布**上，拟合每一步的条件分布。
    

因此它是低方差、可全量反传、样本效率高的。自回归语言模型训练本身就是这种形式。[arXiv](https://arxiv.org/abs/2005.14165?utm_source=chatgpt.com)

### 2.3 一句话总结

$$
\boxed{ \text{MLE = 固定轨迹分布上的条件密度拟合} }
$$

---

## 3\. Policy Gradient：核心只剩“轨迹分布项”

### 3.1 从统一式出发

现在令轨迹由当前策略采样：

$$
\tau \sim \pi_\theta(\cdot\mid x),
$$

目标是最大化回报

$$
J_{\text{RL}}(\theta) = \mathbb E_{x\sim\rho,\;\tau\sim\pi_\theta}[R(x,\tau)].
$$

如果 $R(x,\tau)$ 不显含 $\theta$，那么

$$
\nabla_\theta C_\theta = 0,
$$

统一式变成

$$
\nabla_\theta J_{\text{RL}} = \mathbb E_{\tau\sim\pi_\theta} \left[ R(x,\tau)\nabla_\theta \log \pi_\theta(\tau\mid x) \right].
$$

再展开轨迹对数概率：

$$
\nabla_\theta J_{\text{RL}} = \mathbb E \left[ R(x,\tau)\sum_{t=1}^{T}\nabla_\theta \log \pi_\theta(y_t\mid h_t) \right].
$$

这就是 REINFORCE / score-function 梯度的核心形式。TRPO、PPO、actor-critic 都建立在这个骨架上。[arXiv+1](https://arxiv.org/pdf/1502.05477)

### 3.2 baseline 与 advantage

加入不改变期望梯度的 baseline $b(h_t)$ 后：

$$
\nabla_\theta J_{\text{RL}} = \mathbb E \left[ \sum_t \big(Q^\pi(h_t,y_t)-b(h_t)\big) \nabla_\theta \log \pi_\theta(y_t\mid h_t) \right].
$$

令 $b(h_t)=V^\pi(h_t)$，得到 advantage 形式：

$$
\boxed{ \nabla_\theta J_{\text{RL}} = \mathbb E \left[ \sum_t A^\pi(h_t,y_t)\, \nabla_\theta \log \pi_\theta(y_t\mid h_t) \right]. }
$$

### 3.3 GAE：把 advantage 估计这层做稳

GAE 使用 TD residual

$$
\delta_t^V = r_t + \gamma V(h_{t+1}) - V(h_t),
$$

再定义

$$
\hat A_t^{\text{GAE}(\gamma,\lambda)} = \sum_{l=0}^{\infty} (\gamma\lambda)^l \delta_{t+l}^V.
$$

于是实际更新常写成

$$
\hat g = \frac1N \sum_{n=1}^N \sum_t \hat A_{n,t} \nabla_\theta \log \pi_\theta(a_{n,t}\mid s_{n,t}).
$$

GAE 论文明确把它定位成 advantage 的偏差-方差折中：$\lambda$ 越小方差更低但偏差更大，$\lambda$ 越接近 1 越接近高方差低偏差的回报估计。[arXiv](https://arxiv.org/pdf/1506.02438)

### 3.4 一句话总结

$$
\boxed{ \text{Policy Gradient = 轨迹分布依赖 }\theta\text{，梯度主要来自“分布移动项”} }
$$

---

## 4\. PPO：不是原目标的精确梯度，而是“局部代理梯度”

### 4.1 先看 TRPO 的几何背景

TRPO 的核心思想是：不要直接沿普通 policy gradient 大步走，而是在新旧策略之间加入 trust region 约束：

$$
\max_\theta\; \mathbb E_{(s,a)\sim \pi_{\theta_{\text{old}}}} \left[ \frac{\pi_\theta(a\mid s)}{\pi_{\theta_{\text{old}}}(a\mid s)} \hat A(s,a) \right] \quad \text{s.t.}\quad \mathbb E_s\big[\mathrm{KL}(\pi_{\theta_{\text{old}}}\|\pi_\theta)\big]\le \delta.
$$

TRPO 论文给出的卖点就是在这种 KL 约束下获得近似单调改进，并指出它与 natural policy gradient/Fisher 几何密切相关。[arXiv](https://arxiv.org/pdf/1502.05477)

### 4.2 PPO 的 surrogate

PPO 保留了“旧策略采样 + 重要性比率修正”的骨架，但把硬约束换成了 clipped surrogate：

$$
r_t(\theta)=\frac{\pi_\theta(a_t\mid s_t)}{\pi_{\theta_{\text{old}}}(a_t\mid s_t)},
$$
 
$$
L^{\text{CLIP}}(\theta) = \mathbb E_t \Big[ \min\big( r_t(\theta)\hat A_t,\; \operatorname{clip}(r_t(\theta),1-\epsilon,1+\epsilon)\hat A_t \big) \Big].
$$

PPO 论文明确说它交替执行“采样数据”和“优化 surrogate objective”，并允许在同一批数据上做多个 minibatch epoch。[arXiv](https://arxiv.org/pdf/1707.06347)

### 4.3 梯度形式

PPO 实际用的是

$$
\nabla_\theta L^{\text{CLIP}}(\theta),
$$

而不是 $\nabla_\theta J_{\text{RL}}(\theta)$ 的原始精确形式。  
当 $r_t$ 处在裁剪区间内时，它近似就是

$$
\nabla_\theta \Big(r_t(\theta)\hat A_t\Big) = r_t(\theta)\hat A_t \nabla_\theta \log \pi_\theta(a_t\mid s_t).
$$

但一旦 $r_t$ 超出区间并且裁剪项被激活，梯度会被截断，防止策略更新过猛。

所以 PPO 的本质是：

$$
\boxed{ \text{score-function 梯度} \;+\; \text{old-policy importance ratio} \;+\; \text{trust-region风格裁剪} }
$$

### 4.4 深刻区别

PPO 和普通 supervised learning 的根本区别不是“损失长得不一样”，而是：

1.  它依赖旧策略采样的 occupancy measure；
    
2.  它优化的是 surrogate，不是原始 return；
    
3.  它把“策略分布几何”显式放进目标里。
    

这也是为什么 PPO 只能容忍“轻度 off-policy”：重要性比率和 clipping 可以修补局部失配，但不能把一个强 stale replay 的问题 magically 变成严格正确的 off-policy 学习。这个定位与 PPO 自己的设计目标是一致的。[arXiv+1](https://arxiv.org/pdf/1707.06347)

---

## 5\. DPO：把 KL-约束 RL 的最优策略闭式解掉

### 5.1 从 KL-约束 RL 开始

DPO 不是“和 RLHF 毫无关系的另一个损失”，而是从一个标准的 KL-约束 reward maximization 问题出发：

$$
\max_\pi\; \mathbb E_{x\sim\rho,\; y\sim\pi(\cdot\mid x)} \big[ r(x,y) \big] - \beta\,\mathrm{KL}\big(\pi(\cdot\mid x)\,\|\,\pi_{\text{ref}}(\cdot\mid x)\big).
$$

DPO 论文明确说，它隐式优化的是与现有 RLHF 相同的目标，也就是“reward maximization with a KL-divergence constraint”。[arXiv](https://arxiv.org/pdf/2305.18290)

### 5.2 闭式最优策略

这个问题的最优策略满足

$$
\pi^\*(y\mid x) \propto \pi_{\text{ref}}(y\mid x)\exp\!\left(\frac{1}{\beta}r(x,y)\right).
$$

等价地，

$$
r(x,y) = \beta \log \frac{\pi^\*(y\mid x)}{\pi_{\text{ref}}(y\mid x)} + \beta \log Z(x).
$$

DPO 论文把这个重参数化写得非常明确：奖励可以表示成参考策略比值的对数，再加一个只与 $x$ 有关的归一化项。[arXiv+1](https://arxiv.org/pdf/2305.18290)

### 5.3 Bradley–Terry 偏好模型

对偏好数据 $(x,y_w,y_l)$，采用 Bradley–Terry：

$$
P(y_w \succ y_l\mid x) = \sigma\big(r(x,y_w)-r(x,y_l)\big).
$$

代入上面的 reward reparameterization，归一化项 $Z(x)$ 抵消，得到

$$
P(y_w \succ y_l\mid x) = \sigma\left( \beta \log \frac{\pi_\theta(y_w\mid x)}{\pi_{\text{ref}}(y_w\mid x)} - \beta \log \frac{\pi_\theta(y_l\mid x)}{\pi_{\text{ref}}(y_l\mid x)} \right).
$$

于是 DPO 损失就是

$$
L_{\text{DPO}}(\theta) = - \mathbb E_{(x,y_w,y_l)\sim \mathcal D} \log \sigma\left( \beta \log \frac{\pi_\theta(y_w\mid x)}{\pi_{\text{ref}}(y_w\mid x)} - \beta \log \frac{\pi_\theta(y_l\mid x)}{\pi_{\text{ref}}(y_l\mid x)} \right).
$$

这正是 DPO 论文给出的闭式形式。[arXiv+1](https://arxiv.org/pdf/2305.18290)

### 5.4 梯度形式

记

$$
\Delta_\theta(x,y_w,y_l) = \beta \log \frac{\pi_\theta(y_w\mid x)}{\pi_{\text{ref}}(y_w\mid x)} - \beta \log \frac{\pi_\theta(y_l\mid x)}{\pi_{\text{ref}}(y_l\mid x)}.
$$

则

$$
L_{\text{DPO}}(\theta) = -\mathbb E \log \sigma(\Delta_\theta).
$$

求导：

$$
\nabla_\theta L_{\text{DPO}} = -\mathbb E\left[ (1-\sigma(\Delta_\theta)) \nabla_\theta \Delta_\theta \right].
$$

而

$$
\nabla_\theta \Delta_\theta = \beta\Big( \nabla_\theta \log \pi_\theta(y_w\mid x) - \nabla_\theta \log \pi_\theta(y_l\mid x) \Big).
$$

所以

$$
\boxed{ \nabla_\theta L_{\text{DPO}} = -\mathbb E\left[ \beta\,\sigma(-\Delta_\theta)\, \Big( \nabla_\theta \log \pi_\theta(y_w\mid x) - \nabla_\theta \log \pi_\theta(y_l\mid x) \Big) \right] }
$$

这和 DPO 论文附录里的梯度推导一致：它是一个**加权的正负样本对数概率差梯度**。[arXiv](https://arxiv.org/pdf/2305.18290)

### 5.5 为什么它“像监督学习”

因为 DPO 已经把原本 RL 中最难的“轨迹分布控制项”通过闭式最优策略关系解析掉了。  
于是训练时你不再需要 on-policy 采样，不再需要显式 reward model + PPO loop，而是在一个固定偏好数据集上做一个带参考模型对数比值的分类损失。DPO 论文也明确把它描述为“simple binary cross-entropy objective”。[arXiv](https://arxiv.org/pdf/2305.18290)

### 5.6 一句话总结

$$
\boxed{ \text{DPO = 先把 KL-约束 RL 的最优策略解析出来，再回到固定数据上的加权MLE/分类梯度} }
$$

---

## 6\. OPD / GKD：理论上有两项，工程上只保留一项

### 6.1 精确 on-policy distillation 目标

设教师为 $p_T$，学生为 $\pi_\theta$。  
on-policy distillation 的自然目标是：

$$
J_{\text{OPD}}(\theta) = \mathbb E_{x\sim\rho} \mathbb E_{y\sim \pi_\theta(\cdot\mid x)} \left[ \sum_{t=1}^{T} D\!\left( p_T(\cdot\mid h_t)\,\|\,\pi_\theta(\cdot\mid h_t) \right) \right].
$$

GKD/On-policy Distillation 论文明确把 on-policy loss 写成：对学生自己生成的序列，用教师在这些中间状态上的 token-level 分布做监督。[arXiv+1](https://arxiv.org/pdf/2306.13649)

### 6.2 如果严格求导，会发生什么

记

$$
D_t(\theta)=D\!\left(p_T(\cdot\mid h_t)\,\|\,\pi_\theta(\cdot\mid h_t)\right).
$$

那么统一母式告诉我们，精确梯度应为

$$
\nabla_\theta J_{\text{OPD}} = \mathbb E\left[\sum_t \nabla_\theta D_t(\theta)\right] + \mathbb E\left[ \left(\sum_t D_t(\theta)\right) \nabla_\theta \log \pi_\theta(y\mid x) \right].
$$

进一步展开第二项：

$$
\nabla_\theta \log \pi_\theta(y\mid x) = \sum_{s=1}^{T} \nabla_\theta \log \pi_\theta(y_s\mid h_s).
$$

所以

$$
\boxed{ \nabla_\theta J_{\text{OPD}} = \underbrace{ \mathbb E\left[\sum_t \nabla_\theta D_t\right] }_{\text{token-level distillation梯度}} + \underbrace{ \mathbb E\left[ \left(\sum_t D_t\right) \sum_s \nabla_\theta \log \pi_\theta(y_s\mid h_s) \right] }_{\text{轨迹分布score-function项}} }
$$

这表明：  
**严格说，OPD 不是纯监督问题。**  
只要样本来自学生自己，它就天然带有一个 RL 式的分布移动项。

### 6.3 GKD/OPD 实际怎么做：semi-gradient

但 GKD 论文明确写了：

> 在 on-policy KD 和 GKD 中，不对学生的采样分布反传梯度。[arXiv+1](https://arxiv.org/pdf/2306.13649)

这意味着实际算法采用的是

$$
\boxed{ \nabla_\theta J_{\text{OPD}}^{\text{semi}} \approx \mathbb E_{x,\; y\sim \text{stopgrad}(\pi_\theta)} \left[ \sum_t \nabla_\theta D_t(\theta) \right] }
$$

也就是：

-   数据是 on-policy 的；
    
-   梯度却按 supervised-style 算；
    
-   采样本身不参与反传。
    

这正是“semi-gradient”的标准味道。

### 6.4 和 supervised KD 的统一

GKD 还进一步给出一个统一目标：

$$
L_{\text{GKD}}(\theta) = (1-\lambda)\, \mathbb E_{(x,y)\sim \mathcal D} [D(p_T\|p_\theta)(y\mid x)] + \lambda\, \mathbb E_{x}\mathbb E_{y\sim p_\theta(\cdot\mid x)} [D(p_T\|p_\theta)(y\mid x)].
$$

其中：

-   $\lambda=0$：就是 supervised KD；
    
-   $\lambda=1$：就是 on-policy KD；
    
-   中间值：就是混合。
    

GKD 论文正是这样定义的。[arXiv](https://arxiv.org/pdf/2306.13649)

### 6.5 一句话总结

$$
\boxed{ \text{OPD/GKD = on-policy 数据分布 + supervised式半梯度} }
$$

---

## 7\. 现在把五种梯度放到“同一张图”里

下面这张“图”建议你直接记住：

```
统一目标：  
    J(θ) = E\_{τ ~ μ\_θ}\[ C\_θ(τ) \]  
  
统一梯度：  
    ∇J = E\[∇C\_θ\] + E\[C\_θ ∇ log μ\_θ\]  
  
                         ┌───────────────────────────────┐  
                         │  第一项：轨迹内损失项 E\[∇C\_θ\] │  
                         │  本质：固定样本上的拟合/投影   │  
                         └───────────────────────────────┘  
                                      │  
                ┌─────────────────────┼─────────────────────┐  
                │                     │                     │  
              MLE                  SFT / CPT            DPO  
    -Σ ∇ log π(y\*|h\*)      -Σ ∇ log π(y\*|h\*)   -w(x,yw,yl)\[∇logπ(yw)-∇logπ(yl)\]  
                │                     │                     │  
                └────────────── 固定数据分布 / 低方差 / 全反传 ───────────────┘  
  
  
                         ┌─────────────────────────────────────┐  
                         │ 第二项：轨迹分布项 E\[C\_θ ∇ log μ\_θ\] │  
                         │ 本质：控制 / 占据分布优化 / 高方差  │  
                         └─────────────────────────────────────┘  
                                      │  
                ┌─────────────────────┼─────────────────────┐  
                │                     │                     │  
         Policy Gradient            PPO                 精确OPD  
    Σ A\_t ∇logπ(a\_t|s\_t)    ∇ surrogate(r\_t,clip)   E\[Σ∇D\_t\] + E\[(ΣD\_t)∇logπ(y)\]  
                │                     │                     │  
                │                     │                     │  
                │             old-policy ratio +           理论上有RL项  
                │             trust region近似              但工程上常丢掉  
                │  
                └──────────────────── 高方差 / 依赖采样策略 ───────────────────┘  
  
  
                         ┌────────────────────────────────────┐  
                         │ OPD/GKD 实际训练：semi-gradient     │  
                         │ y ~ stopgrad(π\_θ), 只算 E\[Σ∇D\_t\]   │  
                         └────────────────────────────────────┘
```

---

## 8\. 从这张图里读出最深的区别

### 8.1 MLE / SFT / CPT

核心是：

$$
\mu_\theta \text{ 不依赖 } \theta.
$$

所以没有 occupancy measure 的问题，没有 exploration 的问题，也没有 policy lag 的问题。  
它们是在一个静态世界里拟合条件分布。

### 8.2 Policy Gradient / PPO

核心是：

$$
\mu_\theta = \pi_\theta.
$$

所以策略一更新，训练数据分布本身也变了。  
你不仅要算“在这个前缀上怎么改 token 概率”，还要面对“你以后会去到哪些前缀”这个更难的问题。  
PPO 只是在这个问题上加了一个近端 surrogate 和 trust-region 风格的稳定器。[arXiv+1](https://arxiv.org/pdf/1707.06347)

### 8.3 DPO

DPO 的厉害之处在于：  
它没有真的“解决了 RL 的所有困难”，而是把一个带 KL 的 preference RL 问题在强结构假设下解析重参数化掉了，于是训练时回到固定偏好数据上的 supervised-like 梯度。[arXiv+1](https://arxiv.org/pdf/2305.18290)

### 8.4 OPD / GKD

它是最“夹在中间”的：

-   数据层面：它承认推理时分布偏移，所以用 on-policy 样本；
    
-   梯度层面：它又不想承受 RL 式高方差，所以不对采样过程反传，只保留 token-level distillation 项。[arXiv+1](https://arxiv.org/pdf/2306.13649)
    

---

## 9\. 最后的总纲：一句话讲透五类方法

你可以把这几种方法压缩成下面这五句话：

$$
\boxed{ \text{MLE} = \text{固定数据分布上的全监督拟合} }
$$
 
$$
\boxed{ \text{Policy Gradient} = \text{当前策略诱导分布上的score-function控制} }
$$
 
$$
\boxed{ \text{PPO} = \text{带重要性比率与trust-region裁剪的局部policy gradient surrogate} }
$$
 
$$
\boxed{ \text{DPO} = \text{把KL-约束偏好RL闭式化后得到的加权偏好分类梯度} }
$$
 
$$
\boxed{ \text{OPD/GKD} = \text{on-policy采样 + 不穿过采样反传的semi-gradient蒸馏} }
$$

而整套统一框架真正最重要的一句话是：

$$
\boxed{ \text{大模型后训练方法的本质差别，不在“损失函数名字”，而在“是否对模型自己诱导的数据分布求导”。} }
$$



![](https://www.google.com/s2/favicons?domain=https://arxiv.org&sz=32)

来源

You: 

# ＧＲＰＯ的方案 case study

ChatGPT: 

我先把 **GRPO** 的原始定义和它在 DeepSeekMath/后续推理强化学习里的具体写法核对一下，再把它放回刚才那张统一梯度图里。重点会放在两件事：**它和 PPO / policy gradient / DPO / OPD 的“梯度来源差在哪”**，以及 **为什么它在可验证奖励、长推理里会有效**。

我已经把 GRPO 的关键差别钉住了：**它不是从 PPO 跳到另一个范式，而是“去 critic 的、组内相对优势估计的 PPO 家族成员”**。真正让它在推理任务里有效的点，不是名字里的“group”，而是它把“难学的 token 级 value function”换成了“同题多采样后的相对排序信号”，这对只有终局奖励、可验证答案的任务特别合适。

Thought for 2m 40s

可以把 **GRPO** 放回我们刚才那张“统一梯度图”里看：它**不是跳出了 policy gradient / PPO 这条线**，而是这条线上的一个很具体的分支——**critic-free、group-relative advantage 的 PPO 型方法**。DeepSeekMath 对它的定义非常明确：GRPO 是 PPO 的变体，去掉了 value model，用“同一题目下多条采样输出的组内得分”来估计 baseline；同时它仍然保留 PPO 式的 clipped surrogate 和 KL 正则。[arXiv+1](https://arxiv.org/html/2402.03300v3)

## 1\. 先把 GRPO 写进统一框架

对一个 prompt $x$，GRPO 先从旧策略 $\pi_{\text{old}}$ 采样一组输出

$$
y_1,\dots,y_G \sim \pi_{\text{old}}(\cdot\mid x),
$$

对每条输出打 reward $r_i$，再做组内标准化，最典型的 outcome 版本是

$$
\hat A_i = \frac{r_i-\bar r}{s_r+\varepsilon}, \qquad \bar r=\frac1G\sum_{j=1}^G r_j,
$$

然后把这条序列上的所有 token 都赋同一个 advantage；如果有过程监督，就把每一步的过程奖励做归一化后再往后累加到 token 上。DeepSeekMath 文中就是这么描述的：先按同一问题采样一组输出，再用组均值与组标准差做归一化；outcome supervision 把归一化后的最终 reward 赋给整条输出的全部 token，process supervision 则把后续步骤的归一化 reward 累加成 token advantage。[arXiv](https://arxiv.org/html/2402.03300v3)

把它写成一个“示意版”目标，大致就是：

$$
L_{\text{GRPO}}(\theta) \approx \mathbb E\left[ \frac1G\sum_{i=1}^G \sum_t \min\!\big( \rho_{i,t}(\theta)\hat A_{i,t}, \operatorname{clip}(\rho_{i,t}(\theta),1-\epsilon,1+\epsilon)\hat A_{i,t} \big) \right] - \beta\,D_{\mathrm{KL}}(\pi_\theta\|\pi_{\text{ref}}),
$$

其中

$$
\rho_{i,t}(\theta) = \frac{\pi_\theta(y_{i,t}\mid h_{i,t})}{\pi_{\text{old}}(y_{i,t}\mid h_{i,t})}.
$$

这不是我在发明新公式，而是把 DeepSeekMath 对 GRPO 的 verbal 定义和 PPO 的标准 surrogate 直接拼起来得到的“统一写法”：**PPO 的壳没变，变的是 advantage 的来源**。PPO 在 DeepSeekMath 里被表述为依赖 learned value function + GAE；GRPO 则用组内相对分数代替 critic，并把 KL 直接加在 loss 上。[arXiv](https://arxiv.org/html/2402.03300v3)

---

## 2\. 从梯度角度看，GRPO 和 PPO 的本质区别到底是什么

如果把 PPO 的梯度写成最抽象的样子，它是

$$
\nabla_\theta L_{\text{PPO}} \sim \mathbb E\Big[ w_t(\theta)\,\hat A_t\,\nabla_\theta \log \pi_\theta(a_t\mid s_t) \Big] -\beta\nabla_\theta \mathrm{KL},
$$

其中 $w_t(\theta)$ 来自 importance ratio 和 clipping，$\hat A_t$ 来自 critic/value model + GAE。DeepSeekMath 对 PPO 的总结正是：优势函数由 GAE 基于 learned value function 计算，而 value function 是与 policy 并行训练的。[arXiv](https://arxiv.org/html/2402.03300v3)

GRPO 只改了一件最关键的事：

$$
\hat A_t^{\text{PPO}} \quad\Longrightarrow\quad \hat A_{i,t}^{\text{GRPO}}
$$

也就是把“**critic 估计的优势**”换成“**同一 prompt 下多条 rollout 的相对优势**”。

所以在统一梯度图里，GRPO 的位置其实很清楚：

$$
\boxed{ \text{GRPO}=\text{PPO式 score-function 梯度} +\text{组内相对 baseline} -\text{显式 critic} }
$$

它仍然属于 **on-policy / near-on-policy 的 policy gradient 家族**，不是 DPO 那种“把 RL 问题闭式化后变成静态分类”的路线，也不是 OPD 那种“teacher logits 驱动的 semi-gradient 蒸馏”路线。[arXiv+2arXiv+2](https://arxiv.org/html/2402.03300v3)

---

## 3\. 它和上面几类方法的差别，可以压成四句话

### 和 PPO 的差别

**同属 policy gradient 家族，但 advantage 的估计器不一样。**  
PPO 用 critic/value model + GAE；GRPO 不训练 critic，而是用同题多采样后的组内相对 reward 当 baseline。DeepSeekMath 明确指出，PPO 里的 value model 通常和 policy 同量级，代价大；而在 LLM 里如果奖励通常只出现在最后一个 token，训练一个对每个 token 都准确的 value function 本身就很难。GRPO 正是针对这一点提出的。[arXiv](https://arxiv.org/html/2402.03300v3)

### 和 DPO 的差别

**GRPO 是在线 RL，DPO 是离线偏好优化。**  
DPO 的核心卖点就是：不用显式 reward model，也不用采样-更新的 RL 回路，而是在固定偏好对上做一个简单分类损失。GRPO 则相反：它必须在线采样当前策略的输出，再根据 verifier/reward 给出相对优势来更新策略。[arXiv+1](https://arxiv.org/abs/2305.18290?utm_source=chatgpt.com)

### 和 OPD / GKD 的差别

**GRPO 的信号是 scalar reward 的相对排序，OPD 的信号是 teacher 的 dense token distribution。**  
On-policy distillation 的定义是：学生在自己生成的轨迹上学习教师 logits；GKD 论文强调它是在 student-generated trajectories 上做 distillation。GRPO 没有 token-level teacher，它只知道“这一条 rollout 相对另外几条更好还是更差”。所以 OPD 更像 dense imitation，GRPO 更像 sparse-reward control。[arXiv+1](https://arxiv.org/abs/2306.13649?utm_source=chatgpt.com)

### 和 MLE / SFT / CPT 的差别

**GRPO 优化的是模型自己诱导出来的 rollout 分布，MLE/SFT/CPT 优化的是固定数据分布。**  
这也是 GRPO 能“搜索出训练集里没有的新解法”的根本原因：它不是在固定答案上模仿，而是在当前策略真实会走到的推理轨迹上，根据回报做提升。这个结论是从它的 on-policy 采样机制直接推出来的，DeepSeekMath 也正是按“采样一组输出—打分—再更新 policy”的循环来定义 GRPO。[arXiv](https://arxiv.org/html/2402.03300v3)

---

## 4\. 为什么像 GRPO 这样的方案会有效

我觉得最本质的原因有五个。

### 原因一：它把“难学的 critic”换成了“容易算的组内相对 baseline”

在 LLM 推理里，reward 经常是**终局给分**，甚至是二元正确/错误。DeepSeekMath 明确指出，这会让“训练一个对每个 token 都准确的 value function”变得困难；GRPO 用同题多采样的平均分做 baseline，直接绕开了这个难点。[arXiv](https://arxiv.org/html/2402.03300v3)

从梯度直觉上看，GRPO 其实是在做类似

$$
\sum_i (\text{本条奖励}-\text{同题平均奖励})\nabla \log \pi(y_i\mid x)
$$

的更新。  
这意味着模型学到的不是“绝对好不好”，而是“**在同一题的多个候选里，哪条比平均更值得增大概率**”。

这非常适合数学、代码、定理证明这类任务，因为“同一题不同尝试之间的相对优劣”比“跨题比较 reward 大小”更稳定。

### 原因二：它天然适配“可验证奖励”

GRPO 最成功的场景，恰好是 **verifiable rewards**：数学答案对不对、代码能不能过测试、证明能不能验过。DeepSeekMath 报告中，GRPO 用在 GSM8K/MATH 这类数学推理上取得了明显提升，而且只用了一部分数学 instruction 数据，RL 后在 in-domain 和 out-of-domain 数学任务上都提升了。[arXiv+1](https://arxiv.org/html/2402.03300v3)

原因很直接：  
在这类任务里，reward 不一定密，但**很可靠**。  
一旦同题采样里出现“有的对、有的错”，组内相对优势立刻就变成了强学习信号。

### 原因三：它和“比较式奖励”天然匹配

DeepSeekMath 明确写到，GRPO 的 group-relative advantage 与 reward model 的比较式本性是匹配的，因为 reward model 往往就是在“同一问题下比较不同输出”这样的数据上训练出来的。[arXiv](https://arxiv.org/html/2402.03300v3)

也就是说，GRPO 不是在强行把 reward model 当绝对标尺，而是顺着 reward model 的本性来用它：

-   同一题内比较，reward 更可信；
    
-   跨题比较，reward 标度往往更飘。
    

这就是为什么“组内归一化”不是个随手拍的 trick，而是和 reward supervision 的统计结构深度一致。

### 原因四：它保留了 RL 的“探索”能力

DPO、SFT 这种方法的上限经常受限于已有数据分布；GRPO 这类在线 RL 方法会真实采样当前策略的输出，因此有可能发现训练集里没有、但 verifier 会给高分的新推理轨迹。这个能力在数学和代码上尤其重要，因为“正确 reasoning path”通常不唯一。DeepSeekMath 的结果也体现了这一点：只在 GSM8K 和 MATH 的 chain-of-thought 数据上做 RL，却能带来更广泛的 benchmark 提升。[arXiv+1](https://arxiv.org/html/2402.03300v3)

### 原因五：最近理论开始解释“为什么没有 critic 也能成”

2026 年一篇理论工作把 GRPO 的 policy gradient 分析成一个 **U-statistic**，并给出了两个很强的结论：  
第一，GRPO 的梯度在统计上可以系统分析其 MSE 和有限样本误差；第二，它**渐近等价于一个“有 oracle value function 的 policy gradient 算法”**，并且还能导出关于最优 group size 的缩放规律。[arXiv+1](https://arxiv.org/abs/2603.01162)

这件事很重要，因为它说明：

-   GRPO 不是“碰巧 work 的工程黑魔法”；
    
-   它确实在用组采样，逼近一个本来需要 value function 才能拿到的好梯度。
    

当然，这个结论是**渐近**和理论条件下的，不等于说任意小 batch、任意 group size、任意任务都自动最优，但它已经解释了“为什么去 critic 之后仍然能学出东西”。[arXiv+1](https://arxiv.org/abs/2603.01162)

---

## 5\. 那为什么后面会冒出“各种 GRPO 变体”

因为原始 GRPO 很强，但也有非常明确的三个病灶。

### 病灶一：全组都错时，优势直接塌成 0

这就是最近很多工作说的 **learning cliff**。  
Scaf-GRPO 的动机写得非常直白：当模型面对超出当前能力的题时，所有尝试都失败，reward 全是 0，于是 advantage 也全是 0，这些题就对梯度“不可见”了。Scaf-GRPO 通过在训练停滞时注入分层提示，帮助模型跨过这个 cliff。[OpenReview](https://openreview.net/pdf?id=bOwVr0yr7r)

所以这类变体的本质不是“换 optimizer”，而是：

$$
\text{解决 } \hat A_i = 0 \text{ 的长期零梯度问题。}
$$

### 病灶二：on-policy 太贵，样本利用率不高

2025 年那篇 “Revisiting GRPO” 明确就是冲着这个问题来的：它把 GRPO 推到 off-policy 设置，结论是 on-policy 和 off-policy 版本都能带来 reward 提升，而且 off-policy 版在实验里经常优于或至少不差于 on-policy 版。[arXiv](https://arxiv.org/abs/2505.22257)

所以这类变体的本质是：

$$
\text{把 GRPO 从纯 on-policy 推向更高样本复用率的 regime。}
$$

### 病灶三：训练久了会 entropy collapse

2026 年关于 prompt augmentation 的工作指出，GRPO 这类 RL 后训练经常出现 policy entropy 单调下降，最后导致不稳定甚至 collapse，因此很多方法只能训很短的 horizon；他们用多模板 prompt augmentation 来增加 rollout diversity，从而在低熵 regime 下维持更稳定的训练。[arXiv](https://arxiv.org/html/2602.03190v1)

所以这类变体的本质是：

$$
\text{保住探索多样性，别让策略太快塌成单一路径。}
$$

---

## 6\. 用一句最硬的话总结 GRPO

在我们前面那套统一框架里，GRPO 最准确的位置是：

$$
\boxed{ \text{GRPO} = \text{PPO式近端策略优化} + \text{组内相对优势估计} - \text{显式 critic/value model} }
$$

它和 PPO 的本质区别，不是“从强化学习变成了别的东西”，而是：

$$
\boxed{ \text{把优势函数的来源，从 learned value baseline，换成了 same-prompt group baseline。} }
$$

它之所以有效，是因为在数学、代码、证明这类**终局奖励可靠、但 token 级 value 很难学**的任务里，这个替换非常对症；而最近的理论结果又说明，这种组相对梯度在统计上并不是瞎来的，它渐近上接近一个有 oracle value function 的 policy gradient。[arXiv+2arXiv+2](https://arxiv.org/html/2402.03300v3)

# **PPO / GRPO / DPO / OPD** 四者写成一张“**目标函数—梯度估计器—方差来源—适用任务**”的统一对照表。


| 方法                                    | 目标函数（示意）                                                                                                                                                                                                  | 梯度估计器                                                                                                                                    | 主要方差 / 不稳定来源                                                                                                                         | 最适合任务                                                                                                                  |
| ------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------- |
| **PPO**                               | $(\displaystyle L_{\text{PPO}}=\mathbb E_t\big[\min(r_t(\theta)\hat A_t,\operatorname{clip}(r_t(\theta),1-\epsilon,1+\epsilon)\hat A_t)\big])$                                                            | **clipped policy gradient**：本质是 score-function / importance-ratio 加权的策略梯度，通常配合 **critic + advantage/GAE** 来降方差；同一批新鲜样本可做多个 epoch。        | 1) rollout 采样噪声；<br>2) reward 噪声；<br>3) advantage / critic 估计误差；<br>4) old policy 与 current policy 的偏移过大时，importance ratio 变差。       | **在线 RL**、有标量 reward、允许持续采样的场景；例如通用 RLHF/RLAIF、长程控制、需要直接优化最终回报的任务。                                                     |
| **GRPO**                              | 仍是 **PPO 式 clipped surrogate**，但 advantage 改为 **group-relative**：对同一题采样 (G) 条输出，outcome 版常用 ($\hat A_i=(r_i-\text{mean}(r))/\text{std}(r)$)；process 版把后续步骤的归一化 step rewards 累加到 token advantage。          | **critic-free PPO-style gradient**：保留 PPO 的 ratio + clipping，但把 **critic/GAE** 换成 **组内相对 baseline**。本质仍是近端 policy gradient，只是优势估计器变了。    | 1) 同题多采样的组内方差；<br>2) 奖励稀疏时全组都错会导致梯度很弱；<br>3) group size 选取不当；<br>4) reward model / verifier 噪声。它比 PPO 少了 critic 方差，但更依赖“同题多候选的可比较性”。 | **数学、代码、证明、可验证推理** 最合适：终局 reward 较可靠，但 token-level value 很难学时，GRPO 往往比显式 critic 更省资源、更对症。DeepSeekMath 报告了它在数学推理上的明显提升。 |
| **DPO**                               | ($\displaystyle L_{\text{DPO}}=-\mathbb E\log \sigma\Big(\beta \log \frac{\pi_\theta(y_w\mid x)}{\pi_{\text{ref}}(y_w\mid x)}-\beta \log \frac{\pi_\theta(y_l\mid x)}{\pi_{\text{ref}}(y_l\mid x)}\Big)$) | **静态偏好数据上的加权对数概率差梯度**：(\nabla \log \pi(y_w)-\nabla \log \pi(y_l)) 乘上一个 logistic 权重；**不需要显式 reward model，也不需要训练时在线采样**。                   | 1) 偏好标签噪声；<br>2) pairwise 数据覆盖不足；<br>3) 训练分布与真实推理分布偏移；<br>4) reference / ($\beta$) 选择不当。它通常比 PPO 方差低很多，但探索能力弱。                       | **离线偏好对齐** 最合适：有高质量 chosen/rejected 数据，希望训练简单、稳定、便宜时；比如聊天风格、帮助性、无害性、总结偏好等。                                             |
| **OPD（GKD / On-Policy Distillation）** | on-policy 版典型写法：$\displaystyle L_{\text{OD}}(\theta)=\mathbb E_{x}\mathbb E_{y\sim p_S(\cdot\mid x)}[D(p_T\|p_S)(y\mid x)]$；\\GKD 还允许把固定数据与 student-generated data 按 ($\lambda$) 混合。                      | **semi-gradient token-level distillation**：学生先按自己策略生成轨迹，再在这些轨迹上模仿教师 token 分布；论文明确说**不对学生采样分布反传梯度**，因此它不是完整 RL 梯度，而是 on-policy 数据上的蒸馏半梯度。 | 1) 学生采样带来的轨迹波动；<br>2) 教师分布校准误差；<br>3) 仍有 on-policy 数据成本；<br>4) 因为不穿过采样反传，方差低于 RL，但会引入“忽略分布移动项”的偏差。                                   | **teacher-to-student transfer**、压缩、推理蒸馏、分布偏移明显的生成任务最合适；尤其适合“想让学生在自己真实会犯错的轨迹上学教师”，而不是只在固定演示数据上学。                        |

### 一眼看穿这四者

- **PPO**：直接优化 **reward**，梯度核心是 **policy gradient**。
- **GRPO**：还是优化 **reward**，但把 **critic-based advantage** 换成 **group-relative advantage**。
- **DPO**：不在线优化 reward，而是在**固定偏好数据**上优化一个与 KL-约束 RLHF 对应的闭式目标。
- **OPD**：不优化 reward，而是优化 **teacher imitation**；数据是 on-policy 的，但梯度通常不是完整 RL 梯度，而是 **stop-grad 的蒸馏半梯度**。

### 最短选择建议

- **有可靠标量 reward，且愿意在线采样**：先想 **PPO / GRPO**。
- **reward 主要来自“同题候选谁更好”或 verifier，且 critic 很难学**：优先 **GRPO**。
- **只有离线偏好对，不想跑复杂 RL 管线**：优先 **DPO**。
- **核心目的是把强教师能力迁到学生，尤其要解决 train-inference mismatch**：优先 **OPD**。



