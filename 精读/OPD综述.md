
https://arxiv.org/pdf/2604.00626v1 讲解这一篇OPD综述

下面我把这篇 **《A Survey of On-Policy Distillation for Large Language Models》** 当成一篇“综述论文”来讲，不是复述目录，而是帮你抓住它到底在重构什么问题、哪些地方讲得好、哪些地方要保留怀疑。先给结论：**这篇 survey 最重要的价值，不在于提出了新算法，而在于把一堆原本分散在 KD、RLHF、imitation learning、self-play 里的工作，统一改写成“学生在自己的 rollout 上学习”这一条主线。** 它把 OPD 从“某几个技巧”提升成了一个方法学框架。这个定位是清晰的，也是这篇综述真正的贡献。[arXiv+3arXiv+3arXiv+3](https://arxiv.org/html/2604.00626v1)
# summary
## 1\. 这篇综述到底在讲什么

作者想解决的不是“如何做蒸馏”这个泛问题，而是一个更窄、更硬的命题：**为什么传统 LLM distillation 大多是 off-policy，而 off-policy 在生成任务上会有结构性缺陷；以及 OPD 如何作为一个统一范式来修补这个缺陷。** 他们的核心判断是，传统蒸馏让学生只在静态老师数据上训练，但推理时学生要在自己的 prefix 上自回归生成，这就造成了训练分布和测试分布的不一致，也就是 exposure bias。作者把这件事直接接到 imitation learning 里的 DAgger 叙事上：训练如果只看专家状态，测试时一旦偏离，就会进入从未受监督的状态区；而 OPD 的关键是让学生在**自己访问到的状态**上得到反馈。[arXiv+2Proceedings of Machine Learning Research+2](https://arxiv.org/html/2604.00626v1)

这也是为什么这篇综述把 **DeepSeek-R1 风格的 reasoning distillation 明确归为 off-policy，而不是 OPD**。它特别强调：R1-style 蒸馏虽然强，但本质上仍是离线 teacher traces 上的 SFT，学生训练时并没有在自己的 rollout 上被老师纠偏。这个区分非常重要，因为很多人会把“有老师+有 reasoning trace”误当成 on-policy distillation；这篇 survey 在概念上把这个误区切开了。[arXiv+1](https://arxiv.org/pdf/2604.00626)

## 2\. 作者的主张，可以压成四条

第一条主张：**OPD 的核心不是 teacher-generated data，而是 student-generated trajectories + feedback。** 反馈可以是 logits、reward、pairwise preference，甚至 self-play 产生的自监督信号。[arXiv+1](https://arxiv.org/html/2604.00626v1)

第二条主张：**现有 OPD 方法虽然长得很不一样，但可以放进一个统一的框架里。** 这个统一框架的骨架是：用某种 behavioral policy 采样轨迹，再在这些轨迹上最小化某种 $f$\-divergence 或其 reward 化变体。作者用这个框架把 GKD、MiniLLM、DistiLLM 放到了一个连续设计空间里。[arXiv+3arXiv+3arXiv+3](https://arxiv.org/pdf/2604.00626)

第三条主张：**OPD 不是单一算法族，而是一个三维设计空间。** 作者用三条正交轴来组织文献：反馈信号、teacher access、loss granularity。Figure 2 这张 taxonomy 图是整篇 survey 的中心结构。[arXiv+1](https://arxiv.org/pdf/2604.00626)

第四条主张：**KD 与 RL 的边界正在消失。** 作者认为很多现代 reasoning distillation 方法，最终都会走向 “dense teacher supervision + sparse outcome reward” 的混合体，即先靠 KD 稳住学习，再用 RL/verification 打开探索空间。[arXiv+2arXiv+2](https://arxiv.org/pdf/2604.00626)

## 3\. 这篇综述最关键的数学主线

### 3.1 从经典 KD 到生成式 KD

作者先回到 Hinton 式蒸馏：让学生匹配老师的 soft targets。然后指出，这种经典 token-level KD 隐含一个很强的前提：**prefix 来自数据分布或老师分布，而不是学生自己的错误历史。** 这在分类里问题不大，但在 autoregressive generation 里会出大问题。[arXiv+1](https://arxiv.org/html/2604.00626v1)

接着他们区分了 token-level KD 和 sequence-level KD。Kim & Rush 式 sequence-level KD 已经比逐 token 匹配更接近生成目标，因为它让学生拟合整条老师输出序列；但作者强调，**它仍然是 off-policy**，因为学生训练时依然没有在自己的 prefix 上生成、再被纠错。[arXiv+1](https://arxiv.org/html/2604.00626v1)

### 3.2 OPD 的问题形式化：训练分布从 $d_D$ 变成 $d_{\pi_\theta}$

这篇 survey 在第 2.3 节把生成过程写成 MDP：状态是 token prefix，动作是下一个 token，转移是把新 token 接到 prefix 后面。于是 off-policy KD 的训练目标，本质是在数据分布 $d_D$ 下最小化 teacher-student divergence；而真正推理表现对应的是学生自己 induce 出来的状态分布 $d_{\pi_\theta}$。作者把 exposure bias 表述成 **$d_D \neq d_{\pi_\theta}$**。[arXiv+1](https://arxiv.org/html/2604.00626v1)

他们再借 DAgger 的经典结果解释为什么这很严重：如果只在专家分布上学，轨迹误差会随长度二次累积；而如果在 learner 自己访问到的状态上持续得到专家反馈，误差上界会变好。对 LLM 来说，这个叙事很直观，因为长 CoT、长代码生成、本来就是最容易被 early-token error 拖垮的场景。[arXiv+1](https://arxiv.org/html/2604.00626v1)

但这篇 survey 最值得肯定的一点，是它**没有把 DAgger 类比讲成“严格定理已经直接适用于 LLM”**。作者自己专门提醒：在 LLM 里，如果学生已经生成到一个非常离谱的 prefix，teacher 在这个 prefix 上的条件分布也可能不再可靠，因此“让学生逼近老师”未必还满足 DAgger 中“专家在任意状态都给可靠动作”的条件。这个保留是学术上负责的。[arXiv](https://arxiv.org/html/2604.00626v1)

### 3.3 统一的 $f$\-divergence 视角(\*)

作者的统一公式是：

$$
L_{\text{OPD}}(\theta)=\mathbb{E}_{y\sim \pi_{\text{mix}}}\left[\sum_t D_f\big(p_T(\cdot|x,y_{<t}),\,p_\theta(\cdot|x,y_{<t})\big)\right]
$$

这里最关键的不是公式本身，而是它把三件原本混在一起的设计决定拆开了：

1.  **谁来决定走到哪些状态**：$\pi_{\text{mix}}$
2.  **在这些状态上怎么比较老师和学生**：$D_f$
3.  **teacher / student 谁放在 divergence 的哪一侧**：forward KL 还是 reverse KL

这使得 GKD、MiniLLM、DistiLLM 不再像三种互不相干的方法，而像是同一设计空间里的不同点。[arXiv](https://arxiv.org/pdf/2604.00626)

作者对 forward KL / reverse KL 的解释也比较到位：forward KL 倾向 mode-covering，容易把概率摊到“模式之间的空白区”；reverse KL 倾向 mode-seeking，更像“选一条清晰路径”。他们把这件事画成了 Figure 1：forward KL 更容易保多样性，但也更可能在 generative setting 里带来“平均化/幻觉区”；reverse KL 更适合 reasoning 这类“给出一个连贯解答就够了”的任务。[arXiv](https://arxiv.org/pdf/2604.00626)

这和 MiniLLM 的核心选择直接对应：它把标准 forward KL 改成 reverse KL，并把优化转成 policy-gradient 形式。GKD 则更像一个通用壳子，允许不同的 mixture ratio 和 divergence；DistiLLM 试图在稳定性和 on-policy 信息之间折中，用 skewed KL 降低纯 RL 风格优化的方差与代价。[arXiv+3arXiv+3arXiv+3](https://arxiv.org/abs/2306.13649?utm_source=chatgpt.com)

## 4\. 这篇 survey 的 taxonomy，应该怎么读

Figure 2 其实就一句话：**把 OPD 拆成“反馈类型 × teacher可见性 × 损失粒度”三条轴。** 这比“按年份列方法名”有用得多。[arXiv](https://arxiv.org/pdf/2604.00626)

### 4.1 反馈信号：logit-based / outcome-based / self-play

-   **logit-based**：老师给 full distribution，监督最密，典型是 GKD、MiniLLM、DistiLLM。
-   **outcome-based**：不强迫逐 token 模仿，只对完整答案给 reward 或 verifier 分数，典型是 RLKD 一类。
-   **self-play**：不依赖更强外部老师，而是让模型与自己或历史版本博弈，典型是 SPIN、OPSD。[arXiv+1](https://arxiv.org/html/2604.00626v1)

这个划分很实用，因为它直接对应工程约束：你拿得到老师 logits 吗？你只有 API 吗？你甚至没有更强老师吗？这决定了你根本能不能用某类 OPD。[arXiv+1](https://arxiv.org/html/2604.00626v1)

### 4.2 teacher access：white-box / black-box / self-distillation

作者把“老师是什么”进一步拆成访问权限问题：

-   **white-box**：能读老师 logits，适合做精确 divergence matching。
-   **black-box**：只能拿老师输出文本，得靠 preference、adversarial、curriculum 等间接信号。
-   **self-distillation**：没有更强老师，只能用自身历史版本、dropout ensemble、或带 privileged info 的 teacher variant。[arXiv+1](https://arxiv.org/html/2604.00626v1)

这三分法有一个好处：它把“方法优劣”变成“信息带宽差异”。white-box 本质上信息量最大；black-box 信息量最少，但现实里常常更可用；self-distillation 则是在没有外部 teacher 的约束下追求自举。这个 framing 比单纯按 benchmark 排名更有解释力。[arXiv](https://arxiv.org/html/2604.00626v1)

### 4.3 granularity：token / sequence / hybrid

第三条轴是 loss 的时间分辨率：

-   **token-level**：每个位置都有局部监督，稳定、带宽高。
-   **sequence-level**：把整个 trajectory 当一个决策单位，更贴近最终生成质量，但优化方差更大。
-   **hybrid / adaptive**：在局部与全局之间动态切换。[arXiv+2arXiv+2](https://arxiv.org/pdf/2604.00626)

这个轴尤其适合理解为什么小模型和大模型常常不该用同一套 OPD。小模型更依赖 dense token-level guidance；规模更大的学生在有 verifier 时，更有条件用 sequence-level reward 去探索老师没写出来的解法。综述后面的 practical guideline 基本就是围绕这个判断展开的。[arXiv](https://arxiv.org/pdf/2604.00626)

## 5\. 逐类方法怎么抓重点

### 5.1 White-box token-level：GKD / DistiLLM 这一支

这一支的核心不是“让学生抄答案”，而是**让学生在自己的前缀上，看到老师对整个词表的局部判断**。GKD 是最像“范式定义”的工作：它把 on-policy rollout 和 KL/JSD 等 divergence 搭起来，明确说明 student sampling 是为了让训练状态覆盖学生自己的错误区。GKD 也是 ICLR 2024 正式会议论文，因此在这个谱系里算比较坚实的起点。[arXiv+1](https://arxiv.org/pdf/2306.13649?utm_source=chatgpt.com)

DistiLLM 的定位更工程一些：它希望保留 on-policy 信息的同时，减少纯 student-generated rollout 带来的高算力和高方差代价，所以原论文摘要里明确把自己描述为带有 **adaptive off-policy approach** 的 KD 框架。这里就出现了这篇 survey 的一个重要“口径扩张”：作者把 DistiLLM 也纳入 OPD 统一视角，因为它在统一公式下可以写成包含 student-generated outputs 的近邻点。这个纳入在“谱系分析”上可以理解，但在概念上确实让 **OPD 边界变得更宽、更模糊**。[arXiv+1](https://arxiv.org/abs/2402.03898)

### 5.2 White-box sequence-level：MiniLLM 这一支

MiniLLM 的关键不是“小模型”，而是它把 **reverse KL + on-policy optimization** 结合到了一起。survey 认为它是 sequence-level OPD 的基准性方法：因为一旦优化目标在学生分布上取期望，梯度就必须处理“学生既负责采样，又负责被优化”的耦合，MiniLLM 用 REINFORCE 把这件事写通了。[arXiv+1](https://arxiv.org/abs/2306.08543?utm_source=chatgpt.com)

从 reviewer 视角看，MiniLLM 的意义大于它的具体分数：它让大家看到“生成式蒸馏不是只能做 teacher-forcing cross-entropy”，而可以真的转成 trajectory-level optimization。但它也自然带来 policy gradient 的方差问题，所以后来很多方法——包括 survey 里列的 constrained / K-step / adaptive 类变体——本质都在修补这一点。[arXiv+1](https://arxiv.org/pdf/2604.00626)

### 5.3 Black-box / self-distillation：SPIN、OPSD 这一支

SPIN 代表的是“没有强老师也能 on-policy”的路线：模型用自己旧版本与人类参考对抗，自我提升。它原始目标不是“KD 压缩”，而是 self-play alignment，但这篇 survey 把它纳入 OPD，是因为它满足了最关键的操作学定义：**模型在自己的 rollout 上获得反馈并更新。** 这种纳入是有道理的。[arXiv+1](https://arxiv.org/abs/2401.01335?utm_source=chatgpt.com)

OPSD 则更接近你熟悉的“蒸馏”直觉：同一个模型的 teacher variant 拿到 privileged information，例如 ground-truth answer，再去监督 student 在自己 rollout 上的 token decisions。survey 把它视为 genuine on-policy reasoning distillation 的代表之一，这一点与 OPSD 原文摘要是一致的。[arXiv+1](https://arxiv.org/abs/2601.18734?utm_source=chatgpt.com)

## 6\. 为什么这篇综述把“reasoning distillation”单独拎出来

这是我认为它最贴近 2025–2026 现实的一节。原因很简单：**OPD 在开放式聊天场景中是一个“可选增强”，但在长链 reasoning 场景里，它越来越像“必要补丁”。** survey 的论据是，数学推理和代码这类任务的错误传播更强，静态 teacher traces 很难覆盖学生会犯出的组合性错误。[arXiv+1](https://arxiv.org/pdf/2604.00626)

但作者也没有简单说“on-policy 一定比 off-policy 强”。相反，他们用 DeepSeek-R1 作为一个反例式提醒：**高质量 off-policy distillation 依然可以非常强。** survey 直接指出，R1 的蒸馏本质上是经典 sequence-level KD at scale，没有 on-policy rollouts，但效果极其显著；因此真正的问题不是“off-policy 无用”，而是“off-policy 的 ceiling 在哪里、什么时候需要 on-policy 继续推”。这点非常重要。[arXiv+2arXiv+2](https://arxiv.org/pdf/2604.00626)

接着它给出的答案是：在 reasoning 上，最佳流程越来越像 **staged hybrid**——先靠高质量老师数据做 off-policy warm-up，再接 on-policy RL / OPD 去补 distribution gap。作者把 Qwen3 看作这种思路的产业化例子：多阶段训练、后续 RL、thinking budget 控制推理长度。[arXiv+2arXiv+2](https://arxiv.org/pdf/2604.00626)

## 7\. 这篇综述最有价值的地方

我认为有三点。

第一，它把 **“OPD 不是某种 loss，而是一种数据分布选择”** 讲清楚了。很多人一谈蒸馏，只会看 KL 的形式；这篇 survey 把真正的一阶问题改成了：训练时到底让学生在哪些 prefix 上接受监督。这个视角是对的。[arXiv+1](https://arxiv.org/html/2604.00626v1)

第二，它把 **white-box / black-box / self-distillation** 放到同一个坐标系里。以前这几类工作常被分别看成 KD、RLHF、self-play；这篇 survey 的好处是让你意识到它们都在回答同一个问题：怎样把 supervision 带到 learner 自己会走到的状态上。[arXiv+1](https://arxiv.org/html/2604.00626v1)

第三，它没有只讲算法，还讲了**工业决策逻辑**：什么时候先用便宜的 off-policy SFT，什么时候值得为 on-policy 支付“distillation tax”。这对工程人员是有实际价值的。[arXiv](https://arxiv.org/pdf/2604.00626)

## 8\. 但 reviewer 视角下，这篇综述也有几个要小心的地方

### 8.1 它的 taxonomy 很强，但边界有时被拉宽了

最典型就是 DistiLLM。原论文摘要明确把它说成含有 **adaptive off-policy approach** 的蒸馏框架；而这篇 survey 在统一公式下把它吸收到 OPD 主线里。这个处理在“连续谱系”意义上成立，但如果你把 OPD 理解成“student rollout 上在线受监督”的严格定义，那它会让边界变松。也就是说，这篇 survey 的统一框架有解释力，但带有一定“再诠释”色彩。[arXiv+1](https://arxiv.org/abs/2402.03898)

### 8.2 DAgger 类比是启发，不是直接可套的理论保证

作者自己已经承认这个问题：老师在学生极度偏移的 prefix 上未必校准，因而 DAgger 中“专家随处可问且回答可靠”的假设并不天然成立。也因此，文中从 $O(\epsilon T^2)$ 到 $O(\epsilon T)$ 的叙事，更适合当作理论直觉，而不是对真实 LLM OPD 的严格性能承诺。[arXiv+1](https://arxiv.org/html/2604.00626v1)

### 8.3 它对“实践建议”的口吻有时比证据更强

比如文中给出的 “distillation tax” 经验配比：60–70% 预算给 off-policy warm-up，20–30% 给 on-policy logit distillation，10% 给 reward-guided refinement。这种建议很实用，但它显然不是来自系统 scaling-law 验证；作者自己在 open problems 里又承认，**on-policy distillation 还没有相应的 scaling law**。所以这里更像经验法则，不该当成普适准则。[arXiv+2arXiv+2](https://arxiv.org/pdf/2604.00626)

### 8.4 它的大量证据来自非常新的 preprints，结论应视为“当前最优综合判断”，不是定论

Table 1 / Table 2 里收录了不少 2026 年方法，很多还只是 arXiv preprint。也就是说，这篇 survey 的覆盖很前沿，但稳定性天然较弱。它更像“领域地图的当前快照”，而不是经过多年收敛后的定型教材。[arXiv+2arXiv+2](https://arxiv.org/pdf/2604.00626)

### 8.5 它对“为什么 OPD 有效”的理论解释仍然不够闭合

这不是这篇 survey 独有的问题，而是整个领域的问题。作者提出 exposure bias、mode-seeking vs mode-covering、teacher calibration、KD+RL 混合等解释，但真正的机制层理论仍在形成。比如 2025 年 Cha 与 Cho 的工作把 generative KD 解释为 precision–recall trade-off；而 Chen 等人关于 on-policy data 缓解 forgetting 的研究，又从另一个角度支持“on-policy 数据本身”具有额外价值。换句话说，这篇 survey 更像把多种合理解释拼到一起，而不是证明了唯一机制。[arXiv+1](https://arxiv.org/abs/2505.13111?utm_source=chatgpt.com)

## 9\. 这篇 survey 在学术版图里怎么定位

和 2024 年几篇 broader KD survey 相比，这篇文章的创新不在“第一次讲 LLM distillation”，而在于**第一次把 OPD 单独抽成主角，并用 imitation learning + f-divergence + access constraints 的语言重组文献。** 所以它更像一篇“问题重命名 + 方法重排布”的综述，而不是一篇定义全新理论对象的论文。这个定位我认为是合理的。[arXiv+2arXiv+2](https://arxiv.org/abs/2402.13116?utm_source=chatgpt.com)

如果你问我它最重要的一句话是什么，我会说是：

**“OPD 不是在问怎样更像老师，而是在问怎样让学生在自己会犯错的位置也能学到东西。”**

这句话基本就是整篇 survey 的灵魂。[arXiv+1](https://arxiv.org/html/2604.00626v1)

## 10\. 你读这篇综述时，最该带走的认知

第一，**OPD 是训练分布问题，不只是损失函数问题。**  
第二，**reasoning 蒸馏的最佳实践很可能不是纯 off-policy，也不是纯 RL，而是 staged hybrid。**  
第三，**white-box logits、black-box rewards、self-play signals，本质上是在不同信息预算下近似“让学生在自己状态上学习”这件事。**  
第四，**这篇综述很值得读，但它给出的工程配方还远没有到“行业定律”的程度。** [arXiv+2arXiv+2](https://arxiv.org/pdf/2604.00626)

下一步最值得做的，不是继续泛读，而是直接把这篇 survey 的 **第 2 章统一公式** 和 **第 4/5/6 章代表方法** 拆开。我下一条可以继续给你做两件事中的一个：  
**一是把 GKD / MiniLLM / DistiLLM / SPIN / OPSD 画成一张 reviewer 级对照表；二是把 survey 第 2 章的公式推导逐行讲透。**

# survey 第 2 章的公式推导逐行讲透

ChatGPT: 

我先把第 2 章原文里的公式和上下文精确对齐，再按“定义—变形—为什么能这么写—它对应什么直觉”逐行拆。重点会放在 off-policy 到 on-policy 的目标变化、DAgger 联系、以及统一的 $f$\-divergence 框架。

Thought for 2m 51s

下面我按 **第 2 章原始编号**，把公式 **(1)–(15)** 全部拆开讲。  
我会区分两类内容：

1.  **论文原文明确写出的公式与结论**。
    
2.  **为了“逐行讲透”而补出的中间代数步骤**。这些补充步骤是标准 softmax / KL / policy gradient 推导，不是论文额外声称的新结论。
    

先统一记号。survey 在第 2 章里约定：小写 $p$ 表示 **token-level 条件分布**，大写 $P$ 表示 **sequence-level 分布**；在 exposure bias 的 MDP 形式化里，用 $\pi$ 表示策略。也就是说，$p_T(\cdot\mid x,y_{<t})$ 是老师在前缀 $y_{<t}$ 上的下一 token 分布，而 $P_T(y\mid x)$ 是老师对整条序列 $y$ 的概率。[arXiv+1](https://arxiv.org/pdf/2604.00626v1)

---

## 1\. §2.1：经典 KD 基础，从 softmax 到“高温极限下等价于 logit MSE”

### 1.1 公式 (1)：温度 softmax 到底在干什么

原文公式是

$$
p(y\mid x;\tau)=\frac{\exp(z_y/\tau)}{\sum_{y'\in V}\exp(z_{y'}/\tau)}.
$$

这里：

-   $z_y$ 是类别或 token $y$ 的 logit。
    
-   $\tau>0$ 是温度。
    
-   $|V|$ 是词表大小。[arXiv](https://arxiv.org/pdf/2604.00626v1)
    

你可以把它理解成：  
普通 softmax 是“谁 logit 大谁概率大”；而加入 $\tau$ 以后：

-   $\tau=1$ 时，就是普通 softmax。
    
-   $\tau>1$ 时，分布被“拉平”，老师不只告诉你 top-1，还暴露一堆次优 token 的相对关系。
    
-   $\tau<1$ 时，分布更尖锐。
    

所以温度 softmax 的作用，不是改变模型语义，而是把老师分布里的 **dark knowledge** 放大出来。survey 这一节就是沿着 Hinton 的经典 KD 叙事展开的。[arXiv+1](https://arxiv.org/pdf/2604.00626v1)

---

### 1.2 公式 (2)：KD 损失为什么写成 KL

原文写的是
$$
L_{\mathrm{KD}} = \tau^2 D_{\mathrm{KL}}\!\bigl(p_T(\cdot\mid x;\tau)\,\|\,p_\theta(\cdot\mid x;\tau)\bigr) = \tau^2\sum_{y\in V}p_T(y\mid x;\tau)\log\frac{p_T(y\mid x;\tau)}{p_\theta(y\mid x;\tau)}.
$$
这表示：学生去逼近老师的 softened distribution。前面的 $\tau^2$ 是作者特别强调的缩放因子，因为温度升高后，梯度量级会缩小到 $1/\tau^2$ 级别，所以乘回 $\tau^2$ 后，KD 项和普通 hard-label CE 项才处在可比尺度上。[arXiv](https://arxiv.org/pdf/2604.00626v1)
把这个式子稍微改写一下，更容易看清优化本质：

$$
L_{\mathrm{KD}} = \tau^2 \sum_y p_T(y)\log p_T(y) - \tau^2 \sum_y p_T(y)\log p_\theta(y).
$$
第一项只依赖老师，不依赖学生参数 $\theta$，因此对优化来说是常数。  
所以最小化 KL，本质上等价于最小化 soft target cross-entropy：

$$
L_{\mathrm{KD}} \equiv -\tau^2\sum_y p_T(y)\log p_\theta(y) \quad (+\text{const}).
$$

这一步非常重要，因为后面求梯度时，你只需要对第二项求导。

---

### 1.3 公式 (3)：对学生 logits 的梯度，逐行推

paper 直接给出

$$
\frac{\partial L_{\mathrm{KD}}}{\partial z_i^S} = \tau(p_i^S-p_i^T).
$$

下面把中间步骤补全。原文只给了结论，我这里把代数过程写出来。原式是：[arXiv](https://arxiv.org/pdf/2604.00626v1)

$$
L_{\mathrm{KD}} = -\tau^2\sum_j p_j^T \log p_j^S \quad (+\text{const}).
$$

对 $z_i^S$ 求导：
$$
\frac{\partial L_{\mathrm{KD}}}{\partial z_i^S} = -\tau^2\sum_j p_j^T \frac{\partial \log p_j^S}{\partial z_i^S}.
$$
而温度 softmax 满足

$$
p_j^S = \frac{\exp(z_j^S/\tau)}{\sum_k \exp(z_k^S/\tau)}.
$$

先对 $\log p_j^S$ 写开：

$$
\log p_j^S = \frac{z_j^S}{\tau} - \log\sum_k \exp(z_k^S/\tau).
$$
对 $z_i^S$ 求导：
$$
\frac{\partial \log p_j^S}{\partial z_i^S} = \frac{1}{\tau}\delta_{ij} - \frac{1}{\sum_k \exp(z_k^S/\tau)} \cdot \frac{\partial \sum_k \exp(z_k^S/\tau)}{\partial z_i^S}.
$$

继续化简第二项：

$$
\frac{\partial \sum_k \exp(z_k^S/\tau)}{\partial z_i^S} = \frac{1}{\tau}\exp(z_i^S/\tau).
$$

所以

$$
\frac{\partial \log p_j^S}{\partial z_i^S} = \frac{1}{\tau}\delta_{ij} - \frac{1}{\tau}\frac{\exp(z_i^S/\tau)}{\sum_k \exp(z_k^S/\tau)} = \frac{1}{\tau}(\delta_{ij}-p_i^S).
$$

代回去：

$$
\frac{\partial L_{\mathrm{KD}}}{\partial z_i^S} = -\tau^2\sum_j p_j^T \cdot \frac{1}{\tau}(\delta_{ij}-p_i^S).
$$

把 $\tau$ 提出来：

$$
\frac{\partial L_{\mathrm{KD}}}{\partial z_i^S} = -\tau \sum_j p_j^T(\delta_{ij}-p_i^S).
$$

拆开求和：

$$
\sum_j p_j^T\delta_{ij}=p_i^T,
$$

而

$$
\sum_j p_j^T p_i^S = p_i^S \sum_j p_j^T = p_i^S,
$$
因为老师分布求和为 1。于是：

$$
\frac{\partial L_{\mathrm{KD}}}{\partial z_i^S} = -\tau(p_i^T-p_i^S) = \tau(p_i^S-p_i^T).
$$

这就是原文公式 (3)。[arXiv](https://arxiv.org/pdf/2604.00626v1)

这个梯度的意义很直白：  
**==学生第 $i$ 个 token 概率如果比老师高，就往下拉；如果比老师低，就往上推。==**

---

### 1.4 公式 (4)：高温极限下，softmax 为什么近似线性

paper 继续写，当 $\tau\to\infty$ 时，

$$
\exp(z_i/\tau)\approx 1+\frac{z_i}{\tau},
$$

并在假设 logits 零均值 $\sum_j z_j=0$ 下得到

$$
p_i \approx \frac{1+z_i/\tau}{|V|+\sum_j z_j/\tau} = \frac{1}{|V|} + \frac{z_i}{|V|\tau}.
$$

survey 这里的关键假设就是 **高温近似 + 零均值 logits**。[arXiv](https://arxiv.org/pdf/2604.00626v1)

把中间步骤写完整：

先从 softmax 出发：

$$
p_i = \frac{\exp(z_i/\tau)}{\sum_j \exp(z_j/\tau)}.
$$

高温时，$\frac{z_i}{\tau}$ 很小，因此一阶泰勒展开：

$$
\exp(z_i/\tau) \approx 1+\frac{z_i}{\tau}.
$$

分母同理：

$$
\sum_j \exp(z_j/\tau) \approx \sum_j \left(1+\frac{z_j}{\tau}\right) = |V|+\frac{1}{\tau}\sum_j z_j.
$$

于是：

$$
p_i \approx \frac{1+z_i/\tau}{|V|+\sum_j z_j/\tau}.
$$

如果进一步用 survey 假设 $\sum_j z_j=0$，那么分母就变成 $|V|$，于是

$$
p_i \approx \frac{1+z_i/\tau}{|V|} = \frac{1}{|V|}+\frac{z_i}{|V|\tau}.
$$

这一步的含义是：  
当温度很高时，softmax 分布接近“均匀分布 + 一个与 logit 成正比的小扰动”。也就是说，概率差异被近似地线性化了。[arXiv](https://arxiv.org/pdf/2604.00626v1)

---

### 1.5 公式 (5)：为什么高温 KD 退化成 logit MSE

把公式 (4) 代回公式 (3)：

$$
p_i^S-p_i^T \approx \left(\frac{1}{|V|}+\frac{z_i^S}{|V|\tau}\right) - \left(\frac{1}{|V|}+\frac{z_i^T}{|V|\tau}\right) = \frac{z_i^S-z_i^T}{|V|\tau}.
$$

乘上公式 (3) 里的 $\tau$：

$$
\frac{\partial L_{\mathrm{KD}}}{\partial z_i^S} = \tau(p_i^S-p_i^T) \approx \tau\cdot \frac{z_i^S-z_i^T}{|V|\tau} = \frac{1}{|V|}(z_i^S-z_i^T).
$$

这正是 paper 的公式 (5)。[arXiv](https://arxiv.org/pdf/2604.00626v1)

然后你看一个二次损失：

$$
L_{\mathrm{MSE}} = \frac{1}{2|V|}\sum_i (z_i^S-z_i^T)^2.
$$

它对 $z_i^S$ 的梯度是：

$$
\frac{\partial L_{\mathrm{MSE}}}{\partial z_i^S} = \frac{1}{|V|}(z_i^S-z_i^T).
$$

这与上面的高温 KD 梯度一致。  
所以结论不是“KD 和 MSE 完全一样”，而是：

> **在高温极限下，它们对学生 logits 的梯度等价到一个常数尺度。**

这就是 survey 说的“经典 KD 在高温极限退化为 raw logits 的 MSE”。[arXiv](https://arxiv.org/pdf/2604.00626v1)

### 1.6 这一小节真正想说明什么

第 2.1 节的真正目的，不是回顾一个老知识点，而是埋下后文批判点：

-   经典 KD 的监督对象是 **固定前缀上的 token 分布**。
-   它默认输入前缀 $x$ 来自训练数据分布。
-   但自回归生成时，模型的前缀是自己一步步采样出来的。

所以经典 KD 虽然能学到“局部 token 概率结构”，却没有处理 **前缀分布会随学生错误而漂移** 这个核心问题。survey 在第 2.1 节末尾明确把这一点挑出来，为第 2.2 和 2.3 节铺路。[arXiv](https://arxiv.org/pdf/2604.00626v1)

---

## 2\. §2.2：token-level KD 与 sequence-level KD

### 2.1 公式 (6)：token-level KD

原文公式是
$$
L_{\mathrm{Token\text{-}KD}} = \mathbb{E}_{x,y\sim \mathcal D} \left[ \sum_{t=1}^{|y|} D_{\mathrm{KL}}\bigl( p_T(\cdot\mid x,y_{<t}) \;\|\; p_\theta(\cdot\mid x,y_{<t}) \bigr) \right]. \tag{6}
$$
这就是把经典 KD 套到自回归 LM 上：  
对数据集里的每个真实前缀 $y_{<t}$，让学生去匹配老师的下一 token 分布。[arXiv](https://arxiv.org/pdf/2604.00626v1)
如果把每一步 KL 展开：

$$
D_{\mathrm{KL}}(p_T\|p_\theta) = \sum_{v\in V} p_T(v\mid x,y_{<t}) \log \frac{p_T(v\mid x,y_{<t})}{p_\theta(v\mid x,y_{<t})}.
$$
于是整个损失就是
$$
L_{\mathrm{Token\text{-}KD}} = \mathbb{E}_{x,y\sim \mathcal D} \left[ \sum_{t=1}^{|y|} \sum_{v\in V} p_T(v\mid x,y_{<t}) \log \frac{p_T(v\mid x,y_{<t})}{p_\theta(v\mid x,y_{<t})} \right].
$$
注意它为什么 tractable：  
因为所有前缀 $y_{<t}$ 都来自数据集 $\mathcal D$，是 **静态、预先给定** 的。你不需要枚举学生可能产生的所有错误前缀。survey 随后马上指出，正因为它只在这些静态前缀上学习，所以它和真实生成目标并不完全一致。[arXiv](https://arxiv.org/pdf/2604.00626v1)

---

### 2.2 为什么公式 (6) 仍然有问题

问题不在“每一步 KL 不对”，而在“这些 KL 是在哪些状态上算的”。

公式 (6) 的前缀 $y_{<t}$ 都来自数据或 teacher-forcing 轨迹。  
但推理时真正喂给学生的是它自己生成的前缀 $\hat y_{<t}$。  
如果第 3 个 token 就错了，那么第 4 步看到的上下文已经不再是训练分布里的 $y_{<4}$，而是一个偏移前缀。

所以 token-level KD 优化的是
-   “在真实前缀上，下一 token 怎么选”，
但测试真正需要的是
-   “在**自己曾经选错过**的前缀上，接下来怎么纠正”。

这就是它与 global generative objective 不对齐的地方，survey 在公式 (6) 后明确说明了这一点。[arXiv](https://arxiv.org/pdf/2604.00626v1)

---

### 2.3 公式 (7)：sequence-level KD

为了贴近“整句生成”，Kim & Rush 把目标抬升到整条序列：

$$
L_{\mathrm{Seq\text{-}KD}} = D_{\mathrm{KL}}\bigl(P_T(y\mid x)\,\|\,P_\theta(y\mid x)\bigr) = \sum_{y\in \mathcal Y} P_T(y\mid x) \log \frac{P_T(y\mid x)}{P_\theta(y\mid x)}.
$$
- 这里 $\mathcal Y$ 是所有可能序列组成的空间。survey 明确指出，这个空间大小会随长度 $T$ 指数增长，达到 $|V|^T$，所以直接算这个求和不可行。[arXiv](https://arxiv.org/pdf/2604.00626v1)
这个式子的好处在于：  它不再是逐步独立地比对局部 token，而是把整个轨迹当一个随机对象来对齐。

进一步，序列概率会因链式法则分解为

$$
P_\theta(y\mid x) = \prod_{t=1}^{|y|} p_\theta(y_t\mid x,y_{<t}),
$$
老师也是一样：
$$
P_T(y\mid x) = \prod_{t=1}^{|y|} p_T(y_t\mid x,y_{<t}).
$$

所以 sequence-level KL 在概念上是“对整条轨迹分布做匹配”，比公式 (6) 更接近真正的生成任务。

---

### 2.4 公式 (8)：Dirac delta 近似

Kim & Rush 的关键近似是：  
老师序列分布 $P_T(y\mid x)$ 往往很尖，主要质量集中在最优或近最优序列上。于是把它近似成集中在 beam-search 输出 $\hat y$ 上的 Dirac delta：

$$
P_T(y\mid x) \approx \begin{cases} 1, & y=\hat y=\arg\max_{y'\in\mathcal Y}P_T(y'\mid x),\\ 0, & \text{otherwise}. \end{cases}
$$

这就是公式 (8)。[arXiv](https://arxiv.org/pdf/2604.00626v1)

这个近似的数学意义是：  
原本老师对整个序列空间分配概率，现在直接退化成“只关心老师最喜欢的那一条序列”。

所以 sequence-level KD 从“匹配老师整条分布”进一步简化为“拟合老师选出的伪标签序列”。

---

### 2.5 公式 (9)：为什么会变成 NLL

把公式 (8) 代入公式 (7)：

$$
L_{\mathrm{Seq\text{-}KD}} = \sum_{y\in\mathcal Y} P_T(y\mid x)\log\frac{P_T(y\mid x)}{P_\theta(y\mid x)}.
$$

由于只有 $y=\hat y$ 时 $P_T(y\mid x)=1$，其他都为 0，这个和式只剩一项：

$$
L_{\mathrm{Seq\text{-}KD}} \approx 1\cdot \log\frac{1}{P_\theta(\hat y\mid x)} = -\log P_\theta(\hat y\mid x).
$$

再对学生序列概率做链式分解：

$$
P_\theta(\hat y\mid x) = \prod_{t=1}^{|\hat y|} p_\theta(\hat y_t\mid x,\hat y_{<t}).
$$

取对数：

$$
\log P_\theta(\hat y\mid x) = \sum_{t=1}^{|\hat y|} \log p_\theta(\hat y_t\mid x,\hat y_{<t}).
$$

因此

$$
L_{\mathrm{Seq\text{-}Approx}} = -\sum_{t=1}^{|\hat y|} \log p_\theta(\hat y_t\mid x,\hat y_{<t}),
$$

这就是公式 (9)。[arXiv](https://arxiv.org/pdf/2604.00626v1)

所以 sequence-level KD 的近似版，本质上就是：

> **让学生对老师整句 decode 出来的序列做 teacher-forcing NLL。**

---

### 2.6 为什么 sequence-level KD 依然是 off-policy

这一点 survey 说得很关键。虽然监督目标从 token 提升到了 sequence，但训练时学生仍然是在老师序列 $\hat y$ 的前缀上做条件预测：

$$
p_\theta(\hat y_t\mid x,\hat y_{<t}).
$$

它从头到尾都没有在自己的前缀 $\tilde y_{<t}$ 上训练。  
因此：

-   它确实学到了 **老师偏好的整条轨迹结构**。
-   但它没有解决 **学生自己的 prefix drift**。

所以 paper 明确说：Sequence-Level KD 仍然是 off-policy。[arXiv](https://arxiv.org/pdf/2604.00626v1)

---

## 3\. §2.3：distribution mismatch 与 exposure bias

这一节是第 2 章的核心，因为 OPD 的全部必要性都从这里出来。

### 3.1 先把生成写成 MDP

survey 先把自回归生成形式化成一个 MDP：
-   状态空间 $S$：所有 token 前缀 $s_t=(x,y_{<t})$
-   动作空间 $A$：词表 $V$
-   转移：选出 token $y_t$ 后，进入新状态 $s_{t+1}=(x,y_{<t},y_t)$

这一步的本质，是把语言生成重新解释成 **序列决策问题**。只有这样，后面才能把 imitation learning / DAgger 的结论接进来。[arXiv](https://arxiv.org/pdf/2604.00626v1)

---

### 3.2 公式 (10)：训练目标为什么写成 $d_D$ 下的期望

原文写：

$$
L_{\mathrm{train}} = \mathbb E_{s\sim d_D} \bigl[ D_{\mathrm{KL}}(\pi^*(\cdot\mid s)\,\|\,\pi_\theta(\cdot\mid s)) \bigr].
$$

这里：

-   $\pi^*$ 是专家或老师策略。
-   $\pi_\theta$ 是学生策略。
-   $d_D(s)$ 是 **数据集策略下的状态访问分布**。[arXiv](https://arxiv.org/pdf/2604.00626v1)

这和前面的 token-level KD 是同一件事，只是写法换成了 MDP 语言：

-   数据集给你一堆“正常前缀”。
-   你只在这些前缀上，让学生模仿老师。

所以公式 (10) 其实就是：“在训练时学生看到的状态分布”上做 local imitation。

---

### 3.3 公式 (11)：测试目标为什么变了

原文接着写：

$$
L_{\mathrm{test}} = \mathbb E_{s\sim d_{\pi_\theta}} \bigl[ L_{\mathrm{task}}(s,\pi_\theta) \bigr].
$$

这里最大的变化在于：  
期望不再是对 $d_D$ 取，而是对 $d_{\pi_\theta}$ 取。也就是：

-   **训练时**状态来自数据集或老师轨迹。
-   **测试时**状态来自学生自己的 rollout。[arXiv](https://arxiv.org/pdf/2604.00626v1)

所以 exposure bias 的数学化表达，就是

$$
d_D(s)\neq d_{\pi_\theta}(s).
$$

这行式子才是第 2.3 节真正的“病根诊断”。survey 明确说，学生从没在 $d_{\pi_\theta}(s)\setminus d_D(s)$ 这些区域收到监督。[arXiv](https://arxiv.org/pdf/2604.00626v1)

---

### 3.4 为什么一个早期 token 错误会不断放大

这是公式 (10) 和 (11) 之间差异的直觉解释。

假设第 1 步前缀正确，到了第 2 步学生选错一个 token。  
那么第 3 步的状态就从

$$
(x,y_1,y_2)
$$

变成了

$$
(x,y_1,\hat y_2),
$$

而第二个前缀可能从未出现在训练数据中。  
此时模型实际上是在一个“陌生状态”里继续生成。  
由于训练时没被教过如何在这个陌生状态恢复，它更容易继续犯错，于是偏移进一步扩大。

这就是 survey 所说的 autoregressive compounding effect。对长链 reasoning 或长文本生成，这个问题会被 horizon $T$ 放大得尤其明显。[arXiv+1](https://arxiv.org/pdf/2604.00626v1)

---

### 3.5 公式 (12)：为什么会出现 $O(\epsilon T^2)$

survey 直接引用了 DAgger 分析给出的阶数量级：

$$
\mathbb E_{s\sim d_{\pi_\theta}} \left[ \sum_{t=1}^{T}\mathcal L(s_t) \right] \le O(\epsilon T^2).
$$

并说明如果改成在学生自己访问的状态上学习，可把累计误差从 $O(\epsilon T^2)$ 降到 $O(\epsilon T)$。[arXiv+2arXiv+2](https://arxiv.org/pdf/2604.00626v1)

这里 survey **没有给出完整定理证明**，只给了阶数结论。下面我给你一个标准直觉版推导，不把它冒充成原文完整证明。

设：
-   在专家分布下，每一步模仿错误概率不超过 $\epsilon$。
-   一旦在某步偏离专家轨迹，后续状态分布就可能开始漂移。

那么到第 $t$ 步之前，发生过至少一次错误的概率，粗略可以按并合上界写成

$$
\Pr(\text{前 } t-1 \text{ 步至少一次错}) \le (t-1)\epsilon.
$$

于是第 $t$ 步落在“坏状态”里的概率，至多与 $t\epsilon$ 同阶。  
若坏状态会带来 $O(1)$ 级别的额外损失，那么总损失大概是

$$
\sum_{t=1}^{T} O(t\epsilon) = O\!\left(\epsilon\sum_{t=1}^{T} t\right) = O(\epsilon T^2).
$$

这就是“二次累积”的来源：  
不是每一步都损失 $O(\epsilon)$，而是 **越往后，历史错误污染前缀的概率越大**。

---

### 3.6 OPD 为什么能把它降到 $O(\epsilon T)$

如果训练时你不再只看 $d_D$，而改成直接在学生自己诱导的状态分布 $d_{\pi_\theta}$ 上采样，那么学生会在那些“本来测试时才会遇到的错误前缀”上收到老师反馈。

也就是说，训练目标从

$$
\mathbb E_{s\sim d_D}[\cdots]
$$

变成

$$
\mathbb E_{s\sim d_{\pi_\theta}}[\cdots].
$$

这样每一步学习都发生在“真正会访问到的状态”上，误差不再像纯 behavior cloning 那样沿时间平方累积，而可以做到线性级别。这正是 survey 用来解释 OPD 的核心思想。[arXiv+2Proceedings of Machine Learning Research+2](https://arxiv.org/pdf/2604.00626v1)

---

### 3.7 这一节最重要的保留意见：LLM 里 DAgger 不能生搬硬套

survey 这里很谨慎，它专门提醒了一点：

DAgger 原始理论假设存在一个 **在任意状态都能提供正确动作的交互式专家**。  
但 LLM 的 white-box OPD 里，老师给的是

$$
p_T(y_t\mid \hat y_{<t}),
$$

也就是“条件在学生前缀 $\hat y_{<t}$ 上的老师分布”。  
如果这个前缀已经严重偏离自然语言分布，老师自己的条件分布也可能不再校准。[arXiv](https://arxiv.org/pdf/2604.00626v1)

所以这里不能说“LLM 里必然严格获得 DAgger 的 $O(\epsilon T)$ 保证”。  
更准确地说是：

-   DAgger 给了 OPD 一个**理论类比和动机**；
-   但在 LLM 中，这个类比受制于 **teacher calibration on off-manifold prefixes**。

这是第 2.3 节最容易被忽略、但最值得保留的学术边界。[arXiv+1](https://arxiv.org/pdf/2604.00626v1)

---

## 4\. §2.4：$f$\-divergence 框架

### 4.1 公式 (13)：为什么统一写成 $Q(x)f(P/Q)$

survey 的定义是

$$
D_f(P\|Q) = \int_{\mathcal X} Q(x)\, f\!\left(\frac{P(x)}{Q(x)}\right)\,dx = \mathbb E_{x\sim Q} \left[ f\!\left(\frac{P(x)}{Q(x)}\right) \right].
$$

其中 $f:(0,\infty)\to\mathbb R$ 是凸函数，且 $f(1)=0$。[arXiv](https://arxiv.org/pdf/2604.00626v1)

这个写法的好处在于：  
你不用一上来只看 KL，而是把很多分布差异度量都放进同一个模板里。  
在 OPD 里，survey 约定通常把

$$
P\equiv p_T,\qquad Q\equiv p_\theta.
$$

也就是老师分布和学生分布。[arXiv](https://arxiv.org/pdf/2604.00626v1)

---

### 4.2 Forward KL 是怎么从公式 (13) 里出来的

取

$$
f(u)=u\log u.
$$

代回去：

$$
D_f(P\|Q) = \int Q(x)\cdot \frac{P(x)}{Q(x)}\log\frac{P(x)}{Q(x)}\,dx.
$$

约掉 $Q(x)$：

$$
D_f(P\|Q) = \int P(x)\log\frac{P(x)}{Q(x)}\,dx = D_{\mathrm{KL}}(P\|Q).
$$

这就是 forward KL。survey 用它来解释 **mode-covering / zero-avoiding**：  
如果老师某处 $P(x)>0$，而学生 $Q(x)\approx 0$，惩罚会很大，所以学生会被迫在老师有质量的所有地方都分配一些概率。[arXiv+1](https://arxiv.org/pdf/2604.00626v1)

这对分类任务常常很好，但对生成式语言模型可能有副作用：  
当老师分布是多峰的，而学生容量不够时，覆盖所有峰会把概率撒到峰与峰之间，产生“平均化”甚至 hallucination 区域。survey 用 Figure 1 专门画了这个几何直觉。[arXiv+1](https://arxiv.org/pdf/2604.00626v1)

---

### 4.3 Reverse KL 怎么出来

取

$$
f(u)=-\log u.
$$

代入公式 (13)：

$$
D_f(P\|Q) = \int Q(x)\left[-\log\frac{P(x)}{Q(x)}\right]dx = \int Q(x)\log\frac{Q(x)}{P(x)}dx.
$$

于是

$$
D_f(P\|Q)=D_{\mathrm{KL}}(Q\|P).
$$

注意这里结果已经变成“反过来的 KL”了。  
这也是 survey 为什么在统一目标里刻意写 $D_f(P,Q)$ 而不直接写 $D_f(P\|Q)$ 的原因：  
不同方法会把 teacher 和 student 放在不同位置。[arXiv](https://arxiv.org/pdf/2604.00626v1)

reverse KL 的几何倾向是 **mode-seeking / zero-forcing**：

-   如果学生在某个老师几乎不给质量的位置放了概率，惩罚很大。
    
-   所以学生更倾向集中到老师支持集中的一两个主要峰上，而不是覆盖所有峰。
    

对开放式生成，这往往意味着“生成一个连贯答案”优先于“试图同时照顾多个可能答案”。这也是 MiniLLM 把 forward KL 改成 reverse KL 的理论动机。[arXiv+1](https://arxiv.org/pdf/2604.00626v1)

---

### 4.4 JSD 与 TVD 在这里扮演什么角色

survey 还列了 JSD 和 TVD：

-   JSD 通过对称地比较 $P$ 和 $Q$ 到混合分布 $M=\frac12(P+Q)$，得到更稳定、上界有限的梯度场。
    
-   TVD 更像“绝对概率差”的 robust 距离，但在神经网络优化中会遇到可导性问题。[arXiv](https://arxiv.org/pdf/2604.00626v1)
    

这两者在第 2.4 节的作用，不是马上拿来大规模推导，而是告诉你：

> OPD 不是“选 KL 还是不选 KL”这么简单，而是“你到底想让学生呈现哪种几何偏好”。

---

## 5\. §2.5：现代 OPD 的统一目标

### 5.1 公式 (14)：统一目标的结构

survey 给出的统一目标是

$$
L_{\mathrm{OPD}}(\theta) = \mathbb E_{y\sim \pi_{\mathrm{mix}}} \left[ \sum_{t=1}^{|y|} D_f\bigl( p_T(\cdot\mid x,y_{<t}), p_\theta(\cdot\mid x,y_{<t}) \bigr) \right].
$$

这个式子非常重要，因为它把现代 OPD 拆成了三个互相独立的设计维度：[arXiv](https://arxiv.org/pdf/2604.00626v1)

1.  **采样分布 $\pi_{\mathrm{mix}}$**  
    决定你在哪些前缀上训练。
    
2.  **散度 $D_f$**  
    决定你用什么几何方式比较 teacher / student。
    
3.  **参数顺序与目标分布**  
    决定是 teacher-first 还是 student-first，是否对目标做 skew / mixture 改写。
    

从这个角度看，很多方法不是“完全不同的招”，而是在这个三维空间里的不同点。

---

### 5.2 为什么公式 (14) 能统一前面的东西

你把它特殊化一下，就能看清：

#### 情况 A：退回传统 token-level KD

如果训练前缀来自数据集 $\mathcal D$，那本质上就是

$$
\pi_{\mathrm{mix}} = d_D,
$$

再取

$$
D_f = D_{\mathrm{KL}}(p_T\|p_\theta),
$$

你就回到了公式 (6) 那种 off-policy token-level KD。

#### 情况 B：纯 on-policy GKD

如果学生自己采样序列，即

$$
\pi_{\mathrm{mix}} = p_\theta,
$$

再选某种 divergence，例如 forward KL、reverse KL 或 JSD，那么你就得到 white-box on-policy distillation 的一大类目标。survey 明确说 GKD 允许不同 divergence，并通过 mixture 系数控制 dataset / student 之间的插值；当 $\lambda\to 1$ 时就是纯 on-policy。[arXiv+1](https://arxiv.org/pdf/2604.00626v1)

#### 情况 C：MiniLLM

MiniLLM 选的是 reverse KL，并引入 teacher-mixed 采样来缓解问题；survey 写的是 $\pi_{\mathrm{mix}}=(1-\alpha)p_\theta+\alpha p_T$，其中实验里给了 $\alpha=0.2$ 的 teacher mixing。[arXiv+1](https://arxiv.org/pdf/2604.00626v1)

#### 情况 D：DistiLLM

DistiLLM 保持学生生成输出，但把标准 KL 的目标改成了 skewed mixture，从而兼顾 tractability 与稳定性。survey 把它也放进公式 (14) 的统一视角里。[arXiv+1](https://arxiv.org/pdf/2604.00626v1)

---

## 6\. 公式 (15)：MiniLLM 的 policy-gradient 形式，逐步推出来

这一条是第 2 章最“容易一眼看过去、但不容易真正吃透”的公式。

survey 写的是：对 reverse KL，定义 reward-to-go

$$
R_t = \sum_{t'=t}^{|y|} \log \frac{ p_T(y_{t'}\mid y_{<t'}) }{ p_\theta(y_{t'}\mid y_{<t'}) },
$$

则梯度为

$$
\nabla_\theta L_{\mathrm{MiniLLM}} = - \mathbb E_{y\sim p_\theta} \left[ \sum_{t=1}^{|y|} (R_t-1)\nabla_\theta \log p_\theta(y_t\mid y_{<t}) \right].
$$

这就是 survey 的公式 (15)。[arXiv](https://arxiv.org/pdf/2604.00626v1)

下面从 reverse KL 原目标把它推出来。

---

### 6.1 从 sequence-level reverse KL 出发

先定义整条序列上的 reverse KL 目标：

$$
L(\theta) = D_{\mathrm{KL}}(P_\theta\|P_T) = \sum_y P_\theta(y)\log\frac{P_\theta(y)}{P_T(y)}.
$$

写成期望：

$$
L(\theta) = \mathbb E_{y\sim P_\theta} \left[ \log P_\theta(y)-\log P_T(y) \right].
$$

注意这里麻烦的地方是：  
$P_\theta$ 同时出现在

-   外层采样分布里，
    
-   内层 $\log P_\theta(y)$ 里。
    

这就是为什么不能像普通 forward KL 那样直接做 supervised CE，而要上 score-function / REINFORCE。

---

### 6.2 先直接对求和式求导

从

$$
L(\theta)=\sum_y P_\theta(y)\Bigl(\log P_\theta(y)-\log P_T(y)\Bigr)
$$

开始求导：

$$
\nabla_\theta L = \sum_y \nabla_\theta P_\theta(y) \Bigl(\log P_\theta(y)-\log P_T(y)\Bigr) + \sum_y P_\theta(y)\nabla_\theta \log P_\theta(y).
$$

第二项可以先化简：

$$
\sum_y P_\theta(y)\nabla_\theta \log P_\theta(y) = \sum_y \nabla_\theta P_\theta(y) = \nabla_\theta \sum_y P_\theta(y) = \nabla_\theta 1 = 0.
$$

更方便的写法是把两项合并成标准 score-function 形式。利用

$$
\nabla_\theta P_\theta(y)=P_\theta(y)\nabla_\theta \log P_\theta(y),
$$

得到

$$
\nabla_\theta L = \sum_y P_\theta(y)\nabla_\theta \log P_\theta(y) \Bigl(\log P_\theta(y)-\log P_T(y)+1\Bigr).
$$

于是

$$
\nabla_\theta L = \mathbb E_{y\sim P_\theta} \left[ \Bigl(\log P_\theta(y)-\log P_T(y)+1\Bigr) \nabla_\theta \log P_\theta(y) \right].
$$

再把括号变成“老师对学生的对数比”：

$$
\log P_\theta(y)-\log P_T(y)+1 = -\Bigl(\log \frac{P_T(y)}{P_\theta(y)}-1\Bigr).
$$

所以

$$
\nabla_\theta L = - \mathbb E_{y\sim P_\theta} \left[ \Bigl(\log \frac{P_T(y)}{P_\theta(y)}-1\Bigr) \nabla_\theta \log P_\theta(y) \right].
$$

这已经和公式 (15) 很接近了。

---

### 6.3 把整条序列对数比拆成逐 token 累加

利用自回归分解：

$$
P_\theta(y)=\prod_{t=1}^{|y|}p_\theta(y_t\mid y_{<t}),
$$
 
$$
P_T(y)=\prod_{t=1}^{|y|}p_T(y_t\mid y_{<t}).
$$

因此

$$
\log \frac{P_T(y)}{P_\theta(y)} = \sum_{t=1}^{|y|} \log \frac{p_T(y_t\mid y_{<t})}{p_\theta(y_t\mid y_{<t})}.
$$

定义单步 reward：

$$
r_t = \log \frac{p_T(y_t\mid y_{<t})}{p_\theta(y_t\mid y_{<t})}.
$$

那么

$$
\log \frac{P_T(y)}{P_\theta(y)} = \sum_{t=1}^{|y|} r_t.
$$

同时，

$$
\nabla_\theta \log P_\theta(y) = \sum_{t=1}^{|y|} \nabla_\theta \log p_\theta(y_t\mid y_{<t}).
$$

代回去：

$$
\nabla_\theta L = - \mathbb E_{y\sim P_\theta} \left[ \left(\sum_{t=1}^{|y|}r_t-1\right) \left(\sum_{t=1}^{|y|}\nabla_\theta \log p_\theta(y_t\mid y_{<t})\right) \right].
$$

---

### 6.4 为什么能从“全序列 return”变成 “reward-to-go”

现在还没到 survey 的公式 (15)，因为现在每个时刻的梯度前都乘着整条序列总 return。  
标准 policy gradient 的因果性告诉我们：第 $t$ 步动作的梯度，不应该承担已经发生在 $t$ 之前的奖励项。

所以把总和按因果关系改写成 reward-to-go：

$$
R_t=\sum_{t'=t}^{|y|} r_{t'}.
$$

于是梯度写成

$$
\nabla_\theta L = - \mathbb E_{y\sim P_\theta} \left[ \sum_{t=1}^{|y|} (R_t-1)\nabla_\theta \log p_\theta(y_t\mid y_{<t}) \right].
$$

这就是公式 (15)。[arXiv+1](https://arxiv.org/pdf/2604.00626v1)

这里的 $-1$ 可以看成从前面导数里自然出来的 baseline 项；它来自对 $P_\theta \log P_\theta$ 求导时多出的那个 $+1$。

---

### 6.5 公式 (15) 的直觉意义

这个式子告诉你：

-   如果某个后缀从老师视角看“比学生自己更合理”，那么  
    $R_t$ 大，更新会增大当前动作的概率。
    
-   如果学生在某些 token 上给了远高于老师的概率，那么  
    $\log \frac{p_T}{p_\theta}$ 为负，更新会把这些动作压下去。
    

所以 reverse KL 的 REINFORCE 形式，本质是在做：

> **把老师的 log-prob 当成奖励，用学生自己的 rollout 来优化。**

这也是 MiniLLM 与传统 KD 的根本分界：  
传统 KD 在固定前缀上做解析梯度；MiniLLM 则因为目标是 reverse KL，必须处理“学生既负责采样，又负责被评估”这一耦合。[arXiv+1](https://arxiv.org/abs/2306.08543)

---

### 6.6 为什么 MiniLLM 会有高方差问题

从公式 (15) 你一眼就能看出来：

-   梯度是对 $y\sim p_\theta$ 的采样期望。
    
-   前面乘的是一串累积 return $R_t$。
    
-   序列越长，return 波动越大。
    

所以它天然有 policy gradient 的高方差问题。survey 也正是顺着这一点引出 DistiLLM：  
DistiLLM 想保留 on-policy 信息，但又不想完全承受 reverse-KL + RL 的高方差代价，于是提出 skewed KL 目标。[arXiv+1](https://arxiv.org/pdf/2604.00626v1)

---

## 7\. 你把第 2 章读完后，真正应该抓住的五件事

第一，**公式 (1)–(5)** 的目标，是说明经典 KD 在高温下近似成 logit MSE。  
这解释了它为什么擅长“传递局部概率结构”，但也说明它还是一个静态前缀上的局部匹配器。[arXiv](https://arxiv.org/pdf/2604.00626v1)

第二，**公式 (6)–(9)** 的重点，不在于 token-level 和 sequence-level 谁更“高级”，而在于它们虽然监督粒度不同，但都还没有跳出 off-policy。因为训练前缀仍不是学生自己生成的。[arXiv+1](https://arxiv.org/pdf/2604.00626v1)

第三，**公式 (10)–(12)** 才是 OPD 的理论心脏：问题不是单步 KL，而是训练分布 $d_D$ 与测试分布 $d_{\pi_\theta}$ 不一致。[arXiv+1](https://arxiv.org/pdf/2604.00626v1)

第四，**公式 (13)** 告诉你：OPD 不是“只是在 KL 上做小修小补”，而是在一个更大的 $f$\-divergence 设计空间里选几何偏好。forward KL 偏 mode-covering，reverse KL 偏 mode-seeking。[arXiv+1](https://arxiv.org/pdf/2604.00626v1)

第五，**公式 (14)–(15)** 说明现代方法的差别，本质上是：

-   在哪些轨迹上学；
    
-   用什么 divergence 学；
    
-   teacher 和 student 分别放在什么位置。[arXiv+3arXiv+3arXiv+3](https://arxiv.org/pdf/2604.00626v1)
    

---

你下一步最值得做的是二选一：  
我可以继续把 **公式 (14) 如何一一落到 GKD / MiniLLM / DistiLLM** 做成“统一框架对照推导”，或者把 **第 2 章全部改写成黑板式推导版**，也就是每个等号单独一行、不省略任何代数步骤。


公式 (14) 如何一一落到 把 第 2 章全部改写成黑板式推导版
# GKD / MiniLLM / DistiLLM 做成“统一框架对照推导”
ChatGPT: 

我先把第 2 章的原始公式、GKD / MiniLLM / DistiLLM 各自的原论文目标函数对齐起来，然后给你两部分：先做“统一框架落点图”，再给“黑板式逐行推导版”。这次我会尽量把每个方法到底改了哪一维——采样分布、散度、还是目标分布——讲清楚。

Thought for 3m 28s

下面我分成两部分来做：

第一部分，把 survey 的公式 (14) 精确落到 **GKD / MiniLLM / DistiLLM**，说明三者分别改了哪一维。  
第二部分，把 **第 2 章公式 (1)–(15)** 全部改写成“黑板式推导版”：每个等号单独成行，中间不跳代数步骤；其中凡是论文只给结论、没有写出的中间代数，我会用标准 KL / softmax / policy-gradient 公式补出来，但不会把这些补充步骤说成论文自己的新结论。survey 原始公式 (1)–(15) 与方法定位见第 2 章相关页；GKD、MiniLLM、DistiLLM 的原始目标与训练机制分别见对应原论文。[arXiv+5arXiv+5arXiv+5](https://arxiv.org/pdf/2604.00626v1)

## 一、统一 GKD / MiniLLM / DistiLLM

survey 的统一目标是

$$
L_{\mathrm{OPD}}(\theta) = \mathbb E_{y\sim \pi_{\mathrm{mix}}} \left[ \sum_{t=1}^{|y|} D_f\bigl( p_T(\cdot\mid x,y_{<t}), p_\theta(\cdot\mid x,y_{<t}) \bigr) \right].
$$

它把现代 OPD 分成三件事：

$$
\text{方法} = (\pi_{\mathrm{mix}},\, D_f,\, \text{argument ordering / target distribution}).
$$

也就是：

$$
\text{在哪些轨迹上训练} + \text{用什么散度比较 teacher / student} + \text{散度内部到底比较谁对谁，目标是否被改写}.
$$

这正是 survey 在第 2.5 节给出的统一视角。[arXiv+1](https://arxiv.org/pdf/2604.00626v1)

### 1\. GKD：主要改的是采样分布 $\pi_{mix}$

GKD 原论文先定义了对一条序列 $y$ 的 token-level discrepancy：

$$
D(p_T\|p_\theta)(y\mid x) := \frac{1}{L_y} \sum_{n=1}^{L_y} D\!\left( p_T(\cdot\mid y_{<n},x) \;\|\; p_\theta(\cdot\mid y_{<n},x) \right).
$$

然后在训练时，以概率 $\lambda$ 使用学生生成序列，以概率 $1-\lambda$ 使用数据集序列；算法 1 里明确写了“若 $u\le \lambda$ 则生成 $y\sim p_\theta(\cdot\mid x)$，否则从数据集 $(X,Y)$ 取样”，并对 batch 上的 $D(p_T|p_\theta)$ 做更新。survey 也据此把 GKD 总结为“$\pi_{\mathrm{mix}}$ 是 dataset 与 student on-policy distribution 的显式插值；$\lambda\to1$ 时变成纯 on-policy”。[arXiv+2arXiv+2](https://arxiv.org/pdf/2306.13649)

所以，放进公式 (14) 里，GKD 的自然写法是

$$
\pi_{\mathrm{mix}}^{\mathrm{GKD}} = (1-\lambda)\,\mathcal D + \lambda\,p_\theta,
$$
以及

$$
D_f^{\mathrm{GKD}} = D,
$$

其中 $D$ 在 GKD 原论文里可以取 forward KL、reverse KL、或 generalized JSD；survey 也明确说 GKD 对 $D\_f$ 是灵活的。于是

$$
L_{\mathrm{GKD}}(\theta) = \mathbb E_{y\sim (1-\lambda)\mathcal D+\lambda p_\theta} \left[ \sum_t D\!\left( p_T(\cdot\mid x,y_{<t}) \;\|\; p_\theta(\cdot\mid x,y_{<t}) \right) \right].
$$

所以 **GKD 的一阶本质** 不是“发明了某个新散度”，而是把训练前缀从固定 dataset prefix 改成了 **dataset / student prefix 的可调混合**。也因此，在公式 (14) 的三维里，GKD 的主变化在 $\pi\_{\mathrm{mix}}$，而不是在 $D_f$ 本身。[arXiv+2arXiv+2](https://arxiv.org/pdf/2306.13649)

### 2\. MiniLLM：主要改的是散度方向与优化方式

MiniLLM 原论文的核心目标不是 forward KL，而是 sequence-level reverse KL：

$$
\theta = \arg\min_\theta L(\theta) = \arg\min_\theta \mathrm{KL}[q_\theta\|p] = \arg\min_\theta \left[ - \mathbb E_{x\sim p_x,\; y\sim q_\theta} \log \frac{p(y\mid x)}{q_\theta(y\mid x)} \right].
$$

也就是说，它不是像 SeqKD 那样让学生拟合老师采样出来的序列，而是让学生在 **自己采样的序列** 上，最大化老师对这些序列的相对偏好。survey 概括成：MiniLLM 选择 reverse KL，令 $D_f = D_{\mathrm{KL}}(p_\theta|p_T)$，并用 teacher-mixed sampling 近似 $\pi_{\mathrm{mix}}=(1-\alpha)p_\theta+\alpha p_T$，实践中常取 $\alpha=0.2$。[arXiv+1](https://arxiv.org/pdf/2306.08543)

因此，在公式 (14) 里，MiniLLM 的“概念落点”是

$$
\pi_{\mathrm{mix}}^{\mathrm{MiniLLM}} \approx (1-\alpha)p_\theta+\alpha p_T,
$$

而理想化目标是

$$
\pi_{\mathrm{mix}}^{\mathrm{MiniLLM,ideal}} = p_\theta.
$$

它对应的散度是 student-first 的 reverse KL：

$$
D_f^{\mathrm{MiniLLM}} = D_{\mathrm{KL}}(p_\theta\|p_T).
$$

但这里有一个非常重要的技术差异：  
MiniLLM **不是简单地把 reverse KL 塞进 token-sum 里直接反传**。因为 reverse KL 里学生既出现在外层期望里，又出现在 log-ratio 里，所以原论文必须把它改写成 policy-gradient 形式；survey 的公式 (15) 正是在这一点上把 MiniLLM 单独拎出来。也就是说，MiniLLM 相比 GKD，不只是把 $D\_f$ 从 forward KL 改成 reverse KL，而是连优化器形态都从“解析梯度的 supervised-style divergence minimization”改成了“REINFORCE on student rollouts”。[arXiv+1](https://arxiv.org/pdf/2306.08543)

所以用一句话概括：

$$
\text{GKD 更像改采样分布，MiniLLM 更像改散度几何与优化路径。}
$$

[arXiv+1](https://arxiv.org/pdf/2604.00626v1)

### 3\. DistiLLM：主要改的是“目标分布”本身

DistiLLM 与前两者最不一样的地方在于：它没有只问“用 forward 还是 reverse KL”，而是先把 **被比较的目标分布做了 skew/mixing**。原论文定义

$$
D_{\mathrm{SKL}}^{(\alpha)}(p,q_\theta) = D_{\mathrm{KL}} \bigl( p,\, \alpha p + (1-\alpha)q_\theta \bigr),
$$

以及

$$
D_{\mathrm{SRKL}}^{(\alpha)}(p,q_\theta) = D_{\mathrm{KL}} \bigl( q_\theta,\, (1-\alpha)p+\alpha q_\theta \bigr).
$$

也就是说，DistiLLM 不是直接最小化

$$
D_{\mathrm{KL}}(p\|q_\theta) \quad\text{或}\quad D_{\mathrm{KL}}(q_\theta\|p),
$$

而是最小化

$$
D_{\mathrm{KL}}(p\|\tilde p) \quad\text{或}\quad D_{\mathrm{KL}}(q_\theta\|\tilde q),
$$

其中

$$
\tilde p = \alpha p+(1-\alpha)q_\theta,
$$
 
$$
\tilde q = (1-\alpha)p+\alpha q_\theta.
$$

原论文给出的理由是：这样可避免普通 KL 在 $q_\theta(y\mid x)\approx 0$ 时的梯度不稳定，并改善 mini-batch 估计误差；survey 也把它概括为“replaces the standard KL target from $p_T$ to skewed mixtures, achieving tractability and stability”。[arXiv+2arXiv+2](https://arxiv.org/pdf/2402.03898)

因此，放进公式 (14) 时，DistiLLM 的主变化不是单纯换 $f$，而是换了 **比较对象**：

标准 forward KL 是

$$
D_{\mathrm{KL}}(p_T\|p_\theta),
$$

DistiLLM 的 skew forward 变成

$$
D_{\mathrm{KL}} \bigl( p_T \;\|\; \alpha p_T+(1-\alpha)p_\theta \bigr).
$$

标准 reverse KL 是

$$
D_{\mathrm{KL}}(p_\theta\|p_T),
$$

DistiLLM 的 skew reverse 变成

$$
D_{\mathrm{KL}} \bigl( p_\theta \;\|\; (1-\alpha)p_T+\alpha p_\theta \bigr).
$$

所以 DistiLLM 在公式 (14) 的三维里，最核心的是第三维：

$$
\text{argument ordering / target distribution}.
$$

它把“teacher vs student”的硬比较，改成了“teacher vs teacher-student mixture”或“student vs teacher-student mixture”的软比较。[arXiv+2arXiv+2](https://arxiv.org/pdf/2402.03898)

### 4\. 但这里要加一个 reviewer 级保留：survey 对 DistiLLM 的“纯 on-policy 化”是概念化写法，不是原论文训练循环的字面复现

survey 在第 2.5 节把 DistiLLM 总结为“在 unified view 下保持 $\pi_{\mathrm{mix}}=p_\theta$，只是把目标从 $p_T$ 换成 skewed mixtures”。这个说法在“概念主线”上是可以理解的，因为 DistiLLM 的确处理 student-generated outputs。[arXiv](https://arxiv.org/pdf/2604.00626v1)

但如果你回到 DistiLLM 原论文，它实际上明确提出的是 **adaptive off-policy approach**：  
用概率 $\phi$ 决定是否用 student-generated outputs；再用 replay buffer $\mathcal D_R$ 存储过去 student-generated outputs；并令 replay 写入概率

$$
\lambda_R = \phi\left(1-\frac{t}{T}\right).
$$

所以它更接近

$$
\pi_{\mathrm{mix}}^{\mathrm{DistiLLM,impl}} \approx (1-\phi)\mathcal D + \phi \mathcal D_R,
$$

而不是严格意义上的纯

$$
\pi_{\mathrm{mix}}=p_\theta.
$$

因此，**survey 对 DistiLLM 的落点是“理论连续体中的概念化重写”，不是原论文工程训练环节的逐字等价翻译**。这个边界要记住。[arXiv+3arXiv+3arXiv+3](https://arxiv.org/pdf/2402.03898)

### 5\. 三者的统一对照，压缩成一句话

把公式 (14) 作为坐标系时：

$$
\text{GKD}:\ \ \text{主要改 } \pi_{\mathrm{mix}}
$$
 
$$
\text{MiniLLM}:\ \ \text{主要改 } D_f \text{ 的方向，并把优化变成 policy gradient}
$$
 
$$
\text{DistiLLM}:\ \ \text{主要改比较目标本身，把 teacher / student 改成 skewed mixture}
$$

这正是 survey 说的 “continuous theoretical space, differing in the choice of $f$, the argument ordering, and the target distribution”。[arXiv](https://arxiv.org/pdf/2604.00626v1)

---

## 二、第 2 章“黑板式推导版”

下面严格按 survey 的公式编号 (1)–(15) 来。原始公式来源于 survey；中间补出的每一步是标准代数展开。[arXiv+3arXiv+3arXiv+3](https://arxiv.org/pdf/2604.00626v1)

## 2.1 公式 (1)–(5)

### 公式 (1)

$$
p(y\mid x;\tau) = \frac{\exp(z_y/\tau)} {\sum_{y'\in V}\exp(z_{y'}/\tau)}. \tag{1}
$$

这是温度 softmax。$\\tau$ 越大，分布越平。[arXiv](https://arxiv.org/pdf/2604.00626v1)

### 公式 (2)

$$
L_{\mathrm{KD}} = \tau^2 D_{\mathrm{KL}} \bigl( p_T(\cdot\mid x;\tau)\,\|\,p_\theta(\cdot\mid x;\tau) \bigr)
\\

= \tau^2 \sum_{y\in V} p_T(y\mid x;\tau) \log \frac{p_T(y\mid x;\tau)} {p_\theta(y\mid x;\tau)}. \tag{2}
$$

把与 $\theta$ 无关的常数项拆开：

$$
L_{\mathrm{KD}} = \tau^2 \sum_y p_T(y)\log p_T(y) - \tau^2 \sum_y p_T(y)\log p_\theta(y).
$$

所以对学生参数优化时，可写成

$$
L_{\mathrm{KD}} \equiv -\tau^2 \sum_y p_T(y)\log p_\theta(y) \quad (+\mathrm{const}).
$$

[arXiv](https://arxiv.org/pdf/2604.00626v1)

### 公式 (3)

令 $p_i^S:=p_\theta(i\mid x;\tau)$，$p_i^T:=p_T(i\mid x;\tau)$。

从

$$
L_{\mathrm{KD}} = -\tau^2\sum_j p_j^T \log p_j^S \quad (+\mathrm{const})
$$

开始，对学生 logit $z_i^S$ 求导：

$$
\frac{\partial L_{\mathrm{KD}}}{\partial z_i^S} = -\tau^2 \sum_j p_j^T \frac{\partial \log p_j^S}{\partial z_i^S}.
$$

而

$$
p_j^S = \frac{\exp(z_j^S/\tau)} {\sum_k \exp(z_k^S/\tau)}.
$$

所以

$$
\log p_j^S = \frac{z_j^S}{\tau} - \log\sum_k \exp(z_k^S/\tau).
$$

对 $z_i^S$ 求导：

$$
\frac{\partial \log p_j^S}{\partial z_i^S} = \frac{1}{\tau}\delta_{ij} - \frac{1}{\tau} \frac{\exp(z_i^S/\tau)} {\sum_k \exp(z_k^S/\tau)}.
$$

即

$$
\frac{\partial \log p_j^S}{\partial z_i^S} = \frac{1}{\tau} (\delta_{ij}-p_i^S).
$$

代回：

$$
\frac{\partial L_{\mathrm{KD}}}{\partial z_i^S} = -\tau^2 \sum_j p_j^T \cdot \frac{1}{\tau} (\delta_{ij}-p_i^S).
$$
 
$$
= -\tau \sum_j p_j^T (\delta_{ij}-p_i^S).
$$

拆开：

$$
\sum_j p_j^T \delta_{ij} = p_i^T,
$$
 
$$
\sum_j p_j^T p_i^S = p_i^S \sum_j p_j^T = p_i^S.
$$

所以

$$
\frac{\partial L_{\mathrm{KD}}}{\partial z_i^S} = -\tau(p_i^T-p_i^S).
$$
 
$$
= \tau(p_i^S-p_i^T).
$$

这就是 survey 的公式 (3)。[arXiv](https://arxiv.org/pdf/2604.00626v1)

### 公式 (4)

高温极限下，做一阶泰勒展开：

$$
\exp(z_i/\tau) \approx 1+\frac{z_i}{\tau}.
$$

于是

$$
p_i = \frac{\exp(z_i/\tau)} {\sum_j \exp(z_j/\tau)} \approx \frac{1+z_i/\tau} {\sum_j (1+z_j/\tau)}.
$$
 
$$
= \frac{1+z_i/\tau} {|V|+\sum_j z_j/\tau}.
$$

若再用 survey 的零均值假设

$$
\sum_j z_j = 0,
$$

则

$$
p_i \approx \frac{1+z_i/\tau}{|V|}.
$$
 
$$
= \frac{1}{|V|} + \frac{z_i}{|V|\tau}.
$$

这就是公式 (4)。[arXiv](https://arxiv.org/pdf/2604.00626v1)

### 公式 (5)

由公式 (4)，

$$
p_i^S-p_i^T \approx \left( \frac{1}{|V|}+\frac{z_i^S}{|V|\tau} \right) - \left( \frac{1}{|V|}+\frac{z_i^T}{|V|\tau} \right).
$$
 
$$
= \frac{z_i^S-z_i^T}{|V|\tau}.
$$

代回公式 (3)：

$$
\frac{\partial L_{\mathrm{KD}}}{\partial z_i^S} = \tau(p_i^S-p_i^T).
$$
 
$$
\approx \tau \cdot \frac{z_i^S-z_i^T}{|V|\tau}.
$$
 
$$
= \frac{1}{|V|}(z_i^S-z_i^T).
$$

这就是公式 (5)。它说明高温极限下，KD 梯度等价于 logit-level MSE 的梯度。[arXiv](https://arxiv.org/pdf/2604.00626v1)

---

## 2.2 公式 (6)–(9)

### 公式 (6)

token-level KD 写成

$$
L_{\mathrm{Token\text{-}KD}} = \mathbb E_{x,y\sim\mathcal D} \left[ \sum_{t=1}^{|y|} D_{\mathrm{KL}} \bigl( p_T(\cdot\mid x,y_{<t}) \;\|\; p_\theta(\cdot\mid x,y_{<t}) \bigr) \right].
$$

把每一步 KL 展开：

$$
L_{\mathrm{Token\text{-}KD}} = \mathbb E_{x,y\sim\mathcal D} \left[ \sum_{t=1}^{|y|} \sum_{v\in V} p_T(v\mid x,y_{<t}) \log \frac{ p_T(v\mid x,y_{<t}) }{ p_\theta(v\mid x,y_{<t}) } \right].
$$

这里的关键不是 KL 本身，而是所有 prefix $y_{<t}$ 都来自静态数据集 $\mathcal D$。[arXiv](https://arxiv.org/pdf/2604.00626v1)

### 公式 (7)

sequence-level KD 写成

$$
L_{\mathrm{Seq\text{-}KD}} = D_{\mathrm{KL}} \bigl( P_T(y\mid x)\,\|\,P_\theta(y\mid x) \bigr).
$$
 
$$
= \sum_{y\in\mathcal Y} P_T(y\mid x) \log \frac{P_T(y\mid x)} {P_\theta(y\mid x)}.
$$

其中

$$
P_\theta(y\mid x) = \prod_{t=1}^{|y|} p_\theta(y_t\mid x,y_{<t}),
$$
 
$$
P_T(y\mid x) = \prod_{t=1}^{|y|} p_T(y_t\mid x,y_{<t}).
$$

但因为 $\mathcal Y$ 的大小随长度指数增长，所以这个求和不可直接算。[arXiv](https://arxiv.org/pdf/2604.00626v1)

### 公式 (8)

Kim & Rush 的近似是把老师序列分布视作在其 mode 上近似尖峰：

$$
P_T(y\mid x) \approx \begin{cases} 1, & y=\hat y=\arg\max_{y'\in\mathcal Y} P_T(y'\mid x),\\ 0, & \text{otherwise}. \end{cases}
$$

这就是把老师分布近似成一个 Dirac delta。[arXiv](https://arxiv.org/pdf/2604.00626v1)

### 公式 (9)

把公式 (8) 代回公式 (7)：

$$
L_{\mathrm{Seq\text{-}KD}} = \sum_{y\in\mathcal Y} P_T(y\mid x) \log \frac{P_T(y\mid x)} {P_\theta(y\mid x)}.
$$

由于只有 $y=\\hat y$ 时 $P\_T=1$，其余为 0：

$$
L_{\mathrm{Seq\text{-}KD}} \approx \log \frac{1}{P_\theta(\hat y\mid x)}.
$$
 
$$
= -\log P_\theta(\hat y\mid x).
$$

再按链式分解：

$$
P_\theta(\hat y\mid x) = \prod_{t=1}^{|\hat y|} p_\theta(\hat y_t\mid x,\hat y_{<t}),
$$

所以

$$
\log P_\theta(\hat y\mid x) = \sum_{t=1}^{|\hat y|} \log p_\theta(\hat y_t\mid x,\hat y_{<t}).
$$

因此

$$
L_{\mathrm{Seq\text{-}Approx}} = -\sum_{t=1}^{|\hat y|} \log p_\theta(\hat y_t\mid x,\hat y_{<t}).
$$

这就是公式 (9)。它仍然是 teacher-forcing，所以仍然是 off-policy。[arXiv](https://arxiv.org/pdf/2604.00626v1)

---

## 2.3 公式 (10)–(12)

survey 把自回归生成写成 MDP：状态是 prefix $s_t=(x,y_{<t})$，动作是 token $y_t$，转移是把新 token 拼到 prefix 上。[arXiv](https://arxiv.org/pdf/2604.00626v1)

### 公式 (10)

训练分布下的 imitation 目标：

$$
L_{\mathrm{train}} = \mathbb E_{s\sim d_D} \bigl[ D_{\mathrm{KL}}(\pi^*(\cdot\mid s)\,\|\,\pi_\theta(\cdot\mid s)) \bigr].
$$

这里 $d_D$ 是数据集策略诱导的 state visitation distribution。[arXiv](https://arxiv.org/pdf/2604.00626v1)

### 公式 (11)

测试时，真正访问到的状态分布变成学生自己的 rollout：

$$
L_{\mathrm{test}} = \mathbb E_{s\sim d_{\pi_\theta}} \bigl[ L_{\mathrm{task}}(s,\pi_\theta) \bigr].
$$

于是 exposure bias 的根源就是

$$
d_D(s)\neq d_{\pi_\theta}(s).
$$

[arXiv](https://arxiv.org/pdf/2604.00626v1)

### 公式 (12)

survey 引用 DAgger 风格的结论：如果只在专家状态上学，而每步模仿误差是 $\\epsilon$，那么学生自己 rollout 下的总误差会二次累积：

$$
\mathbb E_{s\sim d_{\pi_\theta}} \left[ \sum_{t=1}^{T}\mathcal L(s_t) \right] \le O(\epsilon T^2).
$$

一个直觉推导是：

第 $t$ 步之前至少犯过一次错的概率可粗略上界为

$$
\Pr(\text{前 } t-1 \text{ 步至少一次错}) \le (t-1)\epsilon.
$$

若一旦进入坏状态就带来常数量级损失，则总损失同阶于

$$
\sum_{t=1}^{T} O(t\epsilon).
= O\!\left(\epsilon\sum_{t=1}^{T}t\right)= O(\epsilon T^2).
$$
 
- 而 on-policy distillation 的核心，就是把训练期望从   $\mathbb E_{s\sim d_D}$  改成   $\mathbb E_{s\sim d_{\pi_\theta}}$ ， 
从而把误差累积改善到 $O(\epsilon T)$ 的 DAgger 风格量级。  
但 survey 也明确提醒：LLM 里这只是理论类比，因为 teacher 在严重 off-manifold prefix 上未必仍然校准，所以不能机械地把原始 DAgger 定理直接当成 LLM 的严格保证。[arXiv+1](https://arxiv.org/pdf/2604.00626v1)

---

## 2.4 公式 (13)

### 公式 (13)

$f$-divergence 的定义是

$$
D_f(P\|Q) = \int_{\mathcal X} Q(x)\, f\!\left(\frac{P(x)}{Q(x)}\right)\,dx
$$
 
$$
= \mathbb E_{x\sim Q} \left[ f\!\left(\frac{P(x)}{Q(x)}\right) \right].
$$

其中 $f$ 是凸函数，且 $f(1)=0$。survey 在这一节把 $P$ 识别为 teacher，$Q$ 识别为 student。[arXiv](https://arxiv.org/pdf/2604.00626v1)

### Forward KL 从公式 (13) 推出来

取

$$
f(u)=u\log u.
$$

则

$$
D_f(P\|Q) = \int Q(x)\cdot \frac{P(x)}{Q(x)}\log\frac{P(x)}{Q(x)}\,dx.
$$
 
$$
= \int P(x)\log\frac{P(x)}{Q(x)}\,dx.
$$
 
$$
= D_{\mathrm{KL}}(P\|Q).
$$

### Reverse KL 从公式 (13) 推出来

取

$$
f(u)=-\log u.
$$

则

$$
D_f(P\|Q) = \int Q(x)\left[-\log\frac{P(x)}{Q(x)}\right]dx.
$$
 
$$
= \int Q(x)\log\frac{Q(x)}{P(x)}dx.
$$
 
$$
= D_{\mathrm{KL}}(Q\|P).
$$

所以 survey 在公式 (14) 里用双参数记号 $D_f(P,Q)$，而不固定写成 $D_f(P|Q)$，因为有的方法是 teacher-first，有的方法是 student-first。[arXiv+1](https://arxiv.org/pdf/2604.00626v1)

---

## 2.5 公式 (14)–(15)

### 公式 (14)

统一目标是

$$
L_{\mathrm{OPD}}(\theta) = \mathbb E_{y\sim \pi_{\mathrm{mix}}} \left[ \sum_{t=1}^{|y|} D_f \bigl( p_T(\cdot\mid x,y_{<t}), p_\theta(\cdot\mid x,y_{<t}) \bigr) \right].
$$

它把方法差异拆成：

$$
\pi_{\mathrm{mix}} \quad\text{决定去哪儿采样状态},
$$
 
$$
D_f \quad\text{决定如何比较 teacher / student},
$$
 
$$
\text{argument ordering / target distribution} \quad\text{决定谁在散度左边，谁在右边，以及目标是否被改写}.
$$

survey 就是用这个式子来统一 GKD、MiniLLM、DistiLLM。[arXiv](https://arxiv.org/pdf/2604.00626v1)

### 公式 (15)：从 sequence reverse KL 推到 MiniLLM 的 policy gradient

从 MiniLLM 的 sequence-level reverse KL 开始：

$$
L(\theta) = D_{\mathrm{KL}}(P_\theta\|P_T).
$$
 
$$
= \sum_y P_\theta(y) \log \frac{P_\theta(y)}{P_T(y)}.
$$

写成期望：

$$
L(\theta) = \mathbb E_{y\sim P_\theta} \left[ \log P_\theta(y)-\log P_T(y) \right].
$$

对 $\\theta$ 求导：

$$
\nabla_\theta L = \nabla_\theta \sum_y P_\theta(y) \left[ \log P_\theta(y)-\log P_T(y) \right].
$$
 
$$
= \sum_y \nabla_\theta P_\theta(y) \left[ \log P_\theta(y)-\log P_T(y) \right] + \sum_y P_\theta(y)\nabla_\theta \log P_\theta(y).
$$

利用

$$
\nabla_\theta P_\theta(y) = P_\theta(y)\nabla_\theta\log P_\theta(y),
$$

第二项可并入第一项得到

$$
\nabla_\theta L = \sum_y P_\theta(y)\nabla_\theta\log P_\theta(y) \left[ \log P_\theta(y)-\log P_T(y)+1 \right].
$$

于是

$$
\nabla_\theta L = \mathbb E_{y\sim P_\theta} \left[ \left( \log P_\theta(y)-\log P_T(y)+1 \right) \nabla_\theta\log P_\theta(y) \right].
$$

把括号改写成 teacher/student 对数比：

$$
\log P_\theta(y)-\log P_T(y)+1 = - \left( \log\frac{P_T(y)}{P_\theta(y)}-1 \right).
$$

所以

$$
\nabla_\theta L = - \mathbb E_{y\sim P_\theta} \left[ \left( \log\frac{P_T(y)}{P_\theta(y)}-1 \right) \nabla_\theta\log P_\theta(y) \right].
$$

再利用自回归分解：

$$
P_\theta(y) = \prod_{t=1}^{|y|} p_\theta(y_t\mid y_{<t}),
$$
 
$$
P_T(y) = \prod_{t=1}^{|y|} p_T(y_t\mid y_{<t}).
$$

因此

$$
\log\frac{P_T(y)}{P_\theta(y)} = \sum_{t=1}^{|y|} \log \frac{ p_T(y_t\mid y_{<t}) }{ p_\theta(y_t\mid y_{<t}) }.
$$

定义单步 reward

$$
r_t = \log \frac{ p_T(y_t\mid y_{<t}) }{ p_\theta(y_t\mid y_{<t}) }.
$$

则

$$
\log\frac{P_T(y)}{P_\theta(y)} = \sum_{t=1}^{|y|}r_t.
$$

同时

$$
\nabla_\theta\log P_\theta(y) = \sum_{t=1}^{|y|} \nabla_\theta\log p_\theta(y_t\mid y_{<t}).
$$

代回去：

$$
\nabla_\theta L = - \mathbb E_{y\sim P_\theta} \left[ \left( \sum_{t=1}^{|y|}r_t-1 \right) \left( \sum_{t=1}^{|y|} \nabla_\theta\log p_\theta(y_t\mid y_{<t}) \right) \right].
$$

再把总回报改写成 reward-to-go：

$$
R_t = \sum_{t'=t}^{|y|} r_{t'}.
$$

则可写成标准 policy-gradient 形式：

$$
\nabla_\theta L = - \mathbb E_{y\sim P_\theta} \left[ \sum_{t=1}^{|y|} (R_t-1)\nabla_\theta\log p_\theta(y_t\mid y_{<t}) \right].
$$

这就是 survey 的公式 (15)；它与 MiniLLM 原论文的公式 (2) 一致。[arXiv+1](https://arxiv.org/pdf/2604.00626v1)

---

## 三、最后给你一个最紧凑的阅读抓手（\*）

把第 2 章压成一句“方法学主线”就是：

$$
\text{经典 KD} \;\Rightarrow\; \text{只在固定 prefix 上做局部匹配}
$$
 
$$
\text{exposure bias} \;\Rightarrow\; d_D \neq d_{\pi_\theta}
$$
 
$$
\text{OPD} \;\Rightarrow\; \text{把训练前缀改成 student 会真正访问到的 prefix}
$$
 
$$
\text{公式 (14)} \;\Rightarrow\; \text{所有现代方法都可分解为} \ (\pi_{\mathrm{mix}},D_f,\text{target design})
$$
 
$$
\text{GKD} \;\Rightarrow\; \text{改 } \pi_{\mathrm{mix}}
$$
 
$$
\text{MiniLLM} \;\Rightarrow\; \text{改 } D_f \text{ 的方向，并引入 PG}
$$
 
$$
\text{DistiLLM} \;\Rightarrow\; \text{改 target distribution，使 KL 变成 skewed KL}.
$$

这就是这篇 survey 第 2 章最核心的统一结构。[arXiv+3arXiv+3arXiv+3](https://arxiv.org/pdf/2604.00626v1)

下一条我可以继续把这三种方法再做成一份 **“审稿人式对照表”**：按“优化目标、采样分布、梯度估计、稳定性来源、理论隐患、工程代价”六列展开。

# You: 

Teacher 是谁：单个 expert、多个 experts、self-distillation，还是 RL 后的 teacher model。 Student 在什么分布上学：teacher rollout、offline dataset、student self-rollout，还是 mixed rollout。 蒸馏什么对象：action distribution、Q/value、advantage、reasoning trace、context-conditioned policy。 你的目标是什么：压缩、提速、提升 sample efficiency、跨任务泛化、解释性，还是推理能力迁移。 分析现有文献的特性，并且之处空白之处我能够展开进一步研究的地方


可以把你给的四个问题，直接看成一个 **4 维研究空间**：

$$
(\text{Teacher类型},\ \text{Student训练分布},\ \text{蒸馏对象},\ \text{研究目标})
$$

如果按这个坐标系去看，当前文献其实高度集中在少数几个角落：**单一强 teacher、student 在 teacher rollout 或 student self-rollout 上学习、蒸馏对象以 token/action distribution 或 reasoning trace 为主、目标以压缩与推理能力迁移为主**。而 survey 也明确说，这个设计空间里仍有不少“underexplored combinations”，并点名了 scaling laws、uncertainty-aware feedback、curriculum-driven sampling、agent-level distillation 等开放问题。[arXiv+1](https://arxiv.org/pdf/2604.00626)

## 先给结论：现有文献最拥挤和最空白的区域

最拥挤的区域是：**单一 teacher + action/logit 蒸馏 + student self-rollout 或 mixed rollout + 压缩/提速/推理迁移**。这条线的代表是 GKD、MiniLLM、DistiLLM，以及 reasoning 方向上的 OPSD / OPCD。最稀疏的区域是：**多 teacher 的 on-policy 蒸馏、显式 Q/value/advantage 蒸馏、面向多轮 agent 的 context-conditioned / privileged-policy 蒸馏、以及把 interpretability 或 provenance 当成主目标的蒸馏**。换句话说，当前社区主要还在研究“学生该模仿谁、在什么轨迹上模仿、模仿到什么程度”；但对“学生是否该学老师的 value judgment、uncertainty、branching structure、以及 agent-level decision state”研究明显不足。[arXiv+3arXiv+3arXiv+3](https://arxiv.org/pdf/2604.00626)

---

## 1\. Teacher 是谁

### 1.1 单个 expert teacher 仍然是主流

白盒 OPD 主线几乎都默认 **一个 teacher policy**。GKD 让学生在自己生成的序列上接受 teacher 的 token-level feedback；MiniLLM 用一个表现良好的 teacher 在学生 rollout 上定义 reverse-KL 目标；DistiLLM 也是围绕单 teacher 分布做 skew KL 与 adaptive off-policy 设计。DeepSeek-R1 和 Qwen3 这类工业/系统级工作，也都是“旗舰模型知识向小模型下传”的单 teacher 逻辑。[arXiv+4arXiv+4ICLR 会议论文集+4](https://arxiv.org/pdf/2306.13649)

这类方法的共同优点是定义清楚、工程路径短、蒸馏目标单一；但它们的共同限制也一样：**teacher 偏差就是学生偏差**。如果 teacher 的错误风格、verbosity、或 mode bias 很强，学生通常会继承。survey 也把 teacher calibration 和 uncertainty-aware feedback 单列为开放问题，这实际上就是在承认“单 teacher 监督质量并不总是可靠”。[arXiv](https://arxiv.org/pdf/2604.00626)

### 1.2 多个 experts：有论文，但还不是主线

我检索到的多 teacher reasoning distillation 代表作比较少。FAIR（Learning from Committee）明确提出 mixture of teachers，并通过 simulated peer-review 过滤 rationale(原因)，同时让 teachers 指出学生错误而不只是给“标准答案”。这说明多 teacher 目前主要还停留在 **offline rationale 质量控制**，而不是 **on-policy multi-teacher control**。[ACL Anthology](https://aclanthology.org/2025.findings-acl.217/)

这就是第一个明显空白：**多 teacher on-policy distillation 几乎还是空白地带**。目前缺的不是“再找几个 teacher 做投票”，而是：
-   不同 teacher 何时被查询。
-   teacher 间冲突如何做 state-dependent arbitration。
-   teacher 不同 access mode 如何共存，比如一个白盒 teacher 给 logits，两个黑盒 teachers 只给 textual critique。

这类问题在现有 OPD 主线里基本还没有被系统做透。[arXiv+1](https://arxiv.org/pdf/2604.00626)

### 1.3 self-distillation / teacher-free：正在变热

SPIN 属于典型 self-play 路线：模型用自己旧版本与人类数据对抗式区分，自我提升，不依赖额外 expert opponent。OPSD 更进一步，用“同一模型的强上下文版本”当 teacher：teacher 看到 privileged information，student 只看原题，训练在 student self-rollout 上最小化 per-token divergence。SDPO 则把“带 rich feedback 的当前模型”当自 teacher，将反馈条件下的 next-token 预测再蒸馏回无反馈 policy。[arXiv+2arXiv+2](https://arxiv.org/abs/2401.01335?utm_source=chatgpt.com)

这一支的关键价值在于：**降低对外部 frontier teacher 的依赖**。但目前它们大多还依赖一种“额外信息源”：要么是 privileged trace，要么是环境反馈，要么是人类分布对照。真正纯 teacher-free、又能稳定扩展到复杂 agent setting 的方案，证据还不充分。[arXiv+2OpenReview+2](https://arxiv.org/abs/2601.18734?utm_source=chatgpt.com)

### 1.4 RL 后的 teacher model：越来越重要

DeepSeek-R1 明确提出，纯 RL 可以激发 reasoning patterns，而这些 emergent patterns 可以被用来增强小模型；其公开模型卡还直接说，大模型推理模式蒸馏到小模型，比在小模型上直接做 RL 得到的 reasoning patterns 更强。Qwen3 也在 abstract 里明确说，借助旗舰模型知识，显著降低了构建小模型所需计算资源。[arXiv+2Hugging Face+2](https://arxiv.org/abs/2501.12948)

所以当前一个非常现实的趋势是：**teacher 不再只是“更大 SFT 模型”，而越来越多是“经过 RL 后具备 reasoning/agent 能力的 teacher”**。这对研究很重要，因为它意味着 teacher 输出的不只是“更正确的 token 分布”，而可能包含 self-reflection、verification、tool-use ordering 等后训练后才出现的策略结构。[arXiv+1](https://arxiv.org/abs/2501.12948)

### 1.5 这一轴的空白，你可以做什么

最有研究味道的空白有三个。

第一，**uncertainty-aware teacher routing**。现在大多数 work 默认 teacher 在所有 student 状态都值得信任，但 survey 明确把 teacher calibration 作为 open problem。一个自然方向是：student 只在 high-uncertainty / high-regret 状态查询 teacher，甚至由 committee 选择最合适 teacher。[arXiv](https://arxiv.org/pdf/2604.00626)

第二，**heterogeneous multi-teacher distillation**。现有多 teacher work 更像数据清洗或 peer review，而不是把多个 teacher 放进统一 on-policy control loop。把白盒 logits、黑盒 critique、以及 verifier reward 合到同一个 teacher routing 框架，现有主线几乎没做。[ACL Anthology+1](https://aclanthology.org/2025.findings-acl.217/)

第三，**teacher refresh / evolving teacher**。现有很多方法默认 teacher 固定，但如果 teacher 本身是 RL 持续改进的 reasoning model，那么 student 是否应该追逐一个 moving target，目前公开文献里还缺系统研究。这个问题在工业上很重要，但我未检索到成熟主线。[arXiv+1](https://arxiv.org/abs/2501.12948)

---

## 2\. Student 在什么分布上学

### 2.1 teacher rollout / static teacher data：仍然是工业蒸馏的主流底座

survey 一开头就说，主导范式仍是 off-policy：学生在静态 teacher-generated data 上学，训练时并不会遇到自己的错误。DeepSeek-R1 的蒸馏模型也是用 DeepSeek-R1 生成的样本对多个开源底座做 fine-tune。[arXiv+1](https://arxiv.org/abs/2604.00626?utm_source=chatgpt.com)

这条路线最大的优点是便宜、稳定、好扩展；尤其适合先做 reasoning warm-up。但它的问题同样明确：**prefix 分布是 teacher 的，不是 student 的**，所以 inference-time exposure bias 仍在。survey 对 OPD 的全部动机，本质都建立在这一点上。[arXiv+1](https://arxiv.org/abs/2604.00626?utm_source=chatgpt.com)

### 2.2 offline dataset + teacher relabeling：经典 KD 仍然大量存在

DistiLLM 的问题设置就很典型：当前很多 auto-regressive KD 仍基于固定数据集，teacher 在固定前缀上给 supervision。它之所以提出 skew KL 和 adaptive off-policy，就是因为纯 student-generated outputs 虽然缓解 mismatch，但算力代价太高。[arXiv+2arXiv+2](https://arxiv.org/abs/2402.03898?utm_source=chatgpt.com)

这一类方法说明，文献并没有简单从 off-policy 全面转向纯 on-policy，而是在做一个更现实的折中：**先承认固定数据集的工程价值，再局部引入 student-generated data**。[arXiv+1](https://arxiv.org/abs/2402.03898?utm_source=chatgpt.com)

### 2.3 student self-rollout：OPD 真正的核心区域

GKD 的核心就是 student self-generated outputs；其公式里直接把固定数据与 on-policy 学生数据做混合，且指出当 on-policy 数据比例提高到至少 25% 以上时，性能通常继续提升。MiniLLM 则基本把训练分布放在 student 采样上，再用 teacher-mix-in 稳定训练。OPSD、OPCD、SDPO 也都属于“student 自己先走，再拿 feedback 回来学”的范式。[OpenReview+5arXiv+5arXiv+5](https://arxiv.org/pdf/2306.13649)

这一分支的最大优点是它真正瞄准了 deployment distribution；最大难点则是训练成本、反馈噪声、以及当 student 状态偏离太多时 teacher 监督是否还可信。survey 把这些都列进了 open problems。[arXiv](https://arxiv.org/pdf/2604.00626)

### 2.4 mixed rollout：现在最有工程生命力

GKD 直接把 fixed dataset 和 on-policy data 做了 $(1-\lambda,\lambda)$ 混合；MiniLLM 在实验中用了 teacher-mix-in，$\alpha=0.2$；DistiLLM 更进一步，引入 replay buffer 和 adaptive replay ratio，在性能与效率间折中，并报告了 2.5–4.3× 的训练提速。[arXiv+4arXiv+4arXiv+4](https://arxiv.org/pdf/2306.13649)

所以从工程研究角度看，**不是“纯 on-policy”最有前景，而是“可调的 mixed rollout”最有前景**。因为它既保留了 teacher 数据的稳定性，又让学生逐渐暴露在自己的错误状态上。[arXiv+1](https://arxiv.org/pdf/2306.13649)

### 2.5 这一轴的空白，你可以做什么

最值得做的不是再证明“on-policy 比 off-policy 强”，而是研究 **state-dependent distribution scheduling**。现在大部分方法只在全局层面设置一个 $\lambda$、$\alpha$ 或 replay ratio；但真正合理的做法可能应该是：

-   容易题多用 off-policy，难题多用 on-policy。
    
-   student 高置信状态少查询 teacher，低置信状态多查询 teacher。
    
-   reasoning 中前半段偏 off-policy，后半段偏 on-policy。
    

survey 已经把 curriculum-driven sampling 列为明确开放方向，但现有代表方法还主要停留在全局超参数调度。[arXiv+2arXiv+2](https://arxiv.org/pdf/2604.00626)

另一个明显空白是 **agent environment distribution**。survey 明说 agent-level distillation 仍然不足，而 agentic setting 的状态分布不再只是 token prefix，而是“token + tool state + environment history”。当前大多数 OPD 还是单轮文本生成视角，真正多轮环境分布的蒸馏仍少。[arXiv+2NeurIPS+2](https://arxiv.org/pdf/2604.00626)

---

## 3\. 蒸馏什么对象

### 3.1 action distribution / token logits：绝对主流

survey 的 taxonomy 里，logit-based methods 是最大分支，白盒方法表里也几乎都是这类：GKD、MiniLLM、DistiLLM，以及后续诸多变体。OPSD 与 OPCD 也都还是 per-token divergence 或 reverse-KL 形式，本质蒸馏对象仍是 **context-conditioned next-token policy**。[arXiv+3arXiv+3arXiv+3](https://arxiv.org/pdf/2604.00626)

这是最成熟的一条线，因为 teacher 输出最丰富、优化最直接；但它的问题是也最容易把蒸馏局限成“表面行为拟合”。只蒸馏 action distribution，经常并不能告诉学生“为什么这个分支值得走”。[arXiv+1](https://arxiv.org/html/2505.16142v4?utm_source=chatgpt.com)

### 3.2 reasoning trace：在 reasoning distillation 里非常常见

DeepSeek-R1 的开源蒸馏路线，本质就是把 reasoning data 下传给小模型。FAIR 则更进一步，不只是收 rationale，还要求 teacher 识别并解释学生错误。RLKD 的出发点也非常明确：SFT 把 teacher reasoning path 压扁成平坦 token 序列，无法传递其隐含 multi-branch structure，因此它转向 RL-based distillation。[Hugging Face+2ACL Anthology+2](https://huggingface.co/deepseek-ai/DeepSeek-R1)

所以 reasoning trace 目前是第二大蒸馏对象，但它有一个明显局限：**trace 容易变成 surface artifact**。也就是你看到了长 CoT，却未必真的传递了 underlying decision structure。这正是 RLKD 试图攻击的问题。[arXiv](https://arxiv.org/html/2505.16142v4?utm_source=chatgpt.com)

### 3.3 context-conditioned policy / privileged policy：正在形成新分支

OPCD 直接把 teacher 定义成 **context-aware teacher**，student 则是不带 context 的 policy；目标是把 transient context internalize 进 student 参数。Privileged Information Distillation 进一步把 teacher 定义成 **PI-conditioned teacher**，student 是无 PI policy，并给出 $\pi$\-Distill 和 OPSD 两条路线。[arXiv+2arXiv+2](https://arxiv.org/pdf/2602.12275)

这一分支很重要，因为它把蒸馏对象从“普通 next-token distribution”改成了“**带额外信息条件的 policy**”。这非常适合 agent、tool use、retrieval、system prompt internalization，也非常契合你提到的 context-conditioned policy 维度。[arXiv+1](https://arxiv.org/pdf/2602.12275)

### 3.4 value / reward / advantage：有信号，但还不是主轴

这里当前文献明显比 action/logit 少。TVKD 用 teacher 的 value function 提供 auxiliary reward，并强调它是在 distill reward modeling 而不只是 mimic behavior。ADPA 用 aligned teacher 的 advantage function 给 student 更细粒度的 preference alignment signal。RLAD 则把 teacher-student KL regularizer 换成 PPO/GRPO-style likelihood-ratio objective，做 advantage-aware、trust-region-bounded distillation on student rollouts。[arXiv+2arXiv+2](https://arxiv.org/abs/2509.16965)

我的判断是：**value/advantage 蒸馏已经出现，但仍是边缘分支，不是主流范式**。特别是在通用 reasoning distillation 里，社区主线仍然更偏 action distribution 或 trace，而不是显式 value transfer。这个判断来自 survey 的 taxonomy 主体仍按 logit-based / outcome-based / self-play 组织，且代表 work 大多不是 value-function distillation。[arXiv+3arXiv+3arXiv+3](https://arxiv.org/pdf/2604.00626)

### 3.5 Q-value：我没有检索到明确的通用 LLM OPD 主线

在你给的对象列表里，**显式蒸馏 Q-function** 是我目前检索到最稀缺的一项。相关工作更常见的是：

-   value-based preference distillation，如 TVKD。[arXiv](https://arxiv.org/abs/2509.16965)
    
-   advantage-guided alignment，如 ADPA。[arXiv](https://arxiv.org/abs/2502.17927)
    
-   advantage-aware ratio distillation，如 RLAD。[arXiv](https://arxiv.org/html/2602.22495v1)
    

但我**未检索到一个已经形成主线、面向通用 LLM OPD 的“显式 Q-function distillation”家族**。这本身就是很强的研究空白。[arXiv+2arXiv+2](https://arxiv.org/abs/2509.16965)

### 3.6 这一轴的空白，你可以做什么

我认为这里最值得做的是 **多对象联合蒸馏**，而不是再单独改 KL。

第一条可做的是：

$$
\text{policy distillation} + \text{advantage distillation} + \text{trace supervision}
$$

也就是同时教学生“怎么做”“哪一步值得做”“完整推理是怎么展开的”。当前文献通常只选其中一个主对象，很少联合建模。[arXiv+3arXiv+3arXiv+3](https://arxiv.org/pdf/2604.00626)

第二条可做的是 **branch-aware reasoning object**。RLKD 已经指出 flat CoT 难以传递 multi-branch structure，但这个方向还很早。你完全可以做“把 reasoning 树、candidate branch scores、branch-level regret”当蒸馏对象，而不是只蒸馏最终线性序列。[arXiv](https://arxiv.org/html/2505.16142v4?utm_source=chatgpt.com)

第三条可做的是 **uncertainty-distillation**。survey 已经把 uncertainty-aware feedback 列为 open problem，但大多数 work 仍把 teacher logit 当确定信号，而不是把 teacher confidence / entropy / disagreement 也当被蒸馏对象。[arXiv](https://arxiv.org/pdf/2604.00626)

---

## 4\. 你的目标是什么

### 4.1 压缩、提速：仍然是第一目标

GKD、MiniLLM、DistiLLM 的原始 framing 都还是典型 compression framing：把大模型能力迁到更小 student，同时降低推理成本。DistiLLM 还明确把训练效率做成卖点，报告 2.5–4.3× 训练速度提升。[arXiv+3arXiv+3arXiv+3](https://arxiv.org/abs/2306.13649?utm_source=chatgpt.com)

所以如果你要做“更容易中稿”的选题，压缩/提速依然是最稳的目标，因为评估标准最清楚、工业 relevance 最直接。[arXiv+1](https://arxiv.org/abs/2402.03898?utm_source=chatgpt.com)

### 4.2 提升 sample efficiency：这条线 2025–2026 很热

OPSD 直接报告对 GRPO 有 4–8× token efficiency 改善。SDPO 在 LiveCodeBench v6 上达到 GRPO 最终精度所需 generations 减少到 1/4。DistiLLM 关注的是训练时间效率；这些都说明“sample efficiency / token efficiency”已经从副目标变成主目标。[arXiv+2OpenReview+2](https://arxiv.org/abs/2601.18734?utm_source=chatgpt.com)

这个变化很重要，因为它意味着很多新 work 已不满足于“学生最后更强”，而是问“学生能否更省 rollout、更省 teacher query、更省 verifier cost”。[arXiv+1](https://arxiv.org/abs/2601.18734?utm_source=chatgpt.com)

### 4.3 跨任务泛化：有代表作，但不是多数论文的首要卖点

GKD 有 task-agnostic distillation，报告在 held-out BBH 和 MMLU 上有绝对提升。OPCD 强调在数学、text-based games 和 domain tasks 上保持更好的 OOD capability。Agent Distillation 也专门报告了 in-domain 和 out-of-domain generalization。[arXiv+2arXiv+2](https://arxiv.org/pdf/2306.13649)

但整体上看，**跨任务泛化不是当前 reasoning distillation 的绝对主轴**。很多强结果仍集中在 math、code、logic、scientific reasoning 这类较强可验证或半可验证任务。[arXiv+3arXiv+3arXiv+3](https://arxiv.org/abs/2501.12948)

### 4.4 推理能力迁移：已经是当前最强叙事

DeepSeek-R1 明确把“大模型 emergent reasoning patterns 下传给小模型”写成核心卖点。RLKD、OPSD、AGENTIC DISTILLATION 都是在围绕“如何迁移 reasoning，而不是只迁移答案”做文章。[OpenReview+3arXiv+3arXiv+3](https://arxiv.org/abs/2501.12948)

这也是为什么 reasoning distillation 现在的论文越来越不满足于传统 CE/KL：因为它们担心只学到“答题格式”，学不到“决策结构”。[arXiv+1](https://arxiv.org/html/2505.16142v4?utm_source=chatgpt.com)

### 4.5 解释性 / interpretability：目前更多是副产物，不是主目标

我检索到的文献里，FAIR 会让 teacher 解释学生错误，RLKD 会强调 reasoning 的 implicit multi-branch structure，AGENTIC DISTILLATION 还会分析 knowledge boundary expansion；但这些 work 的主评测指标仍然是准确率、泛化、训练效率、或 token efficiency，而不是 explanation faithfulness / provenance / interpretability 本身。[ACL Anthology+2arXiv+2](https://aclanthology.org/2025.findings-acl.217/)

所以这一轴的结论是：**解释性在文献里常被当作有益属性，而很少被当作第一优化目标**。这就是一个真实空白。[ACL Anthology+1](https://aclanthology.org/2025.findings-acl.217/)

---

## 5\. 把现有文献压成一个“研究地图”

如果粗略画图，当前研究最密集的组合是：

$$
\text{单 teacher} + \text{student self-rollout / mixed rollout} + \text{action distribution} + \text{压缩或推理迁移}
$$

代表是 GKD、MiniLLM、DistiLLM、OPSD、OPCD。[arXiv+2arXiv+2](https://arxiv.org/pdf/2604.00626)

第二密集的组合是：

$$
\text{RL后 reasoning teacher} + \text{teacher rollout / offline traces} + \text{reasoning trace} + \text{推理能力迁移}
$$

代表是 DeepSeek-R1 及其 distill 路线、FAIR、部分 CoT/committee distillation。[Hugging Face+1](https://huggingface.co/deepseek-ai/DeepSeek-R1)

最稀疏的组合则包括：

$$
\text{多 teacher} + \text{on-policy rollout} + \text{advantage/value/object-level hybrid} + \text{agent/generalization/interpretability}
$$

以及

$$
\text{privileged/context teacher} + \text{multi-turn environment distribution} + \text{state-value or tool-policy distillation}.
$$

这些方向要么刚起步，要么我没有检索到成熟主线。[arXiv+3arXiv+3arXiv+3](https://arxiv.org/abs/2602.04942?utm_source=chatgpt.com)

---

## 6\. 最值得你展开的研究空白

我按“可写成论文题目”的粒度给你。

### 方向 A：多 teacher 的 on-policy committee distillation

现有多 teacher work 更多是 offline peer review，而 on-policy OPD 主线又几乎都假设单 teacher。你可以做的是：让 student 在 self-rollout 上，只在高不确定状态查询 committee，并由 disagreement / confidence / verifier 来做 teacher selection。这个方向同时击中 survey 的 uncertainty-aware feedback 与 underexplored combinations。[ACL Anthology+2arXiv+2](https://aclanthology.org/2025.findings-acl.217/)

### 方向 B：从“蒸馏 action”升级到“蒸馏 decision geometry”

现在主线大多蒸馏 action distribution，少量工作蒸馏 value/advantage，但几乎没有系统把三者联合起来。一个很强的题目是：

$$
\text{policy logits} + \text{advantage} + \text{branch structure}
$$

联合蒸馏。你可以借鉴 ADPA、TVKD、RLAD、RLKD，但把它们整合成一个统一框架。[arXiv+3arXiv+3arXiv+3](https://arxiv.org/abs/2502.17927)

### 方向 C：context / privileged information 的 agent-level distillation

OPCD 和 PI-Distill 已经证明“teacher 可以是 context-conditioned 或 PI-conditioned policy”。但 survey 同时指出 agent-level distillation 仍然薄弱。把这两条线结合，做 **tool-using / web / API agent 的 privileged-policy distillation**，很有潜力。[arXiv+2arXiv+2](https://arxiv.org/pdf/2602.12275)

### 方向 D：state-dependent rollout scheduling

现在绝大多数方法只调一个全局 $\lambda$、$\alpha$、replay ratio。真正值得做的是按题目难度、student entropy、teacher calibration、verifier disagreement 来动态决定：

-   用 dataset 还是 self-rollout；
    
-   用 trace 还是 logits；
    
-   用 KL 还是 advantage signal。
    

这条线直接对应 survey 点名的 curriculum-driven sampling 与 uncertainty-aware OPD。[arXiv](https://arxiv.org/pdf/2604.00626)

### 方向 E：显式 Q/value distillation for LLM agents

这是我觉得最“有新意”的一块。我没有检索到已经形成主线的、面向通用 LLM OPD 的显式 Q-function distillation 家族；现有更像是 value shaping、advantage guidance、或 trust-region ratio。若你能把 tool-using agent 的 state-action value 显式蒸馏给小模型，这会和当前主线明显错位。[arXiv+2arXiv+2](https://arxiv.org/abs/2509.16965)

### 方向 F：把 interpretability / provenance 变成第一目标

现在 explanation 多半只是辅助材料，而不是训练目标。你可以反过来做：让 student 不仅复现 teacher performance，还要复现 **reasoning provenance、error attribution、branch justification**。这在 math/code/science reasoning 上尤其自然，因为 FAIR 和 RLKD 已经说明“错误解释”和“branch structure”是可见、可操作的对象。[ACL Anthology+1](https://aclanthology.org/2025.findings-acl.217/)

### 方向 G：distillation scaling laws for OPD

survey 明确说 off-policy distillation scaling laws 已开始出现，但 OPD 还缺“teacher size × rollout budget × feedback type × student size”的标度规律。这个方向不 flashy，但非常硬核，也很容易做成有说服力的系统论文。[arXiv](https://arxiv.org/pdf/2604.00626)

---

## 7\. 如果你想挑一个最容易做出成果的切口

我会推荐这三个，按“创新性 × 可做性”排序。

第一，**uncertainty-aware mixed OPD**。它不需要你重写整个训练范式，只要把 teacher query / rollout mixture 从全局超参改成 state-dependent policy，就已经有明确增量和明确 baselines。[arXiv+2arXiv+2](https://arxiv.org/pdf/2604.00626)

第二，**advantage + logits 的联合蒸馏**。因为当前 action distillation 和 value/advantage distillation 还是两条分开的线，把它们统一起来很自然。[arXiv+2arXiv+2](https://arxiv.org/abs/2502.17927)

第三，**agent-level privileged-policy distillation**。如果你想做更前沿但更难的题，这条线最接近未来两年的真实需求。[arXiv+2NeurIPS+2](https://arxiv.org/abs/2602.04942?utm_source=chatgpt.com)

我的总体判断是：**下一波真正有意思的工作，不会只是再发明一个新 KL，而会是在 teacher 类型、student 训练分布、蒸馏对象三者之间做新的组合。** 当前文献的空白，恰恰就在这些“组合层”而不在单一 loss 层。[arXiv+1](https://arxiv.org/pdf/2604.00626)

你要是愿意，我下一条可以直接把这些空白整理成一份 **可投稿的 research agenda**：每个方向给出“问题定义、最小可行算法、baseline、评测集、风险点”。

![](https://www.google.com/s2/favicons?domain=https://huggingface.co&sz=32)

![](https://www.google.com/s2/favicons?domain=https://aclanthology.org&sz=32)

![](https://www.google.com/s2/favicons?domain=https://arxiv.org&sz=32)

来源

You: 

把这些空白整理成一份 可投稿的 research agenda：每个方向给出“问题定义、最小可行算法、baseline、评测集、风险点”。

ChatGPT: 

我在把这些空白收敛成“可投稿题目”，并补上可直接落地的 baseline 和评测集。为了避免把研究计划写成空泛方向，我会尽量把每个题目压成“最小可行版本 + 明确对照 + 失败风险”。

我已经把代表方法和它们各自最适合作 baseline 的位置对齐了。接下来我会把 agenda 压成“能开题”的粒度：每个方向只保留一个最小可行算法、一个主指标组、和最关键的失败模式。

Thought for 1m 53s

下面这份 agenda 不是“泛方向清单”，而是按**可投稿**来写的：每个方向都收敛到“问题定义、最小可行算法、baseline、评测集、风险点”。我优先挑的是那些和当前主线**有明确错位**、但又**不需要先搭一个超大工业系统**才能验证的题。总体判断基于这篇 OPD survey 提出的开放问题，以及近两年的代表工作：GKD、MiniLLM、DistiLLM、FAIR、OPSD、OPCD、π-Distill、RLKD、SDPO、RLAD、Structured Agent Distillation、Agent Distillation、TVKD、ADPA。survey 明确把 uncertainty-aware feedback、agent-level distillation、以及 OPD scaling laws 视为尚未解决的关键问题；而现有方法大多集中在单 teacher、action/logit 蒸馏、以及固定或简单 mixed rollout 上。[arXiv+14arXiv+14arXiv+14](https://arxiv.org/abs/2604.00626?utm_source=chatgpt.com)

我建议优先考虑 6 个方向。前 3 个最容易落地，后 3 个更有“新题味道”。

## 1) 不确定性感知的多 Teacher On-Policy Distillation

**问题定义**  
现在的 OPD 主线基本假设只有一个 teacher；多 teacher 的代表作 FAIR 主要还是 offline rationale 筛选与 peer-review，而不是 student self-rollout 上的动态 teacher 选择。一个自然空白是：**当 student 在自己的 rollout 上进入高不确定状态时，是否应由不同 teacher 分工提供 logits、critique、或 verifier-style feedback**。这个方向直接命中 survey 提到的 uncertainty-aware feedback，但目前公开主线里还没有成熟的“committee-based OPD”范式。[arXiv+1](https://arxiv.org/abs/2604.00626?utm_source=chatgpt.com)

**最小可行算法**  
先做一个极简版本，不要一上来就搞复杂 committee。  
让 student 自己 rollout；在每个 step 或每个 reasoning segment 计算一个查询分数，例如 student entropy、top-2 margin、或 rollout-level verifier disagreement。只有当分数超过阈值时才触发 teacher routing。routing 可以做成三路：

1.  白盒 teacher 给 token logits。
    
2.  黑盒 teacher 给 textual critique。
    
3.  verifier 只给 outcome reward。  
    训练目标先别太花，直接用一个混合损失：
    

$$
L = \lambda_{\text{logit}} L_{\text{KD}} + \lambda_{\text{critique}} L_{\text{critique-distill}} + \lambda_{\text{reward}} L_{\text{RL}}
$$

其中关键创新不在损失，而在**state-dependent teacher query policy**。这比“固定全部问 teacher”更像一篇独立论文。这个设计和 GKD 的 on-policy student rollout、FAIR 的多 teacher 质检逻辑是兼容的，但组合在一起的公开系统仍很少见。[arXiv+2arXiv+2](https://arxiv.org/abs/2306.13649?utm_source=chatgpt.com)

**Baseline**  
第一组是单 teacher OPD：GKD、MiniLLM、DistiLLM。第二组是多 teacher 但 offline：FAIR。第三组是 reward/self-distill 风格：OPSD、SDPO。你真正要赢的对象不是某一篇论文，而是两类 baseline：

1.  “一个强 teacher 全程监督”；
    
2.  “多个 teacher 但只在离线数据上做筛选”。[arXiv+5arXiv+5arXiv+5](https://arxiv.org/abs/2306.13649?utm_source=chatgpt.com)
    

**评测集**  
首选 competition math，因为 teacher disagreement 与错误纠正最清楚，且 OPSD 已在 AIME 2024、AIME 2025、HMMT 2025 上给出强 baseline。第二组可加 commonsense / logic reasoning，用 FAIR 的任务类型对齐。若想再做代码，可接 LiveCodeBench v6，因为 rich feedback 很适合 teacher routing。[arXiv+2arXiv+2](https://arxiv.org/html/2601.18734v3?utm_source=chatgpt.com)

**风险点**  
最大风险不是实现，而是**teacher arbitration 没有比单 teacher 更值钱**。如果 committee 只是平均化，可能只会增加查询成本。第二个风险是 teacher disagreement 本身未必意味着“值得学”，有时只是 teacher 风格不同。第三个风险是实验成本：多 teacher API/query 开销会很快吃掉 OPD 的效率收益。这个题要赢，必须把“单位 teacher-query 的收益”做成核心指标。[arXiv+1](https://arxiv.org/abs/2604.00626?utm_source=chatgpt.com)

## 2) 状态依赖的 Mixed Rollout Scheduling

**问题定义**  
现有 work 虽然已经不是纯 off-policy，但大多还是用**全局常数**控制数据混合比例。GKD 用混合系数在 dataset rollout 和 student rollout 间插值；MiniLLM 做 teacher-mixed sampling；DistiLLM 用 adaptive off-policy 和 replay buffer 提高效率。空白在于：**混合比例是否应该随样本难度、推理阶段、student 置信度、或者 teacher calibration 动态变化**。[arXiv+3arXiv+3arXiv+3](https://arxiv.org/abs/2306.13649?utm_source=chatgpt.com)

**最小可行算法**  
做一个两层调度器就够：  
外层决定这道题更偏 off-policy 还是 on-policy；内层决定 rollout 到第几步后切到 student self-rollout。  
例如：

$$
\lambda(x,t) = \sigma\!\bigl( a\cdot \text{difficulty}(x) + b\cdot \text{entropy}_\theta(y_{<t}) + c\cdot t/T \bigr)
$$

然后用

$$
\pi_{\text{mix}}(x,t) = (1-\lambda(x,t))\,\pi_{\text{teacher-data}} + \lambda(x,t)\,\pi_\theta
$$

最小版本甚至可以不学调度器，只用 hand-crafted curriculum：前半程 off-policy，后半程 on-policy；简单题 off-policy，困难题 on-policy。只要证明“动态调度优于固定 $\lambda$”就够了。这个题最像一篇工程味和理论味兼顾的 EMNLP/ICLR paper。[arXiv+3arXiv+3arXiv+3](https://arxiv.org/abs/2306.13649?utm_source=chatgpt.com)

**Baseline**  
固定 $\lambda$ 的 GKD；teacher-mix 的 MiniLLM；adaptive off-policy 的 DistiLLM；如果做 reasoning，可再加 OPSD 或 RLAD 作为 on-policy 强 baseline。[arXiv+4arXiv+4arXiv+4](https://arxiv.org/abs/2306.13649?utm_source=chatgpt.com)

**评测集**  
如果要先求稳，我建议两组：  
一组是数学推理，沿用 AIME 2024 / 2025、HMMT 2025。另一组是 text-based games / domain tasks，因为 OPCD 已证明这些任务对 on-policy context distillation 很敏感。[arXiv+1](https://arxiv.org/html/2601.18734v3?utm_source=chatgpt.com)

**风险点**  
最大风险是“动态调度其实只是另一个超参数系统”，结果难以解释。第二个风险是 improvement 只来自更多 student rollout，而不是调度本身。要避免这个问题，必须控制**总 teacher calls、总 generated tokens、总训练 FLOPs**。否则 reviewer 很容易说你只是花了更多算力。[arXiv+1](https://arxiv.org/abs/2402.03898?utm_source=chatgpt.com)

## 3) 联合蒸馏 Policy + Advantage + Trace

**问题定义**  
当前文献在蒸馏对象上是分裂的：GKD/MiniLLM/DistiLLM 主要蒸馏 action distribution；RLKD 关心 reasoning structure；ADPA、TVKD、RLAD 则在 preference/value/advantage 上加入更细粒度的指导。一个明显空白是：**能否把“做什么”“为什么值得做”“推理如何展开”三类信号联合蒸馏到同一个 student**。目前公开文献多是其中之一，不是系统联合建模。[arXiv+4arXiv+4arXiv+4](https://arxiv.org/abs/2604.00626?utm_source=chatgpt.com)

**最小可行算法**  
做三头损失，不需要复杂架构。  
第一头是 token-level policy distillation：

$$
L_{\pi} = \sum_t D_{\mathrm{KL}}(p_T(\cdot\mid s_t)\,\|\,p_\theta(\cdot\mid s_t))
$$

第二头是 teacher-derived advantage regression 或 ranking loss：

$$
L_A = \sum_t \bigl( A_T(s_t,a_t)-\hat A_\theta(s_t,a_t) \bigr)^2
$$

或者只做 pairwise ranking。  
第三头是 trace-level consistency，最小版本可用 segment alignment 或 outcome-conditioned rationale loss。总目标：

$$
L = L_{\pi} + \alpha L_A + \beta L_{\text{trace}}.
$$

如果担心太重，第一版可以不学显式 value head，而是把 advantage 离散成 high / low / neutral 三档做分类。这样实现难度会显著下降。这个方向是把 ADPA、TVKD、RLAD 和 RLKD 拼到一套统一框架里。[arXiv+3arXiv+3arXiv+3](https://arxiv.org/abs/2502.17927?utm_source=chatgpt.com)

**Baseline**  
只蒸馏 policy：GKD、MiniLLM、DistiLLM。  
只蒸馏 structure：RLKD。  
只蒸馏 preference/value：ADPA、TVKD。  
与 RL 融合的强 baseline：RLAD。[arXiv+6arXiv+6arXiv+6](https://arxiv.org/abs/2306.13649?utm_source=chatgpt.com)

**评测集**  
这个方向最适合双赛道评测。  
推理赛道：AIME 2024 / 2025、HMMT 2025、逻辑推理 benchmark。  
偏好对齐赛道：MT-Bench、AlpacaEval、Open LLM Leaderboard，TVKD 已用这些做 preference distillation 评测。[arXiv+2arXiv+2](https://arxiv.org/html/2601.18734v3?utm_source=chatgpt.com)

**风险点**  
风险一是 multi-objective interference：policy loss 和 advantage/trace loss 可能互相抢梯度。风险二是 teacher-derived advantage 本身可能不稳定，尤其在长链推理中 credit assignment 很噪。风险三是 reviewer 会问“为什么不直接 RL”。所以论文必须证明：在同等 rollout 预算下，你比纯 RL 或纯 KD 更 sample-efficient。[arXiv+2arXiv+2](https://arxiv.org/abs/2602.22495?utm_source=chatgpt.com)

## 4) 面向 Agent 的 Privileged / Context Policy Distillation

**问题定义**  
OPCD 说明 context-conditioned teacher 可以把 in-context knowledge 内化到参数中；π-Distill/Privileged Information Distillation 则把 teacher 定义为 training-time 可见 privileged information 的 policy，并专门面向 multi-turn agentic environments。与此同时，Structured Agent Distillation 和 Agent Distillation 证明了 agent 轨迹蒸馏是有效的，但大多仍是 imitation-centric。真正的空白是：**把 on-policy OPD、privileged/context teacher、以及多轮 agent 环境放进同一个统一蒸馏框架**。[arXiv+3arXiv+3arXiv+3](https://arxiv.org/abs/2602.12275?utm_source=chatgpt.com)

**最小可行算法**  
先不要直接做 web agent。最小版本选 text-based game 或 tool-use environment。  
teacher 观察：

$$
s_t^{T} = (x,\ \text{history},\ \text{tool state},\ \text{privileged context})
$$

student 观察：

$$
s_t^{S} = (x,\ \text{history},\ \text{tool state})
$$

student 在自己的轨迹上采样动作，teacher 在同一状态但带 privileged/context 的版本上给 policy target。损失先用 reverse KL 或 per-action distillation：

$$
L = \sum_t D_{\mathrm{KL}} \bigl( \pi_T(\cdot\mid s_t^{T}) \;\|\; \pi_\theta(\cdot\mid s_t^{S}) \bigr)
$$

如果想更像 OPD，再加一个 selective RL 项，只在 teacher 对 student 的当前动作给出高 regret 时施加 imitation。这个最小框架和 OPCD、π-Distill、Structured Agent Distillation 是自然兼容的。[arXiv+2arXiv+2](https://arxiv.org/abs/2602.12275?utm_source=chatgpt.com)

**Baseline**  
context distillation / prompt distillation baseline：OPCD。  
privileged-information baseline：π-Distill、OPSD。  
agent imitation baseline：Structured Agent Distillation、Agent Distillation。  
若加 RL，再对比 RLAD 或 SDPO。[arXiv+6arXiv+6arXiv+6](https://arxiv.org/abs/2602.12275?utm_source=chatgpt.com)

**评测集**  
最稳妥的是 ALFWorld、WebShop、HotPotQA-ReAct，这三套已被 Structured Agent Distillation 使用；若想强调 tool-use 与跨域泛化，再补 Agent Distillation 的 retrieval / code 工具任务设置。[arXiv+2arXiv+2](https://arxiv.org/abs/2505.13820?utm_source=chatgpt.com)

**风险点**  
第一，agent 任务的 variance 很大，实验很容易被 prompt、tool latency、environment seed 左右。第二，privileged context 设计不好会导致问题“过于简单”，reviewer 会质疑这是不是泄露了答案。第三，多轮 agent setting 的评估成本明显高于纯 text reasoning，所以第一版最好只做 1–2 个 environment。[arXiv+2arXiv+2](https://arxiv.org/abs/2602.04942?utm_source=chatgpt.com)

## 5) Branch-Aware Reasoning Distillation

**问题定义**  
RLKD 的核心批评很尖锐：SFT 式 reasoning distillation 只是模仿老师给出的那一条线性 CoT，而真实 reasoning 可能是隐含的 multi-branch 结构。现在大多数蒸馏方法仍把 reasoning 当 flat sequence 学，这意味着 student 学到的常常是“表面步骤”，不是“分支选择规则”。这在数学、逻辑、规划类任务上是非常真实的空白。[arXiv](https://arxiv.org/abs/2505.16142?utm_source=chatgpt.com)

**最小可行算法**  
不要一开始就建完整 reasoning tree。最小版本做“候选分支 + 分支偏好”就够。  
对于每个问题，用 teacher 生成 $k$ 条候选 reasoning branches，定义一个 branch scorer（可用 verifier、teacher reranker、或结构 reward）。student 的训练不再只拟合单条最佳轨迹，而是学习：

$$
p_\theta(b_i \mid x)
$$

以及 branch 内部的 token policy。总目标可以是：

$$
L = L_{\text{branch-rank}} + \gamma L_{\text{within-branch}}
$$

其中 $L_{\text{branch-rank}}$ 让 student 学“该走哪类分支”，$L_{\text{within-branch}}$ 再学分支内部展开。第一版甚至可以只做 binary branching：正确分支 vs 干扰分支。只要证明 branch-level supervision 比单条 CoT imitation 更强，就已经够新。[arXiv](https://arxiv.org/abs/2505.16142?utm_source=chatgpt.com)

**Baseline**  
CoT SFT / SeqKD。  
RLKD。  
若想加 on-policy 对比，可用 OPSD 或 GKD 式 on-policy KD。[arXiv+2arXiv+2](https://arxiv.org/abs/2505.16142?utm_source=chatgpt.com)

**评测集**  
首选 competition math 与逻辑推理，因为“分支选择错误”最可观测。AIME 2024 / 2025、HMMT 2025 都适合；若要更通用，可加深推理 logic benchmarks。[arXiv+1](https://arxiv.org/html/2601.18734v3?utm_source=chatgpt.com)

**风险点**  
最大的坑是 branch extraction 很可能不稳定：teacher 生成的多分支未必真的对应“不同思路”，也可能只是表述变化。第二个坑是 branch reward 设计过重，会把题目变成“训练一个 reranker”，反而偏离 distillation 主线。这个方向要做成，最好先把分支表示压到非常轻量。[arXiv](https://arxiv.org/abs/2505.16142?utm_source=chatgpt.com)

## 6) OPD Scaling Laws 与 Compute-Optimal Recipes

**问题定义**  
survey 明确把 distillation scaling laws 列为开放问题，尤其是 OPD 还缺少“teacher size、student size、rollout budget、feedback type、mixture ratio”之间的经验规律。现有论文通常证明某方法有效，但很少告诉你**什么时候值得花 on-policy distillation tax，什么时候不值得**。这类工作学术上可能不如新算法 flashy，但很容易成为后续方法论文都会引用的“基础图谱”。[arXiv](https://arxiv.org/abs/2604.00626?utm_source=chatgpt.com)

**最小可行算法**  
这不是发明新 loss，而是做系统实验设计。  
固定 3 个 student size、2 个 teacher size、3 种 feedback type（logit / reward / self-distill）、3 个 rollout mixture setting（off-policy / mixed / pure on-policy），然后拟合一个经验模型：

$$
\Delta \text{Perf} = f( N_{\text{student}}, N_{\text{teacher}}, B_{\text{rollout}}, \text{feedback}, \lambda_{\text{mix}} )
$$

重点不是 fancy fitting，而是回答 3 个问题：

1.  何时 on-policy 相对 off-policy 才开始“值回票价”？
    
2.  哪类 feedback 在小 student 上最划算？
    
3.  教师越强是否总值得更高查询成本？  
    这是最像“NeurIPS/ICML systems + empirical study”的题。[arXiv+5arXiv+5arXiv+5](https://arxiv.org/abs/2604.00626?utm_source=chatgpt.com)
    

**Baseline**  
不是单论文 baseline，而是 recipe baseline：  
off-policy SeqKD / SFT；  
mixed GKD / DistiLLM；  
pure-ish on-policy MiniLLM / OPSD；  
RL-style self-distill 如 SDPO。[arXiv+4arXiv+4arXiv+4](https://arxiv.org/abs/2306.13649?utm_source=chatgpt.com)

**评测集**  
必须选可批量跑、自动评测的集合。我建议一组 math reasoning，一组 code / tool use，一组 preference-alignment。数学可用 AIME/HMMT 风格；代码与 rich feedback 可用 LiveCodeBench v6；对齐则可用 MT-Bench、AlpacaEval。这样能覆盖三种反馈形态。[arXiv+2arXiv+2](https://arxiv.org/html/2601.18734v3?utm_source=chatgpt.com)

**风险点**  
最大风险是论文被认为“只是大规模 ablation”。解决办法是让研究问题足够尖：不是“谁更好”，而是“何时该用哪种 OPD recipe”。第二个风险是计算成本高，所以第一版一定要选可自动评测、训练曲线稳定的 setting。[arXiv](https://arxiv.org/abs/2604.00626?utm_source=chatgpt.com)

## 我对这 6 个方向的投稿优先级建议

如果你想要**最快做出一篇扎实论文**，我建议顺序是：  
先做 **方向 2：状态依赖 mixed rollout scheduling**，因为改动最小、baseline 最清楚、最容易证明增益不是偶然。它直接建立在 GKD / MiniLLM / DistiLLM 之上，比较像“把现有 OPD 从全局 mixing 推到状态依赖 mixing”。[arXiv+2arXiv+2](https://arxiv.org/abs/2306.13649?utm_source=chatgpt.com)

如果你想要**更像新方法论文**，我会优先 **方向 3：联合蒸馏 policy + advantage + trace**。这条线能把 ADPA、TVKD、RLAD、RLKD 几条目前分散的支线合到一起，理论叙事也更完整：你不是只在教 student “动作”，而是在教它“局部策略 + 局部价值 + 全局推理结构”。[arXiv+3arXiv+3arXiv+3](https://arxiv.org/abs/2505.16142?utm_source=chatgpt.com)

如果你想押注**未来 1–2 年最可能扩张的方向**，那就是 **方向 4：agent 的 privileged/context policy distillation**。survey 已经把 agent-level distillation 点成开放问题，而 OPCD、π-Distill、Structured Agent Distillation 其实已经把所需组件都摆在桌面上了，只是还没被完整拼起来。[arXiv+3arXiv+3arXiv+3](https://arxiv.org/abs/2604.00626?utm_source=chatgpt.com)

我最不建议第一篇就做的是方向 1 和方向 6。不是因为它们不重要，而是因为一个容易被 teacher 成本拖住，一个容易被算力拖住。

如果你愿意，我下一条可以继续把其中一个方向直接写成 **开题版 proposal**：包括题目、摘要、方法段、实验段、主表设计和预期审稿人质疑点。

![](https://www.google.com/s2/favicons?domain=https://arxiv.org&sz=32)

来源

| 方法族 / 现状位置                                    | Teacher 是谁                                            | Student 在什么分布上学                                                 | 主要蒸馏对象                                                      | 主要目标                                   | 代表方法                                                                                                                                                                                                                                                                                                                                | 当前优点                                                                                                                                                                                                                  | 当前短板 / 空白                                                                                                                                                                                                                                     |
| --------------------------------------------- | ----------------------------------------------------- | --------------------------------------------------------------- | ----------------------------------------------------------- | -------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 经典 off-policy KD / SeqKD 仍是工业底座               | 单个 teacher，通常是更大或更强的 LLM                              | offline dataset 或 teacher rollout                               | action distribution、teacher trace                           | 压缩、提速、初步能力迁移                           | Survey 对主流现状的总结；SeqKD 在 survey 第 2 章被作为 off-policy 基线组织。([arXiv](https://arxiv.org/abs/2604.00626?utm_source=chatgpt.com "A Survey of On-Policy Distillation for Large Language Models"))                                                                                                                                           | 稳定、便宜、易扩展，适合先做 warm-up。([arXiv](https://arxiv.org/abs/2604.00626?utm_source=chatgpt.com "A Survey of On-Policy Distillation for Large Language Models"))                                                              | 训练分布与推理分布不一致，exposure bias 明显；学生不会在自己的错误前缀上学习。([arXiv](https://arxiv.org/abs/2604.00626?utm_source=chatgpt.com "A Survey of On-Policy Distillation for Large Language Models"))                                                               |
| 白盒 on-policy KD 主线                            | 单个白盒 teacher                                          | student self-rollout 或 mixed rollout                            | token/action distribution                                   | 缓解 distribution mismatch，同时保留 KD 的稳定性  | GKD：在 student 生成序列上接收 teacher 反馈，并允许不同 divergence；在 summarization、translation、arithmetic reasoning 和 task-agnostic instruction distillation 上验证。([arXiv](https://arxiv.org/abs/2306.13649?utm_source=chatgpt.com "On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes"))                               | 是 OPD 主线中最“范式定义型”的方法，最清楚地把问题写成“学生在自己轨迹上被 teacher 纠偏”。([arXiv](https://arxiv.org/abs/2306.13649?utm_source=chatgpt.com "On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes"))            | 仍默认单 teacher；混合比例通常是全局超参，不是状态依赖调度。([arXiv](https://arxiv.org/abs/2306.13649?utm_source=chatgpt.com "On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes"))                                                       |
| reverse-KL / policy-gradient 型 OPD            | 单个白盒 teacher                                          | 主要是 student rollout，并用少量 teacher-mix 稳定训练                       | sequence-level policy / action distribution                 | 提升生成质量、校准与长文本生成                        | MiniLLM：以 reverse KL 为目标，强调对 generative LM 更合适，并通过优化策略降低 exposure bias、改善 calibration。([arXiv](https://arxiv.org/abs/2306.08543?utm_source=chatgpt.com "MiniLLM: Knowledge Distillation of Large Language Models"))                                                                                                                 | 把 OPD 从“teacher-forcing KD”推进到“真正按学生分布优化”的 sequence-level 框架。([arXiv](https://arxiv.org/abs/2306.08543?utm_source=chatgpt.com "MiniLLM: Knowledge Distillation of Large Language Models"))                            | 训练方差较高，工程上通常仍需要 teacher-mixed sampling 等稳定技巧。([arXiv](https://arxiv.org/abs/2306.08543?utm_source=chatgpt.com "MiniLLM: Knowledge Distillation of Large Language Models"))                                                                    |
| 稳定化 / 高效化 OPD 近邻路线                            | 单个 teacher                                            | adaptive off-policy + replay / student-generated outputs        | skewed KL 下的 policy matching                                | 在保留 on-policy 信息的同时提效率                 | DistiLLM：提出 skew KLD 和 adaptive off-policy，目标是兼顾效果与训练效率。([arXiv](https://arxiv.org/abs/2402.03898?utm_source=chatgpt.com "Towards Streamlined Distillation for Large Language Models"))                                                                                                                                             | 很适合工程实践，因为它显式优化 sample efficiency / training efficiency。([arXiv](https://arxiv.org/abs/2402.03898?utm_source=chatgpt.com "Towards Streamlined Distillation for Large Language Models"))                               | 更像 OPD 连续谱中的“折中点”，不是最纯粹的 self-rollout OPD；对“什么时候该更 on-policy”仍缺统一规律。([arXiv](https://arxiv.org/abs/2604.00626?utm_source=chatgpt.com "A Survey of On-Policy Distillation for Large Language Models"))                                         |
| self-distillation / teacher-free OPD          | 同一模型的 teacher/student 视图，或历史版本自举                      | student self-rollout                                            | context-conditioned policy、token divergence                 | 减少对外部强 teacher 的依赖，提高 token efficiency | OPSD：同一模型在 privileged context 下当 teacher、无 privileged context 下当 student，在 student 自己轨迹上做 per-token divergence；报告对 GRPO 的 4–8× token efficiency 改善。([arXiv](https://arxiv.org/abs/2601.18734?utm_source=chatgpt.com "Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models"))                              | 很适合 reasoning 任务，因为很多数据集自带可验证轨迹或可构造 privileged trace。([arXiv](https://arxiv.org/abs/2601.18734?utm_source=chatgpt.com "Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models"))              | 仍依赖“可用的 privileged 信息”或较强自我 rationalization；真正纯 teacher-free、可扩展到更复杂 agent setting 的证据仍不足。([arXiv](https://arxiv.org/abs/2601.18734?utm_source=chatgpt.com "Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models")) |
| context / privileged-information distillation | context-conditioned teacher，或 PI-conditioned teacher  | student self-rollout / agent rollout                            | context-conditioned policy、action-only PI policy            | 把 prompt / context / PI 中的能力内化到参数里     | OPCD：把 on-policy distillation 与 context distillation结合，在数学、text-based games、domain tasks 上优于基线；π-Distill/PI-Distill 面向 multi-turn agentic environments。([arXiv](https://arxiv.org/abs/2602.12275?utm_source=chatgpt.com "On-Policy Context Distillation for Language Models"))                                                      | 把“蒸馏对象”从普通 token logits 扩展到“带额外信息条件的 policy”，很适合 agent、tool use、system prompt internalization。([arXiv](https://arxiv.org/abs/2602.12275?utm_source=chatgpt.com "On-Policy Context Distillation for Language Models")) | 目前这条线还没有和更成熟的 OPD 调度、uncertainty routing、多 teacher 机制充分结合。([arXiv](https://arxiv.org/abs/2604.00626?utm_source=chatgpt.com "A Survey of On-Policy Distillation for Large Language Models"))                                                   |
| 多 teacher / committee reasoning distillation  | 多个 experts                                            | 目前主要是 offline rationale generation / filtering                  | reasoning trace、peer-review critique                        | 提高 rationale 质量，减少单 teacher 偏差         | FAIR / Learning from Committee：用 mixture of teachers 与 peer-review 做 reasoning distillation。([ACL Anthology](https://aclanthology.org/2025.findings-acl.217/?utm_source=chatgpt.com "Reasoning Distillation from a Mixture of Teachers with Peer ..."))                                                                             | 说明“teacher 不一定必须是单个 expert”，而且 peer-review 能帮助筛 rationale。([ACL Anthology](https://aclanthology.org/2025.findings-acl.217/?utm_source=chatgpt.com "Reasoning Distillation from a Mixture of Teachers with Peer ...")) | 目前更偏 offline 数据构建，而不是 on-policy multi-teacher OPD；“teacher 何时被查询、如何按状态路由”几乎没被系统解决。([ACL Anthology](https://aclanthology.org/2025.findings-acl.217/?utm_source=chatgpt.com "Reasoning Distillation from a Mixture of Teachers with Peer ...")) |
| RL-aware / reward-guided distillation         | RL 后 teacher、或带 reward/value/advantage 信号的 teacher    | student self-rollout、mixed rollout、或 offline preference data    | reward / value / advantage / branch structure               | 推理迁移、对齐、sample efficiency              | RLKD 用 RL 迁移 implicit multi-branch reasoning structure；RLAD 把 teacher guidance 直接并入 trust-region ratio update；TVKD 用 teacher value 做 reward shaping；ADPA 用 teacher advantage 辅助 preference alignment。([arXiv](https://arxiv.org/html/2505.16142v4?utm_source=chatgpt.com "RLKD: Distilling LLMs' Reasoning via Reinforcement ...")) | 已经开始从“蒸馏 action”扩展到“蒸馏价值判断与结构偏好”。([arXiv](https://arxiv.org/html/2505.16142v4?utm_source=chatgpt.com "RLKD: Distilling LLMs' Reasoning via Reinforcement ..."))                                                       | 这条线还没成为 OPD 主轴；显式 Q-function distillation 尤其稀缺。([arXiv](https://arxiv.org/abs/2604.00626?utm_source=chatgpt.com "A Survey of On-Policy Distillation for Large Language Models"))                                                              |
| agent distillation                            | 单 teacher agent、结构化 teacher pipeline、或多 agent teacher | teacher trajectories、structured agent traces、或 reusable modules | reasoning span、action span、tool-use policy、MCP-like modules | 压缩 agent 成本、跨环境泛化                      | Structured Agent Distillation 用 [REASON]/[ACT] span 级监督；AgentDistill 走 training-free MCP 复用路线；Agent-as-Annotators 显示 structured distillation 可转移到 unseen web environments。([arXiv](https://arxiv.org/abs/2505.13820?utm_source=chatgpt.com "Structured Agent Distillation for Large Language Model"))                               | agent 蒸馏已证明“不是只能 replay 全轨迹”，可以做结构化分段与可复用模块。([arXiv](https://arxiv.org/abs/2505.13820?utm_source=chatgpt.com "Structured Agent Distillation for Large Language Model"))                                               | 但与 OPD 主线仍未完全打通；survey 也把 agent-level distillation 列为开放问题。([arXiv](https://arxiv.org/abs/2604.00626?utm_source=chatgpt.com "A Survey of On-Policy Distillation for Large Language Models"))                                                   |

| 轴               | 当前主流覆盖                                                                                                                                                                                                                                   | 代表文献/现象                                                                                                                                                                                                                                                                                   | 明显空白                                                                                                                                                                                                                                      | 更值得做的切口                                                                                      |
| --------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------- |
| Teacher 是谁      | **单个强 teacher** 仍是主流；其次是 self-distillation / PI-conditioned teacher。([arXiv](https://arxiv.org/abs/2306.13649?utm_source=chatgpt.com "On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes"))                | GKD、MiniLLM、DistiLLM、OPSD、OPCD、π-Distill。([arXiv](https://arxiv.org/abs/2306.13649?utm_source=chatgpt.com "On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes"))                                                                                            | **多 teacher on-policy distillation** 很稀缺；committee 更多停留在 offline rationale 筛选。([ACL Anthology](https://aclanthology.org/2025.findings-acl.217/?utm_source=chatgpt.com "Reasoning Distillation from a Mixture of Teachers with Peer ...")) | uncertainty-aware teacher routing、heterogeneous teachers（白盒 logits + 黑盒 critique + verifier） |
| Student 在什么分布上学 | 从 offline dataset / teacher rollout 向 mixed rollout、student self-rollout 过渡，但主流仍是“全局混合系数”。([arXiv](https://arxiv.org/abs/2604.00626?utm_source=chatgpt.com "A Survey of On-Policy Distillation for Large Language Models"))              | GKD 的全局 mixture、MiniLLM 的 teacher-mixed sampling、DistiLLM 的 adaptive off-policy/replay。([arXiv](https://arxiv.org/abs/2306.13649?utm_source=chatgpt.com "On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes"))                                              | **状态依赖的 rollout 调度** 还没有形成主线；agent environment distribution 更缺。([arXiv](https://arxiv.org/abs/2604.00626?utm_source=chatgpt.com "A Survey of On-Policy Distillation for Large Language Models"))                                          | state-dependent mixed rollout scheduling；agent trajectory distribution scheduling            |
| 蒸馏什么对象          | **action/logit distribution** 最成熟；其次是 reasoning trace；再往外才是 value/advantage、context-conditioned policy。([arXiv](https://arxiv.org/abs/2604.00626?utm_source=chatgpt.com "A Survey of On-Policy Distillation for Large Language Models")) | GKD/MiniLLM/DistiLLM 蒸 action；RLKD 蒸 reasoning structure；TVKD/ADPA 蒸 value/advantage；OPCD/π-Distill 蒸 context/PI-conditioned policy。([arXiv](https://arxiv.org/abs/2306.13649?utm_source=chatgpt.com "On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes")) | **联合蒸馏 policy + value/advantage + trace** 还少；显式 Q-value distillation 更稀缺。([arXiv](https://arxiv.org/abs/2509.16965?utm_source=chatgpt.com "Preference Distillation via Value based Reinforcement Learning"))                              | multi-object joint distillation；branch-aware / uncertainty-aware distillation                |
| 目标是什么           | **压缩、提速、推理迁移、sample efficiency** 是主目标；interpretability 多半只是副产物。([arXiv](https://arxiv.org/abs/2306.13649?utm_source=chatgpt.com "On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes"))                     | GKD/ DistiLLM 仍偏 compression；OPSD、RLKD、RLAD 更偏 reasoning / efficiency；agent distillation 更偏可部署性与泛化。([arXiv](https://arxiv.org/abs/2306.13649?utm_source=chatgpt.com "On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes"))                                  | **把 interpretability / provenance 作为第一目标** 的蒸馏论文很少；OPD scaling laws 也未成体系。([arXiv](https://arxiv.org/abs/2604.00626?utm_source=chatgpt.com "A Survey of On-Policy Distillation for Large Language Models"))                               | provenance-preserving distillation；OPD compute-optimal recipe / scaling laws                 |


| 题目方向                                                    | 问题定义                                                                                                                                                                                                                                                                                                        | 最小可行算法（MVP）                                                                                                                                                                            | 主要 baseline                                                                                                                                                                                                                                     | 首选评测集                                                                                                                                                                                                                | 主要风险点                                                                                   |
| ------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------- |
| **A. 不确定性感知的多 Teacher On-Policy Distillation**          | 解决“单 teacher 在所有 student 状态都值得信任”这一过强假设；让 student 只在高不确定状态查询最合适 teacher。这个空白与 survey 的 uncertainty-aware feedback 直接对齐。([arXiv](https://arxiv.org/abs/2604.00626?utm_source=chatgpt.com "A Survey of On-Policy Distillation for Large Language Models"))                                                    | student self-rollout；用 entropy / top-2 margin / verifier disagreement 触发 teacher routing；按状态在 logits teacher、critique teacher、verifier 之间选择；总损失用 KD + critique distill + reward 的轻量组合。 | 单 teacher GKD / MiniLLM / DistiLLM；多 teacher 但 offline 的 FAIR；self-distill 的 OPSD/SDPO。([arXiv](https://arxiv.org/abs/2306.13649?utm_source=chatgpt.com "On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes"))    | AIME 2024/2025、HMMT 2025、LiveCodeBench v6。OPSD 已在 competition-level math 上给出强效率基线。([arXiv](https://arxiv.org/pdf/2601.18734?utm_source=chatgpt.com "On-Policy Self-Distillation for Large Language Models"))         | teacher arbitration 可能不比单 teacher 更值；committee 成本可能吞掉收益；需要把“单位 teacher-query 收益”做成关键指标。 |
| **B. 状态依赖的 Mixed Rollout Scheduling**                   | 不再使用全局固定的 (\lambda) 或 replay ratio，而是按题目难度、推理阶段、student entropy 动态切换 off-policy / on-policy。survey 已把 curriculum-driven sampling 视为开放问题。([arXiv](https://arxiv.org/abs/2604.00626?utm_source=chatgpt.com "A Survey of On-Policy Distillation for Large Language Models"))                                   | 定义 (\lambda(x,t))；外层按题目难度决定 teacher-data vs self-rollout 比例，内层按步数或 entropy 决定何时切到 self-rollout；第一版可用 hand-crafted curriculum。                                                          | GKD 的固定 mixture；MiniLLM 的 teacher-mix；DistiLLM 的 adaptive off-policy。([arXiv](https://arxiv.org/abs/2306.13649?utm_source=chatgpt.com "On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes"))                      | AIME / HMMT + text-based games / domain tasks；后者与 OPCD 的优势场景一致。([arXiv](https://arxiv.org/abs/2602.12275?utm_source=chatgpt.com "On-Policy Context Distillation for Language Models"))                               | reviewer 可能认为这只是“更复杂的超参数系统”；必须控制总 teacher calls、总 rollout tokens、总训练 FLOPs。             |
| **C. 联合蒸馏 Policy + Advantage + Trace**                  | 把“做什么”“为什么值得做”“完整推理如何展开”三类信号统一进一个学生模型，而不只蒸 action 或只蒸 trace。现有文献更多是分开做。([arXiv](https://arxiv.org/html/2505.16142v4?utm_source=chatgpt.com "RLKD: Distilling LLMs' Reasoning via Reinforcement ..."))                                                                                                       | 三头损失：($L_\pi$) 做 token/action distillation，($L_A$) 做 advantage regression 或 ranking，($L_{\text{trace}}$) 做 rationale/segment consistency；第一版可把 advantage 离散成 3 档标签降低实现难度。              | GKD / MiniLLM / DistiLLM；RLKD；TVKD；ADPA；RLAD。([arXiv](https://arxiv.org/abs/2306.13649?utm_source=chatgpt.com "On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes"))                                              | 数学推理：AIME/HMMT；对齐评测：MT-Bench、AlpacaEval。TVKD/ADPA 已在 preference alignment 场景给出依据。([arXiv](https://arxiv.org/abs/2509.16965?utm_source=chatgpt.com "Preference Distillation via Value based Reinforcement Learning")) | multi-objective interference；advantage 信号可能噪声大；需要证明比“纯 RL”或“纯 KD”更 sample-efficient。    |
| **D. Agent 的 Privileged / Context Policy Distillation** | 面向多轮 agent，把 on-policy distillation 与 context / privileged information teacher 合并，蒸馏 tool-use / environment-conditioned policy。survey 明确把 agent-level distillation 列为开放问题。([arXiv](https://arxiv.org/abs/2604.00626?utm_source=chatgpt.com "A Survey of On-Policy Distillation for Large Language Models")) | teacher 观察 ($s_t^T$)（含 privileged context / tool state），student 观察 ($s_t^S$)；student 在自身轨迹上采样动作，teacher 给 context-conditioned policy target；先用 per-action KL，后续再加 selective RL。        | OPCD、π-Distill / OPSD、Structured Agent Distillation、AgentDistill、Agent-as-Annotators。([arXiv](https://arxiv.org/abs/2602.12275?utm_source=chatgpt.com "On-Policy Context Distillation for Language Models"))                                    | ALFWorld、WebShop、HotPotQA-ReAct、WebArena、WorkArena L1。([arXiv](https://arxiv.org/abs/2505.13820?utm_source=chatgpt.com "Structured Agent Distillation for Large Language Model"))                                    | agent 实验噪声大；privileged context 设计不当会被质疑“泄露答案”；环境评测成本高。                                  |
| **E. Branch-Aware Reasoning Distillation**              | 不再把 reasoning 当单条平坦 CoT，而是蒸馏“候选分支 + 分支偏好 + 分支内展开”。这个问题与 RLKD 对“flat trace 不足以传递真实 reasoning structure”的批评一致。([arXiv](https://arxiv.org/html/2505.16142v4?utm_source=chatgpt.com "RLKD: Distilling LLMs' Reasoning via Reinforcement ..."))                                                                  | 为每题采样 (k) 条 teacher reasoning branches，用 verifier / reranker 得到 branch score；student 先学 ($p_\theta(b_i\mid x)$) 的分支选择，再学 branch 内 token policy；第一版做 binary branch 即可。                  | CoT SFT / SeqKD；RLKD；可再加 GKD/OPSD 作 on-policy 对照。([arXiv](https://arxiv.org/html/2505.16142v4?utm_source=chatgpt.com "RLKD: Distilling LLMs' Reasoning via Reinforcement ..."))                                                                 | AIME 2024/2025、HMMT 2025、逻辑推理 benchmark。([arXiv](https://arxiv.org/pdf/2601.18734?utm_source=chatgpt.com "On-Policy Self-Distillation for Large Language Models"))                                                   | branch extraction 可能不稳定；容易退化成“训练一个 reranker”；需要保持 branch 表示轻量。                          |
| **F. OPD Scaling Laws / Compute-Optimal Recipes**       | 回答“何时值得支付 on-policy distillation tax”；survey 已明确说 OPD 的 scaling law 仍缺系统答案。([arXiv](https://arxiv.org/abs/2604.00626?utm_source=chatgpt.com "A Survey of On-Policy Distillation for Large Language Models"))                                                                                                | 固定 student size、teacher size、feedback type、mixture ratio、rollout budget 做系统扫描；拟合 ($\Delta$)Perf 与 compute / feedback / rollout 的经验关系，目标是给出 recipe 而不是新 loss。                           | off-policy SeqKD/SFT；mixed GKD/DistiLLM；on-policy MiniLLM/OPSD；self-distill / RL-aware 方法。([arXiv](https://arxiv.org/abs/2306.13649?utm_source=chatgpt.com "On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes")) | 一组 math、一组 code/tool-use、一组 alignment；这样能覆盖 logit、reward、self-distill 三类反馈。([arXiv](https://arxiv.org/abs/2604.00626?utm_source=chatgpt.com "A Survey of On-Policy Distillation for Large Language Models"))         | 可能被认为只是“大规模 ablation”；必须把问题收束成“何时用哪种 OPD recipe 最划算”。                                   |
