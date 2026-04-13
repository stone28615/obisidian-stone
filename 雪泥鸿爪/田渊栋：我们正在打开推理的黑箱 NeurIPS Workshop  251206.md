【田渊栋：我们正在打开推理的黑箱 | 田渊栋 | Yuandong Tian | NeurIPS Workshop | 251206 | 原创中英字幕】 https://www.bilibili.com/video/BV1sNSQByE5D/?share_source=copy_web&vd_source=77c59773da151e0f599e604d20a4fa7b

## 观点
RL 实际上绕道而行，它实际上优化了低奇异空间，而保持高奇异空间不变。这与SFT不同，SFT基本上改变了主成分空间【15:36】
当RL 只被允许更新主成分（高奇异空间）的时候，RL的效果不佳
PiSSA 只关注主成分，而LoRA则是能够作用到所有空间，所以PiSSA效果在RL的时候效果不好

## 未来展望
Latent Space Reasoning :有些推理并不需要在CoT中显示地进行推理。
类似于JEPA的思想：核心的表征应该是一种abstract的而非pixel level or human language level 的
