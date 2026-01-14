# fast-transformer-core
一款**高性能、模块化、可扩展**的Transformer核心库，基于PyTorch构建。专为需要简洁、高效、可定制Transformer底层实现的算法研究员与工程开发者设计。

## 核心特性
- 🚀 **极致性能**：基于`torch.compile`编译优化、混合精度训练支持与显存高效的注意力机制实现，训练速度显著提升
- 🔧 **模块化解耦**：核心组件（嵌入层、注意力层、归一化层、前馈网络）完全解耦，支持独立调用与替换
- 🎨 **灵活扩展**：内置多种进阶特性，开箱即用：
  - 动态多头注意力（基于Token重要性自适应调整注意力头权重）
  - 混合位置编码（支持正弦余弦固定编码/可学习编码两种模式）
  - 自适应层归一化（AdaLN）
  - Pre-LN架构设计（保障深层模型训练稳定性）
- 📝 **生产级就绪**：完善的类型注解、单元测试覆盖与清晰的API文档，符合工业级代码规范
- 🎯 **任务无关性**：可无缝适配文本分类、语言建模、机器翻译等各类NLP任务

## 安装指南
```bash
# 源码安装（推荐，支持最新特性）
git clone https://github.com/Kirihara-Yun/fast-transformer-core.git
cd fast-transformer-core
pip install -e .[dev]

# 基础安装（如需发布到PyPI后使用）
pip install fast-transformer-core
```

## 快速上手
### 文本分类任务示例
```python
import torch
from fast_transformer_core.blocks import TransformerEncoder
from fast_transformer_core.utils import create_attention_mask
from fast_transformer_core.examples.text_classification import TransformerTextClassifier

# 初始化模型
model = TransformerTextClassifier(
    vocab_size=10000,
    num_classes=10,
    embed_dim=128,
    num_heads=4,
    num_layers=2,
    max_seq_len=32
)

# 生成模拟数据
input_ids = torch.randint(1, 10000, (4, 32))  # 避开padding_idx=0
labels = torch.randint(0, 10, (4,))

# 前向传播计算
logits, loss = model(input_ids, labels)
print(f"预测输出形状: {logits.shape}")  # 输出: torch.Size([4, 10])
print(f"损失值: {loss.item():.4f}")
```


