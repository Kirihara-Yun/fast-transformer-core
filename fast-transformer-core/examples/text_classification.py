import torch
import torch.nn as nn
import torch.optim as optim
from src.fast_transformer_core.blocks import TransformerEncoder
from src.fast_transformer_core.utils import create_attention_mask, compile_model

# ====================== 1. 定义分类任务头 ======================
class TransformerTextClassifier(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        embed_dim: int = 512,
        num_heads: int = 8,
        num_layers: int = 6,
        max_seq_len: int = 512,
        dropout: float = 0.1,
        padding_idx: int = 0
    ):
        super().__init__()
        # 复用Encoder
        self.encoder = TransformerEncoder(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            max_seq_len=max_seq_len,
            dropout=dropout,
            padding_idx=padding_idx,
            dynamic_head=True,  # 启用动态头数优化
            adaptive_norm=True   # 启用自适应层归一化
        )
        # 分类头
        self.cls_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(embed_dim, num_classes)
        )
        # 损失函数
        self.criterion = nn.CrossEntropyLoss()

    def forward(self, input_ids: torch.Tensor, labels: Optional[torch.Tensor] = None):
        # 创建掩码
        mask = create_attention_mask(input_ids)
        # Encoder前向
        encoder_output, _ = self.encoder(input_ids, mask)
        # 取<CLS> token的输出（假设第一个token是CLS）
        cls_output = encoder_output[:, 0, :]
        # 分类预测
        logits = self.cls_head(cls_output)
        
        if labels is not None:
            loss = self.criterion(logits, labels)
            return logits, loss
        return logits

# ====================== 2. 快速使用示例 ======================
if __name__ == "__main__":
    # 超参数
    VOCAB_SIZE = 10000
    NUM_CLASSES = 10
    BATCH_SIZE = 4
    SEQ_LEN = 32
    
    # 初始化模型
    model = TransformerTextClassifier(
        vocab_size=VOCAB_SIZE,
        num_classes=NUM_CLASSES,
        embed_dim=128,  # 轻量化演示
        num_heads=4,
        num_layers=2,
        max_seq_len=SEQ_LEN
    )
    
    # 模型加速（PyTorch 2.0+）
    model = compile_model(model)
    
    # 模拟数据
    input_ids = torch.randint(1, VOCAB_SIZE, (BATCH_SIZE, SEQ_LEN))  # 避免padding_idx=0
    labels = torch.randint(0, NUM_CLASSES, (BATCH_SIZE,))
    
    # 前向传播
    logits, loss = model(input_ids, labels)
    print(f"Logits shape: {logits.shape}")  # [4, 10]
    print(f"Loss: {loss.item():.4f}")
    
    # 反向传播示例
    optimizer = optim.AdamW(model.parameters(), lr=1e-4)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    print("反向传播完成")