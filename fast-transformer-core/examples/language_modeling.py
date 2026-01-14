import torch
import torch.nn as nn
import torch.optim as optim
from fast_transformer_core import TransformerEncoder
from fast_transformer_core.utils import create_attention_mask, compile_model

# ====================== 1. 定义自回归语言模型 ======================
class TransformerLanguageModel(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 512,
        num_heads: int = 8,
        num_layers: int = 6,
        max_seq_len: int = 512,
        dropout: float = 0.1,
        padding_idx: int = 0
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        
        # 复用Encoder（语言建模可复用Encoder，通过掩码实现自回归）
        self.encoder = TransformerEncoder(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            max_seq_len=max_seq_len,
            dropout=dropout,
            padding_idx=padding_idx,
            dynamic_head=True,
            adaptive_norm=True
        )
        # 语言建模头（将隐藏层映射回词汇表）
        self.lm_head = nn.Linear(embed_dim, vocab_size, bias=False)
        # 权重共享（嵌入层和输出层共享权重，减少参数）
        self.lm_head.weight = self.encoder.embedding.token_embedding.embedding.weight
        
        # 损失函数（忽略padding token）
        self.criterion = nn.CrossEntropyLoss(ignore_index=padding_idx)

    def _create_causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """创建因果掩码（屏蔽未来token）"""
        # 生成下三角矩阵 [seq_len, seq_len]
        causal_mask = torch.tril(torch.ones(seq_len, seq_len, device=device)).bool()
        # 扩展为 [1, 1, seq_len, seq_len]
        causal_mask = causal_mask.unsqueeze(0).unsqueeze(0)
        return causal_mask

    def forward(self, input_ids: torch.Tensor, labels: Optional[torch.Tensor] = None):
        batch_size, seq_len = input_ids.shape
        
        # 1. 创建组合掩码（padding掩码 + 因果掩码）
        padding_mask = create_attention_mask(input_ids)
        causal_mask = self._create_causal_mask(seq_len, input_ids.device)
        combined_mask = padding_mask & causal_mask
        
        # 2. Encoder前向
        encoder_output, _ = self.encoder(input_ids, combined_mask)
        
        # 3. 语言建模头预测
        logits = self.lm_head(encoder_output)  # [batch, seq, vocab]
        
        if labels is None:
            return logits
        
        # 4. 计算损失（labels移位：预测第i个token的下一个token）
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        
        # 展平计算损失
        loss = self.criterion(
            shift_logits.view(-1, self.vocab_size),
            shift_labels.view(-1)
        )
        
        return logits, loss

# ====================== 2. 快速使用示例 ======================
if __name__ == "__main__":
    # 超参数
    VOCAB_SIZE = 10000
    BATCH_SIZE = 4
    SEQ_LEN = 32
    
    # 初始化模型
    model = TransformerLanguageModel(
        vocab_size=VOCAB_SIZE,
        embed_dim=128,
        num_heads=4,
        num_layers=2,
        max_seq_len=SEQ_LEN
    )
    
    # 模型加速
    model = compile_model(model)
    
    # 模拟数据（自回归语言建模：输入=标签）
    input_ids = torch.randint(1, VOCAB_SIZE, (BATCH_SIZE, SEQ_LEN))
    labels = input_ids.clone()
    
    # 前向传播
    logits, loss = model(input_ids, labels)
    print(f"Logits shape: {logits.shape}")  # [4, 32, 10000]
    print(f"LM Loss: {loss.item():.4f}")
    
    # 生成预测（简单示例：贪心解码）
    model.eval()
    with torch.no_grad():
        # 输入起始token（<bos> = 1）
        generate_input = torch.tensor([[1]], device=input_ids.device)
        # 生成10个token
        for _ in range(10):
            # 前向预测
            pred_logits = model(generate_input)
            # 取最后一个token的预测
            next_token = pred_logits.argmax(-1)[:, -1].unsqueeze(1)
            # 拼接
            generate_input = torch.cat([generate_input, next_token], dim=1)
        
        print(f"Generated sequence: {generate_input.squeeze().tolist()}")
    
    # 反向传播示例
    model.train()
    optimizer = optim.AdamW(model.parameters(), lr=1e-4)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    print("反向传播完成")