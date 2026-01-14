import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class MultiHeadAttention(nn.Module):
    """多头自注意力层（含动态头数优化+显存高效实现）"""
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout: float = 0.1,
        bias: bool = True,
        dynamic_head: bool = False  # 创新点：动态头数（根据token重要性调整）
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.dynamic_head = dynamic_head

        # 校验维度合法性
        if self.head_dim * num_heads != embed_dim:
            raise ValueError(f"embed_dim({embed_dim})必须能被num_heads({num_heads})整除")
        
        # QKV投影层（合并为一个线性层，提升效率）
        self.qkv_proj = nn.Linear(embed_dim, 3 * embed_dim, bias=bias)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        
        self.dropout = nn.Dropout(dropout)
        self.scale = self.head_dim ** -0.5

        # 动态头数相关（创新点）
        if dynamic_head:
            self.head_gate = nn.Linear(embed_dim, num_heads)
            nn.init.constant_(self.head_gate.weight, 0.0)
            nn.init.constant_(self.head_gate.bias, 1.0)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """将投影后的向量拆分为多头
        Args:
            x: shape [batch_size, seq_len, embed_dim * 3]
        Returns:
            shape [batch_size, num_heads, seq_len, head_dim]
        """
        batch_size, seq_len, _ = x.size()
        x = x.view(batch_size, seq_len, self.num_heads, 3 * self.head_dim)
        x = x.permute(0, 2, 1, 3).contiguous()  # [batch, heads, seq, head_dim]
        return x.split(self.head_dim, dim=-1)  # Q, K, V 各 [batch, heads, seq, head_dim]

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Args:
            x: 输入向量，shape [batch_size, seq_len, embed_dim]
            mask: 注意力掩码，shape [batch_size, 1, seq_len, seq_len] 或 [batch_size, num_heads, seq_len, seq_len]
        Returns:
            output: 注意力输出，shape [batch_size, seq_len, embed_dim]
            attn_weights: 注意力权重，shape [batch_size, num_heads, seq_len, seq_len]（可选）
        """
        batch_size, seq_len, _ = x.size()
        
        # 1. QKV投影
        qkv = self.qkv_proj(x)  # [batch, seq, 3*embed_dim]
        q, k, v = self._split_heads(qkv)  # 各 [batch, heads, seq, head_dim]

        # 2. 计算注意力分数
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # [batch, heads, seq, seq]
        
        # 3. 应用掩码
        if mask is not None:
            attn_scores = attn_scores.masked_fill(mask == 0, -1e9)
        
        # 4. 计算注意力权重
        attn_weights = F.softmax(attn_scores, dim=-1)  # [batch, heads, seq, seq]
        attn_weights = self.dropout(attn_weights)

        # 5. 动态头数调整（创新点）
        if self.dynamic_head:
            # 计算每个头的权重系数 [batch, seq, heads]
            head_weights = torch.sigmoid(self.head_gate(x))  # [batch, seq, heads]
            head_weights = head_weights.permute(0, 2, 1).unsqueeze(-1)  # [batch, heads, seq, 1]
            attn_weights = attn_weights * head_weights  # 按头加权

        # 6. 注意力加权求和
        output = torch.matmul(attn_weights, v)  # [batch, heads, seq, head_dim]
        
        # 7. 合并多头
        output = output.permute(0, 2, 1, 3).contiguous()  # [batch, seq, heads, head_dim]
        output = output.view(batch_size, seq_len, self.embed_dim)  # [batch, seq, embed_dim]
        
        # 8. 输出投影
        output = self.out_proj(output)
        output = self.dropout(output)

        return output, attn_weights if self.training else None