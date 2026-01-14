
import torch
import torch.nn as nn
from typing import Optional, Tuple
# 修正相对导入（适配包结构）
from .embedding import InputEmbedding
from .attention import MultiHeadAttention
from .normalization import LayerNorm
from .feed_forward import FeedForward


class TransformerEncoderBlock(nn.Module):
    """Transformer Encoder块（整合残差+层归一化+注意力+前馈）"""
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        ff_hidden_dim: Optional[int] = None,
        dropout: float = 0.1,
        norm_eps: float = 1e-5,
        dynamic_head: bool = False,
        adaptive_norm: bool = False
    ):
        super().__init__()
        # 自注意力层
        self.self_attn = MultiHeadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            dynamic_head=dynamic_head
        )
        # 前馈网络
        self.feed_forward = FeedForward(
            embed_dim=embed_dim,
            hidden_dim=ff_hidden_dim,
            dropout=dropout
        )
        # 层归一化（Pre-LN结构，工业界主流，训练更稳定）
        self.norm1 = LayerNorm(embed_dim, norm_eps, adaptive_norm)
        self.norm2 = LayerNorm(embed_dim, norm_eps, adaptive_norm)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Args:
            x: 输入向量，shape [batch_size, seq_len, embed_dim]
            mask: 注意力掩码，shape [batch_size, 1, seq_len, seq_len]
        Returns:
            output: Encoder块输出，shape [batch_size, seq_len, embed_dim]
            attn_weights: 注意力权重，shape [batch_size, num_heads, seq_len, seq_len]
        """
        # 残差连接1：自注意力 + Pre-LN
        x_norm = self.norm1(x)
        attn_output, attn_weights = self.self_attn(x_norm, mask)
        x = x + self.dropout1(attn_output)
        
        # 残差连接2：前馈网络 + Pre-LN
        x_norm = self.norm2(x)
        ff_output = self.feed_forward(x_norm)
        x = x + self.dropout2(ff_output)
        
        return x, attn_weights


class TransformerEncoder(nn.Module):
    """完整的Transformer Encoder（多层EncoderBlock）"""
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 512,
        num_heads: int = 8,
        num_layers: int = 6,
        ff_hidden_dim: int = 2048,
        max_seq_len: int = 512,
        dropout: float = 0.1,
        padding_idx: Optional[int] = None,
        pos_learnable: bool = False,
        dynamic_head: bool = False,
        adaptive_norm: bool = False
    ):
        super().__init__()
        # 输入嵌入层
        self.embedding = InputEmbedding(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            max_seq_len=max_seq_len,
            padding_idx=padding_idx,
            pos_learnable=pos_learnable
        )
        # 嵌入层dropout
        self.embed_dropout = nn.Dropout(dropout)
        # Encoder层堆叠
        self.layers = nn.ModuleList([
            TransformerEncoderBlock(
                embed_dim=embed_dim,
                num_heads=num_heads,
                ff_hidden_dim=ff_hidden_dim,
                dropout=dropout,
                dynamic_head=dynamic_head,
                adaptive_norm=adaptive_norm
            ) for _ in range(num_layers)
        ])
        # 最终层归一化
        self.final_norm = LayerNorm(embed_dim, eps=1e-5)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[list]]:
        """
        Args:
            x: 输入token序列，shape [batch_size, seq_len]
            mask: 注意力掩码，shape [batch_size, 1, seq_len, seq_len]
        Returns:
            output: Encoder最终输出，shape [batch_size, seq_len, embed_dim]
            all_attn_weights: 各层注意力权重列表（可选）
        """
        # 输入嵌入
        x = self.embedding(x)
        x = self.embed_dropout(x)
        
        # 逐层前向
        all_attn_weights = []
        for layer in self.layers:
            x, attn_weights = layer(x, mask)
            if attn_weights is not None:
                all_attn_weights.append(attn_weights)
        
        # 最终归一化
        output = self.final_norm(x)
        
        return output, all_attn_weights if all_attn_weights else None