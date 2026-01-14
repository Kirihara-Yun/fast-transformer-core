import torch
import torch.nn as nn
import math
from typing import Optional, Tuple


class TokenEmbedding(nn.Module):
    """Token嵌入层：将离散token映射为连续向量"""
    def __init__(self, vocab_size: int, embed_dim: int, padding_idx: Optional[int] = None):
        super().__init__()
        self.embed_dim = embed_dim
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=padding_idx)
        # 初始化权重（遵循Transformer原论文）
        nn.init.normal_(self.embedding.weight, mean=0.0, std=embed_dim ** -0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: 输入token序列，shape [batch_size, seq_len]
        Returns:
            嵌入向量，shape [batch_size, seq_len, embed_dim]
        """
        return self.embedding(x) * math.sqrt(self.embed_dim)


class PositionalEncoding(nn.Module):
    """位置编码：支持正弦余弦（固定）和可学习两种模式"""
    def __init__(self, embed_dim: int, max_seq_len: int = 512, learnable: bool = False):
        super().__init__()
        self.embed_dim = embed_dim
        self.max_seq_len = max_seq_len
        self.learnable = learnable

        if learnable:
            # 可学习位置编码（创新点：适配不同任务的灵活性）
            self.pos_embedding = nn.Embedding(max_seq_len, embed_dim)
            nn.init.normal_(self.pos_embedding.weight, mean=0.0, std=embed_dim ** -0.5)
        else:
            # 正弦余弦位置编码（原论文实现）
            pos_enc = torch.zeros(max_seq_len, embed_dim)
            position = torch.arange(0, max_seq_len, dtype=torch.float).unsqueeze(1)
            div_term = torch.exp(torch.arange(0, embed_dim, 2).float() * (-math.log(10000.0) / embed_dim))
            
            pos_enc[:, 0::2] = torch.sin(position * div_term)
            pos_enc[:, 1::2] = torch.cos(position * div_term)
            # 注册为缓冲区（不参与训练）
            self.register_buffer('pos_enc', pos_enc.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: 嵌入向量，shape [batch_size, seq_len, embed_dim]
        Returns:
            加入位置编码的向量，shape [batch_size, seq_len, embed_dim]
        """
        seq_len = x.size(1)
        if seq_len > self.max_seq_len:
            raise ValueError(f"序列长度{seq_len}超过最大支持长度{self.max_seq_len}")
        
        if self.learnable:
            # 生成位置索引 [0, 1, ..., seq_len-1]
            pos_indices = torch.arange(seq_len, device=x.device).unsqueeze(0).expand(x.size(0), -1)
            pos_embed = self.pos_embedding(pos_indices)
        else:
            pos_embed = self.pos_enc[:, :seq_len, :].to(x.device)
        
        return x + pos_embed


class InputEmbedding(nn.Module):
    """整合Token嵌入+位置编码的输入层（即插即用）"""
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        max_seq_len: int = 512,
        padding_idx: Optional[int] = None,
        pos_learnable: bool = False
    ):
        super().__init__()
        self.token_embedding = TokenEmbedding(vocab_size, embed_dim, padding_idx)
        self.pos_encoding = PositionalEncoding(embed_dim, max_seq_len, pos_learnable)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: 输入token序列，shape [batch_size, seq_len]
        Returns:
            最终输入向量，shape [batch_size, seq_len, embed_dim]
        """
        token_embed = self.token_embedding(x)
        return self.pos_encoding(token_embed)