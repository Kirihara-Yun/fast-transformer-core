
# feed_forward.py
import torch
import torch.nn as nn
import torch.nn.functional as F


class FeedForward(nn.Module):
    """前馈神经网络（支持GELU激活+隐藏层维度扩展）"""
    def __init__(
        self,
        embed_dim: int,
        hidden_dim: Optional[int] = None,
        dropout: float = 0.1,
        activation: str = "gelu"
    ):
        super().__init__()
        hidden_dim = hidden_dim or 4 * embed_dim  # 原论文默认4倍
        self.fc1 = nn.Linear(embed_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)
        
        # 激活函数映射
        self.activation = {
            "relu": F.relu,
            "gelu": F.gelu,
            "swish": F.silu
        }[activation.lower()]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: shape [batch_size, seq_len, embed_dim]
        Returns:
            shape [batch_size, seq_len, embed_dim]
        """
        x = self.fc1(x)
        x = self.activation(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x
