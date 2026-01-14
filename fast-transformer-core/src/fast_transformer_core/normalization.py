# normalization.py
import torch
import torch.nn as nn


class LayerNorm(nn.Module):
    """适配Transformer的层归一化（支持自适应缩放偏移）"""
    def __init__(self, embed_dim: int, eps: float = 1e-5, adaptive: bool = False):
        super().__init__()
        self.eps = eps
        self.adaptive = adaptive
        
        # 基础层归一化参数
        self.weight = nn.Parameter(torch.ones(embed_dim))
        self.bias = nn.Parameter(torch.zeros(embed_dim))
        
        # 自适应层归一化（创新点：AdaLN）
        if adaptive:
            self.ada_scale = nn.Linear(embed_dim, embed_dim)
            self.ada_bias = nn.Linear(embed_dim, embed_dim)
            nn.init.constant_(self.ada_scale.weight, 0.0)
            nn.init.constant_(self.ada_scale.bias, 1.0)
            nn.init.constant_(self.ada_bias.weight, 0.0)
            nn.init.constant_(self.ada_bias.bias, 0.0)

    def forward(self, x: torch.Tensor, cond: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: 输入向量，shape [batch_size, seq_len, embed_dim]
            cond: 自适应条件向量（仅adaptive=True时需要），shape [batch_size, embed_dim]
        Returns:
            归一化后的向量，shape [batch_size, seq_len, embed_dim]
        """
        # 基础层归一化
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        x_norm = (x - mean) / torch.sqrt(var + self.eps)
        
        # 自适应缩放偏移
        if self.adaptive and cond is not None:
            scale = self.ada_scale(cond).unsqueeze(1)  # [batch, 1, embed_dim]
            bias = self.ada_bias(cond).unsqueeze(1)    # [batch, 1, embed_dim]
            x_norm = x_norm * scale + bias
        else:
            x_norm = x_norm * self.weight + self.bias
        
        return x_norm
