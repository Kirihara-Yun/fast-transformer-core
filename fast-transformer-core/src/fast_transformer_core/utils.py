import torch
from typing import Optional


def create_attention_mask(
    input_ids: torch.Tensor,
    padding_idx: int = 0
) -> Optional[torch.Tensor]:
    """创建自注意力掩码（屏蔽padding token）
    Args:
        input_ids: 输入token序列，shape [batch_size, seq_len]
        padding_idx: padding token的索引
    Returns:
        注意力掩码，shape [batch_size, 1, seq_len, seq_len]
    """
    if padding_idx is None:
        return None
    
    # 生成padding掩码 [batch, seq_len]
    padding_mask = (input_ids != padding_idx).unsqueeze(1).unsqueeze(2)  # [batch, 1, 1, seq_len]
    # 扩展为注意力掩码 [batch, 1, seq_len, seq_len]
    attn_mask = padding_mask.expand(-1, 1, input_ids.size(1), -1)
    return attn_mask.to(input_ids.device)


def compile_model(model: torch.nn.Module, mode: str = "reduce-overhead") -> torch.nn.Module:
    """使用torch.compile加速模型（PyTorch 2.0+）
    Args:
        model: 待加速的模型
        mode: 编译模式，可选 "reduce-overhead" / "max-autotune"
    Returns:
        编译后的模型
    """
    if torch.__version__ >= "2.0.0":
        return torch.compile(model, mode=mode)
    return model