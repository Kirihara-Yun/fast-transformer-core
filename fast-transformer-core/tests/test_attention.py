import torch
import pytest
from fast_transformer_core import MultiHeadAttention

@pytest.fixture
def attention_config():
    return {
        "embed_dim": 128,
        "num_heads": 8,
        "dropout": 0.1,
        "dynamic_head": True
    }

def test_multi_head_attention(attention_config):
    """测试多头自注意力层"""
    model = MultiHeadAttention(
        embed_dim=attention_config["embed_dim"],
        num_heads=attention_config["num_heads"],
        dropout=attention_config["dropout"],
        dynamic_head=attention_config["dynamic_head"]
    )
    # 测试数据
    x = torch.randn(4, 32, 128)
    # 生成掩码
    mask = torch.ones(4, 1, 32, 32)
    mask[:, :, :, 20:] = 0  # 屏蔽后12个token
    
    # 前向传播
    output, attn_weights = model(x, mask)
    
    # 验证输出形状
    assert output.shape == (4, 32, 128)
    assert attn_weights.shape == (4, 8, 32, 32)
    # 验证掩码生效（屏蔽位置的注意力权重接近0）
    assert torch.all(attn_weights[:, :, :, 20:] < 1e-6)
    
    # 测试维度不匹配报错
    with pytest.raises(ValueError):
        MultiHeadAttention(embed_dim=129, num_heads=8)

def test_dynamic_head_attention(attention_config):
    """测试动态头数注意力"""
    model = MultiHeadAttention(
        embed_dim=attention_config["embed_dim"],
        num_heads=attention_config["num_heads"],
        dynamic_head=True
    )
    x = torch.randn(4, 32, 128)
    output, attn_weights = model(x)
    
    # 验证动态头数权重生成
    head_weights = model.head_gate(x)
    assert head_weights.shape == (4, 32, 8)
    # 验证权重在0-1之间（sigmoid）
    assert torch.all(head_weights >= 0) and torch.all(head_weights <= 1)