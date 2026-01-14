import torch
import pytest
from fast_transformer_core import TransformerEncoderBlock, TransformerEncoder
from fast_transformer_core.utils import create_attention_mask

@pytest.fixture
def encoder_config():
    return {
        "embed_dim": 128,
        "num_heads": 8,
        "ff_hidden_dim": 512,
        "dropout": 0.1,
        "vocab_size": 1000,
        "num_layers": 2,
        "max_seq_len": 32
    }

def test_encoder_block(encoder_config):
    """测试单个Encoder块"""
    model = TransformerEncoderBlock(
        embed_dim=encoder_config["embed_dim"],
        num_heads=encoder_config["num_heads"],
        ff_hidden_dim=encoder_config["ff_hidden_dim"],
        dropout=encoder_config["dropout"],
        dynamic_head=True,
        adaptive_norm=True
    )
    # 测试数据
    x = torch.randn(4, 32, 128)
    mask = create_attention_mask(torch.randint(1, 1000, (4, 32)))
    
    # 前向传播
    output, attn_weights = model(x, mask)
    
    # 验证输出形状
    assert output.shape == (4, 32, 128)
    assert attn_weights.shape == (4, 8, 32, 32)

def test_transformer_encoder(encoder_config):
    """测试完整的Encoder"""
    model = TransformerEncoder(
        vocab_size=encoder_config["vocab_size"],
        embed_dim=encoder_config["embed_dim"],
        num_heads=encoder_config["num_heads"],
        num_layers=encoder_config["num_layers"],
        ff_hidden_dim=encoder_config["ff_hidden_dim"],
        max_seq_len=encoder_config["max_seq_len"],
        dropout=encoder_config["dropout"],
        dynamic_head=True,
        adaptive_norm=True
    )
    # 测试数据
    input_ids = torch.randint(1, 1000, (4, 32))
    mask = create_attention_mask(input_ids)
    
    # 前向传播
    output, all_attn_weights = model(input_ids, mask)
    
    # 验证输出形状
    assert output.shape == (4, 32, 128)
    # 验证每层都有注意力权重
    assert len(all_attn_weights) == 2
    assert all_attn_weights[0].shape == (4, 8, 32, 32)
    
    # 测试torch.compile加速
    compiled_model = torch.compile(model)
    compiled_output, _ = compiled_model(input_ids, mask)
    assert torch.allclose(output, compiled_output, atol=1e-5)