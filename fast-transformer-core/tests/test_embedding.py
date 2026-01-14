import torch
import pytest
from fast_transformer_core import TokenEmbedding, PositionalEncoding, InputEmbedding

@pytest.fixture
def basic_config():
    return {
        "vocab_size": 1000,
        "embed_dim": 128,
        "max_seq_len": 32,
        "padding_idx": 0
    }

def test_token_embedding(basic_config):
    """测试Token嵌入层"""
    model = TokenEmbedding(
        vocab_size=basic_config["vocab_size"],
        embed_dim=basic_config["embed_dim"],
        padding_idx=basic_config["padding_idx"]
    )
    # 生成测试数据
    input_ids = torch.randint(0, 1000, (4, 32))
    # 前向传播
    output = model(input_ids)
    # 验证输出形状
    assert output.shape == (4, 32, 128)
    # 验证padding token的嵌入是否为0（如果启用padding_idx）
    padding_mask = (input_ids == 0)
    assert torch.all(output[padding_mask] == 0)

def test_positional_encoding(basic_config):
    """测试位置编码（固定+可学习）"""
    # 测试固定位置编码
    pos_enc_fixed = PositionalEncoding(
        embed_dim=basic_config["embed_dim"],
        max_seq_len=basic_config["max_seq_len"],
        learnable=False
    )
    # 测试可学习位置编码
    pos_enc_learn = PositionalEncoding(
        embed_dim=basic_config["embed_dim"],
        max_seq_len=basic_config["max_seq_len"],
        learnable=True
    )
    
    # 生成测试嵌入向量
    embed = torch.randn(4, 32, 128)
    # 前向传播
    output_fixed = pos_enc_fixed(embed)
    output_learn = pos_enc_learn(embed)
    
    # 验证形状
    assert output_fixed.shape == (4, 32, 128)
    assert output_learn.shape == (4, 32, 128)
    # 验证固定位置编码不参与梯度更新
    assert not any(p.requires_grad for p in pos_enc_fixed.parameters())
    # 验证可学习位置编码参与梯度更新
    assert all(p.requires_grad for p in pos_enc_learn.parameters())

def test_input_embedding(basic_config):
    """测试整合的输入嵌入层"""
    model = InputEmbedding(
        vocab_size=basic_config["vocab_size"],
        embed_dim=basic_config["embed_dim"],
        max_seq_len=basic_config["max_seq_len"],
        padding_idx=basic_config["padding_idx"],
        pos_learnable=False
    )
    # 测试数据
    input_ids = torch.randint(0, 1000, (4, 32))
    # 前向传播
    output = model(input_ids)
    # 验证形状
    assert output.shape == (4, 32, 128)
    # 验证超长序列报错
    with pytest.raises(ValueError):
        model(torch.randint(0, 1000, (4, 64)))