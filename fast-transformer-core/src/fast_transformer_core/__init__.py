"""
fast-transformer-core: A high-performance, modular Transformer core library.
"""
__version__ = "0.1.0"

# 核心组件导出（方便用户导入）
from .embedding import TokenEmbedding, PositionalEncoding, InputEmbedding
from .attention import MultiHeadAttention
from .normalization import LayerNorm
from .feed_forward import FeedForward
from .blocks import TransformerEncoderBlock, TransformerEncoder
from .utils import create_attention_mask, compile_model

# 导出所有核心类
__all__ = [
    "TokenEmbedding",
    "PositionalEncoding",
    "InputEmbedding",
    "MultiHeadAttention",
    "LayerNorm",
    "FeedForward",
    "TransformerEncoderBlock",
    "TransformerEncoder",
    "create_attention_mask",
    "compile_model"
]