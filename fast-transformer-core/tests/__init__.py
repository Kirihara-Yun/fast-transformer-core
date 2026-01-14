"""
Test suite for fast-transformer-core.

This package contains unit tests for all core components of the library,
ensuring functionality, correctness, and performance of the Transformer
implementation.
"""
import pytest

# 统一导出测试中常用的 fixture（可选，方便跨测试文件复用）
from .test_embedding import basic_config
from .test_attention import attention_config
from .test_blocks import encoder_config

# 导出所有测试模块（方便批量运行测试）
__all__ = [
    "basic_config",
    "attention_config",
    "encoder_config"
]

# 可选：配置 pytest 通用参数（如设置默认设备为CPU/GPU）
def pytest_configure(config):
    """Configure pytest settings for the test suite."""
    # 添加自定义标记，方便筛选测试
    config.addinivalue_line(
        "markers", "core: mark tests for core Transformer components"
    )
    config.addinivalue_line(
        "markers", "performance: mark performance-related tests"
    )