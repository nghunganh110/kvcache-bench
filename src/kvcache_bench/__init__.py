"""kvcache-bench: Modular transformer KV cache implementations, quality evals, and benchmarks."""

from kvcache_bench.cache import (
    BaseKVCache,
    BasicKVCache,
    BlockedKVCache,
    GQAKVCache,
    KVCacheAppendResult,
    KVCacheFactory,
    KVCacheProtocol,
    PreallocatedKVCache,
    QuantizedKVCache,
)
from kvcache_bench.config import DEFAULT_SEED, Device, ModelConfig, get_device, seed_everything
from kvcache_bench.model import (
    TinyDecoderBlock,
    TinyFeedForwardNetwork,
    TinyMultiHeadAttention,
    TinyTransformer,
    load_gpt2_weights,
)

__version__ = "0.2.0"

__all__ = [
    "DEFAULT_SEED",
    "BaseKVCache",
    "BasicKVCache",
    "BlockedKVCache",
    "Device",
    "GQAKVCache",
    "KVCacheAppendResult",
    "KVCacheFactory",
    "KVCacheProtocol",
    "ModelConfig",
    "PreallocatedKVCache",
    "QuantizedKVCache",
    "TinyDecoderBlock",
    "TinyFeedForwardNetwork",
    "TinyMultiHeadAttention",
    "TinyTransformer",
    "__version__",
    "get_device",
    "load_gpt2_weights",
    "seed_everything",
]
