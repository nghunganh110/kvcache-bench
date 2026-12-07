"""KV cache protocol, factory registry, and concrete cache implementations."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import ClassVar, Protocol, TypeVar, runtime_checkable

import torch
from torch.profiler import record_function

from kvcache_bench.config import ModelConfig


@dataclass(frozen=True)
class KVCacheAppendResult:
    keys: torch.Tensor
    values: torch.Tensor


@runtime_checkable
class KVCacheProtocol(Protocol):
    def append(
        self,
        *,
        layer_idx: int,
        keys: torch.Tensor,  # Shape: [B, H_kv, S, d_h]
        values: torch.Tensor,  # Shape: [B, H_kv, S, d_h]
    ) -> KVCacheAppendResult:
        """Write new K/V tensors into the cache at the given layer index."""

    def advance(self, *, num_new_tokens: int) -> None:
        """Commit the step's writes, advancing the cache's shared sequence length."""

    @property
    def length(self) -> int:
        """Committed sequence length represented by every decoder layer's cache."""

    @property
    def used_nbytes(self) -> int:
        """Bytes representing live cached tokens, given the cache's current length."""

    @property
    def allocated_nbytes(self) -> int:
        """Bytes physically reserved by the cache right now, used or not."""


T = TypeVar("T", bound=KVCacheProtocol)


class KVCacheFactory:
    _registry: ClassVar[dict[str, type[KVCacheProtocol]]] = {}

    @classmethod
    def register(cls, name: str) -> Callable[[type[T]], type[T]]:
        def decorator(subclass: type[T]) -> type[T]:
            if not isinstance(subclass, KVCacheProtocol):
                raise TypeError(
                    f"Class {subclass.__name__} does not match KVCacheProtocol"
                )
            normalized_name = name.lower()
            if normalized_name in cls._registry:
                raise ValueError(f"{name} is already registered")
            cls._registry[normalized_name] = subclass
            return subclass

        return decorator

    @classmethod
    def create(cls, name: str, *args, **kwargs) -> KVCacheProtocol:
        creator_class = cls._registry.get(name.lower())
        if not creator_class:
            raise ValueError(f"Unknown KV cache: {name}")
        return creator_class(*args, **kwargs)


def _compute_head_dim(*, d_model: int, num_heads: int) -> int:
    if d_model % num_heads != 0:
        raise ValueError(
            f"d_model ({d_model}) must be divisible by num_heads ({num_heads})"
        )
    return d_model // num_heads


def _validate_append_inputs(
    *,
    keys: torch.Tensor,
    values: torch.Tensor,
    layer_idx: int,
    n_layers: int,
    expected_batch_size: int,
    expected_num_heads: int,
    expected_head_dim: int,
) -> None:
    if keys.ndim != 4 or values.ndim != 4:
        raise ValueError("keys and values must both have shape [B, H_kv, S, d_h]")
    if keys.shape != values.shape:
        raise ValueError(
            f"keys and values must have identical shapes; "
            f"got {tuple(keys.shape)} and {tuple(values.shape)}"
        )
    if not 0 <= layer_idx < n_layers:
        raise IndexError(f"layer_idx={layer_idx} is out of range for {n_layers} layers")

    batch_size, num_heads, _, head_dim = keys.shape
    if batch_size != expected_batch_size:
        raise ValueError(f"expected batch_size={expected_batch_size}, got {batch_size}")
    if num_heads != expected_num_heads:
        raise ValueError(f"expected num_heads={expected_num_heads}, got {num_heads}")
    if head_dim != expected_head_dim:
        raise ValueError(f"expected head_dim={expected_head_dim}, got {head_dim}")


class BaseKVCache:
    def __init__(self, *, max_seq_len: int) -> None:
        self.max_seq_len = max_seq_len
        self._length = 0

    @property
    def length(self) -> int:
        return self._length

    def advance(self, *, num_new_tokens: int) -> None:
        new_length = self._length + num_new_tokens
        if new_length > self.max_seq_len:
            raise RuntimeError(
                f"KV cache length exceeded max_seq_len: length={new_length}"
            )
        self._length = new_length

    def _bounds_for_append(self, seq_len: int) -> tuple[int, int]:
        if seq_len <= 0:
            raise ValueError(f"seq_len must be positive, got {seq_len}")
        start = self._length
        end = start + seq_len
        if end > self.max_seq_len:
            raise RuntimeError(
                f"KV cache overflow: requested end={end}, max_seq_len={self.max_seq_len}"
            )
        return start, end


class PreallocatedKVCache(BaseKVCache):
    def __init__(
        self,
        *,
        n_layers: int,
        num_cache_heads: int,
        head_dim: int,
        batch_size: int,
        max_seq_len: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        super().__init__(max_seq_len=max_seq_len)
        self.n_layers = n_layers
        self.head_dim = head_dim

        shape = (n_layers, batch_size, num_cache_heads, max_seq_len, head_dim)
        self.keys = torch.zeros(shape, dtype=dtype, device=device)
        self.values = torch.zeros(shape, dtype=dtype, device=device)

    @property
    def used_nbytes(self) -> int:
        _, batch_size, num_cache_heads, _, head_dim = self.keys.shape
        elems_per_tensor = (
            self.n_layers * batch_size * num_cache_heads * self._length * head_dim
        )
        return 2 * elems_per_tensor * self.keys.element_size()

    @property
    def allocated_nbytes(self) -> int:
        return (self.keys.numel() + self.values.numel()) * self.keys.element_size()


@KVCacheFactory.register("basic")
class BasicKVCache(PreallocatedKVCache):
    """Store K/V in full FP32 across all query heads."""

    def __init__(
        self,
        *,
        config: ModelConfig,
        batch_size: int,
        device: torch.device,
    ) -> None:
        self.num_heads = config.num_heads
        super().__init__(
            n_layers=config.n_layers,
            num_cache_heads=config.num_heads,
            head_dim=_compute_head_dim(
                d_model=config.d_model, num_heads=config.num_heads
            ),
            batch_size=batch_size,
            max_seq_len=config.max_seq_len,
            dtype=torch.float32,
            device=device,
        )

    def append(
        self,
        *,
        layer_idx: int,
        keys: torch.Tensor,
        values: torch.Tensor,
    ) -> KVCacheAppendResult:
        _validate_append_inputs(
            keys=keys,
            values=values,
            layer_idx=layer_idx,
            n_layers=self.n_layers,
            expected_batch_size=self.keys.shape[1],
            expected_num_heads=self.num_heads,
            expected_head_dim=self.head_dim,
        )
        start, end = self._bounds_for_append(keys.shape[2])

        with record_function("cache_write"):
            self.keys[layer_idx, :, :, start:end, :] = keys
            self.values[layer_idx, :, :, start:end, :] = values

        with record_function("cache_read"):
            all_keys = self.keys[layer_idx, :, :, :end, :]
            all_values = self.values[layer_idx, :, :, :end, :]

        return KVCacheAppendResult(keys=all_keys, values=all_values)


@KVCacheFactory.register("gqa")
class GQAKVCache(PreallocatedKVCache):
    """Store only `num_kv_heads` shared K/V heads per layer."""

    def __init__(
        self,
        *,
        config: ModelConfig,
        batch_size: int,
        device: torch.device,
    ) -> None:
        num_kv_heads = config.num_kv_heads
        if not num_kv_heads:
            raise ValueError(f"expected num_kv_heads > 0, got {num_kv_heads}")
        self.num_kv_heads = num_kv_heads

        super().__init__(
            n_layers=config.n_layers,
            num_cache_heads=num_kv_heads,
            head_dim=_compute_head_dim(
                d_model=config.d_model, num_heads=config.num_heads
            ),
            batch_size=batch_size,
            max_seq_len=config.max_seq_len,
            dtype=torch.float32,
            device=device,
        )

    def append(
        self,
        *,
        layer_idx: int,
        keys: torch.Tensor,
        values: torch.Tensor,
    ) -> KVCacheAppendResult:
        _validate_append_inputs(
            keys=keys,
            values=values,
            layer_idx=layer_idx,
            n_layers=self.n_layers,
            expected_batch_size=self.keys.shape[1],
            expected_num_heads=self.num_kv_heads,
            expected_head_dim=self.head_dim,
        )
        start, end = self._bounds_for_append(keys.shape[2])

        with record_function("cache_write"):
            self.keys[layer_idx, :, :, start:end, :] = keys
            self.values[layer_idx, :, :, start:end, :] = values

        with record_function("cache_read"):
            all_keys = self.keys[layer_idx, :, :, :end, :]
            all_values = self.values[layer_idx, :, :, :end, :]

        return KVCacheAppendResult(keys=all_keys, values=all_values)


@KVCacheFactory.register("paged")
class BlockedKVCache(BaseKVCache):
    """Allocate fixed-size token blocks on demand instead of worst-case reservation."""

    def __init__(
        self,
        *,
        config: ModelConfig,
        batch_size: int,
        device: torch.device,
        block_size: int = 128,
    ) -> None:
        super().__init__(max_seq_len=config.max_seq_len)
        self.n_layers = config.n_layers
        self.head_dim = _compute_head_dim(
            d_model=config.d_model, num_heads=config.num_heads
        )
        self.num_heads = config.num_heads
        self.batch_size = batch_size
        self.block_size = block_size
        self.dtype = torch.float32
        self.device = device
        self.layer_blocks: list[list[tuple[torch.Tensor, torch.Tensor]]] = [
            [] for _ in range(config.n_layers)
        ]

    @property
    def used_nbytes(self) -> int:
        element_size = torch.zeros((), dtype=self.dtype).element_size()
        elems_per_tensor = (
            self.n_layers
            * self.batch_size
            * self.num_heads
            * self._length
            * self.head_dim
        )
        return 2 * elems_per_tensor * element_size

    @property
    def allocated_nbytes(self) -> int:
        total_blocks = sum(len(blocks) for blocks in self.layer_blocks)
        if total_blocks == 0:
            return 0
        element_size = torch.zeros((), dtype=self.dtype).element_size()
        bytes_per_block = (
            self.batch_size * self.num_heads * self.block_size * self.head_dim
        ) * element_size
        return 2 * total_blocks * bytes_per_block

    def append(
        self,
        *,
        layer_idx: int,
        keys: torch.Tensor,
        values: torch.Tensor,
    ) -> KVCacheAppendResult:
        _validate_append_inputs(
            keys=keys,
            values=values,
            layer_idx=layer_idx,
            n_layers=self.n_layers,
            expected_batch_size=self.batch_size,
            expected_num_heads=self.num_heads,
            expected_head_dim=self.head_dim,
        )
        batch_size, _, seq_len, head_dim = keys.shape
        start, end = self._bounds_for_append(seq_len)
        blocks = self.layer_blocks[layer_idx]

        with record_function("cache_write"):
            pos = start
            written = 0
            while written < seq_len:
                block_idx = pos // self.block_size
                offset_in_block = pos % self.block_size
                if block_idx == len(blocks):
                    new_k = torch.zeros(
                        (batch_size, self.num_heads, self.block_size, head_dim),
                        dtype=self.dtype,
                        device=self.device,
                    )
                    blocks.append((new_k, torch.zeros_like(new_k)))

                k_block, v_block = blocks[block_idx]
                write_now = min(self.block_size - offset_in_block, seq_len - written)
                src_slice = slice(written, written + write_now)
                dst_slice = slice(offset_in_block, offset_in_block + write_now)

                k_block[:, :, dst_slice, :] = keys[:, :, src_slice, :]
                v_block[:, :, dst_slice, :] = values[:, :, src_slice, :]

                pos += write_now
                written += write_now

        with record_function("cache_read"):
            all_keys = torch.cat([kb for kb, _ in blocks], dim=2)[:, :, :end, :]
            all_values = torch.cat([vb for _, vb in blocks], dim=2)[:, :, :end, :]

        return KVCacheAppendResult(keys=all_keys, values=all_values)


@KVCacheFactory.register("quantized")
class QuantizedKVCache(PreallocatedKVCache):
    """Asymmetric uint8 affine quantization with per-position scale and zero-point."""

    def __init__(
        self,
        *,
        config: ModelConfig,
        batch_size: int,
        device: torch.device,
    ) -> None:
        self.num_heads = config.num_heads
        super().__init__(
            n_layers=config.n_layers,
            num_cache_heads=config.num_heads,
            head_dim=_compute_head_dim(
                d_model=config.d_model, num_heads=config.num_heads
            ),
            batch_size=batch_size,
            max_seq_len=config.max_seq_len,
            dtype=torch.uint8,
            device=device,
        )
        metadata_shape = (*self.keys.shape[:-1], 1)
        self.k_scale = torch.ones(metadata_shape, device=device)
        self.k_zero = torch.zeros(metadata_shape, device=device)
        self.v_scale = torch.ones(metadata_shape, device=device)
        self.v_zero = torch.zeros(metadata_shape, device=device)

    @property
    def used_nbytes(self) -> int:
        _, batch_size, num_cache_heads, _, _ = self.keys.shape
        used_metadata_elems = (
            self.n_layers * batch_size * num_cache_heads * self._length
        )
        return (
            super().used_nbytes + 4 * used_metadata_elems * self.k_scale.element_size()
        )

    @property
    def allocated_nbytes(self) -> int:
        scale_tensors = (self.k_scale, self.k_zero, self.v_scale, self.v_zero)
        scale_bytes = sum(t.numel() * t.element_size() for t in scale_tensors)
        return super().allocated_nbytes + scale_bytes

    @staticmethod
    def _quantize_tensor(
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x_min = x.min()
        x_max = x.max()
        scale = torch.clamp((x_max - x_min) / 255.0, min=1e-6)
        zero_point = x_min
        x_q = ((x - zero_point) / scale).round().clamp(0, 255).to(torch.uint8)
        return x_q, scale, zero_point

    @staticmethod
    def _dequantize_tensor(
        x_q: torch.Tensor,
        scale: torch.Tensor,
        zero_point: torch.Tensor,
    ) -> torch.Tensor:
        return x_q.float() * scale + zero_point

    def append(
        self,
        *,
        layer_idx: int,
        keys: torch.Tensor,
        values: torch.Tensor,
    ) -> KVCacheAppendResult:
        _validate_append_inputs(
            keys=keys,
            values=values,
            layer_idx=layer_idx,
            n_layers=self.n_layers,
            expected_batch_size=self.keys.shape[1],
            expected_num_heads=self.num_heads,
            expected_head_dim=self.head_dim,
        )
        start, end = self._bounds_for_append(keys.shape[2])

        with record_function("cache_write"):
            k_q, k_scale, k_zero = self._quantize_tensor(keys)
            v_q, v_scale, v_zero = self._quantize_tensor(values)
            self.keys[layer_idx, :, :, start:end, :] = k_q
            self.values[layer_idx, :, :, start:end, :] = v_q
            self.k_scale[layer_idx, :, :, start:end, :] = k_scale
            self.k_zero[layer_idx, :, :, start:end, :] = k_zero
            self.v_scale[layer_idx, :, :, start:end, :] = v_scale
            self.v_zero[layer_idx, :, :, start:end, :] = v_zero

        with record_function("cache_read"):
            all_keys = self._dequantize_tensor(
                self.keys[layer_idx, :, :, :end, :],
                self.k_scale[layer_idx, :, :, :end, :],
                self.k_zero[layer_idx, :, :, :end, :],
            )
            all_values = self._dequantize_tensor(
                self.values[layer_idx, :, :, :end, :],
                self.v_scale[layer_idx, :, :, :end, :],
                self.v_zero[layer_idx, :, :, :end, :],
            )

        return KVCacheAppendResult(keys=all_keys, values=all_values)
