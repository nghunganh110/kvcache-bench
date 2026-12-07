"""Configuration, device detection, and deterministic seeding."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
import random

import torch

DEFAULT_SEED = 42


class Device(StrEnum):
    CUDA = "cuda"
    MPS = "mps"
    CPU = "cpu"


def get_device() -> Device:
    if torch.cuda.is_available():
        return Device.CUDA
    if torch.backends.mps.is_available():
        return Device.MPS
    return Device.CPU


def seed_everything(*, seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    d_model: int
    max_seq_len: int
    n_layers: int
    num_heads: int
    # Specific to GQA. num_kv_heads = 0 -> MHA
    num_kv_heads: int
    attention_backend: str = "expanded"

    def __post_init__(self) -> None:
        if self.attention_backend not in ("expanded", "repeat_kv", "grouped"):
            raise ValueError(f"Unknown attention backend: {self.attention_backend}")
