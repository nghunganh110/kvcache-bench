"""GPT-2-shaped transformer architecture and weight loader."""

from __future__ import annotations

from typing import cast

import torch
from torch import nn
from torch.profiler import record_function
from transformers.models.llama.modeling_llama import repeat_kv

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
from kvcache_bench.config import ModelConfig


class TinyMultiHeadAttention(nn.Module):
    def __init__(self, *, config: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        num_query_heads = config.num_heads
        num_kv_heads = config.num_kv_heads or config.num_heads
        if num_query_heads % num_kv_heads != 0:
            raise ValueError("num_heads must be divisible by num_kv_heads")

        self.d_model = config.d_model
        self.num_query_heads = num_query_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = config.d_model // num_query_heads
        self.layer_idx = layer_idx
        self.attention_backend = config.attention_backend

        self.Q_proj = nn.Linear(config.d_model, config.d_model, bias=True)
        kv_dim = self.num_kv_heads * self.head_dim
        self.K_proj = nn.Linear(config.d_model, kv_dim, bias=True)
        self.V_proj = nn.Linear(config.d_model, kv_dim, bias=True)
        self.out_proj = nn.Linear(config.d_model, config.d_model, bias=True)

        self.mask: torch.Tensor
        self.register_buffer(
            "mask", torch.tril(torch.ones(config.max_seq_len, config.max_seq_len))
        )

        self.kv_group_idx: torch.Tensor
        group_size = self.num_query_heads // self.num_kv_heads
        self.register_buffer(
            "kv_group_idx", torch.arange(self.num_query_heads) // group_size
        )

    def attend(
        self,
        queries: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, _, query_len, _ = queries.shape
        key_len = keys.shape[2]
        offset = key_len - query_len

        if self.attention_backend == "grouped":
            queries = queries.reshape(batch_size, self.num_kv_heads, -1, self.head_dim)
        elif self.attention_backend == "repeat_kv":
            n_rep = self.num_query_heads // self.num_kv_heads
            keys = repeat_kv(keys, n_rep)
            values = repeat_kv(values, n_rep)
        else:
            keys = keys[:, self.kv_group_idx, :, :]
            values = values[:, self.kv_group_idx, :, :]

        with record_function("attention_matmul"):
            attn_scores = (
                torch.matmul(queries, keys.transpose(2, 3)) / self.head_dim**0.5
            )
            attn_scores = attn_scores.reshape(
                batch_size, self.num_query_heads, query_len, key_len
            )
            if query_len > 1:
                if offset == 0:
                    attn_scores = attn_scores.masked_fill(
                        self.mask[:query_len, :query_len] == 0, -torch.inf
                    )
                else:
                    attn_scores[..., -query_len:] = attn_scores[
                        ..., -query_len:
                    ].masked_fill(
                        self.mask[:query_len, :query_len] == 0, float("-inf")
                    )
            attn_weights = torch.softmax(attn_scores, dim=-1)
            if self.attention_backend == "grouped":
                attn_weights = attn_weights.reshape(
                    batch_size, self.num_kv_heads, -1, key_len
                )
            return torch.matmul(attn_weights, values).reshape(
                batch_size, self.num_query_heads, query_len, self.head_dim
            )

    def forward(
        self,
        x: torch.Tensor,
        *,
        cache: KVCacheProtocol | None = None,
    ) -> torch.Tensor:
        with record_function("qkv_projection"):
            queries = self.Q_proj(x)
            keys = self.K_proj(x)
            values = self.V_proj(x)

        batch_size, seq_len, _ = queries.shape
        queries = queries.view(batch_size, seq_len, self.num_query_heads, self.head_dim).transpose(1, 2)
        keys = keys.view(batch_size, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        values = values.view(batch_size, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        if cache is not None:
            append_result = cache.append(
                layer_idx=self.layer_idx, keys=keys, values=values
            )
            keys, values = append_result.keys, append_result.values

        context_vect = self.attend(queries, keys, values)
        context_vect = (
            context_vect.transpose(1, 2)
            .contiguous()
            .view(batch_size, seq_len, self.d_model)
        )

        with record_function("out_projection"):
            return self.out_proj(context_vect)


class TinyFeedForwardNetwork(nn.Module):
    def __init__(self, *, config: ModelConfig) -> None:
        super().__init__()
        hidden_dim = 4 * config.d_model
        self.fc1 = nn.Linear(config.d_model, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, config.d_model)
        self.act = nn.GELU(approximate="tanh")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class TinyDecoderBlock(nn.Module):
    def __init__(self, *, config: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        self.attn = TinyMultiHeadAttention(config=config, layer_idx=layer_idx)
        self.ln_1 = nn.LayerNorm(config.d_model)
        self.ffn = TinyFeedForwardNetwork(config=config)
        self.ln_2 = nn.LayerNorm(config.d_model)

    def forward(
        self,
        x: torch.Tensor,
        *,
        cache: KVCacheProtocol | None = None,
    ) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x), cache=cache)
        x = x + self.ffn(self.ln_2(x))
        return x


class TinyTransformer(nn.Module):
    def __init__(self, *, config: ModelConfig) -> None:
        super().__init__()
        self.input_embed = nn.Embedding(config.vocab_size, config.d_model)
        self.pos_embed = nn.Embedding(config.max_seq_len, config.d_model)
        self.layers = nn.ModuleList(
            [
                TinyDecoderBlock(config=config, layer_idx=idx)
                for idx in range(config.n_layers)
            ]
        )
        self.ln_f = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.lm_head.weight = self.input_embed.weight

    def forward(
        self,
        x: torch.Tensor,
        *,
        cache: KVCacheProtocol | None = None,
        logits_to_keep: int | None = None,
    ) -> torch.Tensor:
        if logits_to_keep is not None and logits_to_keep < 1:
            raise ValueError(f"logits_to_keep must be positive, got {logits_to_keep}")

        seq_len = x.shape[1]
        start_idx = cache.length if cache is not None else 0
        if start_idx + seq_len > self.pos_embed.num_embeddings:
            raise ValueError(
                "Input sequence length exceeds model's maximum sequence length"
            )

        positions = torch.arange(start_idx, start_idx + seq_len, device=x.device)
        x = self.input_embed(x) + self.pos_embed(positions)
        for layer in self.layers:
            x = layer(x, cache=cache)
        x = self.ln_f(x)

        if cache is not None:
            cache.advance(num_new_tokens=seq_len)
        if logits_to_keep is not None:
            x = x[:, -logits_to_keep:, :]
        return self.lm_head(x)


def _mean_pool_kv_heads(
    tensor: torch.Tensor, *, attn: TinyMultiHeadAttention
) -> torch.Tensor:
    trailing_shape = tensor.shape[1:]
    return (
        tensor.reshape(
            attn.num_kv_heads,
            attn.num_query_heads // attn.num_kv_heads,
            attn.head_dim,
            *trailing_shape,
        )
        .mean(dim=1)
        .reshape(attn.num_kv_heads * attn.head_dim, *trailing_shape)
    )


def load_gpt2_weights(
    model: TinyTransformer, *, gpt2_state_dict: dict[str, torch.Tensor]
) -> None:
    max_seq_len = model.pos_embed.num_embeddings

    with torch.no_grad():
        model.input_embed.weight.copy_(gpt2_state_dict["wte.weight"])
        model.pos_embed.weight.copy_(gpt2_state_dict["wpe.weight"][:max_seq_len])

        d_model = model.input_embed.embedding_dim
        for i, module in enumerate(model.layers):
            layer = cast(TinyDecoderBlock, module)
            prefix = f"h.{i}."

            layer.ln_1.weight.copy_(gpt2_state_dict[prefix + "ln_1.weight"])
            layer.ln_1.bias.copy_(gpt2_state_dict[prefix + "ln_1.bias"])
            layer.ln_2.weight.copy_(gpt2_state_dict[prefix + "ln_2.weight"])
            layer.ln_2.bias.copy_(gpt2_state_dict[prefix + "ln_2.bias"])

            c_attn_weight = gpt2_state_dict[prefix + "attn.c_attn.weight"].T
            c_attn_bias = gpt2_state_dict[prefix + "attn.c_attn.bias"]
            q_w, k_w, v_w = c_attn_weight.split(d_model, dim=0)
            q_b, k_b, v_b = c_attn_bias.split(d_model, dim=0)

            if layer.attn.num_kv_heads != layer.attn.num_query_heads:
                k_w, v_w, k_b, v_b = (
                    _mean_pool_kv_heads(tensor, attn=layer.attn)
                    for tensor in (k_w, v_w, k_b, v_b)
                )

            layer.attn.Q_proj.weight.copy_(q_w)
            layer.attn.Q_proj.bias.copy_(q_b)
            layer.attn.K_proj.weight.copy_(k_w)
            layer.attn.K_proj.bias.copy_(k_b)
            layer.attn.V_proj.weight.copy_(v_w)
            layer.attn.V_proj.bias.copy_(v_b)

            layer.attn.out_proj.weight.copy_(
                gpt2_state_dict[prefix + "attn.c_proj.weight"].T
            )
            layer.attn.out_proj.bias.copy_(gpt2_state_dict[prefix + "attn.c_proj.bias"])
            layer.ffn.fc1.weight.copy_(gpt2_state_dict[prefix + "mlp.c_fc.weight"].T)
            layer.ffn.fc1.bias.copy_(gpt2_state_dict[prefix + "mlp.c_fc.bias"])
            layer.ffn.fc2.weight.copy_(gpt2_state_dict[prefix + "mlp.c_proj.weight"].T)
            layer.ffn.fc2.bias.copy_(gpt2_state_dict[prefix + "mlp.c_proj.bias"])

        model.ln_f.weight.copy_(gpt2_state_dict["ln_f.weight"])
        model.ln_f.bias.copy_(gpt2_state_dict["ln_f.bias"])


__all__ = [
    "BaseKVCache",
    "BasicKVCache",
    "BlockedKVCache",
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
    "load_gpt2_weights",
]
