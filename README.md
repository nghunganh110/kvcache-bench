# kvcache-bench

Modular PyTorch implementation of a GPT-2-compatible transformer with pluggable **KV Cache** strategies, GQA quality evaluation, latency/memory benchmarks, and publication-ready chart generators.

## Project Structure

```text
kvcache-bench/
├── data/eval_passage.txt          # Evaluation prose for perplexity scoring
├── src/kvcache_bench/
│   ├── config.py                  # ModelConfig, Device enum, deterministic seeding
│   ├── cache.py                   # KVCacheProtocol, Factory, Basic / GQA / Blocked / Quantized caches
│   ├── model.py                   # TinyMultiHeadAttention, TinyTransformer, GPT-2 weight loader
│   ├── generate.py                # Cached text generation CLI (`kvcache-generate`)
│   ├── evaluate_gqa.py            # Perplexity evaluation for mean-pooled GQA (`kvcache-eval-gqa`)
│   ├── stats/                     # Bootstrap confidence intervals & report interval helpers
│   ├── benchmarks/                # Baseline, GQA sweep, CUDA-graph decode, and kernel profiler
│   └── charts/                    # Matplotlib chart & appendix table generators
└── tests/                         # Comprehensive unit test suite (450+ tests)
```

## Quick Start

```bash
# Generate with standard, quantized, paged, or GQA KV caches
python -m kvcache_bench.generate --prompt "The quick brown fox jumps over" --max-new-tokens 20
python -m kvcache_bench.generate --cache-type quantized --max-new-tokens 20
python -m kvcache_bench.generate --cache-type paged --max-new-tokens 20
python -m kvcache_bench.generate --cache-type gqa --num-kv-heads 3 --attention-backend grouped

# Evaluate GQA perplexity degradation without uptraining
python -m kvcache_bench.evaluate_gqa --num-kv-heads 12 3 1

# Run full test suite
pytest -q
```
