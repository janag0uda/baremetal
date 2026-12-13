# baremetal

**Unified Bare-Metal Apple Silicon (M1 Ultra) Metal 3.0 LLM Engine**

`baremetal` combines two zero-dependency C++20 / Objective-C++ / Metal 3.0 inference engines into a single binary with automatic `config.json` architecture detection and zero hot-path overhead:

| Architecture (`config.json`) | Model Family | Speculative Decoding | Auxiliary Memory |
|---|---|---|---|
| `qwen4_moe` / `qwen4_moe_text` | **Qwen4-35B-A3B** (`8bit`, `oQ8e-mtp`, `oQ4e-mtp`) | **DFlash 2** block-diffusion drafter (`block=8`) | Async PLE n-gram streamer (`mmap` or `ram`) |
| `qwen4_exp` / `qwen4_exp_text` | **Qwen3.8-Flash-Next** (`4bit`, `mixed-4-8bit`) | **MTP** multi-token prediction (`K=1..3`) | Zero-RAM SSD Engram cache |

## Key Properties

- **Single binary, zero framework dependencies:** Only Apple `Metal` and `Foundation` frameworks (`clang++ -std=c++20 -O3 -ffast-math -mcpu=apple-m1`).
- **Zero performance loss:** Inside every forward pass, decode step, and speculative verification round, `baremetal` runs the exact specialized Metal 3.0 kernels and single-command-buffer encoding loops with zero virtual dispatch inside layer loops.
- **Unified OpenAI / Pi server (`--serve`):**
  - `GET /health` (reports `arch`, `spec_mode`, `core_gb`, `last_metrics`, `aux_hits`/`aux_misses`)
  - `GET /v1/models`
  - `POST /v1/chat/completions` (streaming & non-streaming, architecture-exact chat templates, `<think>` reasoning separation, `<tool_call>` XML/JSON parsing, multi-turn prefix KV/recurrent state caching)
  - `POST /v1/completions`
- **Universal tokenizer:** Supports both HuggingFace BPE (`tokenizer.json`) and tiktoken (`vocab.tiktoken`) checkpoints out of the box.

## Build & Verify

```bash
make clean all
make test    # Runs 17 Metal 3.0 kernel numerical parity tests
```

## Usage

### OpenAI-Compatible Server (auto-detects model family)

```bash
# Qwen4-35B-A3B (8-bit or oQ4e, DFlash 2 auto-detected)
./baremetal --serve --port 8081 --ctx 131072 --ple-io ram \
  --model ~/.mlx-serve/models/zviratko/Qwen4-35B-A3B-Uncensored-oQ8e-mtp

# Qwen3.8-Flash-Next (MTP K=3)
./baremetal --serve --port 8081 --ctx 131072 --mtp 3 \
  --model ~/.mlx-serve/models/yomie4343/Qwen3.8-Flash-Next-Uncensored-MLX-Serve-mixed-4-8bit
```

### CLI & Standardized Benchmark Suite

```bash
# Run full benchmark suite (2 raw oracles + 256-tok chat x2 + ~1412-tok long prefill)
./baremetal --model ~/.mlx-serve/models/mlx-community/Qwen4-35B-A3B-oQ4e-mtp --ple-io ram --no-lock --bench

# Single-shot Qwen3.8-Flash-Next with MTP K=3
./baremetal --model ~/.mlx-serve/models/yomie4343/Qwen3.8-Flash-Next-Uncensored-MLX-Serve-mixed-4-8bit \
  --chat --prompt "Write quicksort in Python" --max-tokens 256 --mtp 3

# Per-component GPU decode breakdown
./baremetal --model ~/.mlx-serve/models/mlx-community/Qwen4-35B-A3B-oQ4e-mtp --ple-io ram --no-lock --profile
```

## Head-to-Head Evaluation (Apple M1 Ultra 128 GB, 48 GPU cores)

Interleaved A-B-B-A benchmarks comparing `baremetal` against the standalone `qwen4flash` and `qflash` engines on identical models, prompts, and greedy decoding. Greedy outputs and acceptance lengths (`AL`) were **100% byte-for-byte identical** across all tests.

### 1. Qwen4-35B-A3B Uncensored `oQ8e-mtp` (37.21 GB core, DFlash 2, `--ple-io ram`)

| Benchmark | Standalone `qwen4flash` | Unified `baremetal` | Delta | Parity |
|---|---:|---:|---:|---|
| Greedy Oracle #1 (64 tok, `AL=3.50`) | 104.0 tok/s | **105.6 tok/s** | +1.6% | Exact |
| Greedy Oracle #2 (128 tok, `AL=6.68`) | 185.0 tok/s | **184.8 tok/s** | -0.1% | Exact |
| Chat 256-tok Decode (warm, `AL=4.11`) | 118.8 tok/s | **117.4 tok/s** | -1.2% | Exact |
| Long Prefill (~1,412 tok) | 1,018.3 tok/s | **1,030.3 tok/s** | +1.2% | Exact |
| Long Prefill Decode (64 tok, `AL=6.30`) | 160.1 tok/s | **168.5 tok/s** | +5.2% | Exact |

### 2. Qwen4-35B-A3B `oQ4e-mtp` (21.01 GB core, DFlash 2, `--ple-io ram`)

| Benchmark | Standalone `qwen4flash` | Unified `baremetal` | Delta | Parity |
|---|---:|---:|---:|---|
| Greedy Oracle #1 (64 tok, `AL=3.71`) | 113.5 tok/s | **113.8 tok/s** | +0.3% | Exact |
| Code Oracle `quicksort` (64 tok, `AL=7.00`) | 204.6 tok/s | **204.3 tok/s** | -0.2% | Exact |
| M=1 GPU Decode Profile (10-step avg) | 10.17 ms | **9.94–10.73 ms** | ~0% | Exact |
| Long Prefill (~1,412 tok) | 1,043.1 tok/s | **1,038.6 tok/s** | -0.4% | Exact |

### 3. Qwen3.8-Flash-Next `mixed-4-8bit` (74.41 GB zero-copy, `--mtp 3`)

| Benchmark | Standalone `qflash` | Unified `baremetal` | Delta | Parity |
|---|---:|---:|---:|---|
| Warm Prefill (37 tok) | 116.3 tok/s | **115.6 tok/s** | -0.6% | Exact |
| Warm Decode (179 tok, 83.7% MTP, `AL=3.51`) | 67.25 tok/s | **67.51 tok/s** (peak 68.04) | +0.4% | Exact |

## Project Layout

```text
baremetal/
├── Makefile
├── README.md
└── src/
    ├── main.mm                  # Unified CLI, --bench, --profile, --serve launcher
    ├── core/
    │   ├── types.hpp            # ModelArch, SamplingParams, LoadOptions, EngineInfo
    │   ├── engine.hpp           # Abstract ModelEngine + config.json auto-detection
    │   ├── json.hpp             # Zero-dependency JSON parser
    │   ├── tokenizer.hpp        # Universal HF BPE + tiktoken tokenizer
    │   └── http_server.hpp      # Unified OpenAI / Pi HTTP & SSE server
    ├── models/
    │   ├── qwen4/               # Qwen4-35B-A3B backend (DFlash 2, PLE, Q4/Q6/Q8 Metal)
    │   └── flash_next/          # Qwen3.8-Flash-Next backend (MTP, Engram, 4/8-bit Metal)
    └── tests/
        └── test_kernels.mm      # 17 Metal 3.0 numerical parity tests
```
