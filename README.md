# baremetal

**Unified Bare-Metal Apple Silicon (M1 Ultra) Metal 3.0 LLM Engine**

<p align="center">
  <img src="assets/showcase-preview.png" alt="baremetal Dark-Mode Telemetry Showcase" width="100%" />
</p>

> **Dark-Mode Demo Recording:** [`assets/demo.mp4`](assets/demo.mp4) (1440×810, 30 fps H.264) · Interactive dashboard: [`showcase.html`](showcase.html)

`baremetal` unites two zero-dependency C++20 / Objective-C++ / Metal 3.0 inference engines into a **single binary** with automatic `config.json` architecture detection, Apple7/8 register-matrix AMX kernels, fused Gated DeltaNet verify, `MTLResidencySet` keep-alive, bounded 128K prefill, and a native SwiftUI macOS menu bar app (**`BaremetalMenu.app`**).

| Architecture (`config.json`) | Model Family | Speculative Decoding | Auxiliary Memory |
|---|---|---|---|
| `qwen4_moe` / `qwen4_moe_text` | **Qwen4-35B-A3B** (`8bit`, `oQ8e-mtp`, `oQ4e-mtp`) | **DFlash 2** block-diffusion drafter (`block=8`) | Async PLE n-gram streamer (`mmap` or `ram`) |
| `qwen4_exp` / `qwen4_exp_text` | **Qwen3.8-Flash-Next** (`4bit`, `mixed-4-8bit`) | **MTP** multi-token prediction (`K=1..3`) | Zero-RAM SSD Engram cache |

---

## Benchmarks (Apple M1 Ultra 128 GB, 48 GPU Cores, macOS 27.2)

Interleaved **A-B-B-A** runs comparing our previous standalone engines (`qwen4flash` / `qflash`) against **`baremetal v2`** (with M1/M2 optimizations inspired by [timlikesai/splash-m1](https://github.com/timlikesai/splash-m1)), greedy (`T=0`), `--ple-io ram`.

### 1. Qwen4-35B-A3B Uncensored `oQ8e-mtp` (37.21 GB 8-bit Core, DFlash 2)

| Benchmark | Standalone `qwen4flash` | **`baremetal v2`** | Peak | Gain |
|---|---:|---:|---:|---:|
| Raw Oracle #1 (64 tok) | 107.7 tok/s | **123.0 tok/s** | 123.5 tok/s | **+14.2%** |
| Code Oracle `quicksort` (128 tok, `AL=6.68`) | 196.8 tok/s | **209.8 tok/s** | **210.5 tok/s** | **+6.6%** |
| Chat 256-Token Decode (warm, `AL=4.18`) | 124.2 tok/s | **133.5 tok/s** | **133.8 tok/s** | **+7.5%** |
| Long Prefill (~1,412 tok) | 1,017.9 tok/s | **1,018.6 tok/s** | 1,022.9 tok/s | parity |

### 2. Qwen4-35B-A3B `oQ4e-mtp` (21.01 GB Q4-MoE / Q6-LM Core, DFlash 2)

| Benchmark | Standalone `qwen4flash` | **`baremetal v2`** | Peak | Gain |
|---|---:|---:|---:|---:|
| Raw Oracle #1 (64 tok, `AL=3.71`) | 112.5 tok/s | **119.0 tok/s** | 119.1 tok/s | **+5.8%** |
| Chat 256-Token Decode (warm, `AL=4.40`) | 125.6 tok/s | **140.5 tok/s** | **140.7 tok/s** | **+11.9%** |
| Long Prefill Decode (64 tok, `AL=6.30`) | 174.8 tok/s | **188.9 tok/s** | **189.3 tok/s** | **+8.1%** |
| Live HTTP `/v1/chat/completions` (Python code) | — | **153.3 tok/s** | `AL=5.59` | live SSE |

### 3. Qwen3.8-Flash-Next `mixed-4-8bit` (74.41 GB Zero-Copy Core, `--mtp 3`)

| Benchmark | Standalone `qflash` | **`baremetal v2`** | Peak | Gain |
|---|---:|---:|---:|---:|
| Warm Prefill (37 tok) | 116.3 tok/s | **115.6 tok/s** | 115.8 tok/s | parity |
| Warm Decode (179 tok, 83.7% MTP, `AL=3.51`) | 67.25 tok/s | **67.51 tok/s** | **68.04 tok/s** | **+0.4% (+1.2% peak)** |

---

## Key M1 Ultra Optimizations (v2)

1. **Zero-Shared-Memory Register-Matrix AMX (`thread_elements()` + `0x6400` Unpack):**
   Eliminates `threadgroup` staging buffers and K-loop barriers in Q8 verify GEMMs (`qgemm_smallm_q8`, `qgemm_multi4_amx8_q8`, `hc_up_reduce_smallm_q8`, `lm_head_smallm_stage1_q8`). Unpacks uint8 weights to exact `half2` in 2 ALU ops via `as_type<half2>(bits | 0x64006400u) - 1024.0h` and defers `scale * dot + bias * sum(x)` to FP32 once per 64-element quant group — cutting numerical error **1.6x** (`5.41e-4` → `3.35e-4` in `test_kernels`) while boosting verify speed and DFlash 2 acceptance length.
2. **Fused Single-Kernel Gated DeltaNet Verify (`deltanet_verify_fused`):**
   Fuses `conv1d_verify` + `prep_ab_verify` + 128-TG recurrent scan into one dispatch per layer, cutting **90 → 30 GPU dispatches per verify round** across all 30 DeltaNet layers and removing device-RAM readback of `ver_conv` while maintaining 100% 48-core M1 Ultra saturation.
3. **`MTLResidencySet` Keep-Alive Heartbeat (`src/core/residency.hpp`):**
   Pins mapped weight buffers into GPU residency via a 500 ms GCD heartbeat while serving, then automatically releases wired memory after `--keep-alive <sec>` idle (default `120s`) so macOS reclaims unified RAM cleanly without static `mlock()`.
4. **Bounded Prefill Command Buffers (`--prefill-bound-ms`, default `2000` ms):**
   Dynamically adapts prefill chunk sizes on long 64K–128K prompts so no single GPU command buffer triggers macOS WindowServer `ImpactingInteractivity` aborts.

---

## Native macOS Menu Bar App (`BaremetalMenu.app`)

A zero-Xcode SwiftUI menu bar companion app lives in [`macos/BaremetalMenu.swift`](macos/BaremetalMenu.swift):

```bash
make app
open BaremetalMenu.app
```

- **Live Menu Bar Telemetry:** Shows real-time status indicator & live `tok/s` badge in the macOS menu bar.
- **Obsidian & Molten Copper Popover:** Displays active architecture, model name, core GB, context window, speculative mode (`DFlash 2` / `MTP-3`), `MTLResidencySet` state, live decode/prefill/AL/cache metrics, recent throughput sparkline, and a live Apple Silicon unified memory gauge (`host_statistics64`).
- **One-Click Model Switcher & Playground:** Auto-discovers all compatible Qwen4 & Flash-Next checkpoints in `~/.mlx-serve/models`, switches models or restarts `baremetal --serve` with `--ple-io ram` / `--kv int8` / `32K–128K` context toggles, includes an instant ping prompt box, copy `/v1` endpoint button, showcase launcher, and log viewer.

---

## Build & Run

```bash
# Build engine & run all 17 Metal 3.0 numerical parity tests
make clean all test

# Build native macOS menu bar app
make app
```

### OpenAI-Compatible Server (`--serve`)

```bash
# Qwen4-35B-A3B (8-bit or oQ4e — DFlash 2 auto-detected)
./baremetal --serve --port 8081 --ctx 131072 --no-lock --ple-io ram \
  --keep-alive 120 --prefill-bound-ms 2000 \
  --model ~/.mlx-serve/models/zviratko/Qwen4-35B-A3B-Uncensored-oQ8e-mtp

# Qwen3.8-Flash-Next (MTP K=3, 74 GB zero-copy + MTLResidencySet)
./baremetal --serve --port 8081 --ctx 131072 --mtp 3 --keep-alive 120 \
  --model ~/.mlx-serve/models/yomie4343/Qwen3.8-Flash-Next-Uncensored-MLX-Serve-mixed-4-8bit
```

### CLI & Benchmark Suite

```bash
# Standardized benchmark suite (2 raw oracles + 256-tok chat x2 + ~1412-tok long prefill)
./baremetal --model ~/.mlx-serve/models/zviratko/Qwen4-35B-A3B-Uncensored-oQ8e-mtp --ple-io ram --no-lock --bench

# Per-component M=1 GPU decode profile
./baremetal --model ~/.mlx-serve/models/mlx-community/Qwen4-35B-A3B-oQ4e-mtp --ple-io ram --no-lock --profile
```

---

## Project Layout

```text
baremetal/
├── Makefile
├── README.md
├── showcase.html                # 16:9 dark-mode Obsidian & Molten Copper telemetry page
├── record_demo.py               # Playwright + ffmpeg 1440x810 30fps H.264 recorder
├── assets/
│   ├── demo.mp4                 # Dark-mode benchmark recording
│   └── showcase-preview.png     # Preview frame
├── macos/
│   ├── BaremetalMenu.swift      # Native SwiftUI macOS menu bar app
│   └── build_menu_app.sh        # One-command swiftc .app bundler
└── src/
    ├── main.mm                  # Unified CLI, --bench, --profile, --serve launcher
    ├── core/
    │   ├── types.hpp            # ModelArch, LoadOptions, EngineInfo
    │   ├── engine.hpp           # Abstract ModelEngine + config.json auto-detection
    │   ├── residency.hpp        # MTLResidencySet keep-alive heartbeat
    │   ├── json.hpp             # Zero-dependency JSON parser
    │   ├── tokenizer.hpp        # Universal HF BPE + tiktoken tokenizer
    │   └── http_server.hpp      # Unified OpenAI / Pi HTTP & SSE server
    ├── models/
    │   ├── qwen4/               # Qwen4-35B-A3B backend (DFlash 2, PLE, register-MMA Metal)
    │   └── flash_next/          # Qwen3.8-Flash-Next backend (MTP, Engram, 4/8-bit Metal)
    └── tests/
        └── test_kernels.mm      # 17 Metal 3.0 numerical parity tests
```

## Credits

Apple7/8 (M1/M2) register-matrix `thread_elements()` MMA, `0x6400` half-unpack, fused DeltaNet verify, `MTLResidencySet` keep-alive, and bounded prefill ideas were inspired by [timlikesai/splash-m1](https://github.com/timlikesai/splash-m1) (fork of [incoai/splash](https://github.com/incoai/splash)).
