<p align="center">
  <img src="assets/gta-hero.png" alt="BAREMETAL v2 — Vice Metal Edition for Apple M1 Ultra" width="100%" />
</p>

**210.5 tokens per second on 8-bit Qwen4-35B-A3B. One M1 Ultra. One native binary. Zero frameworks.**
`baremetal` compiles straight to Apple Metal 3.0 with only `Metal` and `Foundation` linked — no Python runtime, no MLX graph dispatch, no background daemon bloat. Point it at a checkpoint and it auto-detects `qwen4_moe` (**Qwen4-35B-A3B**) or `qwen4_exp` (**Qwen3.8-Flash-Next**) from `config.json` and runs specialized Apple7/M1 kernels straight on the metal.

In interleaved A-B-B-A runs on a single **M1 Ultra 128 GB (48 GPU cores)**, `baremetal v2` jumped **+14.2%** on raw 8-bit decode (`107.7 → 123.0 tok/s`), **+11.9%** on Q4-MoE chat (`125.6 → 140.7 tok/s`), and **+7.5%** on full 8-bit 256-token reasoning chat (`124.2 → 133.8 tok/s`), while hitting **210.5 tok/s** on 8-bit code generation and **68.0 tok/s** on 74.4 GB Qwen3.8-Flash-Next.

---

### Live Dark-Mode Telemetry Replay

<p align="center">
  <img src="assets/demo.gif" alt="baremetal v2 live dark-mode benchmark replay" width="100%" />
</p>

> Full 1440×810 30 fps H.264 recording: [`assets/demo.mp4`](assets/demo.mp4) · Open interactive dashboard: [`showcase.html`](showcase.html)

---

### Native macOS Menu Bar App (`BaremetalMenu.app`)

<p align="center">
  <img src="assets/menu-app.png" alt="BaremetalMenu.app — native SwiftUI macOS menu bar monitor and model switcher" width="82%" />
</p>

Build & launch in one command (`make app && open BaremetalMenu.app`): live `tok/s` menu bar pill, active model & `MTLResidencySet` telemetry, unified memory gauge, decode sparkline, instant ping prompt, one-click **Auto-Restart Watchdog** pause / **Quit Engine** (to free GPU & RAM for Blender or heavy graphics work), and persistent model switching across `~/.mlx-serve/models`.

---

### Highlights

- **One binary. Two flagship MoE families.** Drop in `Qwen4-35B-A3B` (`8bit`, `oQ8e-mtp`, `oQ4e-mtp` with DFlash 2) or `Qwen3.8-Flash-Next` (`4bit`, `mixed-4-8bit` with MTP K=3 and zero-RAM SSD Engram) — `baremetal` inspects `config.json` and switches Metal pipelines, speculative drafters, and chat templates automatically with zero hot-path virtual overhead.
- **Zero-shared-memory register AMX (`+6.6%` to `+14.2%` faster).** Inspired by [timlikesai/splash-m1](https://github.com/timlikesai/splash-m1), v2 replaces `threadgroup` staging buffers and K-loop barriers in Q8 verify GEMMs and the LM head with direct `thread_elements()` register-matrix MMA, 2-op IEEE-754 `0x6400` half unpacking, and deferred FP32 group scaling. All 17/17 kernel tests pass with **1.6× lower numerical error** (`5.41e-4 → 3.35e-4`), which also lifts DFlash 2 acceptance length.
- **Fused Gated DeltaNet verify (`90 → 30` GPU dispatches).** `deltanet_verify_fused` merges `conv1d_verify`, `prep_ab_verify`, and the 128-TG recurrent scan into a single dispatch per DeltaNet layer across all 30 linear-attention layers, keeping all 48 M1 Ultra GPU cores saturated while cutting device-RAM roundtrips.
- **Hot weights without permanent `mlock()`.** `MTLResidencySet` keep-alive (`--keep-alive 120`) pins mapped weight shards into GPU residency via a 500 ms GCD heartbeat while serving — including 74.4 GB Flash-Next — and cleanly releases wired unified RAM back to macOS when idle.
- **128K agent sessions without WindowServer kills.** Bounded prefill command buffers (`--prefill-bound-ms 2000`) adapt prefill chunk sizes dynamically so long 64K–128K prompts never trip macOS `ImpactingInteractivity` GPU aborts.
- **Native macOS Menu Bar app (`BaremetalMenu.app`).** Run `make app && open BaremetalMenu.app` for a live `tok/s` menu bar pill, active model & `MTLResidencySet` telemetry, unified RAM gauge (`host_statistics64`), recent throughput sparkline, instant ping prompt, and one-click model switching across `~/.mlx-serve/models`.

---

### The Numbers

<p align="center">
  <img src="assets/gta-solo-run.png" alt="01 / 02 — THE SOLO RUN: 210.5 tok/s on M1 Ultra" width="100%" />
</p>

<p align="center">
  <img src="assets/gta-upgrade.png" alt="02 / 02 — THE V2 SPEEDUP: up to +14.2% faster" width="100%" />
</p>

#### Interleaved A-B-B-A Benchmark Matrix (Apple M1 Ultra 128 GB · macOS 27.2 · Greedy `T=0` · `--ple-io ram`)

| Model | Workload | Baseline (`qwen4flash` / `qflash`) | **`baremetal v2`** | Peak | Gain |
|---|---|---:|---:|---:|---:|
| **Qwen4-35B-A3B** `oQ8e-mtp` (37.2 GB, 8-bit) | Raw Oracle #1 (64 tok, `AL=3.71`) | 107.7 tok/s | **123.0 tok/s** | 123.5 tok/s | **+14.2%** |
| **Qwen4-35B-A3B** `oQ8e-mtp` (37.2 GB, 8-bit) | Code `quicksort` (128 tok, `AL=6.68`) | 196.8 tok/s | **209.8 tok/s** | **210.5 tok/s** | **+6.6%** |
| **Qwen4-35B-A3B** `oQ8e-mtp` (37.2 GB, 8-bit) | Chat 256-Tok (warm, `AL=4.18`) | 124.2 tok/s | **133.5 tok/s** | **133.8 tok/s** | **+7.5%** |
| **Qwen4-35B-A3B** `oQ8e-mtp` (37.2 GB, 8-bit) | Long Prefill (~1,412 tok) | 1,017.9 tok/s | **1,018.6 tok/s** | 1,022.9 tok/s | parity |
| **Qwen4-35B-A3B** `oQ4e-mtp` (21.0 GB, Q4 MoE) | Chat 256-Tok (warm, `AL=4.40`) | 125.6 tok/s | **140.5 tok/s** | **140.7 tok/s** | **+11.9%** |
| **Qwen4-35B-A3B** `oQ4e-mtp` (21.0 GB, Q4 MoE) | Long Prefill Decode (64 tok, `AL=6.30`) | 174.8 tok/s | **188.9 tok/s** | **189.3 tok/s** | **+8.1%** |
| **Qwen4-35B-A3B** `oQ4e-mtp` (21.0 GB, Q4 MoE) | Raw Oracle #1 (64 tok, `AL=3.71`) | 112.5 tok/s | **119.0 tok/s** | 119.1 tok/s | **+5.8%** |
| **Qwen4-35B-A3B** `oQ4e-mtp` (21.0 GB, Q4 MoE) | Live HTTP `/v1/chat/completions` | — | **153.3 tok/s** | `AL=5.59` | live SSE |
| **Qwen3.8-Flash-Next** `mixed-4-8bit` (74.4 GB) | Chat MTP K=3 (179 tok, 83.7% acc, `AL=3.51`) | 67.25 tok/s | **67.51 tok/s** | **68.04 tok/s** | **+1.2% peak** |

---

### Quick Reference & Launch Guide

| If you want | Run |
|---|---|
| **Build engine + 17 Metal parity tests** | `make clean all test` |
| **Build & launch the macOS Menu Bar app** | `make app && open BaremetalMenu.app` |
| **Serve Qwen4-35B-A3B (8-bit, 128K, DFlash 2)** | `./baremetal --serve --port 8081 --ctx 131072 --no-lock --ple-io ram --keep-alive 120 --model ~/.mlx-serve/models/zviratko/Qwen4-35B-A3B-Uncensored-oQ8e-mtp` |
| **Serve Qwen4-35B-A3B (`oQ4e`, fastest Q4 MoE)** | `./baremetal --serve --port 8081 --ctx 131072 --no-lock --ple-io ram --keep-alive 120 --model ~/.mlx-serve/models/mlx-community/Qwen4-35B-A3B-oQ4e-mtp` |
| **Serve Qwen3.8-Flash-Next (74 GB, MTP K=3)** | `./baremetal --serve --port 8081 --ctx 131072 --mtp 3 --keep-alive 120 --model ~/.mlx-serve/models/yomie4343/Qwen3.8-Flash-Next-Uncensored-MLX-Serve-mixed-4-8bit` |
| **Run standardized benchmark suite** | `./baremetal --model <model_dir> --ple-io ram --no-lock --bench` |
| **Profile M=1 GPU breakdown per component** | `./baremetal --model <model_dir> --ple-io ram --no-lock --profile` |
| **Connect Pi / OpenAI clients** | Point base URL to `http://127.0.0.1:8081/v1` (supports streaming SSE, `<think>` separation, `<tool_call>` XML/JSON, and prefix caching) |
| **Check live engine & residency health** | `curl -s http://127.0.0.1:8081/health` (returns `arch`, `spec_mode`, `residency_active`, `residency_gb`, `prefill_bound_ms`, `last_metrics`) |

---

### Project Layout

```text
baremetal/
├── Makefile                     # make all | test | app | clean
├── README.md
├── showcase.html                # 16:9 dark-mode Obsidian & Molten Copper telemetry page
├── record_demo.py               # Playwright + ffmpeg 1440x810 30fps recorder
├── build_gta_cards.py           # GTA Vice City README hero & benchmark card renderer
├── assets/
│   ├── gta-hero.png             # GTA Vice City hero poster
│   ├── gta-solo-run.png         # 01 / 02 — THE SOLO RUN card
│   ├── gta-upgrade.png          # 02 / 02 — THE V2 SPEEDUP card
│   ├── demo.gif                 # Auto-playing GitHub README demo GIF
│   └── demo.mp4                 # Full 1440x810 30fps H.264 video
├── macos/
│   ├── BaremetalMenu.swift      # Native SwiftUI macOS menu bar app
│   └── build_menu_app.sh        # One-command swiftc .app bundler
└── src/
    ├── main.mm                  # Unified CLI, --bench, --profile, --serve launcher
    ├── core/
    │   ├── types.hpp            # ModelArch, LoadOptions, EngineInfo
    │   ├── engine.hpp           # Abstract ModelEngine + config.json auto-detection
    │   ├── residency.hpp        # MTLResidencySet 500ms keep-alive heartbeat
    │   ├── json.hpp             # Zero-dependency JSON parser
    │   ├── tokenizer.hpp        # Universal HF BPE + tiktoken tokenizer
    │   └── http_server.hpp      # Unified OpenAI / Pi HTTP & SSE server
    ├── models/
    │   ├── qwen4/               # Qwen4-35B-A3B backend (DFlash 2, PLE, register-MMA Metal)
    │   └── flash_next/          # Qwen3.8-Flash-Next backend (MTP, Engram, 4/8-bit Metal)
    └── tests/
        └── test_kernels.mm      # 17 Metal 3.0 numerical parity tests
```

### Credits

- Apple7/8 (M1/M2) register-matrix `thread_elements()` MMA, `0x6400` half-unpack, fused DeltaNet verify, `MTLResidencySet` keep-alive, and bounded prefill ideas inspired by **[timlikesai/splash-m1](https://github.com/timlikesai/splash-m1)** (fork of [incoai/splash](https://github.com/incoai/splash)).
- Vice City release card inspiration from **[ddalcu/mlx-serve](https://github.com/ddalcu/mlx-serve/releases)**.
