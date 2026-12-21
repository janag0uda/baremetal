<p align="center">
  <img src="assets/gta-hero.png" alt="BAREMETAL v2 — Vice Metal Edition for Apple M1 Ultra" width="100%" />
</p>

**210 tokens/sec on an M1 Ultra. One binary. No Python, no MLX, no frameworks.**

I wanted to see how fast a single Mac Studio M1 Ultra could really run big local MoE models if you stripped away every layer of abstraction and wrote custom Metal shaders straight for the hardware.

Point `baremetal` at a **Qwen4-35B-A3B** (text + images), **Qwen3.8-Flash-Next** (74 GB), **NemoChonk-Nano-95B-A7B / Mistral 5 Nano** (55 GB native MXFP4), **Muse-Glimmer-1.5-30B** (32.8 GB `oQ8e` dense + DFlash 2), or **ACE-Music-V1-Flash** (48 kHz 24-bit stereo neural music synthesis) model folder and it just runs — hitting up to **210.5 tok/s** on 8-bit Qwen4, **74.4 tok/s** on 95B NemoChonk-Nano, **68 tok/s** on 74 GB Flash-Next, **46.5 tok/s** on dense 30B Muse-Glimmer-1.5 (`2.22×` speculative speedup), and **1.00× real-time** full-song 48 kHz stereo music generation on ACE-Music-V1-Flash. It serves OpenAI-compatible LLM & streaming Music Studio HTTP/SSE APIs out of the box and ships with **Baremetal Studio (`BaremetalMenu.app`)** — a native SwiftUI macOS menu bar + full windowed Studio app with live telemetry, model switching, Airah music blueprints, real-time audio streaming, and one-click GPU/RAM release.

---

### Benchmarks in Action

<p align="center">
  <img src="assets/demo.gif" alt="baremetal benchmark demo" width="100%" />
</p>

> Full recording: [`assets/demo.mp4`](assets/demo.mp4) · Interactive page: [`showcase.html`](showcase.html)

---

### Native macOS Studio & Menu Bar App (`BaremetalMenu.app`)

<p align="center">
  <img src="assets/menu-app.png" alt="BaremetalMenu.app — native SwiftUI macOS menu bar monitor, LLM controller, and ACE-Music Studio" width="82%" />
</p>

Build & launch in one command (`make app && open BaremetalMenu.app`):
- **Menu Bar Pill & Popover:** Live `tok/s` pill, active model & `MTLResidencySet` telemetry, unified memory gauge, decode sparkline, instant ping prompt, one-click **Auto-Restart Watchdog** pause / **Quit Engine**, and persistent model switching across `~/.mlx-serve/models`.
- **Full Windowed Baremetal Studio (`1340×860`, Dual-Engine):** Runs **LLM (`:8081`)** and **ACE-Music (`:8082`)** side by side on Apple Silicon unified memory, featuring a full **Music Studio** tab (caption/lyrics editor, **Airah Blueprints** + *Surprise Me*, 30 vocal languages, BPM/Key/Time-Sig/Duration constraints, **AB3 / Euler / Midpoint** flow-matching sampler, APG CFG, Loop Depth, optional ABC score stage, per-stage LM sampling sliders, live `AVAudioEngine` SSE chunk playback, interactive waveform scrubber, track library, and 24-bit WAV / MP3 / FLAC export) alongside an expanded **LLM Engine** desktop dashboard.

---

### Highlights

- **One binary. Five model families (LLMs + 48 kHz Music Synthesis).** Drop in `Qwen4-35B-A3B` (`8bit`, `oQ8e-mtp`, `oQ6e-mtp`, `oQ4e-mtp` with DFlash 2), `Qwen3.8-Flash-Next` (`4bit`, `mixed-4-8bit` with MTP K=3 and zero-RAM SSD Engram), **Mistral 5 Nano / `NemoChonk-Nano-95B-A7B`** (55 GB native **OCP MXFP4** + Q8 affine + depth-3 MTP + Tekken v15), **`Muse-Glimmer-1.5-30B`** (`oQ8e` dense 52L + Q8 **DFlash 2** block-diffusion drafter), or **`ACE-Music-V1-Flash`** (8.32 GB native Metal 3.0 music synthesizer) — `baremetal` inspects `config.json` and switches Metal pipelines, tokenizers, speculative drafters, and HTTP endpoints automatically with zero hot-path virtual overhead.
- **Native Metal 3.0 `Muse-Glimmer-1.5-30B` (`oQ8e` + DFlash 2, `1.5–1.9 s` load).** Runs Meta's dense 52-layer architecture (`H=6656`, `FF=19968`, `32Q/2KV` GQA, `V=202,048`) with 3:1 sliding-window (`2048`, NeoX RoPE `θ=500k`) / full attention (NoPE), weightless FP32 QK-norm (`qk_scale_factor=3.87`), sigmoid output gate, fused sandwich centered RMSNorm (`1+w`, pre `1e-5` / post `1e-8`), softcapped logits (`20.0`), `MTLDispatchTypeConcurrent` encoders, and an auto-discovered 5-layer Q8 DFlash 2 drafter (`block=8`, bilinear candidate selector, bit-identical greedy parity). Supports native `to=self` / `to=user` reasoning channels and `<atem:function_calls>` XML tool calling.
- **Native Metal 3.0 `ACE-Music-V1-Flash` (`1.00×` real-time 48 kHz 24-bit stereo).** Full zero-Python pipeline inside the same binary: payload-aligned parallel `F_NOCACHE` safetensors loader (`3.27 s`), 3-stage Looped Qwen3.5 LM (`plan` YAML → optional `abc` score → `25 Hz` restricted 32,768+2 music token head @ `101–135 tok/s` with `orthoinj` loop boundaries), LRU-cached dual text encoders, 24-layer bidirectional GDN + 6-layer 16-slot cross-attention audio-refiner Flow-Matching DiT (`AB3` / `Euler` / `Midpoint` + APG CFG + Threefry2x32-20 deterministic noise), FP16 AMX implicit-im2col + phase-decomposed transposed-Conv2D spectral decoder, `Accelerate vDSP` 4096-pt iSTFT, and BS.1770 `-16 LUFS` K-weighted mastering with 4× oversampled 271-tap Hann-sinc soft clipping. Generates a mastered 30.0 s track in **30.08 s** (`RTF = 1.003×`) with live SSE audio-chunk streaming over `/v1/music/generate`.
- **Native OCP MXFP4 + 3-Householder GDP + 100% GPU Radix Top-2048 DSA (NemoChonk-Nano 95B).** Runs Mistral 5 Nano's 512-expert Latent MoE bit-exact in native MXFP4 (`E2M1` + `UE8M0`, `gs=32`, unique-expert grouped verify + fused reduce/RMSNorm), 3-stream `WideResidual`, fused 3-Householder Gated DeltaProduct linear attention with zero-copy MTP snapshots, fused multi-matrix QKV+Gate AMX, fused AMX32 LM-head argmax, single-CommandBuffer MTP speculative rounds, and a **zero-CPU-sync 32-bit exact GPU Radix Top-2048 Lightning Indexer** that keeps 32K–64K context decode flat at ~50–60 tok/s (up from ~29 tok/s).
- **Zero-shared-memory register AMX (`+6.6%` to `+14.2%` faster).** Inspired by [timlikesai/splash-m1](https://github.com/timlikesai/splash-m1), v2 replaces `threadgroup` staging buffers and K-loop barriers in Q8 verify GEMMs and the LM head with direct `thread_elements()` register-matrix MMA, 2-op IEEE-754 `0x6400` half unpacking, and deferred FP32 group scaling. All **47/47** Metal kernel & DSP tests pass with **1.6× lower numerical error** (`5.41e-4 → 3.35e-4`), which also lifts DFlash 2 acceptance length.
- **Native Apple Metal Vision (`27L ViT` + `3D M-RoPE`).** Decodes PNG/JPEG/WebP/HEIC via macOS `ImageIO`/`CoreGraphics`, runs the full 27-layer BF16 Qwen4-VL ViT + 2×2 spatial merger on Metal AMX (`~136 ms` warm), and injects embeddings with interleaved 3D M-RoPE (`mrope_section = [11, 11, 10]`). Weights lazy-load on the first image (`~213 ms`) so text-only startup and RAM stay untouched.
- **Fused Gated DeltaNet verify (`90 → 30` GPU dispatches).** `deltanet_verify_fused` merges `conv1d_verify`, `prep_ab_verify`, and the 128-TG recurrent scan into a single dispatch per DeltaNet layer across all 30 linear-attention layers, keeping all 48 M1 Ultra GPU cores saturated while cutting device-RAM roundtrips.
- **Hot weights without permanent `mlock()`.** `MTLResidencySet` keep-alive (`--keep-alive 120`) pins mapped weight shards into GPU residency via a 500 ms GCD heartbeat while serving — including 74.4 GB Flash-Next — and cleanly releases wired unified RAM back to macOS when idle.
- **128K agent sessions without WindowServer kills.** Bounded prefill command buffers (`--prefill-bound-ms 2000`) adapt prefill chunk sizes dynamically so long 64K–128K prompts never trip macOS `ImpactingInteractivity` GPU aborts, backed by schema-aware `<tool_call>` / `[TOOL_CALLS]` / `<atem:function_calls>` parsing and exact Qwen, Tekken v15 & Muse-Glimmer pre-tokenization (34/34 parser & tokenizer parity tests passing).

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
| **Qwen4-35B-A3B** `oQ6e-mtp` (29.2 GB, Q6 MoE) | Raw Oracle / Code `quicksort` / Long Prefill | — | **129.2 / 172.2 / 995.7 tok/s** | `AL=5.77` | 8 GB saved |
| **Qwen4-35B-A3B** `oQ4e-mtp` (21.0 GB, Q4 MoE) | Chat 256-Tok (warm, `AL=4.40`) | 125.6 tok/s | **140.5 tok/s** | **140.7 tok/s** | **+11.9%** |
| **Qwen4-35B-A3B** `oQ4e-mtp` (21.0 GB, Q4 MoE) | Long Prefill Decode (64 tok, `AL=6.30`) | 174.8 tok/s | **188.9 tok/s** | **189.3 tok/s** | **+8.1%** |
| **Qwen4-35B-A3B** `oQ4e-mtp` (21.0 GB, Q4 MoE) | Raw Oracle #1 (64 tok, `AL=3.71`) | 112.5 tok/s | **119.0 tok/s** | 119.1 tok/s | **+5.8%** |
| **Qwen4-35B-A3B** `oQ4e-mtp` (21.0 GB, Q4 MoE) | Live HTTP `/v1/chat/completions` | — | **153.3 tok/s** | `AL=5.59` | live SSE |
| **Qwen3.8-Flash-Next** `mixed-4-8bit` (74.4 GB) | Chat MTP K=3 (179 tok, 83.7% acc, `AL=3.51`) | 67.25 tok/s | **67.51 tok/s** | **68.04 tok/s** | **+1.2% peak** |
| **NemoChonk-Nano-95B-A7B** `MXFP4+Q8` (55.1 GB) | Raw Oracle #1 / Code `quicksort` (MTP K=2) | — | **66.61 / 66.97 tok/s** | `AL=2.40` | native MXFP4 |
| **NemoChonk-Nano-95B-A7B** `MXFP4+Q8` (55.1 GB) | Chat 256-Tok (warm, MTP K=2, `AL=2.43`) | 66.00 tok/s | **66.93 tok/s** | **66.93 tok/s** | 1-CB MTP |
| **NemoChonk-Nano-95B-A7B** `MXFP4+Q8` (55.1 GB) | Long Context 4K–32K Decode (MTP K=2, GPU Top-2048) | ~29.9 tok/s | **52.7–55+ tok/s** | **+75% long-ctx** | zero CPU sync |
| **Muse-Glimmer-1.5-30B** `oQ8e` + DFlash 2 (32.8 GB) | Raw Oracle #1 / Code `quicksort` / `is_prime` (`dflash2-b8`) | 20.94 tok/s raw | **31.47 / 39.48 / 46.47 tok/s** | `AL=3.15–4.75` | **2.22×** code |
| **Muse-Glimmer-1.5-30B** `oQ8e` + DFlash 2 (32.8 GB) | Chat 256-Tok LIS (`dflash2-b8`, `AL=3.65`) | — | **35.58 tok/s** (`147.8` pp) | **35.58 tok/s** | bit-exact |
| **Muse-Glimmer-1.5-30B** `oQ8e` + DFlash 2 (32.8 GB) | Long Prefill (1,210 tok) / HTTP Tools (`AL=4.50–4.88`) | — | **159.1 pp / 40.51–45.66 tok/s** | **45.66 tok/s** | `<atem>` tools |
| **ACE-Music-V1-Flash** `Q8+BF16+FP16` (8.32 GB) | 30.0 s 48 kHz 24-bit Stereo Song (`loop-d2`, `AB3` 15-step) | — | **30.08 s** (`1.003× RTF`) | **LM 101–135 tok/s** | `-16 LUFS` stereo |

---

### Quick Reference & Launch Guide

| If you want | Run |
|---|---|
| **Build engine + 81 Metal, DSP & parser tests** | `make clean all test` |
| **Build & launch Baremetal Studio + Menu Bar app** | `make app && open BaremetalMenu.app` |
| **Serve Muse-Glimmer-1.5-30B (`oQ8e`, 128K, DFlash 2)** | `./baremetal --model ~/.mlx-serve/models/merge-pt/Muse-Glimmer-1.5-30B-oQ8e --serve --port 8083` |
| **Serve ACE-Music-V1-Flash Studio API (`:8082`)** | `./baremetal --serve --port 8082 --keep-alive 120 --model ~/.mlx-serve/models/ACE-Music/ACE-Music-V1-Flash` |
| **Generate 48 kHz 24-bit WAV via CLI** | `./baremetal --model ~/.mlx-serve/models/ACE-Music/ACE-Music-V1-Flash --caption "Indian synthpop, crisp 130 BPM groove" --lyrics-file lyrics.txt --duration 30 --bpm 130 --key "C minor" --lang hi --sampler ab3 --dit-steps 15 --out track.wav` |
| **Serve NemoChonk-Nano-95B-A7B (55 GB, native MXFP4, MTP)** | `./baremetal --serve --port 8081 --ctx 131072 --mtp 2 --keep-alive 120 --model ~/.mlx-serve/models/TokenAI-zer/NemoChonk-Nano-95B-A7B-Preview-4bit-MLX` |
| **Serve Qwen4-35B-A3B (8-bit, 128K, DFlash 2)** | `./baremetal --serve --port 8081 --ctx 131072 --no-lock --ple-io ram --keep-alive 120 --model ~/.mlx-serve/models/zviratko/Qwen4-35B-A3B-Uncensored-oQ8e-mtp` |
| **Serve Qwen4-35B-A3B (`oQ4e`, fastest Q4 MoE)** | `./baremetal --serve --port 8081 --ctx 131072 --no-lock --ple-io ram --keep-alive 120 --model ~/.mlx-serve/models/mlx-community/Qwen4-35B-A3B-oQ4e-mtp` |
| **Serve Qwen3.8-Flash-Next (74 GB, MTP K=3)** | `./baremetal --serve --port 8081 --ctx 131072 --mtp 3 --keep-alive 120 --model ~/.mlx-serve/models/yomie4343/Qwen3.8-Flash-Next-Uncensored-MLX-Serve-mixed-4-8bit` |
| **Ask about an image via CLI (native Metal ViT)** | `./baremetal --model <qwen4_dir> --ple-io ram --no-lock --image photo.png --prompt "Describe this image"` |
| **Run standardized benchmark suite** | `./baremetal --model <model_dir> --ple-io ram --no-lock --bench` |
| **Profile M=1 GPU breakdown per component** | `./baremetal --model <model_dir> --ple-io ram --no-lock --profile` |
| **Connect Pi / OpenAI clients** | Point base URL to `http://127.0.0.1:8081/v1` (supports streaming SSE, `<think>` separation, schema-aware `<tool_call>` XML/JSON, OpenAI `image_url` vision, and prefix caching) |
| **Check live engine & residency health** | `curl -s http://127.0.0.1:8081/health` (returns `arch`, `spec_mode`, `supports_vision`, `residency_active`, `residency_gb`, `prefill_bound_ms`, `last_metrics`) |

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
│   ├── menu-app.png             # Retina BaremetalMenu.app showcase
│   ├── demo.gif                 # Auto-playing GitHub README demo GIF
│   └── demo.mp4                 # Full 1440x810 30fps H.264 video
├── macos/
│   ├── BaremetalMenu.swift      # Native SwiftUI macOS menu bar pill, popover & LLM view model
│   ├── MusicStudioModel.swift   # ACE-Music :8082 manager, SSE streaming AVAudioEngine, Airah blueprints & library
│   ├── StudioWindowView.swift   # Full 1340×860 dark Baremetal Studio window (Music Studio + LLM Engine tabs)
│   └── build_menu_app.sh        # One-command swiftc .app bundler
├── scripts/
│   └── watchdog.sh              # Optional 60s launchd self-healing watchdog
└── src/
    ├── main.mm                  # Unified CLI, --image, --caption/--lyrics/--out, --bench, --profile, --serve
    ├── core/
    │   ├── types.hpp            # ModelArch, LoadOptions, ImageData, EngineInfo
    │   ├── engine.hpp           # Abstract ModelEngine + config.json auto-detection
    │   ├── residency.hpp        # MTLResidencySet 500ms keep-alive heartbeat
    │   ├── json.hpp             # Zero-dependency strict RFC-8259 JSON parser
    │   ├── tokenizer.hpp        # Exact Qwen regex HF BPE, tiktoken, & Mistral Tekken v15 tokenizer
    │   └── http_server.hpp      # OpenAI / Pi LLM + /v1/music/* SSE streaming HTTP server
    ├── models/
    │   ├── qwen4/               # Qwen4-35B-A3B backend (DFlash 2, 27L Metal ViT, Q4/Q6/Q8)
    │   ├── flash_next/          # Qwen3.8-Flash-Next backend (MTP, Engram, 4/8-bit Metal)
    │   ├── nemochonk/           # Mistral 5 Nano 95B backend (native MXFP4, 3-HH GDP, DSA, MTP)
    │   ├── muse_glimmer/        # Muse-Glimmer-1.5-30B backend (dense 52L Q8, DFlash 2, softcap, gated GQA)
    │   └── acemusic/            # ACE-Music-V1-Flash backend (Looped LM, 24L Bidir DiT, AMX Decoder, vDSP iSTFT)
    └── tests/
        ├── test_kernels.mm      # 47 Metal 3.0 & DSP parity tests (Qwen4 + NemoChonk + ACE-Music + Muse-Glimmer)
        └── test_tool_parser.mm  # 34 tool-call, strict JSON, Qwen, Tekken v15 & Muse-Glimmer tokenizer tests
```

### Credits

- Apple7/8 (M1/M2) register-matrix `thread_elements()` MMA, `0x6400` half-unpack, fused DeltaNet verify, `MTLResidencySet` keep-alive, and bounded prefill ideas inspired by **[timlikesai/splash-m1](https://github.com/timlikesai/splash-m1)** (fork of [incoai/splash](https://github.com/incoai/splash)).
- Vice City release card inspiration from **[ddalcu/mlx-serve](https://github.com/ddalcu/mlx-serve/releases)**.
