# NALA-airllm-rs (`v4.1.0-nala.6.6.6`)

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-10b981.svg)](./LICENSE)
[![Rust Edition 2024](https://img.shields.io/badge/Rust-Edition_2024_%7C_Zero_Unsafe-06b6d4.svg)](./Cargo.toml)
[![Standalone Pure Rust](https://img.shields.io/badge/Standalone-Zero_Python_%7C_Zero_Node.js_%7C_0_Crates-f59e0b.svg)](./src/main.rs)
[![GitHub Release](https://img.shields.io/github/v/release/Master-MD/NALA-airllm-rs?color=10b981&label=Release)](https://github.com/Master-MD/NALA-airllm-rs/releases/latest)
[![Multi-OS CI](https://github.com/Master-MD/NALA-airllm-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/Master-MD/NALA-airllm-rs/actions/workflows/ci.yml)

**Sprachen / Languages / Linguas:**  
[**Deutsch (`DE`)**](./docs/README_DE.md) · [**English (`EN`)**](./docs/README_EN.md) · [**Français (`FR`)**](./docs/README_FR.md) · [**Italiano (`IT`)**](./docs/README_IT.md) · [**Rumantsch (`RM`)**](./docs/README_RM.md) · [**5-Language License Summary**](./LICENSE_SUMMARY_5LANG.md) · [**60s Caveman Guide**](./CAVEMAN_GUIDE.md) · [**FAQ**](./FAQ.md) · [**Security**](./SECURITY.md) · [**Contributing**](./CONTRIBUTING.md)

---

**`NALA-airllm-rs`** (`nala-airllm-rs` / alias `airllm-rs`) is a **100% Native Pure Safe Rust (`Edition 2024`, `#![forbid(unsafe_code)]`, `0` external crates, Zero-Python, Zero-Node.js, Zero-Telemetry)** clean-room rewrite of **[`lyogavin/airllm`](https://github.com/lyogavin/airllm)** — fully synchronized with **Upstream AirLLM `v4.0.1` + December 2026 PR Bug-Killers** (`#405`, `#410`, `#411`, `#412`, `#432`, `#433`, `#434`, `#436`, `#350`, `#295`).

Run **70B to 2.8T parameter models on a single 4 GB GPU** and fine-tune **27B to 125B models via Streamed LoRA under 6 GB VRAM** — packaged in a single native binary (~780 KB) with zero Python/PyTorch/CUDA wheel hell.

- **Apache-2.0 Derivative Work:** Full attribution preserved in [`LICENSE`](./LICENSE), [`NOTICE`](./NOTICE), [`THIRD_PARTY_NOTICES.md`](./THIRD_PARTY_NOTICES.md), and [`README_UPSTREAM_AIRLLM.md`](./README_UPSTREAM_AIRLLM.md).
- **Cross-OS Parity (macOS Restriction Lifted):** Runs natively on **macOS (Apple Silicon & Intel)**, **Linux (`x86_64` & `arm64` static musl + `.deb`)**, and **Windows (`x86_64`)** across **all** supported architectures (lifting upstream AirLLM's macOS Llama/Mistral-only restriction).

---

## What's New in `v4.1.0-nala.6.6.6` (Upstream `v4.0.1` + Dec 2026 PR Sync)

1. **Upstream `PR #410` (2D-Only Matrix Compression Guard):** NF4 (`4bit`) and INT8 (`8bit`) block-wise quantization strictly quantizes `rank >= 2` weight matrices and **never** corrupts 1D RMSNorm weights, biases, or per-layer scalars (eliminating Gemma 4 4-bit gibberish output).
2. **Upstream `PR #412` (Accurate 4-Bit Disk-Space Estimator):** Multiplies checkpoint size by `0.2813` (not dividing!) so splitting a 52 GB model in 4-bit mode requires ~14.6 GB instead of falsely demanding 184 GB.
3. **Upstream `PR #411` (`--no-clean-per-layer` Optional Per-Layer Cleanup):** Configurable per-layer cleanup toggle paired with deterministic Rust RAII `Drop` eviction.
4. **Upstream `PR #405` (Tied Word Embeddings Fallback):** Automatically reuses `embed_tokens` as `lm_head` when checkpoints tie embeddings and omit an `lm_head` shard.
5. **Upstream `PR #432 / #392 / #345` (`Gemma 4` & `Gemma 3` Nested Multimodal Support):** Native `Gemma4ForConditionalGeneration` / `Gemma3ForConditionalGeneration` decoder mapping (`model.language_model.layers` + resident `vision_tower` / `audio_tower` / `embed_vision` / `multi_modal_projector`) plus new frontier presets `gemma-4-26b-a4b` and `gemma-4-31b-it`.
6. **Upstream `PR #350` + `AIRLLM-PEARL-02` (`FixedSlotExpertCache` Flat Clock-Ring Cache):** Contiguous O(1) bounded-slot hot-expert cache (`--expert-cache-slots N`) for **PhiMoE (`phi-moe-42b`)**, **Kimi K3 (2.8T)**, **DeepSeek-V3 (671B)**, and **Gemma 4 MoE** — eliminates repeated NVMe seeks on warm experts with live hit-rate telemetry.
7. **Upstream `PR #433` (SFT First-Answer-Token Preservation):** Exact byte-offset boundary (`answer_start_byte`) prevents BPE leading-space merges (e.g. `"assistant: Hello"`) from masking out the first assistant answer token.
8. **Upstream `PR #434` & `PR #436` (Safe Auxiliary Shard Parsing & Passthrough Completeness):** Safely handles non-numeric auxiliary checkpoint filenames (`tensors/native-QB.safetensors`) and guarantees 0 dropped tensors when splitting around hardlink-passthrough shards.
9. **Upstream `Issue #295` (`verify-claims` Reproducible SHA-256 Verification Harness):** Run `nala-airllm-rs verify-claims`, `GET /api/verify-claims`, or MCP tool `airllm_verify_claims` for live end-to-end cryptographic proof of every claim on your own hardware.

---

## Complete Feature Parity & Rust-Turbo Architecture

| Capability | Upstream Python AirLLM `v4.0.1` | `NALA-airllm-rs v4.1.0-nala.6.6.6` (Pure Safe Rust) |
| :--- | :--- | :--- |
| **Runtime Dependencies** | Python + PyTorch + `transformers` + `accelerate` + `bitsandbytes` + `safetensors` + `mlx` | **0 dependencies** (`std` only, `#![forbid(unsafe_code)]`, ~780 KB binary) |
| **AutoModel & Presets** | Generic `*ForCausalLM` + ChatGLM, QWen, Baichuan, InternLM, Kimi K3, Qwen3.5, Qwen4Exp | **100% parity + Gemma 4 / Gemma 3 / PhiMoE** (13 frontier presets, `src/catalog.rs`) |
| **Safetensors Layer Splitter** | Single-file & multi-shard index, hardlink passthrough | **100% native binary parser/writer**, longest-prefix `layer_owner()`, PR #410/#412/#434/#436 fixes (`src/safetensors.rs`) |
| **Per-Expert MoE Streaming** | Kimi K3 (896 experts / 16 routed, ~1 GB vs 55 GB) | **Direct byte-offset seek + `FixedSlotExpertCache` clock-ring** (`src/streamer.rs`) |
| **PLE N-Gram Host Mmap** | Qwen3.8-Flash-Next 51B (~102 GB) host table | **Contiguous shard merger** -> flat `.mmap` + `.mmap.json` + direct row-seek `gather_ngram_rows()` |
| **Block-Wise Compression** | `4bit` NF4 & `8bit` via CUDA-only `bitsandbytes` | **Cross-OS Pure Safe Rust** 2D-only NF4 (**3.56x**), INT8, OCP MXFP4 GEMV & FP8 verbatim guard (`src/quant.rs`) |
| **Streamed LoRA + Chunked CE** | `AirLLMLoRA`, `AirLLMLoRAQwen4Exp`, `chunked_linear_cross_entropy`, SFT loader | **Pure Rust `LoRALinear` + `AdamW`**, exact online-`logaddexp` Chunked CE, PR #433 byte-offset SFT loader (`src/lora.rs`) |
| **Security, UI, MCP & Evolution** | None | **sHeriFF `SEC-01..05` + Zero-PII Gate**, **13-Tool MCP Server**, **OpenAI `127.0.0.1` Server**, **Offline AAA 2-Click Dream/REA/RSI Cockpit** & **Multi-IDE Prompt Compiler** |

---

## Quickstart

### 1. Build & Install (or download prebuilt binaries from Releases)
```bash
git clone https://github.com/Master-MD/NALA-airllm-rs.git
cd NALA-airllm-rs
./install.sh          # macOS / Linux (or .\install.ps1 on Windows)
```

### 2. Plan 4 GB GPU Runs & Reproducible Claim Verification
```bash
nala-airllm-rs plan --model kimi-k3-2.8t --compression mxfp4 --simulate-vram-gb 4
nala-airllm-rs plan --model gemma-4-26b-a4b --compression 4bit --simulate-vram-gb 4
nala-airllm-rs plan --model phi-moe-42b --compression 4bit --simulate-vram-gb 4
nala-airllm-rs verify-claims
```

### 3. Split & Stream Local Safetensors Checkpoints
```bash
nala-airllm-rs detect /path/to/checkpoint
nala-airllm-rs split --dir /path/to/checkpoint --compression 4bit
nala-airllm-rs infer --dir /path/to/checkpoint/splitted_model.4bit --layers 30 --hidden 2816 --vocab 262144 --arch Gemma4ForConditionalGeneration --expert-cache-slots 16
```

### 4. Launch Offline AAA Precision Cockpit, OpenAI API & 13-Tool MCP Server
```bash
nala-airllm-rs serve --bind 127.0.0.1:18794
# Open http://127.0.0.1:18794/

# Or run stdio MCP server for Antigravity / Codex / ZCode / OpenCode:
nala-airllm-rs mcp
```

### 5. Dream / Software-Pearls / REA / RSI Evolution & 2-Click Gate
```bash
nala-airllm-rs dream
nala-airllm-rs dream --apply AIRLLM-RSI-01-DIRECT-NVME-PREFETCH-RING --confirm-step2
nala-airllm-rs dream --compile-prompt Antigravity --proposal AIRLLM-RSI-01-DIRECT-NVME-PREFETCH-RING
```

---

## Security & NCSP v2.5 Verification
```bash
RUSTFLAGS="-D warnings" cargo test --release
nala-airllm-rs verify-claims
nala-airllm-rs doctor
nala-airllm-rs audit-pii .
nala-airllm-rs snapshot pre_release
```
- **Triple-Council Deliberation Records:** [`docs/TRIPLE_COUNCIL_AIRLLM_RS_20261230.json`](./docs/TRIPLE_COUNCIL_AIRLLM_RS_20261230.json) · [`docs/TRIPLE_COUNCIL_AIRLLM_RS_20261120.json`](./docs/TRIPLE_COUNCIL_AIRLLM_RS_20261120.json).
- **Upstream No-Token Notice:** Per upstream `lyogavin/airllm` (`PR #413`), AirLLM / `NALA-airllm-rs` has **no official cryptocurrency or token**.
