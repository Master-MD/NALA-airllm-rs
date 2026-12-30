# NALA-airllm-rs (`v4.1.0-nala.6.6.6`) — English (`EN`)

**Languages:** [Deutsch (`DE`)](./README_DE.md) · **English (`EN`)** · [Français (`FR`)](./README_FR.md) · [Italiano (`IT`)](./README_IT.md) · [Rumantsch (`RM`)](./README_RM.md) · [5-Language License](../LICENSE_SUMMARY_5LANG.md) · [60s Caveman Guide](../CAVEMAN_GUIDE.md) · [FAQ](../FAQ.md)

---

**`NALA-airllm-rs`** (`nala-airllm-rs` / alias `airllm-rs`) is a **100% Native Pure Safe Rust clean-room rewrite** (`Edition 2024`, `#![forbid(unsafe_code)]`, `0` external crates, Zero-Python, Zero-Node.js, Zero-Telemetry) of [`lyogavin/airllm`](https://github.com/lyogavin/airllm), fully synchronized with **Upstream AirLLM `v4.0.1` + December 2026 PRs** (`#405`, `#410`, `#411`, `#412`, `#432`, `#433`, `#434`, `#436`, `#350`, `#295`).

## New in `v4.1.0-nala.6.6.6`
- **Gemma 4 / Gemma 3 & PhiMoE Support (`PR #432`, `PR #350`):** Nested `model.language_model.layers` + resident vision/audio towers and **13 built-in frontier presets** (`gemma-4-26b-a4b`, `gemma-4-31b-it`, `phi-moe-42b`, `kimi-k3-2.8t`, `deepseek-v3-671b`, `qwen3.8-flash-next-125b`, etc.).
- **2D-Only Matrix Quantization Guard (`PR #410`):** Preserves 1D RMSNorm/bias tensors verbatim while quantizing `rank >= 2` matrices to NF4/INT8.
- **Fixed-Slot Clock-Ring Hot-Expert Cache (`PR #350` + `AIRLLM-PEARL-02`):** Flat contiguous ring cache (`--expert-cache-slots N`) eliminating repeat NVMe expert seeks with hit-rate telemetry.
- **SFT First-Answer-Token Preservation (`PR #433`), Accurate 4-Bit Disk Estimator (`PR #412`), Optional Per-Layer Cleanup (`PR #411`), Tied Embeddings (`PR #405`) & Passthrough/Aux-Shard Guards (`PR #434/#436`).**
- **Reproducible SHA-256 Claim Verification (`#295`):** `nala-airllm-rs verify-claims`, `/api/verify-claims`, and 13th MCP tool `airllm_verify_claims`.

## Quickstart
```bash
./install.sh
nala-airllm-rs verify-claims
nala-airllm-rs plan --model gemma-4-26b-a4b --compression 4bit --simulate-vram-gb 4
nala-airllm-rs serve --bind 127.0.0.1:18794
```
