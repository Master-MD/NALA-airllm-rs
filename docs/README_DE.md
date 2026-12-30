# NALA-airllm-rs (`v4.1.0-nala.6.6.6`) — Deutsch (`DE`)

**Sprachen:** **Deutsch (`DE`)** · [English (`EN`)](./README_EN.md) · [Français (`FR`)](./README_FR.md) · [Italiano (`IT`)](./README_IT.md) · [Rumantsch (`RM`)](./README_RM.md) · [5-Sprachen Lizenz](../LICENSE_SUMMARY_5LANG.md) · [60s Caveman Guide](../CAVEMAN_GUIDE.md) · [FAQ](../FAQ.md)

---

**`NALA-airllm-rs`** (`nala-airllm-rs` / Alias `airllm-rs`) ist eine **100 % native Pure-Safe-Rust-Neuimplementierung** (`Edition 2024`, `#![forbid(unsafe_code)]`, `0` externe Crates, Zero-Python, Zero-Node.js, Zero-Telemetry) von [`lyogavin/airllm`](https://github.com/lyogavin/airllm) — vollständig synchronisiert mit **Upstream AirLLM `v4.0.1` + Dezember-2026-PRs** (`#405`, `#410`, `#411`, `#412`, `#432`, `#433`, `#434`, `#436`, `#350`, `#295`).

## Neu in `v4.1.0-nala.6.6.6`
- **Gemma 4 / Gemma 3 & PhiMoE Support (`PR #432`, `PR #350`):** Verschachtelte `model.language_model.layers`-Decoder + residente `vision_tower`/`audio_tower`-Module sowie **13 Frontier-Presets** (`gemma-4-26b-a4b`, `gemma-4-31b-it`, `phi-moe-42b`, `kimi-k3-2.8t`, `deepseek-v3-671b`, `qwen3.8-flash-next-125b` u. a.).
- **2D-Only NF4/INT8 Kompressions-Schutz (`PR #410`):** Quantisiert ausschliesslich Matrizen (`rank >= 2`) und schützt 1D RMSNorm-Gewichte & Biases verlustfrei (behebt Gemma-4-4-Bit-Korruption).
- **Fixed-Slot Clock-Ring Hot-Expert Cache (`PR #350` + `AIRLLM-PEARL-02`):** Hält heisse MoE-Experten per flachem Ring-Buffer im Speicher (`--expert-cache-slots N`) mit `O(1)` Eviction & Hit-Rate-Telemetrie.
- **SFT First-Answer-Token-Schutz (`PR #433`), 4-Bit Disk-Ratio Fix (`PR #412`), Optionales Per-Layer-Cleanup (`PR #411`), Tied Embeddings (`PR #405`) & Passthrough/Aux-Shard-Schutz (`PR #434/#436`).**
- **Reproduzierbare SHA-256 Verifikation (`#295`):** `nala-airllm-rs verify-claims`, `/api/verify-claims` & 13. MCP-Tool `airllm_verify_claims`.

## Schnellstart
```bash
./install.sh
nala-airllm-rs verify-claims
nala-airllm-rs plan --model gemma-4-26b-a4b --compression 4bit --simulate-vram-gb 4
nala-airllm-rs serve --bind 127.0.0.1:18794
```
