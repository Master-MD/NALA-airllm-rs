# NALA-airllm-rs (`v4.1.0-nala.6.6.6`) — Rumantsch (`RM`)

**Linguas:** [Deutsch (`DE`)](./README_DE.md) · [English (`EN`)](./README_EN.md) · [Français (`FR`)](./README_FR.md) · [Italiano (`IT`)](./README_IT.md) · **Rumantsch (`RM`)** · [Licenza 5 linguas](../LICENSE_SUMMARY_5LANG.md) · [Guida Caveman 60s](../CAVEMAN_GUIDE.md) · [FAQ](../FAQ.md)

---

**`NALA-airllm-rs`** (`nala-airllm-rs` / alias `airllm-rs`) è ina nova implementaziun **100 % Pure Safe Rust** (`Edition 2024`, `#![forbid(unsafe_code)]`, `0` crates externs, Zero-Python, Zero-Telemetria) da [`lyogavin/airllm`](https://github.com/lyogavin/airllm), sincronisada cun **Upstream `v4.0.1` + PRs Dezember 2026** (`#405`, `#410`, `#411`, `#412`, `#432`, `#433`, `#434`, `#436`, `#350`, `#295`).

## Novitads `v4.1.0-nala.6.6.6`
- **Sustegn per Gemma 4 / Gemma 3 & PhiMoE (`PR #432`, `PR #350`):** Decoder `model.language_model.layers` + moduls vision/audio residents e **13 presets frontier**.
- **Protecziun da quantisaziun 2D (`PR #410`):** Mantegna intactas las normas 1D RMSNorm/bias sut NF4/INT8.
- **Fixed-Slot Ring Cache per Experts MoE (`PR #350` + `AIRLLM-PEARL-02`):** Evitescha seeks NVMe repetids (`--expert-cache-slots N`) cun telemetria.
- **SFT Protecziun dal 1. Token da Resposta (`PR #433`), Calcul dal Disc 4-Bit (`PR #412`), Embeddings Liads (`PR #405`) & Verificaziun Reproducibla SHA-256 (`#295`, 13 utensils MCP).**

## Cumenzament svelt
```bash
./install.sh
nala-airllm-rs verify-claims
nala-airllm-rs plan --model gemma-4-26b-a4b --compression 4bit --simulate-vram-gb 4
nala-airllm-rs serve --bind 127.0.0.1:18794
```
