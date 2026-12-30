# NALA-airllm-rs (`v4.1.0-nala.6.6.6`) — Italiano (`IT`)

**Lingue:** [Deutsch (`DE`)](./README_DE.md) · [English (`EN`)](./README_EN.md) · [Français (`FR`)](./README_FR.md) · **Italiano (`IT`)** · [Rumantsch (`RM`)](./README_RM.md) · [Licenza 5 lingue](../LICENSE_SUMMARY_5LANG.md) · [Guida Caveman 60s](../CAVEMAN_GUIDE.md) · [FAQ](../FAQ.md)

---

**`NALA-airllm-rs`** (`nala-airllm-rs` / alias `airllm-rs`) è una riscrittura **100% Pure Safe Rust** (`Edition 2024`, `#![forbid(unsafe_code)]`, `0` crate esterni, Zero-Python, Zero-Telemetria) di [`lyogavin/airllm`](https://github.com/lyogavin/airllm), sincronizzata con **Upstream `v4.0.1` + PR Dicembre 2026** (`#405`, `#410`, `#411`, `#412`, `#432`, `#433`, `#434`, `#436`, `#350`, `#295`).

## Novità `v4.1.0-nala.6.6.6`
- **Supporto Gemma 4 / Gemma 3 & PhiMoE (`PR #432`, `PR #350`):** Decoder annidati `model.language_model.layers` + moduli vision/audio residenti e **13 preset frontier**.
- **Guardia Quantizzazione Solo Matrici 2D (`PR #410`):** Preserva intatti i tensori 1D RMSNorm/bias in NF4/INT8 (risolve la corruzione Gemma 4).
- **Cache Circolare a Slot Fissi per Esperti MoE (`PR #350` + `AIRLLM-PEARL-02`):** Riduce i seek NVMe ripetuti (`--expert-cache-slots N`) con telemetria hit-rate.
- **SFT Conservazione Primo Token Risposta (`PR #433`), Stima Disco 4-Bit (`PR #412`), Pulizia Opzionale (`PR #411`), Embedding Condivisi (`PR #405`) & Verifica Riproducibile SHA-256 (`#295`, 13 strumenti MCP).**

## Avvio rapido
```bash
./install.sh
nala-airllm-rs verify-claims
nala-airllm-rs plan --model gemma-4-26b-a4b --compression 4bit --simulate-vram-gb 4
nala-airllm-rs serve --bind 127.0.0.1:18794
```
