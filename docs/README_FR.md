# NALA-airllm-rs (`v4.1.0-nala.6.6.6`) — Français (`FR`)

**Langues :** [Deutsch (`DE`)](./README_DE.md) · [English (`EN`)](./README_EN.md) · **Français (`FR`)** · [Italiano (`IT`)](./README_IT.md) · [Rumantsch (`RM`)](./README_RM.md) · [Licence 5 langues](../LICENSE_SUMMARY_5LANG.md) · [Guide Caveman 60s](../CAVEMAN_GUIDE.md) · [FAQ](../FAQ.md)

---

**`NALA-airllm-rs`** (`nala-airllm-rs` / alias `airllm-rs`) est une réécriture **100 % Rust Pur et Sûr** (`Edition 2024`, `#![forbid(unsafe_code)]`, `0` crate externe, Zéro-Python, Zéro-Télémétrie) de [`lyogavin/airllm`](https://github.com/lyogavin/airllm), synchronisée avec **Upstream `v4.0.1` + PRs Décembre 2026** (`#405`, `#410`, `#411`, `#412`, `#432`, `#433`, `#434`, `#436`, `#350`, `#295`).

## Nouveautés `v4.1.0-nala.6.6.6`
- **Support Gemma 4 / Gemma 3 & PhiMoE (`PR #432`, `PR #350`) :** Décodeurs imbriqués `model.language_model.layers` + modules vision/audio résidents et **13 profils modèles**.
- **Quantification 2D Uniquement (`PR #410`) :** Préserve les vecteurs RMSNorm/biais 1D intacts sous NF4/INT8 (corrige la corruption Gemma 4).
- **Cache Fixe Circulaire d'Experts MoE (`PR #350` + `AIRLLM-PEARL-02`) :** Évite les lectures NVMe répétées (`--expert-cache-slots N`) avec télémétrie du taux de succès.
- **SFT Préservation du 1er Token Réponse (`PR #433`), Estimation Disque 4-Bit (`PR #412`), Nettoyage Optionnel (`PR #411`), Embeddings Liés (`PR #405`) & Vérification Reproductible SHA-256 (`#295`, 13 outils MCP).**

## Démarrage rapide
```bash
./install.sh
nala-airllm-rs verify-claims
nala-airllm-rs plan --model gemma-4-26b-a4b --compression 4bit --simulate-vram-gb 4
nala-airllm-rs serve --bind 127.0.0.1:18794
```
