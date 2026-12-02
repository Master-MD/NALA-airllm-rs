# Security Policy & Forensic Audit — NALA-airllm-rs

## Active Codebase Status (100% Clean)
- **Active Tree:** 100% Pure Safe Rust (`#![forbid(unsafe_code)]`, `0` third-party crates, `0.0%` Python).
- **Personal / Infrastructure Secrets:** **0** Master-MD credentials, API keys, private IPs, or personal identifiers anywhere in the repository or git history.

## Upstream Historical Note (GitHub Secret Scanning Alert #1)
Because this repository is a GitHub fork of `lyogavin/airllm`, GitHub Secret Scanning flags one historical commit from the upstream author (`abfb9c0b`, authored by `Gavin Li`, `2023-12-20`) inside a deleted legacy Jupyter test notebook (`air_llm/tests/test_notebooks/test_sealllm.ipynb`).
- That upstream test notebook has been **completely removed** from `main` (0% Python).
- The historical string belongs strictly to the 2023 upstream repository, **never** to `Master-MD` or NALA infrastructure.

## Reporting a Vulnerability
Please open a GitHub Security Advisory on `Master-MD/NALA-airllm-rs`.
