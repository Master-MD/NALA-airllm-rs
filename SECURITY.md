# Security Policy & Forensic Audit — `NALA-airllm-rs`

## Supported Versions

| Version | Status |
| :--- | :--- |
| `4.1.x-nala.6.6.6` | Actively supported & security-audited |

## Active Codebase Status (100% Clean)
- **Active Tree:** 100% Pure Safe Rust (`Edition 2024`, `#![forbid(unsafe_code)]`, `0` third-party crates, `0.0%` Python).
- **Personal / Infrastructure Secrets:** **0** Master-MD credentials, API keys, private IPs, or personal identifiers anywhere in the active repository (`sHeriFF` FNV-1a `PASS_ZERO_PII`).
- **5-Layer `sHeriFF` Defense (`src/security.rs`):**
  - `SEC-01`: SSRF guard blocking loopback, RFC1918 private networks, CGNAT, and cloud metadata IPs.
  - `SEC-02`: HTML/CSS/SVG script-breakout sanitizer.
  - `SEC-03`: Path-traversal (`..`), NUL-byte, and shell metacharacter validation on all checkpoint/shard paths.
  - `SEC-04`: Strict `10 MiB` HTTP request body limit (`413 Payload Too Large`) + per-client token-bucket rate limiter (`429 Too Many Requests`).
  - `SEC-05`: Hardened HTTP headers (`X-Content-Type-Options: nosniff`, `X-Frame-Options: SAMEORIGIN`, `Referrer-Policy: no-referrer`, strict `CSP`, `X-NALA-Version`) and `127.0.0.1` loopback default binding.
- **Zero-PII & Reproducible Verification Gates:** Every release passes `nala-airllm-rs audit-pii .`, `nala-airllm-rs verify-claims`, and cryptographic `SHA256SUMS.txt` sealing.

## Upstream Historical Note (GitHub Secret Scanning Alert #1)
Because this repository is a GitHub fork of `lyogavin/airllm`, GitHub Secret Scanning flags one historical commit from the upstream author (`abfb9c0b`, authored by `Gavin Li`, `2023-12-20`) inside a deleted legacy Jupyter test notebook (`air_llm/tests/test_notebooks/test_sealllm.ipynb`).
- That upstream test notebook has been **completely removed** from `main` (`0%` Python / `0%` Jupyter Notebooks).
- The historical string belongs strictly to the 2023 upstream repository, **never** to `Master-MD` or NALA infrastructure.

## Reporting a Vulnerability
Please open a GitHub Security Advisory on `Master-MD/NALA-airllm-rs`. Never include secrets, private keys, or personal data in public reports.
