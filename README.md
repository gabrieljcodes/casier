<p align="center">
  <img src="assets/brand/banner.jpg" alt="casier" width="100%" />
</p>

<p align="center">
  <img src="assets/brand/casier-icon.svg" alt="casier icon" width="40" height="40" />
</p>

<h1 align="center">casier</h1>

<p align="center">
  Local-first, 100% private intelligent Downloads organizer, hybrid search engine (visual + text + semantic), and personal Chat-Inbox for Linux.
</p>

<p align="center">
  <em>Organizador local-first e 100% privado de Downloads, busca híbrida (visual + texto + semântica) e Chat-Inbox pessoal para Linux.</em>
</p>

---

## Overview / Visão Geral

**EN:** `casier` acts as a quiet background librarian on Linux. It watches `~/Downloads`, extracts lightweight metadata and optional CPU OCR immediately, runs local GPU vision-language triage only when VRAM/utilization budgets allow, moves files safely into `~/Biblioteca/<Category>` after a cooling period, mirrors notes unidirectionally to Markdown, and keeps every filesystem operation reversible via a ledger and quarantine.

**PT-BR:** O `casier` atua como um bibliotecário silencioso em segundo plano no Linux. Ele observa `~/Downloads`, extrai metadados leves e OCR opcional em CPU imediatamente, executa triagem VLM local na GPU apenas quando o orçamento de VRAM/utilização permite, move arquivos com segurança para `~/Biblioteca/<Categoria>` após o período de *cooling*, espelha notas de forma unidirecional em Markdown e mantém toda operação reversível via *ledger* e quarentena.

## Key Design Decisions

- **Storage:** SQLite (WAL mode) with `FTS5` (`unicode61 remove_diacritics 2` for EN/PT-BR), UUIDv7 primary keys, transactional `ledger_ops`, and exact `BLAKE3` deduplication with reversible quarantine (`~/.local/share/casier/quarantine/`).
- **Language Policy:** Generated filenames and canonical tags stay in **English** (`ref_woman_black_hair.png`, `concept-art`); search, OCR (`eng` + `por`), `FTS5`, and `multilingual-e5-small` support **EN + PT-BR**.
- **AI Stack:**
  - **Tier 1 (CPU, 0 MiB VRAM):** optional `tesseract` OCR (`eng` + `por`), `SigLIP 2` visual embeddings, and `multilingual-e5-small` text embeddings via CPU-only dynamic `onnxruntime`, with idle unload.
  - **Tier 2 (GPU, isolated `llama-server` subprocess):** `fast` profile (`Qwen3-VL-4B`, `Q5_K_M`/`Q4_K_M`) and `quality` profile (`Qwen3-VL-8B` / `Qwen3.5-9B`), `mmproj` in `Q8_0`, `-fa -ctk q8_0 -ctv q8_0 -c 4096 -np 1`, guarded by NVML moving-average utilization hysteresis (8s window, ~48% ceiling) and a hard free-VRAM floor.
- **Vector Search (Marco 2):** In-memory `f16` arena scanned with `simsimd` (AVX2/F16C) fused with `FTS5` BM25.
- **Notes Mirror (Marco 4):** Unidirectional (`SQLite -> .md`) in v1; events written as `.ics` files in a `vdir` folder.
- **Brand & Design Tokens:** Swiss Brutalism + Archival Brass tokens in [`design/tokens.json`](design/tokens.json) and brand assets in [`assets/brand/`](assets/brand/).

## Workspace Layout (Marco 0)

- `crates/casier-protocol` — Pure domain types, declarative TOML configuration, validation, path expansion, and `/v1/*` API DTOs.
- `crates/casier-core` — SQLite WAL storage core, versioned migrations, `FTS5` indexing/sanitization, and transactional repositories.
- `design/tokens.json` — Shared UI design tokens.
- `assets/brand/` — Lowercase `casier` banner, icon (`casier-icon.svg`), and UI reference.
- *(Marco 1 adds `crates/casierd` and `crates/casier-cli`.)*

## Quick Start (NixOS / Nix)

The repository uses a Nix flake devShell with Rust, `pkg-config`, `sqlite`, CPU-only `onnxruntime` (`ORT_DYLIB_PATH`), `ffmpeg`, `poppler-utils`, and `tesseract` (`eng` + `por`).

```bash
# Enter the dev shell
nix develop path:.

# Or run checks directly inside the dev shell
nix develop path:. -c cargo test --workspace
nix develop path:. -c cargo fmt --all --check
nix develop path:. -c cargo clippy --workspace --all-targets -- -D warnings
```

## Author & License

- **Author:** `gabrieljcodes`
- **License:** GNU AGPL-3.0 — see [`LICENSE`](LICENSE).
