# Changelog

All notable changes to `Pi05-SFT-Block` are documented in this file.

## [1.0.0] - 2026-12-18

### Added
- Unified multi-branch repository layout separating shared real-world deployment (`main`), Pi-RLT two-stage online RL (`pi-rlt`), and full-parameter HG-DAgger / IWR+SiriuS SFT (`dagger`).
- Native `piper-rlt-reload` CLI command replacing shell wrapper scripts for atomic multi-GPU Stage 2 weight hot-reloading.
- Grouped, self-documented YAML configuration templates (`configs/server.yaml`, `configs/client.yaml`) with explicit `stage2_checkpoint: null` support and locked real-robot defaults (`10`-step / `50`-horizon pure VLA, `1.5°/step` clamp).
- Standardized English leveled colored logging on `stderr` with fixed-width level/module columns, `NO_COLOR` and non-TTY detection, and noisy third-party logger suppression.
- Bilingual product documentation (`README.md`, `README_CN.md`) with dual-theme SVG logos, 300 DPI quantitative overview chart, real-robot three-view showcase previews, and Hugging Face checkpoint/dataset registry.
- CPU unit test suite covering layered import-DAG enforcement, host-path hygiene, config precedence with explicit `null`, logging isolation, and CLI validation.
