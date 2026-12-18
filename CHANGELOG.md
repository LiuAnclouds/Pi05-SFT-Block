# Changelog

All notable changes to **Pi05-SFT-Block** (`main` branch) are documented here.

## [1.0.0] - 2026-12-18

### Added
- Algorithm-neutral shared deployment runtime package `piper_deploy/` (`config`, `common`, `transport`, `models`, `server`, `client`) with native CLI entrypoints (`piper-serve`, `piper-client`, `piper-reload`) serving Base Pi0.5, Pi-RLT, and HG-DAgger checkpoints uniformly.
- Self-contained OpenPI Piper registration overlay (`integrations/rlinf/`) and grouped YAML configs (`configs/server.yaml`, `configs/client.yaml`).
- Parallel real-robot demo suite (large full-color animated WebPs for Baseline failures, Pi-RLT successes, and HG-DAgger demos 1–3), 4-panel benchmark chart, bilingual READMEs, and 26 CPU unit tests enforcing strict one-way package boundaries.
