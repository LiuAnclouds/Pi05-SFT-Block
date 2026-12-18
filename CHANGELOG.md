# Changelog

All notable changes to the `pi-rlt` branch of **Pi05-SFT-Block** are documented here.

## [1.0.0] - 2026-12-18

### Added
- Complete Pi-RLT Stage 1 (`configs/stage1_rlt.yaml` + sanitized 6-file RLinf overlay under `integrations/rlinf/`) and Stage 2 offline/online RL pipeline (`piper_rlt/`).
- Native CLI entrypoints: `pirlt-extract`, `pirlt-train`, `pirlt-online`, `piper-serve`, `piper-client`, and `piper-reload` with unified English leveled logging on `stderr`, `--log-level`, `--version`, and `NO_COLOR` support.
- Self-documented grouped YAML configs locking production `E1` (`tight_10step`) offline and 159-round online RL hyperparameters.
- Verified real-robot and offline ablation figures (`assets/fig1..fig4.png`) and full CPU unit test suite (32 tests covering checkpoint round-trips, RLT-AC math, import DAG, safety interlocks, and config locks).
