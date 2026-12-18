# Changelog

All notable changes to the `dagger` branch of **Pi05-SFT-Block** are documented here.

## [1.0.0] - 2026-12-18

### Added
- Modular `piper_dagger` package (`config`, `logger`, `indexing`, `sampling`, `schedules`, `ema`, `checkpoint`, `trainer`, `monitor`, `cli`) for 3.35B full-parameter Pi0.5 HG-DAgger (Scheme A) and IWR + SiriuS (Scheme B) supervised fine-tuning.
- Strict `H=50` pure-human intervention window filtering (`build_index_pools_from_arrays`), deterministic resumable `InfiniteUniformBatchSampler` / `InfiniteStratifiedBatchSampler`, zero-GPU-stall `AsyncCpuFp32Ema`, mixed-reference-dtype `safetensors` export, and decoupled optional `CheckpointMirror`.
- Native CLI entrypoints (`dagger-train`, `dagger-monitor`, plus shared `piper-serve` and `piper-client` deployment tools) with unified English leveled colored logging on `stderr`, `--log-level`, `--version`, and `NO_COLOR` support.
- Self-documented YAML configs (`scheme_a_hgdagger.yaml`, `scheme_b_iwr_sirius.yaml`, `serve_dagger.yaml`, `client_dagger.yaml`, `monitor.yaml`), bundled metadata (`data/dagger_source_manifest.json`, `data/norm_stats_epoch7.json`), and zero-drift CPU regression test suite verifying exact golden schedule, sampler, boundary, and EMA parity.
