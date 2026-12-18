<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo_dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/logo_light.svg" />
    <img src="assets/logo_light.svg" alt="Pi05-SFT-Block Logo" width="400" />
  </picture>

  <p><strong>Real-world Pi0.5 post-training (Pi-RLT online RL &amp; full-parameter HG-DAgger) and multi-GPU deployment for AgileX Piper shape sorting.</strong></p>

  <p>
    <a href="./LICENSE"><img src="https://img.shields.io/badge/license-MIT-2563EB.svg" alt="License" /></a>
    <img src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python" />
    <img src="https://img.shields.io/badge/platform-Linux%20(GPU%20%2B%20ARM64)-475569" alt="Platform" />
    <img src="https://img.shields.io/badge/robot-AgileX%20Piper%206--DoF-0F172A" alt="Robot" />
    <a href="./CHANGELOG.md"><img src="https://img.shields.io/badge/release-v1.0.0-16A34A" alt="Release" /></a>
  </p>

  <p>
    <strong>English</strong> | <a href="./README_CN.md">简体中文</a>
  </p>

  <p>
    <a href="#real-world-story">Real-World Demos</a> &bull;
    <a href="#branches">Branches</a> &bull;
    <a href="#benchmarks">Benchmarks</a> &bull;
    <a href="#architecture">Architecture</a> &bull;
    <a href="#installation">Installation</a> &bull;
    <a href="#quick-start">Quick Start</a> &bull;
    <a href="#weights-and-datasets">Weights &amp; Datasets</a>
  </p>
</div>

---

<a id="real-world-story"></a>
## 🎬 From Failure to Precision Insertion (3-View Real-Robot Demos)

Base SFT Pi0.5 (`ckpt_openpi_29999`) grasps blocks reliably but frequently misses millimeter-scale shape-sorting apertures due to slight yaw and rim alignment errors. This repository compares **two real-world post-training paradigms** built on the exact same AgileX Piper 6-DoF hardware and multi-GPU runtime:

<table>
  <tr>
    <th width="33%">1. Baseline Pi0.5 VLA (Problem)</th>
    <th width="33%">2. Pi-RLT Online RL (<code>pi-rlt</code>)</th>
    <th width="33%">3. Full-Param HG-DAgger (<code>dagger</code>)</th>
  </tr>
  <tr>
    <td><img src="assets/demo_baseline_fail.gif" alt="Baseline Pi0.5 insertion failure" width="100%" /></td>
    <td><img src="assets/demo_pirlt_success.gif" alt="Pi-RLT two-stage RL success" width="100%" /></td>
    <td><img src="assets/demo_dagger_success.gif" alt="HG-DAgger full-parameter SFT success" width="100%" /></td>
  </tr>
  <tr>
    <td><em>Misaligned yaw leaves the block stuck on the hole rim without inserting (pure 10-step / 50h VLA).</em></td>
    <td><em>Stage 1 VLA approaches; Stage 2 RLT-AC (10-step / 10h) refines contact-rich insertion.</em></td>
    <td><em>3.35B full-parameter HG-DAgger SFT (Scheme A, Ep 3) clears both blocks smoothly in one pass.</em></td>
  </tr>
</table>

<a id="branches"></a>
## 🌿 Repository Branches

| Branch | Scope | Training Method | Recommended Use |
| :--- | :--- | :--- | :--- |
| **`main`** *(current)* | Unified landing portal &amp; shared deployment runtime (`piper_rlt`) | Serves any Base, Pi-RLT, or DAgger checkpoint | Production multi-GPU inference + AgileX Piper control |
| [**`pi-rlt`**](https://github.com/LiuAnclouds/Pi05-SFT-Block/tree/pi-rlt) | Complete Pi-RLT Stage 1 + Stage 2 Offline/Online RL + deployment | Frozen Pi0.5 + `RLTTokenTransformer` + 8.6 MB Stage 2 Actor-Critic | Fast online RL adaptation on 3090 + edge teleop |
| [**`dagger`**](https://github.com/LiuAnclouds/Pi05-SFT-Block/tree/dagger) | Complete full-parameter DAgger SFT + live monitor + deployment | Scheme A (pure-human HG-DAgger) &amp; Scheme B (50:50 IWR+SiriuS) | Highest real-robot fluency &amp; zero-intervention insertion |

<a id="benchmarks"></a>
## 📊 Verified Real-Robot &amp; Offline Results

<div align="center">
  <img src="assets/benchmark_overview.png" alt="Pi-RLT and DAgger quantitative overview" width="96%" />
  <p><em>(a) Stage 2 physical joint MAE on held-out human interventions (deg, lower is better); (b) 159-round real-robot online RL progression over 312 episodes; (c) Effective frame pools for full-parameter DAgger SFT (Scheme A vs Scheme B).</em></p>
</div>

### Method Comparison Summary

| Dimension | Baseline Pi0.5 SFT | Pi-RLT (`pi-rlt` branch) | HG-DAgger / IWR+SiriuS (`dagger` branch) |
| :--- | :--- | :--- | :--- |
| **Trainable Parameters** | 3.35B (60 demos) | Stage 1: 746.8M RLT Token; Stage 2: ~2M MLP | 3.35B full parameters (`use_rlt=False, is_lora=False`) |
| **Training Data** | 60 demos (`65,401` frames) | 312 real-robot insertion episodes (`58,995` transitions) | 377 episodes (`113,065` pure-human / `134,729` 50:50) |
| **Inference Denoising / Horizon** | `10` steps / `50` steps (1.67s) | `[s]` `10`s/`50`h &rarr; `[b]`/`[n]` `5`s or `10`s / `10`h | `10` steps / `50` steps (1.67s, `stage2_checkpoint: null`) |
| **RTX 3090 Latency (CUDA Graph)** | ~151 ms (`9.42 GB` VRAM/GPU) | ~134 ms (`5`-step) / ~152 ms (`10`-step) | ~150 ms (`9.42 GB` VRAM/GPU) |
| **Key Strength** | Fast coarse reach &amp; grasp | Online adaptation (`80.6% -> 92.9%` SR, `137.5 ms` hot-reload) | End-to-end visual+action correction, cleanest full-rollout insertion |

## ✨ Highlights

- **Zero-Overhead Multi-GPU Serving**: Isolated per-GPU worker processes with `torch.compile(mode="reduce-overhead")`, serving 10-step pure VLA / DAgger (~150 ms on RTX 3090) and 5-step / 10-step Stage 2 RL with per-request hot-switching and atomic `piper-rlt-reload` (~138 ms across 3 GPUs).
- **Safe AgileX Piper Teleoperation (`0xFA <-> 0xFC`)**: Operator-gated CAN mode transitions, monotonic freshness guards, first-frame takeover gap interlock (`<= 15.0°`), 30 Hz joint delta clamping (`1.5°/step`), and crash-safe PyAV H.264 recording.
- **Portable, Reproducible Architecture**: Shallow layered DAG (`config -> common -> {transport, models} -> {server, client}`), zero shell wrapper scripts, self-documented YAML configs, and clean English leveled colored logging on `stderr`.
- **Two Complete Post-Training Pipelines**: Switch between `pi-rlt` and `dagger` branches for reproducible training configs, strict data-pool unit tests, and Hugging Face checkpoint registries.

<a id="architecture"></a>
## 🏗️ Architecture

```mermaid
flowchart LR
    Edge["Edge Host (OrangePi ARM64)<br/>30 Hz Piper Control + Dual Cameras + Web UI"] -->|"MessagePack / WebSocket<br/>(SSH Reverse Tunnel)"| Server["Multi-GPU Server (3x RTX 3090)<br/>Frozen/DAgger Pi0.5 + Optional Stage 2 RL"]
    Server -->|"50x7 Action Chunk"| Edge
    Edge -->|"30 Hz Episodes (Parquet + H.264)"| Post["Post-Training Branches<br/>pi-rlt (Stage 1/2 Online RL) | dagger (Full-Param SFT)"]
    Post -->|"Checkpoints / Atomic Hot-Reload"| Server
```

<a id="installation"></a>
## 📦 Installation

Prerequisites: Linux (Ubuntu 20.04/22.04+), Python 3.10+, CUDA 12.x (GPU host), SocketCAN + V4L2 UVC cameras (edge host).

```console
$ git clone https://github.com/LiuAnclouds/Pi05-SFT-Block.git
$ cd Pi05-SFT-Block
$ python3 -m venv .venv
$ source .venv/bin/activate
$ pip install -e ".[server]"   # GPU inference host (or ".[client]" on edge robot host, ".[dev]" for tests)
$ piper-rlt-reload --help
usage: piper-rlt-reload [-h] --checkpoint CHECKPOINT [--url URL] [--timeout TIMEOUT] [--log-level LOG_LEVEL] [--version]
```

> Install OpenPI / RLinf and the AgileX Piper hardware driver (`piper_sdk` + camera adapter) in their respective host environments before launching live hardware inference. All CPU unit tests run directly with `pip install -e ".[dev]"` and `pytest`.

<a id="quick-start"></a>
## 🚀 Quick Start

### 1. Start the Multi-GPU Inference Server (GPU Host)

Edit `configs/server.yaml` with your checkpoint paths (set `stage2_checkpoint: null` for Base Pi0.5 or DAgger checkpoints, or point to a `.pt` checkpoint for Pi-RLT):

```console
$ piper-rlt-server --config configs/server.yaml
10:51:05 | OK       | server     | WARMUP  | cuda:0 | s1(10)=150.1ms | vram=9.42GB | ok=True
10:51:05 | OK       | server     | READY   | ws://127.0.0.1:8010 | workers=3 | steps=s1:10/s2:5 | stage2=none
```

### 2. Start the AgileX Piper Edge Client (Robot Host)

Forward the server port over SSH (`ssh -NT -R 127.0.0.1:8001:127.0.0.1:8010 <edge-host>`), then launch the client directly:

```console
$ piper-rlt-client --config configs/client.yaml --enable-teacher --auto-align-teacher
19:13:24 | OK       | client     | Web UI ready | http://192.168.1.50:8080
19:13:25 | OK       | client     | Follower enabled (can-l-student) | gripper=0.7mm
19:13:25 | OK       | client     | IDLE    | Ready (saved=0, ok=0, fail=0) | [v] VLA Record (from f0) | [s] Pure Demo (no save) | [b] RL Record | [r] Home | [q] Quit
```

### 3. Atomically Hot-Reload Stage 2 Weights (Optional, Pi-RLT)

```console
$ piper-rlt-reload --checkpoint ./checkpoints/stage2_latest.pt --url ws://127.0.0.1:8010
14:22:01 | INFO     | reload     | Connecting to inference server at ws://127.0.0.1:8010
14:22:01 | OK       | reload     | Reloaded Stage 2 checkpoint (version=12, total_ms=137.5)
{"ok": true, "stage2_version": 12, "total_ms": 137.5, "stage2_ckpt": "./checkpoints/stage2_latest.pt"}
```

### 4. Run CPU Verification Tests

```console
$ pytest
26 passed in 7.86s
```

## ⚙️ Configuration Reference

### `configs/server.yaml`

| Key | Default | Description |
| :--- | :--- | :--- |
| `host` / `port` | `127.0.0.1` / `8010` | WebSocket bind address and TCP port |
| `devices` | `auto` | Comma-separated CUDA GPU IDs (e.g. `0,1,2`) or `auto` |
| `stage1_checkpoint` | `./checkpoints/stage1_actor` | Path to Base Pi0.5, DAgger, or Pi-RLT Stage 1 checkpoint directory |
| `norm_stats_path` | `./checkpoints/norm_stats.json` | OpenPI `norm_stats.json` path (shared across all checkpoints) |
| `stage2_checkpoint` | `null` | Path to Stage 2 `.pt` checkpoint (`null` runs pure VLA / DAgger) |
| `stage1_num_steps` | `10` | Flow-matching denoising steps for pure VLA / DAgger (`rlt_switch=False`) |
| `stage2_num_steps` | `5` | Flow-matching denoising steps for Stage 2 RL (`rlt_switch=True`) |
| `exec_horizon` | `10` | Action steps executed per Stage 2 RL inference chunk |

### `configs/client.yaml`

| Key | Default | Description |
| :--- | :--- | :--- |
| `server_url` | `ws://127.0.0.1:8001` | Inference server WebSocket endpoint |
| `stage1_num_steps` / `stage1_exec_horizon` | `10` / `50` | Pure VLA / DAgger denoising steps and chunk length (`50` = 1.67 s @ 30 Hz) |
| `exec_horizon` | `10` | Stage 2 RL executed steps per chunk (`10` = 0.33 s @ 30 Hz) |
| `max_step_deg` | `1.5` | Per-tick (30 Hz) joint delta clamp during autonomous execution |
| `cameras.front` / `cameras.wrist` | `/dev/video0` / `/dev/video2` | V4L2 device paths or stable `/dev/v4l/by-id/...` symlinks |

<a id="weights-and-datasets"></a>
## 🤗 Hugging Face Checkpoints &amp; Datasets Registry

Large model weights and raw LeRobot v2.1 archives are excluded from Git and packaged for Hugging Face Hub hosting:

### Model Checkpoints

| Artifact | Branch | Precision / Format | Size | Key Notes |
| :--- | :--- | :--- | ---: | :--- |
| `base_pi05_29999_bf16` | `main` | BF16 `safetensors` | 6.47 GB | Base Pi0.5 SFT (`step 29,999`, 60 demos) |
| `rlt_stage1_global_step_5110` | `pi-rlt` | FSDP actor dir | 9.25 GB | Frozen Pi0.5 + trained `RLTTokenTransformer` (`z_dim=2048`) |
| `rlt_stage2_online_ep312_5s10h.pt` | `pi-rlt` | PyTorch `.pt` | 7.9 MB | 159-round online RL (`5`-step / `10`h, `tight_10step`) |
| `rlt_stage2_s10_E1_10s10h.pt` | `pi-rlt` | PyTorch `.pt` | 15.8 MB | 312-ep offline RL (`10`-step / `10`h, `tight_10step`) |
| `rlt_stage2_vla_10s30h_init.pt` | `pi-rlt` | PyTorch `.pt` | 8.6 MB | Offline RL (`10`-step / `30`h, `legacy_50step`) |
| `dagger_schemeA_ep{1,2,3}` | `dagger` | Mixed-ref `safetensors` | 6.47 GB ea. | Classic HG-DAgger (pure human, **Ep 3 recommended**) |
| `dagger_schemeB_ep{1,2,3}` | `dagger` | Mixed-ref `safetensors` | 6.47 GB ea. | IWR + SiriuS (50:50 stratified) |

### Datasets (LeRobot v2.1)

| Dataset Archive | Episodes | Frames | Size | Used By |
| :--- | ---: | ---: | ---: | :--- |
| `piper_shape_sorting_combined_openpi_v21.tar` | 60 | 65,401 | 0.97 GB | Base SFT &amp; Pi-RLT Stage 1 |
| `piper_shape_sorting_dagger_v21.tar` (+ `dagger_source_manifest.json`) | 377 | 177,421 | 5.41 GB | DAgger Scheme A (`113,065` eff.) &amp; Scheme B (`134,729` eff.) |

## 📄 Changelog &amp; License

See [CHANGELOG.md](./CHANGELOG.md) for version history and [LICENSE](./LICENSE) for MIT license terms.
