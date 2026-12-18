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
    <a href="#results">Results</a> &bull;
    <a href="#architecture">Architecture</a> &bull;
    <a href="#installation">Installation</a> &bull;
    <a href="#quick-start">Quick Start</a> &bull;
    <a href="#weights-and-datasets">Weights &amp; Datasets</a>
  </p>
</div>

---

<a id="real-world-story"></a>
## 🎬 Real-World Demos: From Failure to Precision Insertion

Base SFT Pi0.5 (`ckpt_openpi_29999`) grasps blocks reliably but frequently stalls on millimeter-scale shape-sorting apertures due to slight yaw and rim alignment errors. On the exact same AgileX Piper 6-DoF setup, we compare **two real-world post-training solutions**: **Pi-RLT** (frozen VLA + lightweight online Stage 2 RL) and **Full-Parameter HG-DAgger** (3.35B end-to-end fine-tuning).

### 1. The Problem: Baseline Pi0.5 VLA Failures (Before Post-Training)

<div align="center">
  <img src="assets/demo_baseline_3view_fail.webp" alt="Baseline Pi0.5 3-view insertion failure (2x)" width="96%" />
  <p><em>3-view real-robot rollout (2x speed): Base Pi0.5 (10-step / 50h) approaches the box but leaves the block misaligned and stuck on the aperture rim.</em></p>
</div>

<details open>
<summary><strong>▶ All 3 Typical Baseline Failure Modes (Front + Wrist Compilation, 3x)</strong></summary>
<div align="center">
  <img src="assets/demo_baseline_3failures.webp" alt="Baseline Pi0.5 3 typical failure cases" width="96%" />
  <p><em>Three consecutive failure patterns: (1) misaligned rim drop, (2) yaw rotation error stuck on rim, and (3) skewed aperture jam.</em></p>
</div>
</details>

### 2. Solution A: Pi-RLT Online RL ([`pi-rlt` branch](https://github.com/LiuAnclouds/Pi05-SFT-Block/tree/pi-rlt))

<div align="center">
  <img src="assets/demo_pirlt_3view_success.webp" alt="Pi-RLT 3-view real-robot insertion success (2.5x)" width="96%" />
  <p><em>3-view full rollout (2.5x speed): Stage 1 VLA grasps and approaches (<code>[s]</code>), then Stage 2 RLT-AC (<code>10-step / 10h</code>) activates near the aperture for fine contact-rich insertion.</em></p>
</div>

<details open>
<summary><strong>▶ All 3 Pi-RLT Complete Rollout Successes (Front + Wrist Compilation)</strong></summary>
<div align="center">
  <img src="assets/demo_pirlt_3successes.webp" alt="Pi-RLT 3 complete rollout successes" width="96%" />
  <p><em>Three complete start-to-finish trajectories (VLA coarse approach &rarr; Stage 2 RL precision insertion).</em></p>
</div>
</details>

### 3. Solution B: Full-Parameter HG-DAgger ([`dagger` branch](https://github.com/LiuAnclouds/Pi05-SFT-Block/tree/dagger), Best End-to-End Fluency)

<div align="center">
  <img src="assets/demo_dagger_3view_demo1.webp" alt="HG-DAgger Scheme A Ep 3 Demo 1 (2x)" width="96%" />
  <p><em><strong>Demo 1 (2x speed)</strong>: 3.35B full-parameter HG-DAgger SFT (Scheme A, Ep 3, <code>10-step / 50h</code>) grasps and inserts both blocks cleanly in one pass with zero human intervention.</em></p>
</div>

<details open>
<summary><strong>▶ Additional HG-DAgger 3-View Demos (Demo 2 &amp; Demo 3)</strong></summary>
<div align="center">
  <img src="assets/demo_dagger_3view_demo2.webp" alt="HG-DAgger Scheme A Ep 3 Demo 2 (2.5x)" width="96%" />
  <p><em><strong>Demo 2 (2.5x speed)</strong>: Autonomous multi-block insertion with self-correction under shifted initial placement.</em></p>
  <img src="assets/demo_dagger_3view_demo3.webp" alt="HG-DAgger Scheme A Ep 3 Demo 3 (2x)" width="96%" />
  <p><em><strong>Demo 3 (2x speed)</strong>: Clean single-pass grasping and insertion across randomized desktop poses.</em></p>
</div>
</details>

---

<a id="branches"></a>
## 🌿 Repository Branches

| Branch | Scope | Training Method | Recommended Use |
| :--- | :--- | :--- | :--- |
| **`main`** *(current)* | Unified landing portal &amp; shared deployment runtime (`piper_rlt`) | Serves any Base, Pi-RLT, or DAgger checkpoint | Production multi-GPU inference + AgileX Piper control |
| [**`pi-rlt`**](https://github.com/LiuAnclouds/Pi05-SFT-Block/tree/pi-rlt) | Complete Pi-RLT Stage 1 + Stage 2 Offline/Online RL + deployment | Frozen Pi0.5 + `RLTTokenTransformer` + ~2M Stage 2 Actor-Critic | Fast online RL adaptation on consumer GPUs (RTX 3090) |
| [**`dagger`**](https://github.com/LiuAnclouds/Pi05-SFT-Block/tree/dagger) | Complete full-parameter DAgger SFT + live monitor + deployment | Scheme A (pure-human HG-DAgger) &amp; Scheme B (50:50 IWR+SiriuS) | Highest real-robot fluency &amp; zero-intervention insertion |

---

<a id="results"></a>
## 📊 Experimental Results

### Key Findings

- **3.3&times; Finer Physical Insertion Control (Pi-RLT)**: Switching to `tight_10step` normalization and scaling from 144 to 312 real-robot trajectories reduces physical human-intervention joint MAE (`HUM_J`) by **70.2%** (`1.846° → 0.551°`), driving real-robot online success rate from **80.6% &rarr; 92.9%** and zero-intervention autonomous success rate from **14.6% &rarr; 33.3%** (**42.9%** peak).
- **Pure-Human Data Beats Mixed Auto-Rollouts (HG-DAgger)**: Across full-parameter 3.35B A100 fine-tuning, **Scheme A (100% pure-human HG-DAgger)** converges to lower flow-matching EMA loss at every epoch (`0.00108` vs `0.00118` at Ep 3) in **16% fewer gradient steps** (`5,301` vs `6,318`), achieving the cleanest single-pass insertions on hardware.
- **Sub-152 ms Real-Time Serving Across All Paradigms**: One unified CUDA-Graph multi-GPU server runs Base VLA, 3.35B DAgger (`150.1 ms`), 5-step RL (`133.3 ms`), and 10-step RL (`151.5 ms`) at `9.42 GB` VRAM/GPU — comfortably under the `333 ms` (10-step @ 30 Hz) real-time budget, with `137.5 ms` atomic 3-GPU hot-reload.

<div align="center">
  <img src="assets/benchmark_overview.png" alt="Unified 4-panel quantitative benchmark overview" width="100%" />
  <p><em>(a) Pi-RLT Stage 2 physical joint MAE reduction (-70.2%); (b) 159-round real-robot online RL success progression across 312 episodes; (c) Full-parameter DAgger A100 convergence comparing Scheme A (pure human) vs Scheme B (50:50); (d) RTX 3090 inference and multi-GPU hot-reload latencies against the 333 ms real-time budget.</em></p>
</div>

### 1. End-to-End Post-Training Comparison

| Method | Trainable Params | Training Data | Inference Budget (`RTX 3090`) | Quantitative Gain / Hardware Behavior |
| :--- | :--- | :--- | :--- | :--- |
| **Baseline Pi0.5 SFT** | 3.35B *(frozen)* | 60 demos (`65.4k` frames) | `10s / 50h` &bull; `151.3 ms` | Reliable reach &amp; grasp; frequently stalls on millimeter aperture rims |
| **Pi-RLT** ([`pi-rlt`](https://github.com/LiuAnclouds/Pi05-SFT-Block/tree/pi-rlt)) | Stage 1: `746.8M`<br/>Stage 2: `~2M` MLP | 312 insertion eps<br/>(`58,995` transitions) | `[s]` `10s/50h` &rarr; `[b]` `5s` or `10s / 10h`<br/>`133.3–151.5 ms` (`137.5 ms` reload) | **`HUM_J` `1.846° → 0.551°` (-70.2%)**; online SR **`80.6% → 92.9%`**, auto SR **`14.6% → 42.9%`** peak |
| **HG-DAgger** ([`dagger`](https://github.com/LiuAnclouds/Pi05-SFT-Block/tree/dagger)) | **3.35B full params**<br/>(`use_rlt=False`) | 377 eps &rarr; `113.1k` pure human *(Scheme A)* | `10s / 50h` (`stage2: null`)<br/>`150.1 ms` (`9.42 GB` VRAM) | **Ep 3 EMA loss `0.00108`** (`5,301` steps); cleanest single-pass grasp + insertion with zero takeover |

### 2. Full-Parameter DAgger Convergence (Real A100-80GB Checkpoints, `gbs=64`)

| Scheme | Effective Pool | Epoch 1 (`loss_ema` / step) | Epoch 2 (`loss_ema` / step) | Epoch 3 (`loss_ema` / step) | Real-Robot Verdict |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Scheme A — HG-DAgger *(Pure Human)*** | `113,065` | `0.00177` (`1,767`) | `0.00133` (`3,534`) | **`0.00108`** (`5,301`) | **Best** — cleanest alignment &amp; single-pass insertion |
| **Scheme B — IWR + SiriuS *(50:50)*** | `134,729` | `0.00198` (`2,106`) | `0.00138` (`4,212`) | `0.00118` (`6,318`) | Solid, slower convergence and slightly less decisive |

### 3. Pi-RLT Real-Robot Online RL Summary (312 Episodes, 159 Rounds)

| Stage | Episodes | Total Success Rate | Zero-Intervention Auto SR | Intervention Frame Ratio | Mean Insertion Time |
| :--- | :---: | ---: | ---: | ---: | ---: |
| Offline Pool (`Ep 000–143`) | 144 | 80.6% (116/144) | 14.6% (21/144) | 51.4% | 14.3 s |
| Online RL (`Ep 144–311`, 159 rounds) | 168 | **92.9%** (156/168) | **33.3%** *(peak 42.9%)* | **38.7%** | **11.2 s** |

---

## ✨ Highlights

- **Unified Multi-GPU Serving &amp; Hot-Reload**: One server runs Base Pi0.5, 3.35B full-parameter DAgger (`~150 ms` on RTX 3090), and Stage 2 Pi-RLT (`~134 ms` 5-step / `~152 ms` 10-step) with per-request step hot-switching and `137.5 ms` atomic 3-GPU weight updates.
- **Reproducible, Portable Architecture**: Shallow layered package structure (`config -> common -> {transport, models} -> {server, client}`), zero opaque shell wrappers, self-documented YAML configs, and structured English leveled console logging.
- **Two Complete Post-Training Codebases**: Check out `pi-rlt` for Stage 1/Stage 2 offline &amp; online RL on RTX 3090, or `dagger` for full-parameter 3.35B HG-DAgger / IWR+SiriuS fine-tuning with strict `H=50` filtering and live TUI monitoring.

<a id="architecture"></a>
## 🏗️ Architecture

```mermaid
flowchart LR
    Edge["Edge Host (OrangePi ARM64)<br/>30 Hz Piper Control + Dual Cameras + Web UI"] -->|"MessagePack / WebSocket<br/>(SSH Reverse Tunnel)"| Server["Multi-GPU Server (3x RTX 3090)<br/>Base/DAgger Pi0.5 + Optional Stage 2 RL"]
    Server -->|"50x7 Action Chunk"| Edge
    Edge -->|"30 Hz Episodes (Parquet + H.264)"| Post["Post-Training Branches<br/>pi-rlt (Stage 1/2 Online RL) | dagger (Full-Param SFT)"]
    Post -->|"Checkpoints / Atomic Hot-Reload"| Server
```

<a id="installation"></a>
## 📦 Installation

Prerequisites: Linux (Ubuntu 20.04/22.04+), Python 3.10+, CUDA 12.x (GPU host), SocketCAN + V4L2 cameras (edge robot host).

```console
$ git clone https://github.com/LiuAnclouds/Pi05-SFT-Block.git
$ cd Pi05-SFT-Block
$ python3 -m venv .venv
$ source .venv/bin/activate
$ pip install -e ".[server]"   # GPU inference host (or ".[client]" on robot edge host, ".[dev]" for CPU tests)
$ piper-rlt-reload --help
usage: piper-rlt-reload [-h] --checkpoint CHECKPOINT [--url URL] [--timeout TIMEOUT] [--log-level LOG_LEVEL] [--version]
```

> Install OpenPI / RLinf and the AgileX Piper hardware driver (`piper_sdk`) in their respective host environments before live robot runs. CPU unit tests run directly with `pip install -e ".[dev]"` and `pytest`.

<a id="quick-start"></a>
## 🚀 Quick Start

### 1. Start the Multi-GPU Inference Server (GPU Host)

Edit `configs/server.yaml` (`stage2_checkpoint: null` for Base Pi0.5 or DAgger, or a `.pt` path for Pi-RLT):

```console
$ piper-rlt-server --config configs/server.yaml
10:51:05 | OK       | server     | WARMUP  | cuda:0 | s1(10)=150.1ms | vram=9.42GB | ok=True
10:51:05 | OK       | server     | READY   | ws://127.0.0.1:8010 | workers=3 | steps=s1:10/s2:5 | stage2=none
```

### 2. Start the AgileX Piper Edge Client (Robot Host)

Forward the server port over SSH (`ssh -NT -R 127.0.0.1:8001:127.0.0.1:8010 <edge-host>`), then launch the client:

```console
$ piper-rlt-client --config configs/client.yaml --enable-teacher --auto-align-teacher
19:13:24 | OK       | client     | Web UI ready | http://192.168.1.50:8080
19:13:25 | OK       | client     | IDLE    | Ready (saved=0, ok=0, fail=0) | [v] VLA Record | [s] Pure Demo | [b] RL Record | [r] Home | [q] Quit
```

### 3. Atomically Hot-Reload Stage 2 Weights (Optional, Pi-RLT)

```console
$ piper-rlt-reload --checkpoint ./checkpoints/stage2_latest.pt --url ws://127.0.0.1:8010
14:22:01 | OK       | reload     | Reloaded Stage 2 checkpoint (version=12, total_ms=137.5)
{"ok": true, "stage2_version": 12, "total_ms": 137.5, "stage2_ckpt": "./checkpoints/stage2_latest.pt"}
```

### 4. Run CPU Verification Tests

```console
$ pytest
26 passed in 8.90s
```

## ⚙️ Configuration Reference

### `configs/server.yaml`

| Key | Default | Description |
| :--- | :--- | :--- |
| `host` / `port` | `127.0.0.1` / `8010` | WebSocket bind address and TCP port |
| `devices` | `auto` | Comma-separated CUDA GPU IDs (e.g. `0,1,2`) or `auto` |
| `stage1_checkpoint` | `./checkpoints/stage1_actor` | Path to Base Pi0.5, DAgger, or Pi-RLT Stage 1 checkpoint directory |
| `norm_stats_path` | `./checkpoints/norm_stats.json` | OpenPI `norm_stats.json` path (shared across all checkpoints) |
| `stage2_checkpoint` | `null` | Stage 2 `.pt` path (`null` serves pure VLA / DAgger) |
| `stage1_num_steps` / `stage2_num_steps` | `10` / `5` | Denoising steps for pure VLA/DAgger vs Stage 2 RL |
| `exec_horizon` | `10` | Stage 2 RL action steps executed per inference chunk |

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

| Artifact | Branch | Format | Size | Key Notes |
| :--- | :---: | :--- | ---: | :--- |
| `base_pi05_29999_bf16` | `main` | BF16 `safetensors` | 6.47 GB | Base Pi0.5 SFT (`step 29,999`, 60 demos) |
| `rlt_stage1_global_step_5110` | `pi-rlt` | FSDP actor dir | 9.25 GB | Frozen Pi0.5 + Stage 1 `RLTTokenTransformer` (`z_dim=2048`) |
| `rlt_stage2_online_ep312_5s10h.pt` | `pi-rlt` | PyTorch `.pt` | 7.9 MB | 159-round online RL (`5`-step / `10`h, `tight_10step`) |
| `rlt_stage2_s10_E1_10s10h.pt` | `pi-rlt` | PyTorch `.pt` | 15.8 MB | 312-ep offline RL (`10`-step / `10`h, `tight_10step`, demo weight) |
| `rlt_stage2_vla_10s30h_init.pt` | `pi-rlt` | PyTorch `.pt` | 8.6 MB | Offline RL (`10`-step / `30`h, `legacy_50step`) |
| **`dagger_schemeA_ep{1,2,3}`** | `dagger` | Mixed-ref `safetensors` | 6.47 GB ea. | Classic HG-DAgger (pure human, **Ep 3 recommended**) |
| `dagger_schemeB_ep{1,2,3}` | `dagger` | Mixed-ref `safetensors` | 6.47 GB ea. | IWR + SiriuS (50:50 stratified) |
| `piper_shape_sorting_combined_openpi_v21.tar` | `pi-rlt` | LeRobot v2.1 | 0.97 GB | 60 base demos (`65,401` frames) |
| `piper_shape_sorting_dagger_v21.tar` | `dagger` | LeRobot v2.1 | 5.41 GB | 377 mixed eps (`177,421` frames) + `dagger_source_manifest.json` |

## 📄 Changelog &amp; License

See [CHANGELOG.md](./CHANGELOG.md) for version history and [LICENSE](./LICENSE) for MIT license terms.
