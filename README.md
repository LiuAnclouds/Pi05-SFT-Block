<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo_dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/logo_light.svg" />
    <img src="assets/logo_light.svg" alt="Pi05-SFT-Block Logo" width="400" />
  </picture>

  <p><strong>Comparing two independent real-world Pi0.5 post-training methods (Pi-RLT online RL vs. full-parameter HG-DAgger) on AgileX Piper shape sorting, backed by a shared multi-GPU deployment runtime (<code>piper_deploy</code>).</strong></p>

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
## 🎬 Real-World Demos: Two Independent Approaches to Solve Base VLA Insertion Failure

Starting from the **exact same base Pi0.5 SFT checkpoint (`ckpt_openpi_29999`)**, the robot reliably grasps blocks from the table but frequently fails at millimeter-scale aperture insertion due to slight yaw and rim alignment errors. To solve this problem, we independently developed and evaluated **two separate, parallel post-training methods** (with no sequential dependency between them) on the same AgileX Piper 6-DoF robot:

- **Independent Method A — Pi-RLT ([`pi-rlt` branch](https://github.com/LiuAnclouds/Pi05-SFT-Block/tree/pi-rlt))**: Keeps `ckpt_openpi_29999` frozen and learns a lightweight Stage 2 Actor-Critic RL policy online on RTX 3090.
- **Independent Method B — Full-Parameter HG-DAgger ([`dagger` branch](https://github.com/LiuAnclouds/Pi05-SFT-Block/tree/dagger))**: Unfreezes all 3.35B parameters of `ckpt_openpi_29999` and fine-tunes end-to-end on strict `H=50` pure-human intervention trajectories.

### The Shared Starting Problem: Baseline Pi0.5 VLA (`ckpt_openpi_29999`) Failures

<div align="center">
  <img src="assets/demo_baseline_3view_fail.webp" alt="Baseline Pi0.5 3-view insertion failure (2x)" width="96%" />
  <p><em>3-view real-robot rollout (2x speed): Base Pi0.5 (10-step / 50h) grasps and approaches cleanly, then stalls misaligned on the aperture rim.</em></p>
</div>

<details open>
<summary><strong>▶ All 3 Typical Baseline Failure Modes (Front + Wrist Compilation, 3x)</strong></summary>
<div align="center">
  <img src="assets/demo_baseline_3failures.webp" alt="Baseline Pi0.5 3 typical failure cases" width="96%" />
  <p><em>Three recurring failure patterns of Base Pi0.5: (1) misaligned rim drop, (2) yaw rotation error stuck on rim, and (3) skewed aperture jam.</em></p>
</div>
</details>

### Independent Method A: Pi-RLT Online RL ([`pi-rlt` branch](https://github.com/LiuAnclouds/Pi05-SFT-Block/tree/pi-rlt))

<div align="center">
  <img src="assets/demo_pirlt_3view_success.webp" alt="Pi-RLT 3-view real-robot insertion success (2.5x)" width="96%" />
  <p><em>3-view full rollout (2.5x speed): Frozen Stage 1 VLA grasps and approaches (<code>[s]</code>), then Stage 2 RLT-AC (<code>10-step / 10h</code>) activates near the aperture for fine contact-rich insertion.</em></p>
</div>

<details open>
<summary><strong>▶ All 3 Pi-RLT Complete Rollout Successes (Front + Wrist Compilation)</strong></summary>
<div align="center">
  <img src="assets/demo_pirlt_3successes.webp" alt="Pi-RLT 3 complete rollout successes" width="96%" />
  <p><em>Three complete trajectories using Pi-RLT (VLA coarse approach &rarr; Stage 2 RL precision insertion).</em></p>
</div>
</details>

### Independent Method B: Full-Parameter HG-DAgger ([`dagger` branch](https://github.com/LiuAnclouds/Pi05-SFT-Block/tree/dagger))

<div align="center">
  <img src="assets/demo_dagger_3view_demo1.webp" alt="HG-DAgger Scheme A Ep 3 Demo 1 (2x)" width="96%" />
  <p><em><strong>Demo 1 (2x speed)</strong>: Full-parameter 3.35B HG-DAgger (Scheme A, Ep 3, <code>10-step / 50h</code>) trained directly from <code>ckpt_openpi_29999</code> clears both blocks cleanly in one autonomous pass.</em></p>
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
## 🌿 Repository Structure &amp; Branches

The repository isolates shared deployment from method-specific training using clean, strictly one-way packages:

| Branch | Packages | Scope | Recommended Use |
| :--- | :--- | :--- | :--- |
| **`main`** *(current)* | `piper_deploy/` | Algorithm-neutral multi-GPU serving, robot client &amp; method comparison | Serve Base Pi0.5, Pi-RLT, or HG-DAgger checkpoints |
| [**`pi-rlt`**](https://github.com/LiuAnclouds/Pi05-SFT-Block/tree/pi-rlt) | `piper_deploy/` + `piper_rlt/` | Independent Pi-RLT Stage 1 + Stage 2 Offline/Online RL training &amp; configs | Online RL adaptation on consumer GPUs (RTX 3090) |
| [**`dagger`**](https://github.com/LiuAnclouds/Pi05-SFT-Block/tree/dagger) | `piper_deploy/` + `piper_dagger/` | Independent full-parameter HG-DAgger / IWR+SiriuS SFT training &amp; live monitor | Highest end-to-end real-robot fluency (A100 training) |

---

<a id="results"></a>
## 📊 Experimental Results

### Key Findings

- **Pi-RLT (Frozen Backbone + Online RL)**: Adopting `tight_10step` normalization and scaling from 144 to 312 real-robot episodes reduces physical human-intervention joint MAE (`HUM_J`) by **70.2%** (`1.846° → 0.551°`, **3.3&times;** finer), lifting real-robot online success rate from **80.6% &rarr; 92.9%** and zero-intervention autonomous success rate from **14.6% &rarr; 33.3%** (**42.9%** peak).
- **HG-DAgger (Full-Parameter 3.35B SFT)**: Fine-tuning directly from `ckpt_openpi_29999`, **Scheme A (100% pure human)** achieves lower flow-matching EMA loss at every epoch than **Scheme B (50:50 mixed auto)** (`0.00108` vs `0.00118` at Ep 3) in **16% fewer steps** (`5,301` vs `6,318`), producing the smoothest single-pass hardware insertions with zero takeover.
- **Shared Real-Time Deployment (`piper_deploy`)**: One unified CUDA-Graph multi-GPU server runs Base VLA (`151.3 ms`), full-parameter DAgger (`150.1 ms`), 5-step Pi-RLT (`133.3 ms`), and 10-step Pi-RLT (`151.5 ms`) at `9.42 GB` VRAM/GPU — comfortably within the `333 ms` (10-step @ 30 Hz) control budget, with `137.5 ms` atomic 3-GPU hot-reload.

<div align="center">
  <img src="assets/benchmark_overview.png" alt="Unified 4-panel quantitative benchmark overview" width="100%" />
  <p><em>(a) Pi-RLT Stage 2 physical joint MAE reduction (-70.2%); (b) 159-round real-robot online RL success progression across 312 episodes; (c) Full-parameter DAgger A100 convergence comparing Scheme A (pure human) vs Scheme B (50:50); (d) Shared RTX 3090 serving and multi-GPU hot-reload latencies against the 333 ms real-time budget.</em></p>
</div>

### 1. Side-by-Side Comparison of Both Independent Methods

| Method | Init Checkpoint | Trainable Params | Training Data | Inference (`RTX 3090`) | Observed Outcome |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Baseline Pi0.5 SFT** | — | 3.35B *(frozen)* | 60 demos (`65.4k` frames) | `10s / 50h` &bull; `151.3 ms` | Reliable grasp; stalls on millimeter rims |
| **Method A: Pi-RLT** ([`pi-rlt`](https://github.com/LiuAnclouds/Pi05-SFT-Block/tree/pi-rlt)) | `ckpt_openpi_29999` | Stage 1: `746.8M`<br/>Stage 2: `~2M` MLP | 312 insertion eps<br/>(`58,995` transitions) | `[s]` `10s/50h` &rarr; `[b]` `5s`/`10s` `10h`<br/>`133.3–151.5 ms` (`137.5 ms` reload) | **`HUM_J` `1.846° → 0.551°` (-70.2%)**; online SR **`80.6% → 92.9%`**, auto peak **`42.9%`** |
| **Method B: HG-DAgger** ([`dagger`](https://github.com/LiuAnclouds/Pi05-SFT-Block/tree/dagger)) | `ckpt_openpi_29999` | **3.35B full params**<br/>(`use_rlt=False`) | 377 eps &rarr; `113.1k` pure human *(Scheme A)* | `10s / 50h` (`stage2: null`)<br/>`150.1 ms` (`9.42 GB` VRAM) | **Ep 3 EMA loss `0.00108`** (`5,301` steps); cleanest single-pass zero-takeover insertion |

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

<a id="architecture"></a>
## 🏗️ Parallel Architecture &amp; Shared Runtime (`piper_deploy`)

Both independent post-training methods fork directly from the same base checkpoint `ckpt_openpi_29999` and deploy through the exact same algorithm-neutral `piper_deploy` runtime:

```mermaid
flowchart TD
    Base["Base Pi0.5 SFT<br/>ckpt_openpi_29999 (Shared Starting Point)"]
    Base -->|"Independent Method A<br/>(pi-rlt branch · piper_rlt/)"| RLT["Pi-RLT Online RL<br/>Frozen Pi0.5 + Stage 1/2 Actor-Critic<br/>Trains on RTX 3090"]
    Base -->|"Independent Method B<br/>(dagger branch · piper_dagger/)"| DAG["Full-Parameter HG-DAgger<br/>3.35B Full SFT (Scheme A / B)<br/>Trains on A100-80GB"]
    RLT --> Deploy["Shared Deployment Runtime (piper_deploy/)<br/>Multi-GPU CUDA-Graph Server (piper-serve)<br/>AgileX Piper 30 Hz Edge Client (piper-client)"]
    DAG --> Deploy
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
$ piper-reload --help
usage: piper-reload [-h] --checkpoint CHECKPOINT [--url URL] [--timeout TIMEOUT] [--log-level LOG_LEVEL] [--version]
```

> Apply the bundled 5-file OpenPI Piper registration overlay (`cp -r integrations/rlinf/rlinf/* /path/to/RLinf/rlinf/`) in your GPU environment before live inference. CPU unit tests run directly with `pip install -e ".[dev]"` and `pytest`.

<a id="quick-start"></a>
## 🚀 Quick Start

### 1. Start the Shared Multi-GPU Inference Server (`piper-serve`)

Edit `configs/server.yaml` with your checkpoint path (`stage2_checkpoint: null` for Base Pi0.5 or HG-DAgger; set to a `.pt` checkpoint for Pi-RLT):

```console
$ piper-serve --config configs/server.yaml
10:51:05 | OK       | server     | WARMUP  | cuda:0 | s1(10)=150.1ms | vram=9.42GB | ok=True
10:51:05 | OK       | server     | READY   | ws://127.0.0.1:8010 | workers=3 | steps=s1:10/s2:5 | stage2=none
```

### 2. Start the AgileX Piper Edge Client (`piper-client`)

Forward the server port over SSH (`ssh -NT -R 127.0.0.1:8001:127.0.0.1:8010 <edge-host>`), then launch the client:

```console
$ piper-client --config configs/client.yaml --enable-teacher --auto-align-teacher
19:13:24 | OK       | client     | Web UI ready | http://192.168.1.50:8080
19:13:25 | OK       | client     | IDLE    | Ready (saved=0, ok=0, fail=0) | [v] VLA Record | [s] Pure Demo | [b] RL Record | [r] Home | [q] Quit
```

### 3. Atomically Hot-Reload Residual RL Weights (`piper-reload`, Optional for Pi-RLT)

```console
$ piper-reload --checkpoint ./checkpoints/stage2_latest.pt --url ws://127.0.0.1:8010
14:22:01 | OK       | reload     | Reloaded Stage 2 checkpoint (version=12, total_ms=137.5)
{"ok": true, "stage2_version": 12, "total_ms": 137.5, "stage2_ckpt": "./checkpoints/stage2_latest.pt"}
```

### 4. Run CPU Verification Tests

```console
$ pytest
26 passed in 7.0s
```

## ⚙️ Configuration Reference

### `configs/server.yaml`

| Key | Default | Description |
| :--- | :--- | :--- |
| `host` / `port` | `127.0.0.1` / `8010` | WebSocket bind address and TCP port |
| `devices` | `auto` | Comma-separated CUDA GPU IDs (e.g. `0,1,2`) or `auto` |
| `stage1_checkpoint` | `./checkpoints/stage1_actor` | Path to Base Pi0.5, HG-DAgger, or Pi-RLT Stage 1 checkpoint directory |
| `norm_stats_path` | `./checkpoints/norm_stats.json` | OpenPI `norm_stats.json` path (shared across all checkpoints) |
| `stage2_checkpoint` | `null` | Optional Stage 2 `.pt` path (`null` runs pure VLA / DAgger) |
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
| `base_pi05_29999_bf16` | `main` | BF16 `safetensors` | 6.47 GB | Shared starting Base Pi0.5 SFT (`step 29,999`, 60 demos) |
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
