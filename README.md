<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo_dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/logo_light.svg" />
    <img src="assets/logo_light.svg" alt="Pi05-SFT-Block DAgger Logo" width="400" />
  </picture>

  <p><strong>DAgger Branch (Independent SFT Approach) — Full-Parameter 3.35B Pi0.5 HG-DAgger &amp; IWR+SiriuS (<code>piper_dagger/</code>) on top of the shared <code>piper_deploy/</code> runtime.</strong></p>

  <p>
    <a href="./LICENSE"><img src="https://img.shields.io/badge/license-MIT-2563EB.svg" alt="License" /></a>
    <img src="https://img.shields.io/badge/branch-dagger-2563EB" alt="Branch" />
    <img src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python" />
    <img src="https://img.shields.io/badge/robot-AgileX%20Piper%206--DoF-0F172A" alt="Robot" />
    <a href="./CHANGELOG.md"><img src="https://img.shields.io/badge/release-v1.0.0-16A34A" alt="Release" /></a>
  </p>

  <p>
    <strong>English</strong> | <a href="./README_CN.md">简体中文</a> &nbsp;|&nbsp;
    Branches: <a href="https://github.com/LiuAnclouds/Pi05-SFT-Block/tree/main"><code>main</code></a> &bull;
    <a href="https://github.com/LiuAnclouds/Pi05-SFT-Block/tree/pi-rlt"><code>pi-rlt</code></a> &bull;
    <strong><code>dagger</code></strong>
  </p>

  <p>
    <a href="#demos">Real-Robot Demos</a> &bull;
    <a href="#methods">Scheme A vs B</a> &bull;
    <a href="#architecture">Architecture</a> &bull;
    <a href="#installation">Installation</a> &bull;
    <a href="#quick-start">Quick Start</a> &bull;
    <a href="#config-reference">Config</a> &bull;
    <a href="#weights">Weights &amp; Data</a>
  </p>
</div>

---

<a id="demos"></a>
## 🎬 Real-Robot Demos (HG-DAgger Scheme A Ep 3 vs Baseline VLA)

Instead of freezing the visual encoder and training a separate Stage 2 adapter, the **`dagger`** branch fine-tunes all **3.35B parameters** of Pi0.5 (`use_rlt=False, is_lora=False`) directly on strict `H=50` pure-human intervention trajectories combined with the original 60 base demonstrations. On hardware, **Scheme A (Epoch 3)** delivers smooth single-pass grasping and millimeter-precision insertion with zero human takeover.

### 1. HG-DAgger Scheme A Ep 3 Autonomous Rollouts (`10-step / 50h`, 3 Demos)

<div align="center">
  <img src="assets/demo_dagger_3view_demo1.webp" alt="HG-DAgger Scheme A Ep 3 Demo 1 (2x)" width="96%" />
  <p><em><strong>Demo 1 (2x speed)</strong>: Full-parameter HG-DAgger grasps and inserts both blocks cleanly in one pass with zero takeover.</em></p>
</div>

<details open>
<summary><strong>▶ Demo 2 &amp; Demo 3 (Full 3-View Autonomous Rollouts)</strong></summary>
<div align="center">
  <img src="assets/demo_dagger_3view_demo2.webp" alt="HG-DAgger Scheme A Ep 3 Demo 2 (2.5x)" width="96%" />
  <p><em><strong>Demo 2 (2.5x speed)</strong>: Autonomous multi-block insertion with visual self-correction under shifted initial poses.</em></p>
  <img src="assets/demo_dagger_3view_demo3.webp" alt="HG-DAgger Scheme A Ep 3 Demo 3 (2x)" width="96%" />
  <p><em><strong>Demo 3 (2x speed)</strong>: Smooth single-pass grasping and insertion across randomized tabletop placements.</em></p>
</div>
</details>

### 2. Baseline Comparison: Pure Pi0.5 VLA Failures (Before DAgger)

<div align="center">
  <img src="assets/demo_baseline_3view_fail.webp" alt="Baseline Pi0.5 3-view insertion failure (2x)" width="96%" />
  <p><em>Baseline Pi0.5 SFT (2x speed): stalls on the aperture rim due to uncalibrated yaw alignment.</em></p>
</div>

<details>
<summary><strong>▶ All 3 Typical Baseline Failure Modes (Front + Wrist Compilation, 3x)</strong></summary>
<div align="center">
  <img src="assets/demo_baseline_3failures.webp" alt="Baseline Pi0.5 3 typical failure cases" width="96%" />
</div>
</details>

<a id="methods"></a>
## 📊 Training Strategies &amp; Experimental Results (Scheme A vs Scheme B)

All experiments build from the exact 377-episode (`177,421`-frame) LeRobot v2.1 dataset (`data/dagger_source_manifest.json`) and apply a **strict `H=50` pure-human window filter** on rescued trajectories: an intervention frame `t` is included if and only if every frame inside `[t, min(t + 50, L))` is human-controlled (`47,664` frames kept; `42,692` failed AI and cross-boundary frames excluded).

### Key Takeaways

- **Pure Human Beats 50:50 Mixed Sampling**: **Scheme A (HG-DAgger)** achieves lower flow-matching EMA loss at every epoch (`0.00177 → 0.00133 → 0.00108`) than **Scheme B (IWR + SiriuS)** (`0.00198 → 0.00138 → 0.00118`) while requiring **16% fewer optimizer steps** (`5,301` vs `6,318`), because excluding `21.7k` imperfect pure-auto rollouts prevents policy dilution.
- **Epoch 3 Is the Hardware Sweet Spot**: On AgileX Piper hardware, Scheme A **Epoch 3 (`step 5,301`)** consistently delivers the crispest alignment and single-pass insertions at `150.1 ms` per `10`-step / `50`h chunk on RTX 3090 (`9.42 GB` VRAM).

<div align="center">
  <img src="assets/dagger_results.png" alt="Strict H=50 pool filtering and real A100 convergence for Scheme A vs B" width="98%" />
  <p><em>(a) Strict H=50 data pool filtering across the 377-episode dataset; (b) Real A100-80GB full-parameter convergence comparing Scheme A (pure human) vs Scheme B (50:50 stratified).</em></p>
</div>

### Real A100-80GB Training Progression (`gbs=64`, `lr: 1.5e-5 → 1.5e-6`, `ema_decay=0.99`)

| Scheme | Epoch | Optimizer Step | Samples Seen | Learning Rate | Flow-Matching Loss EMA &darr; | Hardware Evaluation |
| :--- | :---: | ---: | ---: | ---: | ---: | :--- |
| **Scheme A (HG-DAgger)** | 1 | 1,767 | 113,088 | `1.45e-5` | `0.00177` | Clear improvement over Base Pi0.5 |
| **Scheme A (HG-DAgger)** | 2 | 3,534 | 226,176 | `1.27e-5` | `0.00133` | Smooth grasp + reliable rim correction |
| **Scheme A (HG-DAgger)** | **3** | **5,301** | **339,264** | **`9.95e-6`** | **`0.00108`** | **Best overall** — zero-takeover single-pass insertion |
| Scheme B (IWR + SiriuS) | 1 | 2,106 | 134,784 | `1.44e-5` | `0.00198` | Higher loss than Scheme A Ep 1 |
| Scheme B (IWR + SiriuS) | 2 | 4,212 | 269,568 | `1.26e-5` | `0.00138` | Stable, slightly slower alignment |
| Scheme B (IWR + SiriuS) | 3 | 6,318 | 404,352 | `9.92e-6` | `0.00118` | Solid baseline, trails Scheme A Ep 3 on precision |

### Scheme A vs Scheme B Configuration Matrix

| Dimension | Scheme A — Classic HG-DAgger *(Recommended)* | Scheme B — IWR + SiriuS (50:50) |
| :--- | :--- | :--- |
| **Config File** | `configs/scheme_a_hgdagger.yaml` | `configs/scheme_b_iwr_sirius.yaml` |
| **Sampling Strategy** | Uniform shuffled sampling over 100%-human pool | Stratified micro-batch: exact `50%` IV + `50%` anchor/auto |
| **Included Data Pools** | `65,401` orig demos + `47,664` strict `H=50` IV | `47,664` strict `H=50` IV + `87,065` (`65,401` orig + `21,664` pure-auto) |
| **Effective Frames / Epoch** | `113,065` (`1,767` steps/ep @ `gbs=64`) | `134,729` (`2,106` steps/ep @ `gbs=64`) |
| **7-Epoch Schedule** | `12,369` total steps | `14,742` total steps |
| **Optimizer &amp; Precision** | FP32 master + BF16 AMP + Grad Checkpointing + Fused `AdamW(lr=1.5e-5 -> 1.5e-6, warmup=200, wd=1e-10, betas=(0.9, 0.95), clip=1.0)` | Identical |
| **EMA Strategy** | `AsyncCpuFp32Ema` (`decay = min(0.99, (1+s)/(10+s))`, zero GPU stall) | Identical |

<a id="architecture"></a>
## 🏗️ Modular Architecture (`piper_dagger` + Shared `piper_deploy` Serving)

```mermaid
flowchart LR
    Data["LeRobot v2.1 Dataset (377 eps)<br/>+ dagger_source_manifest.json"] -->|"indexing.py<br/>Strict H=50 Filter"| Pools["Verified Index Pools<br/>Scheme A (113k) | Scheme B (135k)"]
    Pools -->|"sampling.py<br/>Deterministic Resumable"| Trainer["trainer.py (3.35B Pi0.5)<br/>FP32 Master + BF16 AMP + AsyncCpuFp32Ema"]
    Trainer -->|"checkpoint.py<br/>Mixed-Ref Safetensors"| Export["Deployable Checkpoint<br/>epoch_3_step_005301/ (~6.47 GB)"]
    Trainer -->|"status.json (0.5s)"| Monitor["monitor.py<br/>dagger-monitor Rich TUI"]
    Export -->|"serve_dagger.yaml<br/>stage2_checkpoint: null"| Server["piper-serve (RTX 3090)<br/>10-step / 50h CUDA Graph (~150 ms)"]
    Server <-->|"MessagePack / WS"| Edge["piper-client (OrangePi)<br/>AgileX Piper 30 Hz Control"]
```

### Key Engineering Highlights

- **Zero-GPU-Stall Exact FP32 EMA (`AsyncCpuFp32Ema`)**: Uses a pinned host staging buffer, dedicated CUDA copy stream, and background CPU worker thread to overlap weight DMA transfers and FP32 EMA math with the next training step's forward/backward pass.
- **Exact Bitwise Determinism &amp; Lossless Resume**: Deterministic index samplers (`start_micro_step`) plus atomic FP32 model + optimizer + EMA + RNG checkpoints enable seamless resume without drift.
- **Zero-Overhead Pure-VLA Serving**: Exports mixed-precision `safetensors` matching the base checkpoint's exact per-tensor dtypes alongside `norm_stats_epoch7.json`, plug-and-play with `piper-serve --config configs/serve_dagger.yaml` (`stage2_checkpoint: null`, `10` denoising steps / `50`-step action chunk).

<a id="installation"></a>
## 📦 Installation

Prerequisites: Linux (Ubuntu 20.04/22.04+), Python 3.10+, CUDA 12.x (A100 80 GB recommended for full-parameter training; RTX 3090 24 GB for inference).

```console
$ git clone -b dagger https://github.com/LiuAnclouds/Pi05-SFT-Block.git
$ cd Pi05-SFT-Block
$ python3 -m venv .venv
$ source .venv/bin/activate
$ pip install -e ".[train,monitor]"   # Training & TUI host (use ".[server]" or ".[client]" for deployment, ".[dev]" for CPU tests)
$ dagger-train --version
dagger-train 1.0.0
```

Apply the 5-file RLinf OpenPI Piper config overlay (`integrations/rlinf/`) into your installed RLinf checkout before running GPU training or serving:

```console
$ cp -r integrations/rlinf/rlinf/* /path/to/RLinf/rlinf/
```

<a id="quick-start"></a>
## 🚀 Quick Start

### 1. Train Scheme A (HG-DAgger, Recommended) or Scheme B (IWR + SiriuS)

Place `base_pi05_29999_bf16` under `./checkpoints/` and unpack `piper_shape_sorting_dagger_v21.tar` under `./datasets/local/`, then launch training directly:

```console
$ dagger-train --config configs/scheme_a_hgdagger.yaml
15:10:02 | INFO     | trainer    | Starting Pi0.5 Full-Param DAgger SFT | Scheme A - Classic HG-DAgger (Pure Human) | GPU=NVIDIA A100-SXM4-80GB (79.3 GB)
15:10:19 | OK       | trainer    | Loaded 3.350B trainable FP32 params (fused AdamW + AsyncCpuFp32Ema)
15:10:42 | INFO     | trainer    | Scheme A | step     5/12369 (ep 0.00/7) | loss=0.00841 (ema=0.00832 min=0.00795) | gnorm=0.412 | lr=3.75e-07 | ema_d=0.4000 | 7.45s/st (8.59 samp/s) | vram=76.6GB | ETA=25.6h
```

To train Scheme B or resume an interrupted run:

```console
$ dagger-train --config configs/scheme_b_iwr_sirius.yaml --resume
```

### 2. Monitor Training Live (`0.5s` Rich Terminal Dashboard)

```console
$ dagger-monitor --config configs/monitor.yaml --scheme A --once
╭─ SCHEME A - Classic HG-DAgger (Pure Human) | local ─────────╮
│  TRAINING   PID 14820  |  A100-SXM4-80GB  |  Up 03h 41m     │
│ TOTAL  ━━━━━━━━━━━  42.9%  5,301/12,369  Ep 3.00/7          │
╰─────────────────────────────────────────────────────────────╯
```

### 3. Deploy Trained DAgger Checkpoint on RTX 3090 + AgileX Piper

```console
# GPU host: serve Scheme A Ep 3 with stage2_checkpoint: null (10-step / 50h)
$ piper-serve --config configs/serve_dagger.yaml
19:12:41 | OK       | server     | READY   | ws://127.0.0.1:8010 | workers=3 | steps=s1:10/s2:5 | stage2=none

# Edge robot host (after SSH tunnel): launch client and press [s] for autonomous rollout
$ piper-client --config configs/client_dagger.yaml --enable-teacher --auto-align-teacher
```

### 4. Run Zero-Drift CPU Verification Suite

```console
$ pytest
38 passed in 10.90s
```

<a id="config-reference"></a>
## ⚙️ Configuration Reference

| File | Purpose | Key Locked Parameters |
| :--- | :--- | :--- |
| `configs/scheme_a_hgdagger.yaml` | Pure-human HG-DAgger *(Recommended)* | `scheme: A`, `gbs: 64`, `lr: 1.5e-5 -> 1.5e-6`, `warmup: 200`, `ema_decay: 0.99`, `action_horizon: 50`, `epochs: 7` |
| `configs/scheme_b_iwr_sirius.yaml` | 50:50 Stratified IWR + SiriuS | `scheme: B`, `gbs: 64`, `lr: 1.5e-5 -> 1.5e-6`, `warmup: 200`, `ema_decay: 0.99`, `action_horizon: 50`, `epochs: 7` |
| `configs/serve_dagger.yaml` | Multi-GPU Pure-VLA Server | `stage2_checkpoint: null`, `stage1_num_steps: 10`, `compile_mode: reduce-overhead` |
| `configs/client_dagger.yaml` | Edge AgileX Piper Client | `stage1_num_steps: 10`, `stage1_exec_horizon: 50`, `max_step_deg: 1.5`, `30 Hz` |
| `configs/monitor.yaml` | Live Rich Dashboard | `interval_s: 0.5`, `backend: local` (portable `status.json` + `nvidia-smi`) |

<a id="weights"></a>
## 🤗 Hugging Face Checkpoints &amp; Datasets

| Artifact | Format | Size | Description |
| :--- | :--- | ---: | :--- |
| `base_pi05_29999_bf16` | BF16 `safetensors` | 6.47 GB | Initialization checkpoint (`step 29,999`, 60 base demos) |
| **`dagger_schemeA_ep3`** *(Recommended)* | Mixed-ref `safetensors` | 6.47 GB | Scheme A HG-DAgger Epoch 3 (`step 5,301`, demo checkpoint) |
| `dagger_schemeA_ep{1,2}` | Mixed-ref `safetensors` | 6.47 GB ea. | Scheme A intermediate checkpoints (`step 1,767` / `3,534`) |
| `dagger_schemeB_ep{1,2,3}` | Mixed-ref `safetensors` | 6.47 GB ea. | Scheme B IWR+SiriuS checkpoints (`step 2,106` / `4,212` / `6,318`) |
| `piper_shape_sorting_dagger_v21.tar` | LeRobot v2.1 | 5.41 GB | Full 377-episode (`177,421`-frame) DAgger training archive |
| `data/dagger_source_manifest.json` | JSON *(in repo)* | 60 KB | Per-episode source classification (`orig_sft_60` / `new_vla` / `old_313`) |
| `data/norm_stats_epoch7.json` | JSON *(in repo)* | 1.8 KB | Shared OpenPI quantile normalization statistics |

## 📄 Changelog &amp; License

See [CHANGELOG.md](./CHANGELOG.md) and [LICENSE](./LICENSE).
