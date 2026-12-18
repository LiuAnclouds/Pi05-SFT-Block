<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo_dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/logo_light.svg" />
    <img src="assets/logo_light.svg" alt="Pi05-SFT-Block Pi-RLT Logo" width="400" />
  </picture>

  <p><strong>Pi-RLT Branch (Independent RL Approach) — Stage 1 RLT Token Transformer &amp; Stage 2 Offline/Online Actor-Critic (<code>piper_rlt/</code>) on top of the shared <code>piper_deploy/</code> runtime.</strong></p>

  <p>
    <a href="./LICENSE"><img src="https://img.shields.io/badge/license-MIT-2563EB.svg" alt="License" /></a>
    <img src="https://img.shields.io/badge/branch-pi--rlt-16A34A" alt="Branch" />
    <img src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python" />
    <img src="https://img.shields.io/badge/robot-AgileX%20Piper%206--DoF-0F172A" alt="Robot" />
    <a href="./CHANGELOG.md"><img src="https://img.shields.io/badge/release-v1.0.0-16A34A" alt="Release" /></a>
  </p>

  <p>
    <strong>English</strong> | <a href="./README_CN.md">简体中文</a> &nbsp;|&nbsp;
    Branches: <a href="https://github.com/LiuAnclouds/Pi05-SFT-Block/tree/main"><code>main</code></a> &bull;
    <strong><code>pi-rlt</code></strong> &bull;
    <a href="https://github.com/LiuAnclouds/Pi05-SFT-Block/tree/dagger"><code>dagger</code></a>
  </p>

  <p>
    <a href="#demos">Real-Robot Demos</a> &bull;
    <a href="#pipeline">Pi-RLT Pipeline</a> &bull;
    <a href="#experiments">Experiments</a> &bull;
    <a href="#installation">Installation</a> &bull;
    <a href="#quick-start">Quick Start</a> &bull;
    <a href="#config-reference">Config</a> &bull;
    <a href="#weights">Weights &amp; Data</a>
  </p>
</div>

---

<a id="demos"></a>
## 🎬 Real-Robot Demos (Before vs After Pi-RLT)

On the millimeter-scale AgileX Piper shape-sorting task, the base Pi0.5 VLA (`ckpt_openpi_29999`) reaches the box reliably but stalls on the aperture rim when orientation errors occur. **Pi-RLT** keeps the 3.35B Pi0.5 backbone frozen, learns a lightweight Stage 2 Actor-Critic (~2M parameters, 7.9–15.8 MB `.pt`) from real-robot interventions, and refines contact-rich insertion online.

### 1. Pi-RLT Full-Rollout Successes (`Stage 1 VLA → Stage 2 RL 10s/10h`)

<div align="center">
  <img src="assets/demo_pirlt_3view_success.webp" alt="Pi-RLT 3-view real-robot insertion success (2.5x)" width="96%" />
  <p><em>3-view full rollout (2.5x speed): Stage 1 VLA grasps and approaches (<code>[s]</code>); Stage 2 RL (<code>[b]</code>) rotates and inserts cleanly.</em></p>
</div>

<details open>
<summary><strong>▶ All 3 Pi-RLT Complete Rollout Successes (Front + Wrist Compilation)</strong></summary>
<div align="center">
  <img src="assets/demo_pirlt_3successes.webp" alt="Pi-RLT 3 complete rollout successes" width="96%" />
  <p><em>Three consecutive start-to-finish real-robot insertions combining Stage 1 approach with Stage 2 RL precision control.</em></p>
</div>
</details>

### 2. Baseline Comparison: Pure Pi0.5 VLA Failures (Before Pi-RLT)

<div align="center">
  <img src="assets/demo_baseline_3view_fail.webp" alt="Baseline Pi0.5 3-view insertion failure (2x)" width="96%" />
  <p><em>Baseline Pi0.5 VLA (2x speed): misaligns yaw on the aperture rim and fails to drop the block.</em></p>
</div>

<details>
<summary><strong>▶ All 3 Typical Baseline Failure Modes (Front + Wrist Compilation, 3x)</strong></summary>
<div align="center">
  <img src="assets/demo_baseline_3failures.webp" alt="Baseline Pi0.5 3 typical failure cases" width="96%" />
</div>
</details>

<a id="pipeline"></a>
## 🏗️ Pi-RLT Architecture &amp; Training Pipeline

```mermaid
flowchart LR
    Base["Base Pi0.5 SFT<br/>ckpt_openpi_29999 (Frozen)"] -->|"Stage 1 RLinf FSDP<br/>60 demos, 5,110 steps"| S1["Stage 1 Actor<br/>RLTTokenTransformer (z_dim=2048)"]
    S1 -->|"pirlt-extract<br/>Multi-GPU Lossless Cache"| Feat["Raw Feature Bundle<br/>z_rl (f16) + ref_chunk (deg/mm)"]
    Feat -->|"pirlt-train<br/>E1 tight_10step (8k steps)"| S2Off["Stage 2 Offline Policy<br/>RLTMLPPolicy (.pt, ~8 MB)"]
    S2Off -->|"Init Checkpoint"| Online["pirlt-online (GPU 3)<br/>UTD 1.5 + Safety Gate"]
    Edge["Edge Client (OrangePi)<br/>30 Hz Control + 200 Hz Teleop"] -->|"New Episodes"| Online
    Online -->|"Atomic WebSocket Reload<br/>(137.5 ms median)"| Server["piper-serve (3x RTX 3090)<br/>CUDA Graph 10s/5s Hot-Switch"]
    Server <-->|"MessagePack / WebSocket"| Edge
```

### Key Engineering Design

- **Frozen Backbone + Lightweight Residual RL**: Stage 1 freezes `ckpt_openpi_29999` (`rlt_alpha=0.0`) and trains only the 2-layer, 8-head `RLTTokenTransformer` (`z_dim=2048`). Stage 2 trains a bounded-tanh `RLTMLPPolicy` with `tight_10step` symmetric 99.5th-percentile normalization (`-24.2%` physical joint MAE vs legacy 50-step normalization).
- **Per-Request Denoising Hot-Switch**: `torch.compile(mode="reduce-overhead")` compiles a single-step flow-matching CUDA Graph so pure VLA requests (`[s]`/`[v]`, `rlt_switch=False`) execute `10` steps (`50`h chunk) and Stage 2 RL requests (`[b]`/`[n]`, `rlt_switch=True`) execute `5` or `10` steps (`10`h chunk) with `0.000000` numerical drift and zero extra VRAM (`9.42 GB/GPU`).
- **Safety-Gated Online Learning**: `pirlt-online` runs on a dedicated GPU, ingests new episodes, performs UTD `1.5` (`[160, 640]` critic steps) updates with a `0.15 -> 0.50` recent-pool curriculum, enforces `step_max <= 4.5°` and `shift_J <= 3.0°`, and atomically hot-reloads all inference workers in `137.5 ms` median.

<a id="experiments"></a>
## 📊 Experimental Results (312 Real-Robot Episodes, 159 Online Rounds)

### Key Takeaways

- **-70.2% Physical Joint Error (`1.846° → 0.551°`)**: Fitting symmetric 99.5th-percentile `tight_10step` normalization and scaling from 144 to 312 episodes cuts held-out human-intervention MAE by **3.3&times;** while keeping peak per-step joint delta under `2.45°`.
- **159-Round Real-Robot Online RL Gain**: Total success rate improves from **80.6% &rarr; 92.9%**, zero-intervention autonomous success rate rises from **14.6% &rarr; 33.3%** (**42.9%** peak), intervention frame share drops **51.4% &rarr; 38.7%**, and mean insertion time shrinks **14.3 s &rarr; 11.2 s** (`159/159` safety-gate passes).
- **Sub-152 ms Serving &amp; 137.5 ms Hot-Reload**: RTX 3090 CUDA-Graph inference runs `5`-step RL in `133.3 ms` and `10`-step RL in `151.5 ms` (`9.42 GB` VRAM/GPU), with `0.000000` hot-switch drift and zero dropped frames across 159 live 3-GPU reloads.

### 1. System Latency &amp; Multi-GPU Hot-Reload (`3x RTX 3090`)

| Execution Path | Denoising Steps | Mean (ms) | P50 (ms) | P95 (ms) | Notes |
| :--- | ---: | ---: | ---: | ---: | :--- |
| Stage 1 + Stage 2 RL | 5 | 133.3 | 133.3 | 134.0 | Stage 2 MLP adds `0.6 ms` |
| Stage 1 + Stage 2 RL | 10 | 151.5 | 151.6 | 152.3 | Well under `333 ms` 10-step chunk budget |
| Alternating Hot-Switch (`10 -> 5`) | 5 / 10 | 134.0 / 151.8 | — | — | `0.000000` drift, zero graph recompilation |
| 3-GPU Atomic `reload_stage2` (159 rounds) | — | — | **137.5** | 197.6 | Range `111.2–268.0 ms`, zero dropped frames |

<div align="center">
  <img src="assets/fig1_system_latency.png" alt="RTX 3090 latency and 3-GPU hot-reload distribution" width="94%" />
</div>

### 2. Offline OFAT Ablations &amp; Paired `5`-Step vs `10`-Step Evaluation

Evaluated in physical units (`HUM_J` in degrees on held-out human interventions, `HUM_G` in mm, `HUM_cos` direction cosine, `step_max` in degrees, stratified 90/10 split `seed=1234`):

| Experiment | Dataset | Norm Mode | Arch | `q_w` | `c_loss` &darr; | `HUM_J` (°) &darr; | `HUM_G` (mm) &darr; | `HUM_cos` &uarr; | `step_max` (°) |
| :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stage 1 Ref (frozen) | 144 eps | — | VLA | — | — | 1.846 | 18.49 | +0.193 | 4.52 |
| `E0_baseline` | 144 eps | `legacy_50step` | `rlt_mlp` | 0.10 | 0.03059 | 0.894 | 8.08 | +0.355 | 2.54 |
| **`E1_tight_norm`** | 144 eps | `tight_10step` | `rlt_mlp` | 0.10 | 0.02626 | **0.678** | 7.62 | **+0.429** | **2.44** |
| `E3a_res_q010` | 144 eps | `tight_10step` | `residual_ln` | 0.10 | 0.02131 | 1.130 | 7.38 | +0.326 | 27.47 *(unsafe)* |
| **`s5_E1` (5-step, 8k)** | 312 eps | `tight_10step` | `rlt_mlp` | 0.10 | 0.00539 | **0.551** | 8.78 | **+0.480** | **2.35** |
| **`s10_E1` (10-step, 8k)** | 312 eps | `tight_10step` | `rlt_mlp` | 0.10 | **0.00536** | 0.576 | **8.54** | +0.460 | 2.45 |

<div align="center">
  <img src="assets/fig2_offline_ablations.png" alt="Offline OFAT ablations and window slicing A/B" width="94%" />
  <img src="assets/fig3_steps5_vs_10_curves.png" alt="312-episode Stage 2 learning curves 5-step vs 10-step" width="94%" />
</div>

### 3. 159-Round Real-Robot Online RL Progression (312 Episodes)

| Phase | Episodes | Total Success Rate | Zero-Intervention Auto SR | Intervention Ratio | Mean Insertion Time |
| :--- | :---: | ---: | ---: | ---: | ---: |
| Offline Pool (`Ep 000–143`) | 144 | 80.6% (116/144) | 14.6% (21/144) | 51.4% | 14.3 s |
| Online RL (`Ep 144–311`, 159 rounds) | 168 | **92.9%** (156/168) | **33.3%** (peak 42.9%) | **38.7%** | **11.2 s** |
| **Total Collected** | **312** | **87.2%** (272/312) | **24.7%** (77/312) | **45.3%** | **12.6 s** |

All `159/159` online rounds passed physical safety gating (`step_max`: `1.98°–2.95°`, round shift `shift_J`: `0.13°–0.31°`, final `Q(Success)/Q(Failure) = 0.382 / 0.101`).

<div align="center">
  <img src="assets/fig4_online_rl_progression.png" alt="Real-robot online RL progression across 312 episodes and 159 rounds" width="94%" />
</div>

<a id="installation"></a>
## 📦 Installation

Prerequisites: Linux (Ubuntu 20.04/22.04+), Python 3.10+, CUDA 12.x (GPU host), SocketCAN + V4L2 cameras (edge robot host).

```console
$ git clone -b pi-rlt https://github.com/LiuAnclouds/Pi05-SFT-Block.git
$ cd Pi05-SFT-Block
$ python3 -m venv .venv
$ source .venv/bin/activate
$ pip install -e ".[server,train]"   # GPU host (use ".[client]" on robot edge host, ".[dev]" for CPU tests)
$ pirlt-train --version
pirlt-train 1.0.0
```

### Applying the Stage 1 RLinf Overlay (Required for Stage 1 Training &amp; Serving)

`integrations/rlinf/` contains the 6 minimal files that register the `pi05_piper_shape_sorting` data config and `RLTTokenTransformer` inside an installed RLinf + OpenPI checkout:

```console
$ cp -r integrations/rlinf/rlinf/* /path/to/RLinf/rlinf/
$ cp integrations/rlinf/examples/sft/config/realworld_piper_shape_sorting_rlt_stage1.yaml \
     /path/to/RLinf/examples/sft/config/
```

<a id="quick-start"></a>
## 🚀 Quick Start

### 1. Train Stage 1 RLT Token Transformer (Optional — Pretrained Weights Available)

```console
$ export PIPER_RLT_BASE_CKPT=/path/to/base_pi05_29999
$ export PIPER_RLT_NORM_STATS=/path/to/norm_stats.json
$ export HF_LEROBOT_HOME=/path/to/datasets
$ python /path/to/RLinf/examples/sft/train_embodied_sft.py \
    --config-path $(pwd)/configs --config-name stage1_rlt
```

### 2. Extract Lossless Stage 1 Feature Cache (`4x GPU`)

```console
$ pirlt-extract \
    --data-dir ./collected_data \
    --checkpoint ./checkpoints/rlt_stage1_global_step_5110 \
    --norm-stats ./checkpoints/norm_stats.json \
    --out-file ./runtime/stage2_data/raw_features_312_steps5.pt \
    --gpus 0,1,2,3 --num-steps 5 --exec-horizon 10 --stride 2
14:18:09 | OK       | extract    | Extraction completed in 182.4s -> ./runtime/stage2_data/raw_features_312_steps5.pt (episodes=312, transitions=58995)
```

### 3. Train Offline Stage 2 RLT-AC (`E1 tight_10step`)

```console
$ pirlt-train --config configs/stage2_offline.yaml
14:21:05 | INFO     | train      | Starting Stage 2 offline training | exp=E1_tight_10step | arch=rlt_mlp | norm=tight_10step | steps=8000
14:21:49 | OK       | train      | Stage 2 offline training complete -> ./runtime/stage2_out/E1_tight_10step/stage2_final.pt
{"checkpoint": "./runtime/stage2_out/E1_tight_10step/stage2_final.pt", "exp_name": "E1_tight_10step"}
```

### 4. Launch Multi-GPU Inference Server, Online RL Learner &amp; Edge Client

```console
# Terminal 1 (GPU host — GPUs 0,1,2): inference server
$ piper-serve --config configs/server.yaml
10:51:05 | OK       | server     | READY   | ws://127.0.0.1:8010 | workers=3 | steps=s1:10/s2:5 | stage2=rlt_stage2_online_ep312_5s10h.pt

# Terminal 2 (GPU host — GPU 3): background online RL learner
$ pirlt-online --config configs/online_learner.yaml
10:52:10 | OK       | online     | ONLINE_LEARNER_READY | gpu=3 | episodes=144 (base=144 online=0) | rounds=0 steps=0

# Terminal 3 (Edge host, after SSH tunnel): AgileX Piper client
$ piper-client --config configs/client.yaml --enable-teacher --auto-align-teacher
```

### 5. Run CPU Verification Suite

```console
$ pytest
32 passed in 36.04s
```

<a id="config-reference"></a>
## ⚙️ Configuration Reference

| File | Purpose | Key Locked Parameters |
| :--- | :--- | :--- |
| `configs/stage1_rlt.yaml` | Stage 1 RLinf FSDP SFT | `max_steps: 5110`, `gbs: 128`, `lr: 1e-4 -> 1e-5`, `rlt_alpha: 0.0`, `rlt_num_layers: 2`, `rlt_num_heads: 8`, `rlt_embed_dim: 2048` |
| `configs/stage2_offline.yaml` | Stage 2 Offline RLT-AC | `arch: rlt_mlp`, `norm_mode: tight_10step`, `critic_steps: 8000`, `lr: 3e-4`, `gamma: 0.96`, `tau: 0.005`, `q_weight: 0.10`, `bc_weight: 5.0` |
| `configs/online_learner.yaml` | Background Online RL | `lr: 1.5e-4`, `utd_ratio: 1.5`, `min/max_critic_steps: 160/640`, `recent_frac: 0.15 -> 0.50`, `gate_max_step_deg: 4.5`, `gate_max_shift_deg: 3.0` |
| `configs/server.yaml` | Multi-GPU Inference | `stage1_num_steps: 10`, `stage2_num_steps: 5` (or `10`), `exec_horizon: 10`, `compile_mode: reduce-overhead` |
| `configs/client.yaml` | Edge Robot Controller | `stage1_num_steps: 10`, `stage1_exec_horizon: 50`, `exec_horizon: 10`, `max_step_deg: 1.5`, `30 Hz` |

<a id="weights"></a>
## 🤗 Hugging Face Checkpoints &amp; Datasets

| Artifact | Format | Size | Description |
| :--- | :--- | ---: | :--- |
| `rlt_stage1_global_step_5110` | FSDP actor dir | 9.25 GB | Frozen Pi0.5 + Stage 1 `RLTTokenTransformer` (`z_dim=2048`) |
| `rlt_stage2_online_ep312_5s10h.pt` | PyTorch `.pt` | 7.9 MB | 159-round online RL final checkpoint (`5`-step / `10`h, `tight_10step`) |
| `rlt_stage2_s10_E1_10s10h.pt` | PyTorch `.pt` | 15.8 MB | 312-ep full offline RL (`10`-step / `10`h, `tight_10step`, demo checkpoint) |
| `rlt_stage2_vla_10s30h_init.pt` | PyTorch `.pt` | 8.6 MB | Offline RL (`10`-step / `30`h, `legacy_50step`) |
| `piper_shape_sorting_combined_openpi_v21.tar` | LeRobot v2.1 | 0.97 GB | 60 base demos (`65,401` frames) for Stage 1 |
| `norm_stats.json` | JSON | 1.4 KB | Shared OpenPI quantile normalization statistics |

## 📄 Changelog &amp; License

See [CHANGELOG.md](./CHANGELOG.md) and [LICENSE](./LICENSE).
