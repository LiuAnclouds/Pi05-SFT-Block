<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo_dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/logo_light.svg" />
    <img src="assets/logo_light.svg" alt="Pi05-SFT-Block DAgger Logo" width="400" />
  </picture>

  <p><strong>DAgger 分支（独立全参数监督微调路线）— 基于共享部署底座 <code>piper_deploy/</code>，提供独立的 3.35B 全参数微调包 <code>piper_dagger/</code>（与 <code>pi-rlt</code> 分支平行对比）。</strong></p>

  <p>
    <a href="./LICENSE"><img src="https://img.shields.io/badge/license-MIT-2563EB.svg" alt="License" /></a>
    <img src="https://img.shields.io/badge/branch-dagger-2563EB" alt="Branch" />
    <img src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python" />
    <img src="https://img.shields.io/badge/robot-AgileX%20Piper%206--DoF-0F172A" alt="Robot" />
    <a href="./CHANGELOG.md"><img src="https://img.shields.io/badge/release-v1.0.0-16A34A" alt="Release" /></a>
  </p>

  <p>
    <a href="./README.md">English</a> | <strong>简体中文</strong> &nbsp;|&nbsp;
    分支切换：<a href="https://github.com/LiuAnclouds/Pi05-SFT-Block/tree/main"><code>main</code></a> &bull;
    <a href="https://github.com/LiuAnclouds/Pi05-SFT-Block/tree/pi-rlt"><code>pi-rlt</code></a> &bull;
    <strong><code>dagger</code></strong>
  </p>

  <p>
    <a href="#demos">真机演示</a> &bull;
    <a href="#methods">方案 A 与 B 对比</a> &bull;
    <a href="#architecture">系统架构</a> &bull;
    <a href="#installation">安装步骤</a> &bull;
    <a href="#quick-start">快速上手</a> &bull;
    <a href="#config-reference">配置速查</a> &bull;
    <a href="#weights">权重与数据</a>
  </p>
</div>

---

<a id="demos"></a>
## 🎬 真机演示（HG-DAgger 方案 A Ep 3 vs 基础 VLA）

与冻结主干只训练轻量 Stage 2 头的 `pi-rlt` 路线不同，**`dagger`** 分支将 3.35B 参数的 Pi0.5 视觉编码器与动作专家联合解冻（`use_rlt=False, is_lora=False`），直接在严格 `H=50` 纯人工纠偏片段与原始 60 条基础示范上执行全参数微调。在 AgileX Piper 真机实测中，**方案 A（Epoch 3）** 零接管流畅完成抓取与毫米级插孔。

### 1. HG-DAgger 方案 A Ep 3 自主演示（`10 步 / 50h`，完整 3 段）

<div align="center">
  <img src="assets/demo_dagger_3view_demo1.webp" alt="HG-DAgger 方案 A Ep 3 演示 1（2x）" width="96%" />
  <p><em><strong>演示 1（2x 倍速）</strong>：全参数 HG-DAgger 一气呵成清空双块，全程零人工干预。</em></p>
</div>

<details open>
<summary><strong>▶ 查看演示 2 &amp; 演示 3（完整三视角自主运行）</strong></summary>
<div align="center">
  <img src="assets/demo_dagger_3view_demo2.webp" alt="HG-DAgger 方案 A Ep 3 演示 2（2.5x）" width="96%" />
  <p><em><strong>演示 2（2.5x 倍速）</strong>：物块位置偏移条件下自主微调姿态完成多块入盒。</em></p>
  <img src="assets/demo_dagger_3view_demo3.webp" alt="HG-DAgger 方案 A Ep 3 演示 3（2x）" width="96%" />
  <p><em><strong>演示 3（2x 倍速）</strong>：桌面随机摆放姿态下零接管单趟抓取并精准插入。</em></p>
</div>
</details>

### 2. 基线对照：基础 Pi0.5 VLA 典型失败（微调前）

<div align="center">
  <img src="assets/demo_baseline_3view_fail.webp" alt="基础 Pi0.5 三视角插孔失败（2x）" width="96%" />
  <p><em>基础 Pi0.5 SFT（2x 倍速）：因孔沿旋转角偏差将积木顶在盒面无法入孔。</em></p>
</div>

<details>
<summary><strong>▶ 查看全部 3 种基础失败模式（Front + Wrist 双视角三连播，3x）</strong></summary>
<div align="center">
  <img src="assets/demo_baseline_3failures.webp" alt="基础 Pi0.5 三种典型失败合集" width="96%" />
</div>
</details>

<a id="methods"></a>
## 📊 训练策略与实验结果（方案 A vs 方案 B）

两套方案均基于同一份 377 条轨迹（`177,421` 帧）的 LeRobot v2.1 混合数据（见 `data/dagger_source_manifest.json`），并对发生人工接管的轨迹执行**严格 `H=50` 纯人工动作窗过滤**：仅当 `[t, min(t + 50, L))` 内全部 50 步动作均由操作员遥控完成时才纳入训练池（保留 `47,664` 帧，彻底剔除 `42,692` 帧失败 AI 与跨边界混合窗口）。

### 核心结论

- **纯人类数据池显著优于 50:50 混合自动轨迹**：**方案 A（经典 HG-DAgger）** 在每一轮的流匹配 EMA 损失上都低于 **方案 B（IWR + SiriuS）**（`0.00177 → 0.00133 → 0.00108` vs `0.00198 → 0.00138 → 0.00118`），且所需更新步数少 **16%**（`5,301` vs `6,318`），剔除 `21.7k` 次优纯自动帧有效避免了动作分布被稀释。
- **Epoch 3 是实机最佳甜点权重**：在 AgileX Piper 真机实测中，方案 A **Epoch 3（`step 5,301`）** 孔沿姿态修正最果断，RTX 3090 推理耗时 `150.1 ms`（`10 步 / 50h`，单卡 `9.42 GB` 显存）。

<div align="center">
  <img src="assets/dagger_results.png" alt="严格 H=50 数据池过滤与方案 A/B A100 实测收敛对比图" width="98%" />
  <p><em>(a) 377 条数据经严格 H=50 纯人工窗口过滤后的样本构成；(b) A100-80GB 上方案 A（纯人类）与方案 B（50:50 分层）Ep 1–3 实测收敛曲线。</em></p>
</div>

### A100-80GB 实测训练收敛记录（`gbs=64`，`lr: 1.5e-5 → 1.5e-6`，`ema_decay=0.99`）

| 方案 | 轮次 (Epoch) | 优化步数 | 累计采样帧 | 学习率 (LR) | 流匹配 EMA 损失 &darr; | 真机实测表现 |
| :--- | :---: | ---: | ---: | ---: | ---: | :--- |
| **方案 A（HG-DAgger）** | 1 | 1,767 | 113,088 | `1.45e-5` | `0.00177` | 明显优于基础 Pi0.5 |
| **方案 A（HG-DAgger）** | 2 | 3,534 | 226,176 | `1.27e-5` | `0.00133` | 抓取流畅，孔沿姿态修正稳定 |
| **方案 A（HG-DAgger）** | **3** | **5,301** | **339,264** | **`9.95e-6`** | **`0.00108`** | **综合最佳** — 零接管单趟流畅入盒 |
| 方案 B（IWR + SiriuS） | 1 | 2,106 | 134,784 | `1.44e-5` | `0.00198` | 损失高于方案 A Ep 1 |
| 方案 B（IWR + SiriuS） | 2 | 4,212 | 269,568 | `1.26e-5` | `0.00138` | 稳定可用，微调节奏略慢 |
| 方案 B（IWR + SiriuS） | 3 | 6,318 | 404,352 | `9.92e-6` | `0.00118` | 整体可用，精细度略逊于方案 A Ep 3 |

### 方案 A 与方案 B 配置对照

| 维度 | 方案 A — 经典 HG-DAgger *（推荐）* | 方案 B — IWR + SiriuS（50:50 分层） |
| :--- | :--- | :--- |
| **配置文件** | `configs/scheme_a_hgdagger.yaml` | `configs/scheme_b_iwr_sirius.yaml` |
| **采样方式** | 在 100% 纯人类数据池上均匀随机打乱采样 | 每个 micro-batch 严格 `50%` 人工纠偏 + `50%` 锚点/纯自动成功 |
| **有效数据构成** | `65,401` 原始示范 + `47,664` 严格 `H=50` 人工纠偏 | `47,664` 严格 `H=50` 纠偏 + `87,065`（`65,401` 原始 + `21,664` 纯自动成功） |
| **单轮有效帧 / 步数** | `113,065` 帧（`1,767` 步/轮 @ `gbs=64`） | `134,729` 帧（`2,106` 步/轮 @ `gbs=64`） |
| **7 轮总训练步数** | `12,369` 步 | `14,742` 步 |
| **优化器与精度** | FP32 主权重 + BF16 混合精度 + 梯度检查点 + Fused `AdamW(lr=1.5e-5 -> 1.5e-6, warmup=200, wd=1e-10, betas=(0.9, 0.95), clip=1.0)` | 完全一致 |
| **EMA 策略** | `AsyncCpuFp32Ema`（`decay = min(0.99, (1+s)/(10+s))`，零 GPU 阻塞） | 完全一致 |

<a id="architecture"></a>
## 🏗️ 模块化架构（`piper_dagger` + 共享 `piper_deploy` 推理底座）

```mermaid
flowchart LR
    Data["LeRobot v2.1 数据集 (377 条)<br/>+ dagger_source_manifest.json"] -->|"indexing.py<br/>严格 H=50 窗口过滤"| Pools["纯化索引池<br/>方案 A (113k) | 方案 B (135k)"]
    Pools -->|"sampling.py<br/>确定性断点续训"| Trainer["trainer.py (3.35B Pi0.5)<br/>FP32 主权重 + BF16 AMP + AsyncCpuFp32Ema"]
    Trainer -->|"checkpoint.py<br/>原张量精度 Safetensors"| Export["可部署权重目录<br/>epoch_3_step_005301/ (~6.47 GB)"]
    Trainer -->|"status.json (0.5s)"| Monitor["monitor.py<br/>dagger-monitor 终端看板"]
    Export -->|"serve_dagger.yaml<br/>stage2_checkpoint: null"| Server["piper-serve (RTX 3090)<br/>10 步 / 50h CUDA Graph (~150 ms)"]
    Server <-->|"MessagePack / WS"| Edge["piper-client (OrangePi)<br/>AgileX Piper 30 Hz 实机控制"]
```

### 核心工程亮点

- **零显存阻塞精确 FP32 EMA（`AsyncCpuFp32Ema`）**：利用页锁定内存缓冲区、独立 CUDA 拷贝流与后台 CPU 线程，将权重拷贝与 FP32 EMA 计算完全隐藏在下一步前反向传播耗时内。
- **确定性采样与无损断点续训**：确定性 `start_micro_step` 采样流配合原子保存的 FP32 模型 + 优化器 + EMA + 随机数状态，中断重启后训练轨迹完全一致。
- **即插即用纯 VLA 推理**：按底座 checkpoint 原张量精度导出 `model.safetensors` 与 `norm_stats_epoch7.json`，直接使用 `piper-serve --config configs/serve_dagger.yaml` 启动即可（显式 `stage2_checkpoint: null`，锁定 `10` 步去噪 / `50` 步动作块）。

<a id="installation"></a>
## 📦 安装步骤

运行前提：Linux（Ubuntu 20.04/22.04+）、Python 3.10+、CUDA 12.x（全参数微调推荐 A100 80 GB；推理仅需单张/多张 RTX 3090 24 GB）。

```console
$ git clone -b dagger https://github.com/LiuAnclouds/Pi05-SFT-Block.git
$ cd Pi05-SFT-Block
$ python3 -m venv .venv
$ source .venv/bin/activate
$ pip install -e ".[train,monitor]"   # 训练与监控主机（推理端装 ".[server]"，边端装 ".[client]"，CPU 单测装 ".[dev]"）
$ dagger-train --version
dagger-train 1.0.0
```

在运行 GPU 训练或推理前，将 `integrations/rlinf/` 中的 5 个 OpenPI Piper 数据配置注册文件复制到已安装的 RLinf 源码目录：

```console
$ cp -r integrations/rlinf/rlinf/* /path/to/RLinf/rlinf/
```

<a id="quick-start"></a>
## 🚀 快速上手

### 1. 启动方案 A（HG-DAgger，推荐）或方案 B（IWR + SiriuS）训练

将底座权重 `base_pi05_29999_bf16` 放在 `./checkpoints/`，并将 `piper_shape_sorting_dagger_v21.tar` 解压到 `./datasets/local/`，直接执行：

```console
$ dagger-train --config configs/scheme_a_hgdagger.yaml
15:10:02 | INFO     | trainer    | Starting Pi0.5 Full-Param DAgger SFT | Scheme A - Classic HG-DAgger (Pure Human) | GPU=NVIDIA A100-SXM4-80GB (79.3 GB)
15:10:19 | OK       | trainer    | Loaded 3.350B trainable FP32 params (fused AdamW + AsyncCpuFp32Ema)
15:10:42 | INFO     | trainer    | Scheme A | step     5/12369 (ep 0.00/7) | loss=0.00841 (ema=0.00832 min=0.00795) | gnorm=0.412 | lr=3.75e-07 | ema_d=0.4000 | 7.45s/st (8.59 samp/s) | vram=76.6GB | ETA=25.6h
```

如需训练方案 B 或断点续训：

```console
$ dagger-train --config configs/scheme_b_iwr_sirius.yaml --resume
```

### 2. 实时终端看板监控（`0.5s` 刷新）

```console
$ dagger-monitor --config configs/monitor.yaml --scheme A --once
╭─ SCHEME A - Classic HG-DAgger (Pure Human) | local ─────────╮
│  TRAINING   PID 14820  |  A100-SXM4-80GB  |  Up 03h 41m     │
│ TOTAL  ━━━━━━━━━━━  42.9%  5,301/12,369  Ep 3.00/7          │
╰─────────────────────────────────────────────────────────────╯
```

### 3. 在 RTX 3090 与 AgileX Piper 上部署 DAgger 权重

```console
# GPU 服务端：加载方案 A Ep 3（显式关闭 stage2_checkpoint，走 10 步 / 50h）
$ piper-serve --config configs/serve_dagger.yaml
19:12:41 | OK       | server     | READY   | ws://127.0.0.1:8010 | workers=3 | steps=s1:10/s2:5 | stage2=none

# 边端机械臂主机（SSH 反向隧道连通后）：启动后按 [s] 即可自主插孔
$ piper-client --config configs/client_dagger.yaml --enable-teacher --auto-align-teacher
```

### 4. 运行零漂移 CPU 单元测试

```console
$ pytest
38 passed in 10.90s
```

<a id="config-reference"></a>
## ⚙️ 核心配置速查

| 配置文件 | 用途 | 关键锁定参数 |
| :--- | :--- | :--- |
| `configs/scheme_a_hgdagger.yaml` | 纯人类 HG-DAgger *（推荐）* | `scheme: A`, `gbs: 64`, `lr: 1.5e-5 -> 1.5e-6`, `warmup: 200`, `ema_decay: 0.99`, `action_horizon: 50`, `epochs: 7` |
| `configs/scheme_b_iwr_sirius.yaml` | 50:50 分层 IWR + SiriuS | `scheme: B`, `gbs: 64`, `lr: 1.5e-5 -> 1.5e-6`, `warmup: 200`, `ema_decay: 0.99`, `action_horizon: 50`, `epochs: 7` |
| `configs/serve_dagger.yaml` | 多卡纯 VLA 推理服务 | `stage2_checkpoint: null`, `stage1_num_steps: 10`, `compile_mode: reduce-overhead` |
| `configs/client_dagger.yaml` | 边端 AgileX Piper 客户端 | `stage1_num_steps: 10`, `stage1_exec_horizon: 50`, `max_step_deg: 1.5`, `30 Hz` |
| `configs/monitor.yaml` | 实时 Rich 终端看板 | `interval_s: 0.5`, `backend: local`（读取 `status.json` 与 `nvidia-smi`） |

<a id="weights"></a>
## 🤗 Hugging Face 权重与数据集清单

| 产物名称 | 格式 | 大小 | 说明 |
| :--- | :--- | ---: | :--- |
| `base_pi05_29999_bf16` | BF16 `safetensors` | 6.47 GB | 微调初始底座权重（`step 29,999`，60 条基础示范） |
| **`dagger_schemeA_ep3`** *（推荐）* | 原精度 `safetensors` | 6.47 GB | 方案 A HG-DAgger Epoch 3（`step 5,301`，演示视频对应权重） |
| `dagger_schemeA_ep{1,2}` | 原精度 `safetensors` | 6.47 GB / 个 | 方案 A 中间轮次权重（`step 1,767` / `3,534`） |
| `dagger_schemeB_ep{1,2,3}` | 原精度 `safetensors` | 6.47 GB / 个 | 方案 B IWR+SiriuS 权重（`step 2,106` / `4,212` / `6,318`） |
| `piper_shape_sorting_dagger_v21.tar` | LeRobot v2.1 | 5.41 GB | 377 条混合轨迹完整数据归档（`177,421` 帧） |
| `data/dagger_source_manifest.json` | JSON *（仓库内置）* | 60 KB | 逐条轨迹来源清单（`orig_sft_60` / `new_vla` / `old_313`） |
| `data/norm_stats_epoch7.json` | JSON *（仓库内置）* | 1.8 KB | 全流程共享 OpenPI 分位数归一化统计文件 |

## 📄 更新日志与协议

版本演进记录见 [CHANGELOG.md](./CHANGELOG.md)，开源许可见 [LICENSE](./LICENSE)（MIT）。
