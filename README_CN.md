<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo_dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/logo_light.svg" />
    <img src="assets/logo_light.svg" alt="Pi05-SFT-Block Logo" width="400" />
  </picture>

  <p><strong>面向 AgileX Piper 方块插孔任务的 Pi0.5 真机后训练（Pi-RLT 在线强化学习 &amp; 全参数 HG-DAgger）与多卡部署框架。</strong></p>

  <p>
    <a href="./LICENSE"><img src="https://img.shields.io/badge/license-MIT-2563EB.svg" alt="License" /></a>
    <img src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python" />
    <img src="https://img.shields.io/badge/platform-Linux%20(GPU%20%2B%20ARM64)-475569" alt="Platform" />
    <img src="https://img.shields.io/badge/robot-AgileX%20Piper%206--DoF-0F172A" alt="Robot" />
    <a href="./CHANGELOG.md"><img src="https://img.shields.io/badge/release-v1.0.0-16A34A" alt="Release" /></a>
  </p>

  <p>
    <a href="./README.md">English</a> | <strong>简体中文</strong>
  </p>

  <p>
    <a href="#real-world-story">实机演示对比</a> &bull;
    <a href="#branches">仓库分支</a> &bull;
    <a href="#benchmarks">实测结果</a> &bull;
    <a href="#architecture">系统架构</a> &bull;
    <a href="#installation">安装步骤</a> &bull;
    <a href="#quick-start">快速上手</a> &bull;
    <a href="#weights-and-datasets">权重与数据集</a>
  </p>
</div>

---

<a id="real-world-story"></a>
## 🎬 从插孔失败到精准入盒（真机三视角演示）

基础 SFT 版 Pi0.5（`ckpt_openpi_29999`）可以稳定抓起桌面方块，但在毫米级异形插孔阶段常因轻微偏航角或孔沿对准误差卡在孔口。本仓库基于同一套 AgileX Piper 6-DoF 机械臂与多卡推理框架，完整呈现并对比了 **两种真机后训练路线**：

<table>
  <tr>
    <th width="33%">1. 基础 Pi0.5 VLA（待解决问题）</th>
    <th width="33%">2. Pi-RLT 在线强化学习（<code>pi-rlt</code>）</th>
    <th width="33%">3. 全参数 HG-DAgger（<code>dagger</code>）</th>
  </tr>
  <tr>
    <td><img src="assets/demo_baseline_fail.gif" alt="基础 Pi0.5 插孔失败" width="100%" /></td>
    <td><img src="assets/demo_pirlt_success.gif" alt="Pi-RLT 两阶段 RL 插孔成功" width="100%" /></td>
    <td><img src="assets/demo_dagger_success.gif" alt="HG-DAgger 全参数 SFT 成功" width="100%" /></td>
  </tr>
  <tr>
    <td><em>旋转姿态与孔沿偏差导致方块卡在孔顶面无法落入（纯 10 步 / 50h VLA）。</em></td>
    <td><em>Stage 1 VLA 负责抓取与接近；近孔切入 Stage 2 RLT-AC（10 步 / 10h）精细插孔。</em></td>
    <td><em>3.35B 全参数 HG-DAgger SFT（Scheme A, Ep 3）一气呵成清空双块。</em></td>
  </tr>
</table>

<a id="branches"></a>
## 🌿 仓库分支结构

| 分支 | 定位与内容 | 训练方法 | 适用场景 |
| :--- | :--- | :--- | :--- |
| **`main`** *（当前）* | 项目总览门户与共享部署底座（`piper_rlt`） | 统一服务 Base / Pi-RLT / DAgger 任意权重 | 多卡推理服务 + AgileX Piper 边端实机运行 |
| [**`pi-rlt`**](https://github.com/LiuAnclouds/Pi05-SFT-Block/tree/pi-rlt) | 完整 Pi-RLT Stage 1 + Stage 2 离线/在线 RL 与真机部署 | 冻结 Pi0.5 + `RLTTokenTransformer` + 8.6 MB Stage 2 Actor-Critic | RTX 3090 本地在线强化学习迭代与快速热更 |
| [**`dagger`**](https://github.com/LiuAnclouds/Pi05-SFT-Block/tree/dagger) | 完整全参数 DAgger SFT 训练、实时监控与真机部署 | Scheme A（纯人工 HG-DAgger）与 Scheme B（50:50 IWR+SiriuS） | 最高真机流畅度与零接管端到端插孔 |

<a id="benchmarks"></a>
## 📊 实测指标与数据概览

<div align="center">
  <img src="assets/benchmark_overview.png" alt="Pi-RLT 与 DAgger 核心指标汇总图" width="96%" />
  <p><em>(a) Stage 2 在人工纠偏验证集上的物理关节误差下降（单位 °，越低越好）；(b) 312 条真机轨迹、159 轮在线 RL 成功率演进；(c) 全参数 DAgger SFT 两套采样池数据构成。</em></p>
</div>

### 两种后训练方案核心对比

| 维度 | 基础 Pi0.5 SFT | Pi-RLT（`pi-rlt` 分支） | HG-DAgger / IWR+SiriuS（`dagger` 分支） |
| :--- | :--- | :--- | :--- |
| **可训练参数** | 3.35B（60 条示范） | Stage 1：746.8M RLT Token；Stage 2：约 2M MLP | 3.35B 全参数微调（`use_rlt=False, is_lora=False`） |
| **训练数据规模** | 60 条示范（`65,401` 帧） | 312 条真机插孔轨迹（`58,995` 条宏步转移） | 377 条混合轨迹（Scheme A `113,065` 帧 / Scheme B `134,729` 帧） |
| **推理去噪步数 / 动作块** | `10` 步 / `50` 步（1.67s） | `[s]` `10` 步 / `50`h &rarr; `[b]`/`[n]` `5` 步或 `10` 步 / `10`h | `10` 步 / `50` 步（1.67s，`stage2_checkpoint: null`） |
| **RTX 3090 延迟（CUDA Graph）** | 约 151 ms（每卡 `9.42 GB` 显存） | 约 134 ms（`5` 步）/ 约 152 ms（`10` 步） | 约 150 ms（每卡 `9.42 GB` 显存） |
| **核心优势** | 抓取与粗接近稳定 | 单卡 3090 即可在线更新（成功率 `80.6% -> 92.9%`，热重载 `137.5 ms`） | 视觉编码器与动作专家联合微调，全流程插孔最干脆流畅 |

## ✨ 核心特性

- **零开销多卡推理与热重载**：多进程隔离管理每张 GPU，开启 `torch.compile(mode="reduce-overhead")`；RTX 3090 上 10 步纯 VLA / DAgger 延迟约 150 ms，支持按请求热切去噪步数及 `piper-rlt-reload` 原子多卡权重热更新（中位耗时 137.5 ms）。
- **安全主从遥操与双摄录盘（`0xFA <-> 0xFC`）**：严格由操作员触发 CAN 模式切换，具备单调时间戳防陈旧缓存、首帧接管姿态差拦截（`<= 15.0°`）、30 Hz 单步关节限幅（`1.5°/步`）及防损坏 PyAV H.264 异步写盘。
- **低耦合工程架构**：严格单向分层 DAG（`config -> common -> {transport, models} -> {server, client}`），无黑盒 `.sh` 脚本，统一分组注释 YAML 配置与全英文分级彩色终端日志（日志走 `stderr`、业务数据走 `stdout`）。
- **两套后训练管线一键切换**：切至 `pi-rlt` 或 `dagger` 分支即可直接复现完整训练、监控、测试与部署流程。

<a id="architecture"></a>
## 🏗️ 系统架构

```mermaid
flowchart LR
    Edge["边端主机 (OrangePi ARM64)<br/>30 Hz Piper 控制 + 双路相机 + Web 控制台"] -->|"MessagePack / WebSocket<br/>(SSH 反向隧道)"| Server["多卡推理服务 (3x RTX 3090)<br/>Base/DAgger Pi0.5 + 可选 Stage 2 RL"]
    Server -->|"50x7 动作块"| Edge
    Edge -->|"30 Hz 轨迹 (Parquet + H.264)"| Post["后训练分支<br/>pi-rlt (Stage 1/2 在线 RL) | dagger (全参数 SFT)"]
    Post -->|"导出权重 / 原子热更新"| Server
```

<a id="installation"></a>
## 📦 安装步骤

运行前提：Linux（Ubuntu 20.04/22.04+）、Python 3.10+、CUDA 12.x（GPU 服务端）、SocketCAN 与双路 V4L2 相机（边端机械臂主机）。

```console
$ git clone https://github.com/LiuAnclouds/Pi05-SFT-Block.git
$ cd Pi05-SFT-Block
$ python3 -m venv .venv
$ source .venv/bin/activate
$ pip install -e ".[server]"   # GPU 推理端安装（边端装 ".[client]"，本地单测装 ".[dev]"）
$ piper-rlt-reload --help
usage: piper-rlt-reload [-h] --checkpoint CHECKPOINT [--url URL] [--timeout TIMEOUT] [--log-level LOG_LEVEL] [--version]
```

> 运行实机推理前，请在 GPU 端安装 OpenPI / RLinf 依赖，并在边端安装 AgileX Piper 机械臂驱动（`piper_sdk` 与相机驱动）。纯 CPU 单元测试仅需 `pip install -e ".[dev]"` 即可直接运行 `pytest`。

<a id="quick-start"></a>
## 🚀 快速上手

### 1. 启动多卡推理服务（GPU 服务端）

按实际权重路径编辑 `configs/server.yaml`（部署基础 Pi0.5 或 DAgger 权重时保持 `stage2_checkpoint: null`；部署 Pi-RLT 时填入 Stage 2 `.pt` 路径）：

```console
$ piper-rlt-server --config configs/server.yaml
10:51:05 | OK       | server     | WARMUP  | cuda:0 | s1(10)=150.1ms | vram=9.42GB | ok=True
10:51:05 | OK       | server     | READY   | ws://127.0.0.1:8010 | workers=3 | steps=s1:10/s2:5 | stage2=none
```

### 2. 启动 AgileX Piper 边端客户端（机械臂端）

先通过 SSH 反向隧道映射端口（`ssh -NT -R 127.0.0.1:8001:127.0.0.1:8010 <edge-host>`），再直接启动客户端：

```console
$ piper-rlt-client --config configs/client.yaml --enable-teacher --auto-align-teacher
19:13:24 | OK       | client     | Web UI ready | http://192.168.1.50:8080
19:13:25 | OK       | client     | Follower enabled (can-l-student) | gripper=0.7mm
19:13:25 | OK       | client     | IDLE    | Ready (saved=0, ok=0, fail=0) | [v] VLA Record (from f0) | [s] Pure Demo (no save) | [b] RL Record | [r] Home | [q] Quit
```

### 3. 原子热重载 Stage 2 权重（可选，Pi-RLT）

```console
$ piper-rlt-reload --checkpoint ./checkpoints/stage2_latest.pt --url ws://127.0.0.1:8010
14:22:01 | INFO     | reload     | Connecting to inference server at ws://127.0.0.1:8010
14:22:01 | OK       | reload     | Reloaded Stage 2 checkpoint (version=12, total_ms=137.5)
{"ok": true, "stage2_version": 12, "total_ms": 137.5, "stage2_ckpt": "./checkpoints/stage2_latest.pt"}
```

### 4. 运行 CPU 单元测试

```console
$ pytest
26 passed in 7.86s
```

## ⚙️ 核心配置速查

### `configs/server.yaml`

| 配置键 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `host` / `port` | `127.0.0.1` / `8010` | WebSocket 监听地址与端口 |
| `devices` | `auto` | 指定 GPU 列表（如 `0,1,2`）或 `auto` 自动选卡 |
| `stage1_checkpoint` | `./checkpoints/stage1_actor` | Base Pi0.5 / DAgger / Pi-RLT Stage 1 权重目录 |
| `norm_stats_path` | `./checkpoints/norm_stats.json` | OpenPI 归一化统计文件路径（全方案共用） |
| `stage2_checkpoint` | `null` | Stage 2 `.pt` 权重路径（设为 `null` 即纯 VLA / DAgger 模式） |
| `stage1_num_steps` | `10` | 纯 VLA / DAgger 去噪步数（`rlt_switch=False`） |
| `stage2_num_steps` | `5` | Stage 2 RL 激活时的去噪步数（`rlt_switch=True`） |
| `exec_horizon` | `10` | Stage 2 RL 每次推理执行的动作步数 |

### `configs/client.yaml`

| 配置键 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `server_url` | `ws://127.0.0.1:8001` | 推理服务 WebSocket 地址 |
| `stage1_num_steps` / `stage1_exec_horizon` | `10` / `50` | 纯 VLA / DAgger 去噪步数与动作块长度（`50` 步 = 1.67s @ 30 Hz） |
| `exec_horizon` | `10` | Stage 2 RL 动作块长度（`10` 步 = 0.33s @ 30 Hz） |
| `max_step_deg` | `1.5` | 自动执行时 30 Hz 单帧关节最大变化限幅（°） |
| `cameras.front` / `cameras.wrist` | `/dev/video0` / `/dev/video2` | 前视与腕部相机设备路径（建议使用 `/dev/v4l/by-id/...`） |

<a id="weights-and-datasets"></a>
## 🤗 Hugging Face 权重与数据集清单

大体积模型权重与原始 LeRobot v2.1 数据归档不提交至 Git，统一整理供上传至 Hugging Face Hub：

### 模型权重

| 权重名 | 对应分支 | 格式 / 精度 | 大小 | 说明 |
| :--- | :--- | :--- | ---: | :--- |
| `base_pi05_29999_bf16` | `main` | BF16 `safetensors` | 6.47 GB | 基础 Pi0.5 SFT（`step 29,999`，60 条人工示范） |
| `rlt_stage1_global_step_5110` | `pi-rlt` | FSDP actor 目录 | 9.25 GB | 冻结 Pi0.5 + 已训 `RLTTokenTransformer`（`z_dim=2048`） |
| `rlt_stage2_online_ep312_5s10h.pt` | `pi-rlt` | PyTorch `.pt` | 7.9 MB | 159 轮真机在线 RL 终版（`5` 步 / `10`h，`tight_10step`） |
| `rlt_stage2_s10_E1_10s10h.pt` | `pi-rlt` | PyTorch `.pt` | 15.8 MB | 312 条离线 RL（`10` 步 / `10`h，`tight_10step`） |
| `rlt_stage2_vla_10s30h_init.pt` | `pi-rlt` | PyTorch `.pt` | 8.6 MB | 离线 RL（`10` 步 / `30`h，`legacy_50step`） |
| `dagger_schemeA_ep{1,2,3}` | `dagger` | 混合原精度 `safetensors` | 6.47 GB / 个 | 经典 HG-DAgger（纯人类数据，**推荐 Ep 3**） |
| `dagger_schemeB_ep{1,2,3}` | `dagger` | 混合原精度 `safetensors` | 6.47 GB / 个 | IWR + SiriuS（50:50 分层采样） |

### 数据集（LeRobot v2.1）

| 数据归档 | 轨迹数 | 总帧数 | 大小 | 用途 |
| :--- | ---: | ---: | ---: | :--- |
| `piper_shape_sorting_combined_openpi_v21.tar` | 60 | 65,401 | 0.97 GB | 基础 SFT 与 Pi-RLT Stage 1 |
| `piper_shape_sorting_dagger_v21.tar`（含 `dagger_source_manifest.json`） | 377 | 177,421 | 5.41 GB | DAgger Scheme A（有效 `113,065` 帧）与 Scheme B（有效 `134,729` 帧） |

## 📄 更新日志与协议

版本演进记录见 [CHANGELOG.md](./CHANGELOG.md)，开源许可见 [LICENSE](./LICENSE)（MIT）。
