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
    <a href="#real-world-story">实机演示</a> &bull;
    <a href="#branches">仓库分支</a> &bull;
    <a href="#results">实验结果</a> &bull;
    <a href="#architecture">系统架构</a> &bull;
    <a href="#installation">安装步骤</a> &bull;
    <a href="#quick-start">快速上手</a> &bull;
    <a href="#weights-and-datasets">权重与数据集</a>
  </p>
</div>

---

<a id="real-world-story"></a>
## 🎬 真机演示：从插孔失败到精准入盒

基础 SFT 版 Pi0.5（`ckpt_openpi_29999`）能够稳定抓起桌面方块，但在毫米级异形插孔阶段容易因轻微偏航角和孔沿误差卡在孔顶面。在同一套 AgileX Piper 6-DoF 机械臂与多卡推理框架下，本仓库完整对比了**两种真机后训练路线**：**Pi-RLT**（冻结主干 + 轻量 Stage 2 在线 RL）与**全参数 HG-DAgger**（3.35B 端到端微调）。

### 1. 待解决问题：基础 Pi0.5 VLA 典型插孔失败（后训练前）

<div align="center">
  <img src="assets/demo_baseline_3view_fail.webp" alt="基础 Pi0.5 三视角插孔失败（2x）" width="96%" />
  <p><em>三视角真机实测（2x 倍速）：基础 Pi0.5（10 步 / 50h）接近木盒后，因姿态偏差将积木顶在孔沿无法落入。</em></p>
</div>

<details open>
<summary><strong>▶ 查看全部 3 种典型基础失败案例（Front + Wrist 双视角三连播，3x）</strong></summary>
<div align="center">
  <img src="assets/demo_baseline_3failures.webp" alt="基础 Pi0.5 三种典型失败合集" width="96%" />
  <p><em>三种高频失败模式：(1) 孔沿偏移落空、(2) 旋转角偏差卡在孔口、(3) 倾斜姿态顶死卡孔。</em></p>
</div>
</details>

### 2. 方案一：Pi-RLT 在线强化学习（[`pi-rlt` 分支](https://github.com/LiuAnclouds/Pi05-SFT-Block/tree/pi-rlt)）

<div align="center">
  <img src="assets/demo_pirlt_3view_success.webp" alt="Pi-RLT 三视角真机插孔成功（2.5x）" width="96%" />
  <p><em>三视角完整过程（2.5x 倍速）：前段 Stage 1 VLA 负责抓取与接近（<code>[s]</code>），近孔切入 Stage 2 RLT-AC（<code>10 步 / 10h</code>）微调姿态完成精准插孔。</em></p>
</div>

<details open>
<summary><strong>▶ 查看全部 3 次 Pi-RLT 完整成功演示（Front + Wrist 双视角三连播）</strong></summary>
<div align="center">
  <img src="assets/demo_pirlt_3successes.webp" alt="Pi-RLT 三次完整成功合集" width="96%" />
  <p><em>连续三次从抓取接近到精细插孔的完整轨迹（Stage 1 VLA &rarr; Stage 2 RL）。</em></p>
</div>
</details>

### 3. 方案二：全参数 HG-DAgger（[`dagger` 分支](https://github.com/LiuAnclouds/Pi05-SFT-Block/tree/dagger)，端到端流畅度最佳）

<div align="center">
  <img src="assets/demo_dagger_3view_demo1.webp" alt="HG-DAgger 方案 A Ep 3 演示 1（2x）" width="96%" />
  <p><em><strong>演示 1（2x 倍速）</strong>：3.35B 全参数 HG-DAgger SFT（方案 A, Ep 3，<code>10 步 / 50h</code>）零人工干预、一气呵成清空双块。</em></p>
</div>

<details open>
<summary><strong>▶ 查看更多 HG-DAgger 三视角实机演示（演示 2 &amp; 演示 3）</strong></summary>
<div align="center">
  <img src="assets/demo_dagger_3view_demo2.webp" alt="HG-DAgger 方案 A Ep 3 演示 2（2.5x）" width="96%" />
  <p><em><strong>演示 2（2.5x 倍速）</strong>：初始位置偏移条件下自主调整姿态完成多块入盒。</em></p>
  <img src="assets/demo_dagger_3view_demo3.webp" alt="HG-DAgger 方案 A Ep 3 演示 3（2x）" width="96%" />
  <p><em><strong>演示 3（2x 倍速）</strong>：桌面随机摆放姿态下零接管单趟抓取并精准插入。</em></p>
</div>
</details>

---

<a id="branches"></a>
## 🌿 仓库分支结构

| 分支 | 定位与内容 | 训练方法 | 适用场景 |
| :--- | :--- | :--- | :--- |
| **`main`** *（当前）* | 项目总览门户与共享部署底座（`piper_rlt`） | 统一服务 Base / Pi-RLT / DAgger 任意权重 | 多卡推理服务 + AgileX Piper 边端实机运行 |
| [**`pi-rlt`**](https://github.com/LiuAnclouds/Pi05-SFT-Block/tree/pi-rlt) | 完整 Pi-RLT Stage 1 + Stage 2 离线/在线 RL 与真机部署 | 冻结 Pi0.5 + `RLTTokenTransformer` + 约 2M Stage 2 Actor-Critic | 消费级单卡（RTX 3090）本地在线 RL 快速迭代 |
| [**`dagger`**](https://github.com/LiuAnclouds/Pi05-SFT-Block/tree/dagger) | 完整全参数 DAgger SFT 训练、实时监控与真机部署 | 方案 A（纯人工 HG-DAgger）与方案 B（50:50 IWR+SiriuS） | 追求最高真机流畅度与零接管端到端插孔 |

---

<a id="results"></a>
## 📊 实验结果

### 核心结论

- **Pi-RLT 将精细插孔物理误差降低 70.2%（精度提升 3.3 倍）**：采用 `tight_10step` 归一化并将真机轨迹从 144 条扩展至 312 条后，人工纠偏验证集物理关节误差 `HUM_J` 从 `1.846°` 降至 **`0.551°`**；159 轮在线 RL 将总成功率从 **80.6% 提升至 92.9%**，零介入纯自动成功率从 **14.6% 提升至 33.3%**（区段峰值 **42.9%**）。
- **纯人类数据显著优于混入自动轨迹（全参数 HG-DAgger）**：在 A100-80GB 上对比 3.35B 全参数微调，**方案 A（纯人类 HG-DAgger）** 每一轮的流匹配 EMA 损失都低于方案 B（Ep 3：`0.00108` vs `0.00118`），且所需更新步数减少 **16%**（`5,301` vs `6,318`），实机动作最流畅干脆。
- **三路线共用同一套低延迟推理底座**：RTX 3090 开启 CUDA Graph 后，Base VLA、3.35B DAgger（`150.1 ms`）、5 步 RL（`133.3 ms`）与 10 步 RL（`151.5 ms`）单卡显存均为 `9.42 GB`，远低于 30 Hz 10 步动作块 `333 ms` 预算，三卡原子热重载中位耗时 `137.5 ms`。

<div align="center">
  <img src="assets/benchmark_overview.png" alt="四合一核心定量实验结果图" width="100%" />
  <p><em>(a) Pi-RLT Stage 2 物理关节误差下降（-70.2%）；(b) 312 条轨迹、159 轮在线 RL 真机成功率演进；(c) 全参数 DAgger 在 A100 上的实测收敛曲线（方案 A 全面优于方案 B）；(d) RTX 3090 推理与三卡热重载耗时对比 333 ms 实时预算。</em></p>
</div>

### 1. 三路线端到端对比

| 路线 | 可训练参数 | 训练数据 | RTX 3090 推理开销 | 核心定量收益与真机表现 |
| :--- | :--- | :--- | :--- | :--- |
| **基础 Pi0.5 SFT** | 3.35B *（冻结）* | 60 条示范（`65.4k` 帧） | `10 步 / 50h` &bull; `151.3 ms` | 抓取与粗接近稳定；毫米级异形孔沿易卡住 |
| **Pi-RLT**（[`pi-rlt`](https://github.com/LiuAnclouds/Pi05-SFT-Block/tree/pi-rlt)） | Stage 1：`746.8M`<br/>Stage 2：约 `2M` MLP | 312 条插孔轨迹<br/>（`58,995` 条转移） | `[s]` `10s/50h` &rarr; `[b]` `5s` 或 `10s/10h`<br/>`133.3–151.5 ms`（热更 `137.5 ms`） | **`HUM_J` `1.846° → 0.551°`（-70.2%）**；在线成功率 **`80.6% → 92.9%`**，纯自动峰值 **`42.9%`** |
| **HG-DAgger**（[`dagger`](https://github.com/LiuAnclouds/Pi05-SFT-Block/tree/dagger)） | **3.35B 全参数**<br/>（`use_rlt=False`） | 377 条 &rarr; `113.1k` 纯人类 *（方案 A）* | `10 步 / 50h`（`stage2: null`）<br/>`150.1 ms`（`9.42 GB` 显存） | **Ep 3 EMA 损失 `0.00108`**（`5,301` 步）；单趟零接管抓取插孔最流畅 |

### 2. 全参数 DAgger A100 实测收敛记录（`gbs=64`）

| 方案 | 有效帧池 | Epoch 1（`loss_ema` / 步数） | Epoch 2（`loss_ema` / 步数） | Epoch 3（`loss_ema` / 步数） | 真机综合评价 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **方案 A — HG-DAgger *（纯人类）*** | `113,065` | `0.00177`（`1,767`） | `0.00133`（`3,534`） | **`0.00108`**（`5,301`） | **最佳** — 姿态修正干脆，零接管流畅入盒 |
| **方案 B — IWR + SiriuS *（50:50）*** | `134,729` | `0.00198`（`2,106`） | `0.00138`（`4,212`） | `0.00118`（`6,318`） | 稳定可用，收敛稍慢、精细果断度略弱于方案 A |

### 3. Pi-RLT 真机在线 RL 演进汇总（312 条轨迹 / 159 轮）

| 阶段 | 轨迹数 | 总成功率（含人工纠偏） | 零介入纯自动成功率 | 人工介入帧占比 | `[b]` 后平均完成时长 |
| :--- | :---: | ---: | ---: | ---: | ---: |
| 离线基础池（`Ep 000–143`） | 144 | 80.6% (116/144) | 14.6% (21/144) | 51.4% | 14.3 s |
| 在线 RL 阶段（`Ep 144–311`，159 轮） | 168 | **92.9%** (156/168) | **33.3%** *（峰值 42.9%）* | **38.7%** | **11.2 s** |

---

## ✨ 核心特性

- **统一多卡低延迟服务与热重载**：一套服务端即可部署 Base Pi0.5、3.35B 全参数 DAgger（RTX 3090 约 `150 ms`）与 Stage 2 Pi-RLT（`5` 步约 `134 ms` / `10` 步约 `152 ms`），支持按请求热切去噪步数及 `137.5 ms` 三卡原子热重载。
- **低耦合可移植工程结构**：严格单向分层包结构（`config -> common -> {transport, models} -> {server, client}`），无黑盒 `.sh` 脚本，统一分组注释 YAML 配置与规范英文终端日志。
- **两套完整后训练代码独立维护**：切至 `pi-rlt` 分支可在消费级 3090 上复现两阶段在线 RL；切至 `dagger` 分支可直接复现全参数 HG-DAgger / IWR+SiriuS 微调与实时终端监控。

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

> 运行实机推理前，请在 GPU 端安装 OpenPI / RLinf 依赖，并在边端安装 AgileX Piper 机械臂驱动（`piper_sdk`）。纯 CPU 单元测试仅需 `pip install -e ".[dev]"` 即可直接运行 `pytest`。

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
19:13:25 | OK       | client     | IDLE    | Ready (saved=0, ok=0, fail=0) | [v] VLA Record | [s] Pure Demo | [b] RL Record | [r] Home | [q] Quit
```

### 3. 原子热重载 Stage 2 权重（可选，Pi-RLT）

```console
$ piper-rlt-reload --checkpoint ./checkpoints/stage2_latest.pt --url ws://127.0.0.1:8010
14:22:01 | OK       | reload     | Reloaded Stage 2 checkpoint (version=12, total_ms=137.5)
{"ok": true, "stage2_version": 12, "total_ms": 137.5, "stage2_ckpt": "./checkpoints/stage2_latest.pt"}
```

### 4. 运行 CPU 单元测试

```console
$ pytest
26 passed in 8.90s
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
| `stage1_num_steps` / `stage2_num_steps` | `10` / `5` | 纯 VLA / DAgger 与 Stage 2 RL 的去噪步数 |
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

| 产物名称 | 对应分支 | 格式 | 大小 | 说明 |
| :--- | :---: | :--- | ---: | :--- |
| `base_pi05_29999_bf16` | `main` | BF16 `safetensors` | 6.47 GB | 基础 Pi0.5 SFT（`step 29,999`，60 条人工示范） |
| `rlt_stage1_global_step_5110` | `pi-rlt` | FSDP actor 目录 | 9.25 GB | 冻结 Pi0.5 + Stage 1 `RLTTokenTransformer`（`z_dim=2048`） |
| `rlt_stage2_online_ep312_5s10h.pt` | `pi-rlt` | PyTorch `.pt` | 7.9 MB | 159 轮真机在线 RL 终版（`5` 步 / `10`h，`tight_10step`） |
| `rlt_stage2_s10_E1_10s10h.pt` | `pi-rlt` | PyTorch `.pt` | 15.8 MB | 312 条离线 RL（`10` 步 / `10`h，`tight_10step`，演示权重） |
| `rlt_stage2_vla_10s30h_init.pt` | `pi-rlt` | PyTorch `.pt` | 8.6 MB | 离线 RL（`10` 步 / `30`h，`legacy_50step`） |
| **`dagger_schemeA_ep{1,2,3}`** | `dagger` | 原精度 `safetensors` | 6.47 GB / 个 | 经典 HG-DAgger（纯人类数据，**推荐 Ep 3**） |
| `dagger_schemeB_ep{1,2,3}` | `dagger` | 原精度 `safetensors` | 6.47 GB / 个 | IWR + SiriuS（50:50 分层采样） |
| `piper_shape_sorting_combined_openpi_v21.tar` | `pi-rlt` | LeRobot v2.1 | 0.97 GB | 60 条基础示范（`65,401` 帧） |
| `piper_shape_sorting_dagger_v21.tar` | `dagger` | LeRobot v2.1 | 5.41 GB | 377 条混合轨迹（`177,421` 帧）+ `dagger_source_manifest.json` |

## 📄 更新日志与协议

版本演进记录见 [CHANGELOG.md](./CHANGELOG.md)，开源许可见 [LICENSE](./LICENSE)（MIT）。
