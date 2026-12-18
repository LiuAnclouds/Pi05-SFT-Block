<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo_dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/logo_light.svg" />
    <img src="assets/logo_light.svg" alt="Pi05-SFT-Block Logo" width="400" />
  </picture>

  <p><strong>面向 AgileX Piper 方块插孔任务，横向对比两种独立的 Pi0.5 真机后训练方法（Pi-RLT 在线强化学习 vs 全参数 HG-DAgger），并共用统一的多卡部署底座（<code>piper_deploy</code>）。</strong></p>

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
    <a href="#branches">仓库结构</a> &bull;
    <a href="#results">实验结果</a> &bull;
    <a href="#architecture">并行架构</a> &bull;
    <a href="#installation">安装步骤</a> &bull;
    <a href="#quick-start">快速上手</a> &bull;
    <a href="#weights-and-datasets">权重与数据集</a>
  </p>
</div>

---

<a id="real-world-story"></a>
## 🎬 真机演示：两种独立方法解决基础 VLA 插孔失败

以**同一个基础 Pi0.5 SFT 权重（`ckpt_openpi_29999`）**为起点，机械臂能够稳定抓起桌面方块，但在毫米级异形孔位阶段常因轻微偏航角和孔沿误差卡在孔顶面。为了解决这一共同问题，我们在同一套 AgileX Piper 6-DoF 机械臂上**独立实现并横向对比了两种并行的后训练方法**（二者彼此独立，不存在先后依赖关系）：

- **独立方法 A — Pi-RLT（[`pi-rlt` 分支](https://github.com/LiuAnclouds/Pi05-SFT-Block/tree/pi-rlt)）**：冻结 `ckpt_openpi_29999` 主干，在 RTX 3090 上在线训练轻量级 Stage 2 Actor-Critic 强化学习策略。
- **独立方法 B — 全参数 HG-DAgger（[`dagger` 分支](https://github.com/LiuAnclouds/Pi05-SFT-Block/tree/dagger)）**：直接从 `ckpt_openpi_29999` 解冻全部 3.35B 参数，在严格 `H=50` 纯人类纠偏数据上执行端到端监督微调。

### 共同起点问题：基础 Pi0.5 VLA（`ckpt_openpi_29999`）典型插孔失败

<div align="center">
  <img src="assets/demo_baseline_3view_fail.webp" alt="基础 Pi0.5 三视角插孔失败（2x）" width="96%" />
  <p><em>三视角真机实测（2x 倍速）：基础 Pi0.5（10 步 / 50h）能够抓取并接近木盒，但因孔沿姿态偏差卡在孔口无法落入。</em></p>
</div>

<details open>
<summary><strong>▶ 查看全部 3 种基础模型典型失败模式（Front + Wrist 双视角三连播，3x）</strong></summary>
<div align="center">
  <img src="assets/demo_baseline_3failures.webp" alt="基础 Pi0.5 三种典型失败合集" width="96%" />
  <p><em>基础模型的三种高频失败：(1) 孔沿偏移落空、(2) 旋转角偏差卡在孔口、(3) 倾斜姿态顶死卡孔。</em></p>
</div>
</details>

### 独立方法 A：Pi-RLT 在线强化学习（[`pi-rlt` 分支](https://github.com/LiuAnclouds/Pi05-SFT-Block/tree/pi-rlt)）

<div align="center">
  <img src="assets/demo_pirlt_3view_success.webp" alt="Pi-RLT 三视角真机插孔成功（2.5x）" width="96%" />
  <p><em>三视角完整过程（2.5x 倍速）：冻结 Stage 1 VLA 负责抓取与接近（<code>[s]</code>），近孔切入 Stage 2 RLT-AC（<code>10 步 / 10h</code>）微调姿态完成精准插孔。</em></p>
</div>

<details open>
<summary><strong>▶ 查看全部 3 次 Pi-RLT 完整成功演示（Front + Wrist 双视角三连播）</strong></summary>
<div align="center">
  <img src="assets/demo_pirlt_3successes.webp" alt="Pi-RLT 三次完整成功合集" width="96%" />
  <p><em>三次完整轨迹（Stage 1 VLA 接近 &rarr; Stage 2 RL 精细插孔）。</em></p>
</div>
</details>

### 独立方法 B：全参数 HG-DAgger（[`dagger` 分支](https://github.com/LiuAnclouds/Pi05-SFT-Block/tree/dagger)）

<div align="center">
  <img src="assets/demo_dagger_3view_demo1.webp" alt="HG-DAgger 方案 A Ep 3 演示 1（2x）" width="96%" />
  <p><em><strong>演示 1（2x 倍速）</strong>：直接从 <code>ckpt_openpi_29999</code> 全参数微调的 3.35B HG-DAgger（方案 A, Ep 3，<code>10 步 / 50h</code>）零人工干预清空双块。</em></p>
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
## 🌿 仓库结构与分支划分

公共部署底座与两种独立训练方法严格解耦，所有依赖均保持单向清晰：

| 分支 | 包含目录 | 定位与职责 | 适用场景 |
| :--- | :--- | :--- | :--- |
| **`main`** *（当前）* | `piper_deploy/` | 算法中立的多卡推理与边端部署底座、两方法横向效果对比 | 统一部署 Base Pi0.5 / Pi-RLT / HG-DAgger 任意权重 |
| [**`pi-rlt`**](https://github.com/LiuAnclouds/Pi05-SFT-Block/tree/pi-rlt) | `piper_deploy/` + `piper_rlt/` | 独立的 Pi-RLT Stage 1 + Stage 2 离线/在线 RL 训练与配置 | 消费级单卡（RTX 3090）本地在线 RL 快速迭代 |
| [**`dagger`**](https://github.com/LiuAnclouds/Pi05-SFT-Block/tree/dagger) | `piper_deploy/` + `piper_dagger/` | 独立的全参数 HG-DAgger / IWR+SiriuS 微调代码与实时看板 | A100 全参数微调，追求最高端到端真机流畅度 |

---

<a id="results"></a>
## 📊 实验结果

### 核心结论

- **独立方法 A（Pi-RLT）**：采用 `tight_10step` 归一化并将真机轨迹从 144 条扩展至 312 条后，人工纠偏验证集物理关节误差 `HUM_J` 从 `1.846°` 降至 **`0.551°`（降低 70.2%，精度提升 3.3 倍）**；159 轮在线 RL 将总成功率从 **80.6% 提升至 92.9%**，零介入纯自动成功率从 **14.6% 提升至 33.3%**（区段峰值 **42.9%**）。
- **独立方法 B（全参数 HG-DAgger）**：直接从 `ckpt_openpi_29999` 在 A100-80GB 上做 3.35B 全参数微调，**方案 A（100% 纯人类）** 每一轮的流匹配 EMA 损失均低于 **方案 B（50:50 混合自动）**（Ep 3：`0.00108` vs `0.00118`），所需更新步数少 **16%**（`5,301` vs `6,318`），实机单趟动作最干脆流畅。
- **共享低延迟部署底座（`piper_deploy`）**：RTX 3090 开启 CUDA Graph 后，Base VLA（`151.3 ms`）、全参数 DAgger（`150.1 ms`）、5 步 Pi-RLT（`133.3 ms`）与 10 步 Pi-RLT（`151.5 ms`）单卡显存均为 `9.42 GB`，远低于 30 Hz 10 步动作块 `333 ms` 预算，三卡原子热重载中位耗时 `137.5 ms`。

<div align="center">
  <img src="assets/benchmark_overview.png" alt="四合一核心定量实验结果图" width="100%" />
  <p><em>(a) Pi-RLT Stage 2 物理关节误差下降（-70.2%）；(b) 312 条轨迹、159 轮在线 RL 真机成功率演进；(c) 全参数 DAgger 在 A100 上的实测收敛曲线（方案 A 全面优于方案 B）；(d) 共享部署底座在 RTX 3090 上的推理与热重载耗时。</em></p>
</div>

### 1. 两种独立后训练方法横向对比

| 方法 | 初始底座 | 可训练参数 | 训练数据 | RTX 3090 推理耗时 | 实测定量收益与真机表现 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **基础 Pi0.5 SFT** | — | 3.35B *（冻结）* | 60 条示范（`65.4k` 帧） | `10 步 / 50h` &bull; `151.3 ms` | 抓取与接近稳定；毫米级孔沿易卡死 |
| **方法 A：Pi-RLT**（[`pi-rlt`](https://github.com/LiuAnclouds/Pi05-SFT-Block/tree/pi-rlt)） | `ckpt_openpi_29999` | Stage 1：`746.8M`<br/>Stage 2：约 `2M` MLP | 312 条插孔轨迹<br/>（`58,995` 条转移） | `[s]` `10s/50h` &rarr; `[b]` `5s`/`10s` `10h`<br/>`133.3–151.5 ms`（热更 `137.5 ms`） | **`HUM_J` `1.846° → 0.551°`（-70.2%）**；在线成功率 **`80.6% → 92.9%`**，纯自动峰值 **`42.9%`** |
| **方法 B：HG-DAgger**（[`dagger`](https://github.com/LiuAnclouds/Pi05-SFT-Block/tree/dagger)） | `ckpt_openpi_29999` | **3.35B 全参数**<br/>（`use_rlt=False`） | 377 条 &rarr; `113.1k` 纯人类 *（方案 A）* | `10 步 / 50h`（`stage2: null`）<br/>`150.1 ms`（`9.42 GB` 显存） | **Ep 3 EMA 损失 `0.00108`**（`5,301` 步）；单趟零接管抓取插孔最流畅 |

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

<a id="architecture"></a>
## 🏗️ 并行研究架构与共享部署底座（`piper_deploy`）

两种独立方法均从同一个基础模型 `ckpt_openpi_29999` 平行出发，最终统一接入算法中立的 `piper_deploy` 部署运行时：

```mermaid
flowchart TD
    Base["基础 Pi0.5 SFT<br/>ckpt_openpi_29999 (共同起点)"]
    Base -->|"独立方法 A<br/>(pi-rlt 分支 · piper_rlt/)"| RLT["Pi-RLT 在线强化学习<br/>冻结主干 + Stage 1/2 Actor-Critic<br/>RTX 3090 即可训练"]
    Base -->|"独立方法 B<br/>(dagger 分支 · piper_dagger/)"| DAG["全参数 HG-DAgger 微调<br/>3.35B 全参数 SFT (方案 A / B)<br/>A100-80GB 训练"]
    RLT --> Deploy["共享部署底座 (piper_deploy/)<br/>多卡 CUDA-Graph 推理 (piper-serve)<br/>AgileX Piper 30 Hz 边端客户端 (piper-client)"]
    DAG --> Deploy
```

<a id="installation"></a>
## 📦 安装步骤

运行前提：Linux（Ubuntu 20.04/22.04+）、Python 3.10+、CUDA 12.x（GPU 服务端）、SocketCAN 与双路 V4L2 相机（边端机械臂主机）。

```console
$ git clone https://github.com/LiuAnclouds/Pi05-SFT-Block.git
$ cd Pi05-SFT-Block
$ python3 -m venv .venv
$ source .venv/bin/activate
$ pip install -e ".[server]"   # GPU 推理端（边端装 ".[client]"，本地单测装 ".[dev]"）
$ piper-reload --help
usage: piper-reload [-h] --checkpoint CHECKPOINT [--url URL] [--timeout TIMEOUT] [--log-level LOG_LEVEL] [--version]
```

> 运行 GPU 实机推理前，将仓库内置的 5 个 OpenPI Piper 注册文件复制到已安装的 RLinf 源码目录（`cp -r integrations/rlinf/rlinf/* /path/to/RLinf/rlinf/`）。纯 CPU 单元测试仅需 `pip install -e ".[dev]"` 即可直接运行 `pytest`。

<a id="quick-start"></a>
## 🚀 快速上手

### 1. 启动共享多卡推理服务（`piper-serve`）

按实际权重路径编辑 `configs/server.yaml`（部署基础 Pi0.5 或 HG-DAgger 时保持 `stage2_checkpoint: null`；部署 Pi-RLT 时填入 Stage 2 `.pt` 路径）：

```console
$ piper-serve --config configs/server.yaml
10:51:05 | OK       | server     | WARMUP  | cuda:0 | s1(10)=150.1ms | vram=9.42GB | ok=True
10:51:05 | OK       | server     | READY   | ws://127.0.0.1:8010 | workers=3 | steps=s1:10/s2:5 | stage2=none
```

### 2. 启动 AgileX Piper 边端客户端（`piper-client`）

先通过 SSH 反向隧道映射端口（`ssh -NT -R 127.0.0.1:8001:127.0.0.1:8010 <edge-host>`），再直接启动客户端：

```console
$ piper-client --config configs/client.yaml --enable-teacher --auto-align-teacher
19:13:24 | OK       | client     | Web UI ready | http://192.168.1.50:8080
19:13:25 | OK       | client     | IDLE    | Ready (saved=0, ok=0, fail=0) | [v] VLA Record | [s] Pure Demo | [b] RL Record | [r] Home | [q] Quit
```

### 3. 原子热重载残差 RL 权重（`piper-reload`，仅 Pi-RLT 可选）

```console
$ piper-reload --checkpoint ./checkpoints/stage2_latest.pt --url ws://127.0.0.1:8010
14:22:01 | OK       | reload     | Reloaded Stage 2 checkpoint (version=12, total_ms=137.5)
{"ok": true, "stage2_version": 12, "total_ms": 137.5, "stage2_ckpt": "./checkpoints/stage2_latest.pt"}
```

### 4. 运行 CPU 单元测试

```console
$ pytest
26 passed in 7.0s
```

## ⚙️ 核心配置速查

### `configs/server.yaml`

| 配置键 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `host` / `port` | `127.0.0.1` / `8010` | WebSocket 监听地址与端口 |
| `devices` | `auto` | 指定 GPU 列表（如 `0,1,2`）或 `auto` 自动选卡 |
| `stage1_checkpoint` | `./checkpoints/stage1_actor` | Base Pi0.5 / HG-DAgger / Pi-RLT Stage 1 权重目录 |
| `norm_stats_path` | `./checkpoints/norm_stats.json` | OpenPI 归一化统计文件路径（全方案共用） |
| `stage2_checkpoint` | `null` | 可选 Stage 2 `.pt` 权重路径（设为 `null` 即纯 VLA / DAgger 模式） |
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
| `base_pi05_29999_bf16` | `main` | BF16 `safetensors` | 6.47 GB | 共同起点的基础 Pi0.5 SFT（`step 29,999`，60 条人工示范） |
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
