<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo_dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/logo_light.svg" />
    <img src="assets/logo_light.svg" alt="Pi05-SFT-Block Pi-RLT Logo" width="400" />
  </picture>

  <p><strong>Pi-RLT 分支（独立强化学习路线）— 基于共享部署底座 <code>piper_deploy/</code>，提供独立的 Stage 1/2 离线与在线 Actor-Critic 训练包 <code>piper_rlt/</code>（与 <code>dagger</code> 分支平行对比）。</strong></p>

  <p>
    <a href="./LICENSE"><img src="https://img.shields.io/badge/license-MIT-2563EB.svg" alt="License" /></a>
    <img src="https://img.shields.io/badge/branch-pi--rlt-16A34A" alt="Branch" />
    <img src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python" />
    <img src="https://img.shields.io/badge/robot-AgileX%20Piper%206--DoF-0F172A" alt="Robot" />
    <a href="./CHANGELOG.md"><img src="https://img.shields.io/badge/release-v1.0.0-16A34A" alt="Release" /></a>
  </p>

  <p>
    <a href="./README.md">English</a> | <strong>简体中文</strong> &nbsp;|&nbsp;
    分支切换：<a href="https://github.com/LiuAnclouds/Pi05-SFT-Block/tree/main"><code>main</code></a> &bull;
    <strong><code>pi-rlt</code></strong> &bull;
    <a href="https://github.com/LiuAnclouds/Pi05-SFT-Block/tree/dagger"><code>dagger</code></a>
  </p>

  <p>
    <a href="#demos">真机演示</a> &bull;
    <a href="#pipeline">训练与部署管线</a> &bull;
    <a href="#experiments">实验结果</a> &bull;
    <a href="#installation">安装步骤</a> &bull;
    <a href="#quick-start">快速上手</a> &bull;
    <a href="#config-reference">配置速查</a> &bull;
    <a href="#weights">权重与数据</a>
  </p>
</div>

---

<a id="demos"></a>
## 🎬 真机演示（使用 Pi-RLT 前后对比）

在毫米级异形积木插孔任务中，基础 Pi0.5 VLA（`ckpt_openpi_29999`）能稳定完成抓取和接近，但容易因轻微旋转角偏差卡在孔沿。**Pi-RLT** 冻结 3.35B Pi0.5 主干权重，仅利用真机人工纠偏轨迹在线训练轻量级 Stage 2 Actor-Critic（约 2M 参数，7.9–15.8 MB `.pt` 权重），在近孔阶段完成精细旋转和下压插入。

### 1. Pi-RLT 完整成功演示（`Stage 1 VLA → Stage 2 RL 10 步 / 10h`）

<div align="center">
  <img src="assets/demo_pirlt_3view_success.webp" alt="Pi-RLT 三视角真机插孔成功（2.5x）" width="96%" />
  <p><em>三视角完整过程（2.5x 倍速）：Stage 1 VLA 抓取并接近（<code>[s]</code>）；近孔切入 Stage 2 RL（<code>[b]</code>）微调姿态顺利入盒。</em></p>
</div>

<details open>
<summary><strong>▶ 查看全部 3 次 Pi-RLT 完整成功演示（Front + Wrist 双视角三连播）</strong></summary>
<div align="center">
  <img src="assets/demo_pirlt_3successes.webp" alt="Pi-RLT 三次完整成功合集" width="96%" />
  <p><em>连续三次从抓取接近到精细插孔的完整轨迹（Stage 1 VLA &rarr; Stage 2 RL）。</em></p>
</div>
</details>

### 2. 基线对照：基础 Pi0.5 VLA 典型失败（接入 Pi-RLT 前）

<div align="center">
  <img src="assets/demo_baseline_3view_fail.webp" alt="基础 Pi0.5 三视角插孔失败（2x）" width="96%" />
  <p><em>基础 Pi0.5 VLA（2x 倍速）：因孔沿角度偏差将积木顶在孔顶面无法落入。</em></p>
</div>

<details>
<summary><strong>▶ 查看全部 3 种基础失败模式（Front + Wrist 双视角三连播，3x）</strong></summary>
<div align="center">
  <img src="assets/demo_baseline_3failures.webp" alt="基础 Pi0.5 三种典型失败合集" width="96%" />
</div>
</details>

<a id="pipeline"></a>
## 🏗️ Pi-RLT 系统架构与两阶段流程

```mermaid
flowchart LR
    Base["基础 Pi0.5 SFT<br/>ckpt_openpi_29999 (冻结)"] -->|"Stage 1 RLinf FSDP<br/>60 条示范, 5,110 步"| S1["Stage 1 Actor<br/>RLTTokenTransformer (z_dim=2048)"]
    S1 -->|"pirlt-extract<br/>多卡无损特征抽取"| Feat["原始物理单位特征包<br/>z_rl (f16) + ref_chunk (deg/mm)"]
    Feat -->|"pirlt-train<br/>E1 tight_10step (8k 步)"| S2Off["Stage 2 离线策略<br/>RLTMLPPolicy (.pt, ~8 MB)"]
    S2Off -->|"在线初始权重"| Online["pirlt-online (GPU 3)<br/>UTD 1.5 + 物理安全门控"]
    Edge["边端主机 (OrangePi)<br/>30 Hz 控制 + 200 Hz 主从示教"] -->|"新录盘轨迹"| Online
    Online -->|"原子 WebSocket 热重载<br/>(中位 137.5 ms)"| Server["piper-serve (3x RTX 3090)<br/>CUDA Graph 10步/5步热切"]
    Server <-->|"MessagePack / WebSocket"| Edge
```

### 核心工程设计

- **冻结主干 + 轻量 Stage 2 残差策略**：Stage 1 保持 `ckpt_openpi_29999` 冻结（`rlt_alpha=0.0`），仅训练 2 层 8 头 `RLTTokenTransformer`（`z_dim=2048`）；Stage 2 在冻结特征上训练有界 `tanh` `RLTMLPPolicy`，采用按训练集 99.5 分位拟合的 `tight_10step` 对称归一化，将人工纠偏关节误差降低 `24.2%`。
- **单请求去噪步数热切**：服务端将单步流匹配去噪编译为 CUDA Graph（`reduce-overhead`），按每次请求的 `rlt_switch` 字段无缝切换纯 VLA（`10` 步 / `50`h）与 Stage 2 RL（`5` 步或 `10` 步 / `10`h），数值漂移 `0.000000`，单卡显存稳定在 `9.42 GB`。
- **带物理安全门控的在线强化学习**：`pirlt-online` 在独立 GPU 上监听新轨迹，执行 UTD `1.5`（单轮 `[160, 640]` Critic 步）与 `0.15 -> 0.50` 新数据采样占比课程，经单步跳变（`<= 4.5°`）与轮间漂移（`<= 3.0°`）双重检验后，中位 `137.5 ms` 完成三卡原子热重载。

<a id="experiments"></a>
## 📊 实验结果（312 条真机轨迹 / 159 轮在线 RL）

### 核心结论

- **物理关节纠偏误差降低 70.2%（`1.846° → 0.551°`）**：采用对称 99.5 分位 `tight_10step` 归一化并将轨迹扩充至 312 条后，验证集人工纠偏 MAE 缩小 **3.3 倍**，同时将单步最大关节跳变稳控在 `2.45°` 以内。
- **159 轮在线 RL 真机收益显著**：总成功率由 **80.6% 提升至 92.9%**，零介入纯自动成功率由 **14.6% 提升至 33.3%**（区段峰值 **42.9%**），人工介入占比由 **51.4% 降至 38.7%**，平均插孔时长从 **14.3 s 缩短至 11.2 s**（安全门控 159/159 全部通过）。
- **低延迟实时部署与原子热重载**：RTX 3090 开启 CUDA Graph 后 `5` 步 RL 为 `133.3 ms`、`10` 步 RL 为 `151.5 ms`（单卡 `9.42 GB` 显存），单请求步数热切漂移 `0.000000`，三卡热重载中位耗时 `137.5 ms`。

### 1. 推理延迟与三卡热重载（`3× RTX 3090`）

| 推理路径 | 去噪步数 | 均值 (ms) | P50 (ms) | P95 (ms) | 说明 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| Stage 1 + Stage 2 RL | 5 | 133.3 | 133.3 | 134.0 | Stage 2 MLP 额外开销仅 `0.6 ms` |
| Stage 1 + Stage 2 RL | 10 | 151.5 | 151.6 | 152.3 | 远低于 10 步动作块 `333 ms` 预算 |
| 交替热切（`10 -> 5`） | 5 / 10 | 134.0 / 151.8 | — | — | `0.000000` 数值漂移，无重编译抖动 |
| 三卡原子 `reload_stage2`（159 轮） | — | — | **137.5** | 197.6 | 区间 `111.2–268.0 ms`，0 丢帧 |

<div align="center">
  <img src="assets/fig1_system_latency.png" alt="RTX 3090 推理延迟与三卡热重载分布" width="94%" />
</div>

### 2. 离线单变量消融与 `5` 步 / `10` 步配对对照

所有离线指标均还原至真实物理单位（`HUM_J` 为人工纠偏帧关节 MAE 单位 `°`，`HUM_G` 单位 `mm`，`HUM_cos` 为方向余弦，`step_max` 为单步最大跳变，90/10 分层切分 `seed=1234`）：

| 实验 | 数据量 | 归一化模式 | 网络结构 | `q_w` | `c_loss` &darr; | `HUM_J` (°) &darr; | `HUM_G` (mm) &darr; | `HUM_cos` &uarr; | `step_max` (°) |
| :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stage 1 参考（冻结） | 144 条 | — | VLA | — | — | 1.846 | 18.49 | +0.193 | 4.52 |
| `E0_baseline` | 144 条 | `legacy_50step` | `rlt_mlp` | 0.10 | 0.03059 | 0.894 | 8.08 | +0.355 | 2.54 |
| **`E1_tight_norm`** | 144 条 | `tight_10step` | `rlt_mlp` | 0.10 | 0.02626 | **0.678** | 7.62 | **+0.429** | **2.44** |
| `E3a_res_q010` | 144 条 | `tight_10step` | `residual_ln` | 0.10 | 0.02131 | 1.130 | 7.38 | +0.326 | 27.47 *（不安全）* |
| **`s5_E1`（5 步，8k）** | 312 条 | `tight_10step` | `rlt_mlp` | 0.10 | 0.00539 | **0.551** | 8.78 | **+0.480** | **2.35** |
| **`s10_E1`（10 步，8k）** | 312 条 | `tight_10step` | `rlt_mlp` | 0.10 | **0.00536** | 0.576 | **8.54** | +0.460 | 2.45 |

<div align="center">
  <img src="assets/fig2_offline_ablations.png" alt="离线 OFAT 消融与滑窗策略对比" width="94%" />
  <img src="assets/fig3_steps5_vs_10_curves.png" alt="312 条数据 5 步 vs 10 步 Stage 2 验证曲线" width="94%" />
</div>

### 3. 159 轮在线 RL 真机演进记录（累计 312 条轨迹）

| 阶段 | 轨迹数 | 总成功率（含人工纠偏） | 零介入纯自动成功率 | 人工介入帧占比 | `[b]` 后平均完成时长 |
| :--- | :---: | ---: | ---: | ---: | ---: |
| 离线基础池（`Ep 000–143`） | 144 | 80.6% (116/144) | 14.6% (21/144) | 51.4% | 14.3 s |
| 在线 RL 阶段（`Ep 144–311`，159 轮） | 168 | **92.9%** (156/168) | **33.3%**（峰值 42.9%） | **38.7%** | **11.2 s** |
| **全量累计** | **312** | **87.2%** (272/312) | **24.7%** (77/312) | **45.3%** | **12.6 s** |

全部 `159/159` 轮在线更新均通过物理门控（`step_max` 保持 `1.98°–2.95°`，轮间漂移 `shift_J` 保持 `0.13°–0.31°`，终值 `Q(Success)/Q(Failure) = 0.382 / 0.101`）。

<div align="center">
  <img src="assets/fig4_online_rl_progression.png" alt="312 条真机轨迹与 159 轮在线 RL 演进图" width="94%" />
</div>

<a id="installation"></a>
## 📦 安装步骤

运行前提：Linux（Ubuntu 20.04/22.04+）、Python 3.10+、CUDA 12.x（GPU 主机）、SocketCAN 与双路 V4L2 相机（边端机械臂主机）。

```console
$ git clone -b pi-rlt https://github.com/LiuAnclouds/Pi05-SFT-Block.git
$ cd Pi05-SFT-Block
$ python3 -m venv .venv
$ source .venv/bin/activate
$ pip install -e ".[server,train]"   # GPU 主机（边端装 ".[client]"，纯 CPU 单测装 ".[dev]"）
$ pirlt-train --version
pirlt-train 1.0.0
```

### 应用 Stage 1 RLinf 适配补丁（用于 Stage 1 训练与加载）

`integrations/rlinf/` 包含注册 `pi05_piper_shape_sorting` 数据配置与 `RLTTokenTransformer` 的 6 个增量文件，直接复制到已安装的 RLinf 目录即可：

```console
$ cp -r integrations/rlinf/rlinf/* /path/to/RLinf/rlinf/
$ cp integrations/rlinf/examples/sft/config/realworld_piper_shape_sorting_rlt_stage1.yaml \
     /path/to/RLinf/examples/sft/config/
```

<a id="quick-start"></a>
## 🚀 快速上手

### 1. 训练 Stage 1 RLT Token Transformer（可选，也可直接下载预训练权重）

```console
$ export PIPER_RLT_BASE_CKPT=/path/to/base_pi05_29999
$ export PIPER_RLT_NORM_STATS=/path/to/norm_stats.json
$ export HF_LEROBOT_HOME=/path/to/datasets
$ python /path/to/RLinf/examples/sft/train_embodied_sft.py \
    --config-path $(pwd)/configs --config-name stage1_rlt
```

### 2. 多卡抽取无损 Stage 1 特征缓存（`4x GPU`）

```console
$ pirlt-extract \
    --data-dir ./collected_data \
    --checkpoint ./checkpoints/rlt_stage1_global_step_5110 \
    --norm-stats ./checkpoints/norm_stats.json \
    --out-file ./runtime/stage2_data/raw_features_312_steps5.pt \
    --gpus 0,1,2,3 --num-steps 5 --exec-horizon 10 --stride 2
14:18:09 | OK       | extract    | Extraction completed in 182.4s -> ./runtime/stage2_data/raw_features_312_steps5.pt (episodes=312, transitions=58995)
```

### 3. 离线训练 Stage 2 RLT-AC（`E1 tight_10step`）

```console
$ pirlt-train --config configs/stage2_offline.yaml
14:21:05 | INFO     | train      | Starting Stage 2 offline training | exp=E1_tight_10step | arch=rlt_mlp | norm=tight_10step | steps=8000
14:21:49 | OK       | train      | Stage 2 offline training complete -> ./runtime/stage2_out/E1_tight_10step/stage2_final.pt
{"checkpoint": "./runtime/stage2_out/E1_tight_10step/stage2_final.pt", "exp_name": "E1_tight_10step"}
```

### 4. 启动多卡推理服务、在线学习进程与边端客户端

```console
# 终端 1（GPU 服务端 — GPU 0,1,2）：多卡推理服务
$ piper-serve --config configs/server.yaml
10:51:05 | OK       | server     | READY   | ws://127.0.0.1:8010 | workers=3 | steps=s1:10/s2:5 | stage2=rlt_stage2_online_ep312_5s10h.pt

# 终端 2（GPU 服务端 — GPU 3）：后台在线 RL 学习进程
$ pirlt-online --config configs/online_learner.yaml
10:52:10 | OK       | online     | ONLINE_LEARNER_READY | gpu=3 | episodes=144 (base=144 online=0) | rounds=0 steps=0

# 终端 3（机械臂边端主机，SSH 隧道建立后）：AgileX Piper 客户端
$ piper-client --config configs/client.yaml --enable-teacher --auto-align-teacher
```

### 5. 运行 CPU 单元测试

```console
$ pytest
32 passed in 36.04s
```

<a id="config-reference"></a>
## ⚙️ 核心配置速查

| 配置文件 | 用途 | 关键锁定参数 |
| :--- | :--- | :--- |
| `configs/stage1_rlt.yaml` | Stage 1 RLinf FSDP 训练 | `max_steps: 5110`, `gbs: 128`, `lr: 1e-4 -> 1e-5`, `rlt_alpha: 0.0`, `rlt_num_layers: 2`, `rlt_num_heads: 8`, `rlt_embed_dim: 2048` |
| `configs/stage2_offline.yaml` | Stage 2 离线 RLT-AC 训练 | `arch: rlt_mlp`, `norm_mode: tight_10step`, `critic_steps: 8000`, `lr: 3e-4`, `gamma: 0.96`, `tau: 0.005`, `q_weight: 0.10`, `bc_weight: 5.0` |
| `configs/online_learner.yaml` | 后台在线 RL 进程 | `lr: 1.5e-4`, `utd_ratio: 1.5`, `min/max_critic_steps: 160/640`, `recent_frac: 0.15 -> 0.50`, `gate_max_step_deg: 4.5`, `gate_max_shift_deg: 3.0` |
| `configs/server.yaml` | 多卡推理服务 | `stage1_num_steps: 10`, `stage2_num_steps: 5`（或 `10`）, `exec_horizon: 10`, `compile_mode: reduce-overhead` |
| `configs/client.yaml` | 边端真机控制器 | `stage1_num_steps: 10`, `stage1_exec_horizon: 50`, `exec_horizon: 10`, `max_step_deg: 1.5`, `30 Hz` |

<a id="weights"></a>
## 🤗 Hugging Face 权重与数据集清单

| 产物名称 | 格式 | 大小 | 说明 |
| :--- | :--- | ---: | :--- |
| `rlt_stage1_global_step_5110` | FSDP actor 目录 | 9.25 GB | 冻结 Pi0.5 + Stage 1 `RLTTokenTransformer`（`z_dim=2048`） |
| `rlt_stage2_online_ep312_5s10h.pt` | PyTorch `.pt` | 7.9 MB | 159 轮在线 RL 终版权重（`5` 步 / `10`h，`tight_10step`） |
| `rlt_stage2_s10_E1_10s10h.pt` | PyTorch `.pt` | 15.8 MB | 312 条全量离线 RL（`10` 步 / `10`h，`tight_10step`，演示权重） |
| `rlt_stage2_vla_10s30h_init.pt` | PyTorch `.pt` | 8.6 MB | 离线 RL（`10` 步 / `30`h，`legacy_50step`） |
| `piper_shape_sorting_combined_openpi_v21.tar` | LeRobot v2.1 | 0.97 GB | 60 条基础示范（`65,401` 帧），用于 Stage 1 训练 |
| `norm_stats.json` | JSON | 1.4 KB | 全流程共享 OpenPI 分位数归一化统计文件 |

## 📄 更新日志与协议

版本演进记录见 [CHANGELOG.md](./CHANGELOG.md)，开源许可见 [LICENSE](./LICENSE)（MIT）。
