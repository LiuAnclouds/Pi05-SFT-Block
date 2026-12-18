"""Multi-GPU lossless Stage 1 feature extractor producing ``stage2_raw_deg_mm_v2`` bundles."""
from __future__ import annotations

import argparse
import json
import logging
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
from typing import Any

import cv2
import numpy as np
import torch

from piper_rlt import __version__
from piper_deploy.common.logging_utils import log_ok, setup_logging
from piper_deploy.models.stage1 import load_stage1_vla
from piper_rlt.dataset import build_raw_transitions, read_jpg_rgb, read_selected_video_frames

logger = logging.getLogger("piper_rlt.extract")


@torch.no_grad()
def extract_batch_raw(
    model: Any,
    preprocess_observation: Any,
    fronts: list[np.ndarray],
    wrists: list[np.ndarray],
    states: np.ndarray,
    prompt: str,
    *,
    num_steps: int,
    exec_horizon: int,
    seeds: list[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Extract Stage 1 embeddings ``z_rl`` and unclipped physical reference chunks for a batch.

    Uses deterministic per-frame RNG seeds ``10000 + ep_idx * 100000 + frame_idx``
    so paired comparisons (e.g., ``num_steps=5`` vs ``num_steps=10``) share identical
    initial Gaussian noise ``x_t`` on every frame.

    Args:
        model: Frozen Stage 1 OpenPI model on ``cuda:0``.
        preprocess_observation: OpenPI observation preprocessor function.
        fronts: Batch of RGB uint8 front images.
        wrists: Batch of RGB uint8 wrist images.
        states: Physical proprioception batch ``[B, 7]`` (6 deg + 1 mm).
        prompt: Language task instruction.
        num_steps: Number of flow-matching Euler denoising steps.
        exec_horizon: Action chunk length to slice from the 50-step output.
        seeds: Deterministic per-frame RNG seeds of length ``B``.

    Returns:
        Tuple ``(z_rl_f16 [B, 2048], ref_chunk_deg_mm_f32 [B, exec_horizon, 7])``.
    """
    bsz = len(fronts)
    env_obs = {
        "main_images": torch.from_numpy(np.stack(fronts, axis=0)),
        "wrist_images": torch.from_numpy(np.stack(wrists, axis=0)),
        "states": torch.from_numpy(np.asarray(states, dtype=np.float32)),
        "task_descriptions": [prompt] * bsz,
    }
    observation = model.env_obs_to_observation(env_obs)
    prepared_obs = preprocess_observation(observation, train=False)

    prefix_output, prefix_mask, kv_cache = model.build_prefix_cache(prepared_obs)
    z_rl = model._encode_stage2_z(prefix_output, prefix_mask, prepared_obs.tokenized_prompt).to(dtype=torch.float32)

    noise_list = []
    for seed in seeds:
        gen = torch.Generator(device="cuda:0")
        gen.manual_seed(int(seed))
        noise_list.append(torch.randn(1, model.action_horizon, model.action_dim, device="cuda:0", generator=gen))
    x_t = torch.cat(noise_list, dim=0)

    dt = -1.0 / float(num_steps)
    for step_i in range(int(num_steps)):
        t_tensor = torch.full((bsz,), float(1.0 + step_i * dt), device="cuda:0", dtype=torch.float32)
        v_t = model.velocity_from_suffix(model.run_suffix(prepared_obs, x_t, t_tensor, kv_cache, prefix_mask))
        x_t = x_t + dt * v_t

    ref_chunk = model.output_transform({"actions": x_t, "state": observation.state})["actions"]
    z_np = z_rl.detach().cpu().to(torch.float16).numpy().copy()
    ref_np = ref_chunk[:, :exec_horizon, :7].detach().cpu().to(torch.float32).numpy().copy()
    return z_np, ref_np


def extract_single_episode(
    model: Any,
    preprocess_observation: Any,
    ep_dir: Path,
    *,
    stride: int = 2,
    exec_horizon: int = 10,
    num_steps: int = 5,
    batch_size: int = 24,
    max_side: int = 224,
) -> dict[str, Any]:
    """Extract lossless raw-unit features and RL transitions for a single episode directory.

    Args:
        model: Frozen Stage 1 VLA on ``cuda:0``.
        preprocess_observation: OpenPI observation preprocessor.
        ep_dir: Episode folder containing ``meta.json``, ``data.parquet``, MP4s, and snapshots.
        stride: Frame sampling stride.
        exec_horizon: Macro-step horizon.
        num_steps: Flow-matching denoising steps.
        batch_size: GPU extraction batch size.
        max_side: RGB image resize bound in pixels.

    Returns:
        Dictionary adhering to ``stage2_raw_deg_mm_v2`` episode schema.
    """
    info = build_raw_transitions(ep_dir, stride=stride, exec_horizon=exec_horizon)
    ep_idx = info["episode_index"]
    obs_indices = info["obs_indices"]
    n = info["num_frames"]

    f_map = read_selected_video_frames(ep_dir / "front.mp4", obs_indices, max_side)
    w_map = read_selected_video_frames(ep_dir / "wrist.mp4", obs_indices, max_side)
    fin_f = read_jpg_rgb(ep_dir / "final_front.jpg", max_side)
    fin_w = read_jpg_rgb(ep_dir / "final_wrist.jpg", max_side)

    all_fronts = [f_map[i] for i in obs_indices] + [fin_f]
    all_wrists = [w_map[i] for i in obs_indices] + [fin_w]
    all_states = info["proprio_deg_mm"]
    all_seeds = [10000 + ep_idx * 100000 + i for i in obs_indices] + [10000 + ep_idx * 100000 + n]

    z_chunks, r_chunks = [], []
    for b0 in range(0, len(all_fronts), batch_size):
        b1 = min(len(all_fronts), b0 + batch_size)
        zb, rb = extract_batch_raw(
            model,
            preprocess_observation,
            all_fronts[b0:b1],
            all_wrists[b0:b1],
            all_states[b0:b1],
            info["prompt"],
            num_steps=num_steps,
            exec_horizon=exec_horizon,
            seeds=all_seeds[b0:b1],
        )
        z_chunks.append(zb)
        r_chunks.append(rb)

    return {
        "episode_index": ep_idx,
        "success": info["success"],
        "prompt": info["prompt"],
        "z_rl": torch.from_numpy(np.concatenate(z_chunks, axis=0)),
        "proprio_deg_mm": torch.from_numpy(all_states),
        "ref_chunk_deg_mm": torch.from_numpy(np.concatenate(r_chunks, axis=0)),
        "curr_pos": torch.from_numpy(info["curr_pos"]),
        "next_pos": torch.from_numpy(info["next_pos"]),
        "actions_deg_mm": torch.from_numpy(info["actions_deg_mm"]),
        "intervene_flags": torch.from_numpy(info["intervene_flags"]),
        "rewards": torch.from_numpy(info["rewards"]),
        "dones": torch.from_numpy(info["dones"]),
        "terminations": torch.from_numpy(info["terminations"]),
        "truncations": torch.from_numpy(info["truncations"]),
    }


def _extract_worker(phys_gpu: int, ep_paths: list[str], cfg: dict[str, Any], out_shard: str, queue: Any) -> None:
    """Isolated per-GPU extraction worker process."""
    os.environ["CUDA_VISIBLE_DEVICES"] = str(phys_gpu)
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    try:
        from rlinf.models.embodiment.openpi.modules.model import preprocess_observation

        model = load_stage1_vla(
            cfg["checkpoint"],
            cfg["norm_stats"],
            config_name=cfg["config_name"],
            num_steps=cfg["num_steps"],
            device="cuda:0",
            use_compile=False,
        )
        episodes = []
        t_start = time.monotonic()
        done_obs = 0
        for idx, ep_str in enumerate(ep_paths, 1):
            ep_d = extract_single_episode(
                model,
                preprocess_observation,
                Path(ep_str),
                stride=cfg["stride"],
                exec_horizon=cfg["exec_horizon"],
                num_steps=cfg["num_steps"],
                batch_size=cfg["batch_size"],
                max_side=cfg["max_side"],
            )
            episodes.append(ep_d)
            done_obs += int(ep_d["z_rl"].shape[0])
            fps = done_obs / max(time.monotonic() - t_start, 1e-3)
            logger.info(
                "GPU %d | ep %02d/%d (%s) | obs=%d | %.1f frames/s",
                phys_gpu,
                idx,
                len(ep_paths),
                Path(ep_str).name[:14],
                int(ep_d["z_rl"].shape[0]),
                fps,
            )
        torch.save({"episodes": episodes}, out_shard)
        queue.put({"ok": True, "gpu": phys_gpu, "shard": out_shard})
    except Exception:
        import traceback

        queue.put({"ok": False, "gpu": phys_gpu, "error": traceback.format_exc()})


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint (``pirlt-extract``) for balanced multi-GPU feature extraction.

    Args:
        argv: Optional explicit CLI argument list.
    """
    p = argparse.ArgumentParser(description="Multi-GPU lossless Stage 1 feature extractor.")
    p.add_argument("--data-dir", type=Path, required=True, help="Dataset directory containing episodes/.")
    p.add_argument("--checkpoint", type=Path, required=True, help="Frozen Stage 1 actor checkpoint.")
    p.add_argument("--norm-stats", type=Path, required=True, help="OpenPI norm_stats.json path.")
    p.add_argument("--out-file", type=Path, required=True, help="Output .pt feature bundle path.")
    p.add_argument("--config-name", default="pi05_piper_shape_sorting")
    p.add_argument("--gpus", default="0,1,2,3")
    p.add_argument("--stride", type=int, default=2)
    p.add_argument("--exec-horizon", type=int, default=10)
    p.add_argument("--num-steps", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=24)
    p.add_argument("--max-side", type=int, default=224)
    p.add_argument("--log-level", default="INFO", help="Console log level: DEBUG | INFO | WARNING | ERROR.")
    p.add_argument("--version", action="version", version=f"pirlt-extract {__version__}")
    args = p.parse_args(argv)
    try:
        setup_logging(args.log_level)
    except ValueError as exc:
        p.error(str(exc))

    ep_paths = sorted(x for x in (args.data_dir / "episodes").iterdir() if x.is_dir() and x.name.startswith("episode_"))
    gpus = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]

    # Greedy Longest-Processing-Time-First load balancing across GPUs
    sizes = sorted(
        [(int(json.loads((ep / "meta.json").read_text(encoding="utf-8"))["num_frames"]), str(ep)) for ep in ep_paths],
        reverse=True,
    )
    buckets: list[list[str]] = [[] for _ in gpus]
    loads = [0] * len(gpus)
    for n_f, ep_str in sizes:
        b = min(range(len(gpus)), key=lambda i: loads[i])
        buckets[b].append(ep_str)
        loads[b] += n_f

    tmp_dir = args.out_file.parent / f".extract_shards_{int(time.time())}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "checkpoint": str(args.checkpoint),
        "norm_stats": str(args.norm_stats),
        "config_name": args.config_name,
        "stride": args.stride,
        "exec_horizon": args.exec_horizon,
        "num_steps": args.num_steps,
        "batch_size": args.batch_size,
        "max_side": args.max_side,
    }
    ctx = mp.get_context("spawn")
    q: Any = ctx.Queue()
    procs = []
    t0 = time.monotonic()
    for rank, gpu_id in enumerate(gpus):
        shard = str(tmp_dir / f"shard_gpu{gpu_id}.pt")
        pr = ctx.Process(target=_extract_worker, args=(gpu_id, buckets[rank], cfg, shard, q))
        pr.start()
        procs.append(pr)

    results = [q.get() for _ in procs]
    for pr in procs:
        pr.join()
    bad = [r for r in results if not r.get("ok")]
    if bad:
        for r in bad:
            logger.error("Extraction worker failed on GPU %s:\n%s", r["gpu"], r["error"])
        sys.exit(1)

    ep_map = {}
    for r in results:
        sh = torch.load(r["shard"], map_location="cpu", weights_only=False)
        for ep_d in sh["episodes"]:
            ep_map[int(ep_d["episode_index"])] = ep_d
        Path(r["shard"]).unlink(missing_ok=True)
    tmp_dir.rmdir()

    all_eps = [ep_map[k] for k in sorted(ep_map.keys())]
    payload = {
        "meta": {
            "format": "stage2_raw_deg_mm_v2",
            "stage1_checkpoint": str(args.checkpoint),
            "norm_stats": str(args.norm_stats),
            "config_name": args.config_name,
            "stride": args.stride,
            "exec_horizon": args.exec_horizon,
            "num_steps": args.num_steps,
            "num_episodes": len(all_eps),
            "total_obs": sum(int(e["z_rl"].shape[0]) for e in all_eps),
            "total_transitions": sum(int(e["curr_pos"].numel()) for e in all_eps),
            "created_at_unix": time.time(),
        },
        "episodes": all_eps,
    }
    tmp_out = args.out_file.with_suffix(".pt.tmp")
    torch.save(payload, tmp_out)
    os.replace(tmp_out, args.out_file)
    log_ok(
        "Extraction completed in %.1fs -> %s (episodes=%d, transitions=%d)",
        time.monotonic() - t0,
        args.out_file,
        len(all_eps),
        payload["meta"]["total_transitions"],
    )
    print(json.dumps(payload["meta"], ensure_ascii=False))


if __name__ == "__main__":
    main()
