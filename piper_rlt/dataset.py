"""Raw episode transition construction, video decoding, stratified splits, and replay pools."""
from __future__ import annotations

import json
from pathlib import Path
import random
from typing import Any

import cv2
import numpy as np
import pyarrow.parquet as pq

from piper_deploy.common.images import resize_max_side
from piper_deploy.common.normalizer import ActionNormalizer


def resize_max_side_rgb(bgr: np.ndarray, max_side: int) -> np.ndarray:
    """Convert a BGR uint8 image to RGB and optionally downscale its longest side.

    Args:
        bgr: Input uint8 BGR array ``[H, W, 3]``.
        max_side: Maximum output side length in pixels (``<= 0`` skips resize).

    Returns:
        Contiguous uint8 RGB image ``[H', W', 3]``.
    """
    return np.ascontiguousarray(cv2.cvtColor(resize_max_side(bgr, max_side), cv2.COLOR_BGR2RGB))


def read_selected_video_frames(mp4_path: Path, frame_indices: list[int], max_side: int) -> dict[int, np.ndarray]:
    """Sequentially decode only the requested frame indices from an MP4 video.

    Args:
        mp4_path: Path to ``front.mp4`` or ``wrist.mp4``.
        frame_indices: Zero-based frame numbers to extract.
        max_side: Longest side in pixels for RGB resizing.

    Returns:
        Mapping ``{frame_index: rgb_uint8_array}``.

    Raises:
        RuntimeError: If the video cannot be opened or any requested frame is missing.
    """
    targets = {int(i) for i in frame_indices}
    if not targets:
        return {}
    max_idx = max(targets)
    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {mp4_path}")
    out: dict[int, np.ndarray] = {}
    idx = 0
    try:
        while idx <= max_idx:
            ok, bgr = cap.read()
            if not ok:
                break
            if idx in targets:
                out[idx] = resize_max_side_rgb(bgr, max_side)
            idx += 1
    finally:
        cap.release()
    missing = sorted(targets - set(out.keys()))
    if missing:
        raise RuntimeError(f"{mp4_path}: missing decoded frames {missing[:5]} (total {len(missing)})")
    return out


def read_jpg_rgb(jpg_path: Path, max_side: int) -> np.ndarray:
    """Read a terminal JPEG snapshot into an optionally resized RGB uint8 array.

    Args:
        jpg_path: Path to ``final_front.jpg`` or ``final_wrist.jpg``.
        max_side: Maximum output side length in pixels.

    Returns:
        Contiguous uint8 RGB image ``[H', W', 3]``.
    """
    bgr = cv2.imread(str(jpg_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"Failed to read JPEG: {jpg_path}")
    return resize_max_side_rgb(bgr, max_side)


def build_raw_transitions(ep_dir: Path, *, stride: int = 2, exec_horizon: int = 10) -> dict[str, Any]:
    """Slice one recorded episode into lossless raw-unit macro-step RL transitions.

    Uses stride-``stride`` sampling over recorded frames; each transition maps
    observation ``t`` to an ``exec_horizon``-step physical action chunk and next
    observation ``min(t + exec_horizon, N)`` (where index ``N`` denotes the terminal
    ``final_*.jpg`` snapshot).

    Args:
        ep_dir: Directory containing ``meta.json`` and ``data.parquet``.
        stride: Step stride between consecutive transition start indices.
        exec_horizon: Macro-step action chunk horizon (default ``10``).

    Returns:
        Dictionary with ``episode_index``, ``success``, ``prompt``, ``num_frames``,
        ``obs_indices``, ``proprio_deg_mm``, ``curr_pos``, ``next_pos``,
        ``actions_deg_mm``, ``intervene_flags``, ``rewards``, ``dones``,
        ``terminations``, and ``truncations``.
    """
    meta = json.loads((ep_dir / "meta.json").read_text(encoding="utf-8"))
    tbl = pq.read_table(ep_dir / "data.parquet")
    states = np.asarray(tbl["observation.state"].to_pylist(), dtype=np.float32)
    actions = np.asarray(tbl["action"].to_pylist(), dtype=np.float32)
    iv_col = np.asarray(tbl["complementary_info.is_intervention"].to_pylist(), dtype=np.float32) > 0.5
    rewards_f = np.asarray(tbl["next.reward"].to_pylist(), dtype=np.float32)
    dones_f = np.asarray(tbl["next.done"].to_pylist(), dtype=bool)
    terms_f = np.asarray(tbl["next.terminated"].to_pylist(), dtype=bool)
    truncs_f = np.asarray(tbl["next.truncated"].to_pylist(), dtype=bool)

    n = int(len(states))
    horizon = int(exec_horizon)
    fin_state = np.asarray(meta.get("final_state_deg_mm") or states[-1], dtype=np.float32).reshape(7)

    starts = list(range(0, n, int(stride)))
    obs_set = set(starts)
    for t in starts:
        nxt = t + horizon
        if nxt < n:
            obs_set.add(nxt)
    obs_indices = sorted(obs_set)
    idx_to_pos = {fi: pos for pos, fi in enumerate(obs_indices)}
    final_pos = len(obs_indices)

    proprio_list = [states[fi] for fi in obs_indices] + [fin_state]
    curr_pos, next_pos = [], []
    act_chunks, iv_chunks = [], []
    rew_list, done_list, term_list, trunc_list = [], [], [], []

    for t in starts:
        curr_pos.append(idx_to_pos[t])
        nxt = t + horizon
        next_pos.append(idx_to_pos[nxt] if nxt < n else final_pos)

        chunk_a = np.empty((horizon, 7), dtype=np.float32)
        chunk_iv = np.zeros((horizon, 7), dtype=bool)
        for k in range(horizon):
            fi = min(t + k, n - 1)
            chunk_a[k] = actions[fi]
            if iv_col[fi]:
                chunk_iv[k, :] = True
        act_chunks.append(chunk_a)
        iv_chunks.append(chunk_iv)

        end_fi = min(t + horizon - 1, n - 1)
        rew_list.append(float(rewards_f[t : end_fi + 1].max()))
        done_list.append(bool(dones_f[t : end_fi + 1].any()))
        term_list.append(bool(terms_f[t : end_fi + 1].any()))
        trunc_list.append(bool(truncs_f[t : end_fi + 1].any()))

    return {
        "episode_index": int(meta["episode_index"]),
        "success": bool(meta.get("success", False)),
        "prompt": str(meta.get("task", "")),
        "num_frames": n,
        "obs_indices": obs_indices,
        "proprio_deg_mm": np.stack(proprio_list, axis=0).astype(np.float32),
        "curr_pos": np.asarray(curr_pos, dtype=np.int64),
        "next_pos": np.asarray(next_pos, dtype=np.int64),
        "actions_deg_mm": np.stack(act_chunks, axis=0).astype(np.float32),
        "intervene_flags": np.stack(iv_chunks, axis=0),
        "rewards": np.asarray(rew_list, dtype=np.float32),
        "dones": np.asarray(done_list, dtype=bool),
        "terminations": np.asarray(term_list, dtype=bool),
        "truncations": np.asarray(trunc_list, dtype=bool),
    }


def split_episodes_stratified(
    episodes: list[dict[str, Any]],
    val_ratio: float,
    seed: int = 1234,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split episodes into train and validation subsets stratified by episode success.

    Args:
        episodes: List of raw-unit episode feature dictionaries.
        val_ratio: Target validation fraction in ``[0.0, 0.5]`` (``0.0`` returns empty val).
        seed: Deterministic random seed.

    Returns:
        Tuple ``(train_episodes, val_episodes)`` preserving original episode ordering.
    """
    if val_ratio <= 0.0:
        return list(episodes), []
    rng = random.Random(int(seed))
    succ = [e for e in episodes if bool(e["success"])]
    fail = [e for e in episodes if not bool(e["success"])]
    rng.shuffle(succ)
    rng.shuffle(fail)
    n_val_s = max(1, int(round(len(succ) * val_ratio))) if succ else 0
    n_val_f = max(1, int(round(len(fail) * val_ratio))) if fail else 0
    val_ids = {int(e["episode_index"]) for e in succ[:n_val_s] + fail[:n_val_f]}
    train_eps = [e for e in episodes if int(e["episode_index"]) not in val_ids]
    val_eps = [e for e in episodes if int(e["episode_index"]) in val_ids]
    return train_eps, val_eps


def flatten_episodes(
    episodes: list[dict[str, Any]],
    normalizer: ActionNormalizer,
    device: Any,
) -> tuple[dict[str, Any], dict[str, float]]:
    """Convert raw-unit episodes into a contiguous replay pool tensor dict and report clip rates.

    Args:
        episodes: List of episode dicts containing ``z_rl``, ``proprio_deg_mm``,
            ``ref_chunk_deg_mm``, ``actions_deg_mm``, ``curr_pos``, ``next_pos``,
            ``intervene_flags``, ``rewards``, ``dones``, and ``success``.
        normalizer: Fitted :class:`ActionNormalizer` (``tight_10step`` or ``legacy_50step``).
        device: Target ``torch.device``.

    Returns:
        Tuple ``(pool_dict, clip_stats)`` where ``clip_stats`` contains
        ``act_clip_pct`` and ``ref_clip_pct``.
    """
    import torch

    z_list, p_list, r_list = [], [], []
    curr_idx_list, next_idx_list = [], []
    act_list, raw_act_delta_list, raw_ref_delta_list = [], [], []
    iv_list, rew_list, done_list, ep_succ_list = [], [], [], []
    clip_act = tot_act = clip_ref = tot_ref = 0
    offset = 0

    for ep in episodes:
        p_raw = np.asarray(ep["proprio_deg_mm"], dtype=np.float32)
        r_raw = np.asarray(ep["ref_chunk_deg_mm"], dtype=np.float32)
        a_raw = np.asarray(ep["actions_deg_mm"], dtype=np.float32)
        c_pos_np = np.asarray(ep["curr_pos"], dtype=np.int64)

        p_norm = normalizer.normalize_state(p_raw)
        r_un = normalizer.normalize(p_raw, r_raw, clip=False)
        clip_ref += int((np.abs(r_un) > 1.0).sum())
        tot_ref += r_un.size
        r_norm = np.clip(r_un, -1.0, 1.0).astype(np.float32)

        a_un = normalizer.normalize(p_raw[c_pos_np], a_raw, clip=False)
        clip_act += int((np.abs(a_un) > 1.0).sum())
        tot_act += a_un.size
        a_norm = np.clip(a_un, -1.0, 1.0).astype(np.float32)

        a_delta = a_raw.copy()
        a_delta[..., :6] -= p_raw[c_pos_np, None, :6]
        r_delta = r_raw[c_pos_np].copy()
        r_delta[..., :6] -= p_raw[c_pos_np, None, :6]

        z_list.append(torch.as_tensor(ep["z_rl"], dtype=torch.float32))
        p_list.append(torch.from_numpy(p_norm))
        r_list.append(torch.from_numpy(r_norm))
        curr_idx_list.append(torch.as_tensor(c_pos_np, dtype=torch.long) + offset)
        next_idx_list.append(torch.as_tensor(ep["next_pos"], dtype=torch.long) + offset)
        act_list.append(torch.from_numpy(a_norm))
        raw_act_delta_list.append(torch.from_numpy(a_delta.astype(np.float32)))
        raw_ref_delta_list.append(torch.from_numpy(r_delta.astype(np.float32)))
        iv_list.append(torch.as_tensor(ep["intervene_flags"], dtype=torch.bool))
        rew_list.append(torch.as_tensor(ep["rewards"], dtype=torch.float32).reshape(-1))
        done_list.append(torch.as_tensor(ep["dones"], dtype=torch.bool).reshape(-1))
        ep_succ_list.append(torch.full((len(c_pos_np),), bool(ep["success"]), dtype=torch.bool))
        offset += int(p_raw.shape[0])

    pool = {
        "z_rl": torch.cat(z_list, dim=0).to(device),
        "proprio": torch.cat(p_list, dim=0).to(device),
        "ref_chunk": torch.cat(r_list, dim=0).to(device),
        "curr_idx": torch.cat(curr_idx_list, dim=0).to(device),
        "next_idx": torch.cat(next_idx_list, dim=0).to(device),
        "actions": torch.cat(act_list, dim=0).to(device),
        "raw_act_delta": torch.cat(raw_act_delta_list, dim=0).to(device),
        "raw_ref_delta": torch.cat(raw_ref_delta_list, dim=0).to(device),
        "intervene_flags": torch.cat(iv_list, dim=0).to(device),
        "rewards": torch.cat(rew_list, dim=0).to(device),
        "dones": torch.cat(done_list, dim=0).to(device),
        "ep_success": torch.cat(ep_succ_list, dim=0).to(device),
    }
    stats = {
        "act_clip_pct": round(100.0 * clip_act / max(tot_act, 1), 3),
        "ref_clip_pct": round(100.0 * clip_ref / max(tot_ref, 1), 3),
    }
    return pool, stats


def gather_batch(pool: dict[str, Any], idx: Any) -> dict[str, Any]:
    """Slice a minibatch of transitions from a flattened replay pool.

    Args:
        pool: Flattened replay dictionary produced by :func:`flatten_episodes`.
        idx: 1-D integer transition index tensor of length ``B``.

    Returns:
        Dictionary containing ``curr_obs``, ``next_obs``, ``actions``,
        ``raw_act_delta``, ``raw_ref_delta``, ``intervene_flags``, ``rewards``,
        ``dones``, and ``ep_success``.
    """
    c_i = pool["curr_idx"][idx]
    n_i = pool["next_idx"][idx]
    return {
        "curr_obs": {"z_rl": pool["z_rl"][c_i], "proprio": pool["proprio"][c_i], "ref_chunk": pool["ref_chunk"][c_i]},
        "next_obs": {"z_rl": pool["z_rl"][n_i], "proprio": pool["proprio"][n_i], "ref_chunk": pool["ref_chunk"][n_i]},
        "actions": pool["actions"][idx],
        "raw_act_delta": pool["raw_act_delta"][idx],
        "raw_ref_delta": pool["raw_ref_delta"][idx],
        "intervene_flags": pool["intervene_flags"][idx],
        "rewards": pool["rewards"][idx],
        "dones": pool["dones"][idx],
        "ep_success": pool["ep_success"][idx],
    }
