from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def load_episode_source_map(manifest_path: str | Path) -> dict[int, str]:
    path = Path(manifest_path)
    if not path.is_file():
        raise FileNotFoundError(f"DAgger manifest not found: {path}")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    return {int(e["episode_index"]): str(e["source"]) for e in manifest["episodes"]}


def build_index_pools_from_arrays(
    ep_arr: np.ndarray,
    fr_arr: np.ndarray,
    iv_arr: np.ndarray,
    ep_source: dict[int, str],
    *,
    action_horizon: int = 50,
) -> dict[str, Any]:
    # 严格按 episode 边界与 H=50 纯人工动作窗口构建四类索引池，杜绝跨界混合样本
    ep_arr = np.asarray(ep_arr, dtype=np.int64)
    fr_arr = np.asarray(fr_arr, dtype=np.int64)
    iv_bool = np.asarray(iv_arr, dtype=np.float32) > 0.5
    n_total = len(ep_arr)
    if not (len(fr_arr) == n_total and len(iv_bool) == n_total):
        raise ValueError(f"Array length mismatch: ep={n_total}, fr={len(fr_arr)}, iv={len(iv_bool)}")
    if n_total == 0:
        return {
            "orig_demo": np.asarray([], dtype=np.int64),
            "pure_auto_new": np.asarray([], dtype=np.int64),
            "pure_auto_old": np.asarray([], dtype=np.int64),
            "iv_strict50": np.asarray([], dtype=np.int64),
            "excluded_rescued_noniv": 0,
            "excluded_iv_cross": 0,
            "total_raw": 0,
        }

    orig_demo: list[int] = []
    pure_auto_new: list[int] = []
    pure_auto_old: list[int] = []
    iv_strict50: list[int] = []
    excluded_rescued_noniv = 0
    excluded_iv_cross = 0

    change_pts = np.where(np.diff(ep_arr) != 0)[0] + 1
    starts = np.concatenate(([0], change_pts))
    ends = np.concatenate((change_pts, [n_total]))

    for s, e in zip(starts.tolist(), ends.tolist()):
        ep_idx = int(ep_arr[s])
        ep_len = e - s
        if int(fr_arr[s]) != 0 or int(fr_arr[e - 1]) != ep_len - 1:
            raise ValueError(
                f"Non-contiguous frames in episode {ep_idx}: {fr_arr[s]}..{fr_arr[e - 1]} (len={ep_len})"
            )
        src = ep_source[ep_idx]
        ep_iv = iv_bool[s:e]

        if src == "orig_sft_60":
            orig_demo.extend(range(s, e))
        elif not ep_iv.any():
            if src == "new_vla":
                pure_auto_new.extend(range(s, e))
            else:
                pure_auto_old.extend(range(s, e))
        else:
            for local_t in range(ep_len):
                g_idx = s + local_t
                if not ep_iv[local_t]:
                    excluded_rescued_noniv += 1
                    continue
                win_end = min(local_t + action_horizon, ep_len)
                if ep_iv[local_t:win_end].all():
                    iv_strict50.append(g_idx)
                else:
                    excluded_iv_cross += 1

    return {
        "orig_demo": np.asarray(orig_demo, dtype=np.int64),
        "pure_auto_new": np.asarray(pure_auto_new, dtype=np.int64),
        "pure_auto_old": np.asarray(pure_auto_old, dtype=np.int64),
        "iv_strict50": np.asarray(iv_strict50, dtype=np.int64),
        "excluded_rescued_noniv": excluded_rescued_noniv,
        "excluded_iv_cross": excluded_iv_cross,
        "total_raw": n_total,
    }


def build_index_pools(raw_dataset: Any, manifest_path: str | Path, *, action_horizon: int = 50) -> dict[str, Any]:
    ep_source = load_episode_source_map(manifest_path)
    base_ds = raw_dataset
    while hasattr(base_ds, "_dataset"):
        base_ds = base_ds._dataset
    pa_tbl = base_ds.hf_dataset.data
    ep_arr = np.asarray(pa_tbl.column("episode_index").to_numpy(), dtype=np.int64)
    fr_arr = np.asarray(pa_tbl.column("frame_index").to_numpy(), dtype=np.int64)
    iv_arr = np.asarray(pa_tbl.column("complementary_info.is_intervention").to_numpy(), dtype=np.float32)
    if len(ep_arr) != len(raw_dataset):
        raise ValueError(f"Arrow length mismatch: {len(ep_arr)} vs {len(raw_dataset)}")
    return build_index_pools_from_arrays(ep_arr, fr_arr, iv_arr, ep_source, action_horizon=action_horizon)


def build_scheme_pools(pools: dict[str, Any], scheme: str) -> tuple[dict[str, np.ndarray], dict[str, Any], int]:
    if scheme == "B":
        pool_anchor = np.concatenate([pools["orig_demo"], pools["pure_auto_new"], pools["pure_auto_old"]])
        pool_iv = pools["iv_strict50"]
        effective_size = int(len(pool_anchor) + len(pool_iv))
        summary = {
            "mode": "IWR_50_50_stratified",
            "iv_strict50": int(len(pool_iv)),
            "anchor_plus_pure_auto": int(len(pool_anchor)),
            "orig_demo": int(len(pools["orig_demo"])),
            "pure_auto_new": int(len(pools["pure_auto_new"])),
            "pure_auto_old": int(len(pools["pure_auto_old"])),
            "excluded_rescued_noniv": int(pools["excluded_rescued_noniv"]),
            "excluded_iv_cross": int(pools["excluded_iv_cross"]),
            "effective_frames": effective_size,
        }
        return {"iv": pool_iv, "anchor": pool_anchor}, summary, effective_size

    if scheme == "A":
        pool_human = np.concatenate([pools["orig_demo"], pools["iv_strict50"]])
        effective_size = int(len(pool_human))
        summary = {
            "mode": "HG_DAgger_uniform_pure_human",
            "orig_demo": int(len(pools["orig_demo"])),
            "iv_strict50": int(len(pools["iv_strict50"])),
            "excluded_rescued_noniv": int(pools["excluded_rescued_noniv"]),
            "excluded_iv_cross": int(pools["excluded_iv_cross"]),
            "excluded_pure_auto": int(len(pools["pure_auto_new"]) + len(pools["pure_auto_old"])),
            "effective_frames": effective_size,
        }
        return {"human": pool_human}, summary, effective_size

    raise ValueError(f"Unsupported DAgger scheme: {scheme!r}")
