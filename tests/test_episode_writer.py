"""Unit tests for AsyncEpisodeWriter atomic publish, discard cleanup, and index reconciliation."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from piper_deploy.client.types import EpisodeFrame
from piper_deploy.client.writer import AsyncEpisodeWriter


def _dummy_frame(idx: int) -> EpisodeFrame:
    v = np.array([float(idx), 60.0, -50.0, 0.0, 60.0, -80.0, 25.0], dtype=np.float32)
    return EpisodeFrame(
        timestamp=idx / 30.0,
        frame_index=idx,
        state_deg_mm=v,
        action_deg_mm=v,
        policy_action_deg_mm=v,
        is_intervention=0.0,
        rlt_switch=1.0,
        chunk_id=idx // 10,
        collector_policy_id="stage2_actor",
    )


def test_save_discard_and_startup_reconciliation(tmp_path: Path) -> None:
    """Writer publishes atomically, cleans discarded staging dirs, and reconciles missing JSONL rows."""
    root = tmp_path / "collected"
    writer = AsyncEpisodeWriter(root, prompt="insert block")
    img = np.zeros((32, 32, 3), dtype=np.uint8)

    # 1. Save one valid episode
    ep0 = writer.begin_episode("aaa111")
    for i in range(12):
        ep0.append_frame(_dummy_frame(i), img, img)
    writer.submit_save(
        ep0,
        ep_num=1,
        success=True,
        reward=1.0,
        terminated=True,
        truncated=False,
        final_state_deg_mm=np.zeros(7, dtype=np.float32),
        final_front_img=img,
        final_wrist_img=img,
    )

    # 2. Discard a second episode
    ep1 = writer.begin_episode("bbb222")
    ep1.append_frame(_dummy_frame(0), img, img)
    writer.submit_discard(ep1, ep_num=2)
    writer.close()

    assert writer.stats()["saved_total"] == 1
    assert list((root / ".pending").iterdir()) == []
    ep_dirs = list((root / "episodes").glob("episode_*"))
    assert len(ep_dirs) == 1
    for req in ("meta.json", "data.parquet", "front.mp4", "wrist.mp4", "final_front.jpg", "final_wrist.jpg"):
        assert (ep_dirs[0] / req).is_file()

    # 3. Simulate crash after directory rename by wiping episodes.jsonl and restarting writer
    (root / "episodes.jsonl").unlink()
    writer2 = AsyncEpisodeWriter(root, prompt="insert block")
    try:
        st = writer2.stats()
        assert st["saved_total"] == 1
        assert st["next_episode_index"] == 1
        lines = (root / "episodes.jsonl").read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 1 and json.loads(lines[0])["episode_index"] == 0
    finally:
        writer2.close()
