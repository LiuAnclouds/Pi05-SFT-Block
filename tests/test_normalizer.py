"""Unit tests for unified ActionNormalizer (legacy_50step and tight_10step)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from piper_deploy.common.normalizer import ActionNormalizer


def _write_fake_norm_stats(path: Path) -> Path:
    payload = {
        "norm_stats": {
            "state": {
                "q01": [-100.0, 10.0, -90.0, -50.0, 20.0, -110.0, 0.0],
                "q99": [100.0, 120.0, -10.0, 50.0, 90.0, -50.0, 100.0],
            },
            "actions": {
                "q01": [-30.0, -30.0, -30.0, -30.0, -30.0, -30.0, 0.0],
                "q99": [30.0, 30.0, 30.0, 30.0, 30.0, 30.0, 100.0],
            },
        }
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_legacy_and_dict_roundtrip(tmp_path: Path) -> None:
    """Normalize -> unnormalize round-trip must recover physical actions accurately."""
    ns_path = _write_fake_norm_stats(tmp_path / "norm_stats.json")
    norm = ActionNormalizer.from_legacy_norm_stats(ns_path)
    restored = ActionNormalizer.from_dict(norm.to_dict())

    state = np.array([5.0, 70.0, -50.0, -2.0, 60.0, -80.0, 40.0], dtype=np.float32)
    chunk = np.tile(state, (10, 1))
    chunk[:, :6] += np.linspace(-4.0, 4.0, 10, dtype=np.float32)[:, None]
    chunk[:, 6] = np.linspace(10.0, 80.0, 10, dtype=np.float32)

    z = restored.normalize(state, chunk)
    assert z.shape == (10, 7)
    assert float(np.max(np.abs(z))) <= 1.0 + 1e-6
    rec = restored.unnormalize(state, z)
    np.testing.assert_allclose(rec, chunk, atol=1e-4)


def test_fit_tight_10step_bounds(tmp_path: Path) -> None:
    """Fitting tight_10step produces symmetric joint scales respecting min_joint_scale_deg."""
    ns_path = _write_fake_norm_stats(tmp_path / "norm_stats.json")
    rng = np.random.default_rng(7)
    proprio = np.zeros((20, 7), dtype=np.float32)
    act = np.zeros((10, 10, 7), dtype=np.float32)
    act[..., :6] = rng.uniform(-6.0, 6.0, size=(10, 10, 6)).astype(np.float32)
    act[..., 6] = 50.0
    ref = np.zeros((20, 10, 7), dtype=np.float32)
    ep = {
        "proprio_deg_mm": proprio,
        "curr_pos": np.arange(10, dtype=np.int64),
        "actions_deg_mm": act,
        "ref_chunk_deg_mm": ref,
    }
    norm = ActionNormalizer.fit_tight_10step(ns_path, [ep], percentile=99.5, min_joint_scale_deg=2.5)
    assert norm.mode == "tight_10step"
    np.testing.assert_allclose(norm.act_low[:6], -norm.act_high[:6], atol=1e-6)
    assert np.all(norm.act_high[:6] >= 2.5)
    assert norm.act_low[6] == 0.0 and norm.act_high[6] == 100.0
