"""CPU unit tests for Stage 2 checkpoint round-trip and RLTACUpdater math."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from piper_deploy.common.normalizer import ActionNormalizer
from piper_deploy.models.stage2 import ResidualRLTMLPPolicy, build_stage2_policy
from piper_deploy.models.stage2_checkpoint import load_stage2_checkpoint, save_stage2_checkpoint
from piper_rlt.dataset import flatten_episodes, gather_batch
from piper_rlt.evaluation import evaluate_pool
from piper_rlt.rlt_ac import RLTACUpdater, compute_bc_loss


def _make_normalizer() -> ActionNormalizer:
    return ActionNormalizer(
        mode="tight_10step",
        state_q01=np.array([-100.0, 0.0, -100.0, -50.0, 0.0, -120.0, 0.0], dtype=np.float32),
        state_q99=np.array([100.0, 120.0, 0.0, 50.0, 100.0, 0.0, 100.0], dtype=np.float32),
        act_low=np.array([-5.0, -5.0, -5.0, -5.0, -5.0, -5.0, 0.0], dtype=np.float32),
        act_high=np.array([5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 100.0], dtype=np.float32),
    )


def test_stage2_checkpoint_save_and_load_roundtrip_cpu(tmp_path: Path) -> None:
    """save_stage2_checkpoint -> load_stage2_checkpoint preserves weights, normalizer, and metadata."""
    torch.manual_seed(42)
    policy = build_stage2_policy("residual_ln", exec_horizon=10, fixed_std=0.002)
    with torch.no_grad():
        policy.delta_head.weight.fill_(0.01)
        policy.delta_head.bias.fill_(-0.02)

    norm = _make_normalizer()
    s1_dir = tmp_path / "stage1_actor"
    s1_dir.mkdir()
    ckpt_path = tmp_path / "stage2_test.pt"

    saved = save_stage2_checkpoint(
        ckpt_path,
        policy=policy,
        normalizer=norm,
        exp_name="unit_roundtrip",
        arch="residual_ln",
        step=250,
        exec_horizon=10,
        num_steps=5,
        stage1_checkpoint=s1_dir,
        args_meta={"fixed_std": 0.002},
    )
    assert saved == ckpt_path and ckpt_path.is_file()
    assert not ckpt_path.with_suffix(".pt.tmp").exists()

    loaded_policy, loaded_norm, meta = load_stage2_checkpoint(
        ckpt_path,
        fallback_normalizer=_make_normalizer(),
        exec_horizon=10,
        expected_num_steps=5,
        expected_stage1_checkpoint=s1_dir,
        allowed_arches=("residual_ln",),
        device="cpu",
    )
    assert meta["exp_name"] == "unit_roundtrip"
    assert meta["step"] == 250
    assert loaded_norm.mode == "tight_10step"
    np.testing.assert_allclose(loaded_norm.act_high, norm.act_high, atol=1e-6)

    obs = {
        "z_rl": torch.randn(2, 2048),
        "proprio": torch.randn(2, 7),
        "ref_chunk": torch.zeros(2, 10, 7),
    }
    policy.eval()
    with torch.no_grad():
        out_orig, _, _ = policy.sac_forward(obs, deterministic=True)
        out_loaded, _, _ = loaded_policy.sac_forward(obs, deterministic=True)
    torch.testing.assert_close(out_loaded, out_orig)

    with pytest.raises(ValueError, match="num_steps"):
        load_stage2_checkpoint(
            ckpt_path,
            fallback_normalizer=norm,
            exec_horizon=10,
            expected_num_steps=10,
            allowed_arches=("residual_ln",),
            device="cpu",
        )


def test_compute_bc_loss_fail_ai_masking() -> None:
    """mask_fail_ai_bc=True excludes non-intervention AI frames in failed episodes from BC loss."""
    # Batch size 2, horizon 2, dim 7:
    #   sample 0: success=False, non-intervention AI -> pred deviates from ref_chunk
    #   sample 1: success=True,  human intervention  -> pred matches executed actions exactly
    actions = torch.zeros(2, 2, 7)
    ref_chunk = torch.zeros(2, 2, 7)
    pi = torch.zeros(2, 2, 7)
    pi[0] = 0.5  # error only on failed AI sample
    iv_flags = torch.zeros(2, 2, 7, dtype=torch.bool)
    iv_flags[1] = True
    ep_success = torch.tensor([False, True])

    loss_unmasked = compute_bc_loss(pi.reshape(2, -1), actions, ref_chunk, iv_flags, ep_success, 2, 7, mask_fail_ai_bc=False)
    loss_masked = compute_bc_loss(pi.reshape(2, -1), actions, ref_chunk, iv_flags, ep_success, 2, 7, mask_fail_ai_bc=True)
    assert float(loss_unmasked.item()) > 0.1
    assert float(loss_masked.item()) == pytest.approx(0.0, abs=1e-7)


def test_rlt_ac_updater_critic_target_actor_and_eval() -> None:
    """RLTACUpdater updates critic, Polyak target, and actor cleanly and evaluates pool."""
    torch.manual_seed(7)
    exec_h = 4
    z_dim = 16
    policy = ResidualRLTMLPPolicy(
        z_dim=z_dim, proprio_dim=7, action_dim=7, num_action_chunks=exec_h, fixed_std=0.002, hidden_dim=32
    )
    norm = _make_normalizer()

    def _fake_ep(ep_idx: int, success: bool) -> dict:
        n_obs = 6
        n_tr = 5
        proprio = np.zeros((n_obs, 7), dtype=np.float32)
        proprio[:, 6] = 40.0
        act = np.zeros((n_tr, exec_h, 7), dtype=np.float32)
        act[..., :6] = 0.5 if success else -0.5
        act[..., 6] = 40.0
        ref = np.zeros((n_obs, exec_h, 7), dtype=np.float32)
        ref[..., 6] = 40.0
        iv = np.zeros((n_tr, exec_h, 7), dtype=bool)
        if success:
            iv[0, :, :] = True
        rewards = np.zeros(n_tr, dtype=np.float32)
        dones = np.zeros(n_tr, dtype=bool)
        rewards[-1] = 1.0 if success else 0.0
        dones[-1] = True
        return {
            "episode_index": ep_idx,
            "success": success,
            "z_rl": torch.randn(n_obs, z_dim),
            "proprio_deg_mm": proprio,
            "ref_chunk_deg_mm": ref,
            "curr_pos": np.arange(n_tr, dtype=np.int64),
            "next_pos": np.arange(1, n_tr + 1, dtype=np.int64),
            "actions_deg_mm": act,
            "intervene_flags": iv,
            "rewards": rewards[:, None] if ep_idx == 1 else rewards,
            "dones": dones[:, None] if ep_idx == 1 else dones,
        }

    pool, clip_stats = flatten_episodes([_fake_ep(0, True), _fake_ep(1, False)], norm, torch.device("cpu"))
    assert clip_stats["act_clip_pct"] == 0.0
    batch = gather_batch(pool, torch.arange(int(pool["curr_idx"].numel())))

    updater = RLTACUpdater(
        policy,
        lr=1e-2,
        gamma=0.96,
        tau=0.25,
        q_weight=0.10,
        bc_weight=5.0,
        ref_dropout=0.5,
        exec_horizon=exec_h,
        clamp_target_q=True,
        mask_fail_ai_bc=False,
    )

    actor_w_before = policy.delta_head.weight.detach().clone()
    critic_w_before = next(policy.q_head.parameters()).detach().clone()
    target_w_before = next(updater.target_critic.q_head.parameters()).detach().clone()

    # 1. Critic step modifies critic only
    c_loss = updater.update_critic(batch)
    assert np.isfinite(c_loss)
    assert not torch.equal(next(policy.q_head.parameters()), critic_w_before)
    assert torch.equal(policy.delta_head.weight, actor_w_before)

    # 2. Polyak target update equals exact (1 - tau) * old + tau * new
    critic_w_after = next(policy.q_head.parameters()).detach().clone()
    updater.update_targets()
    expected_target = 0.75 * target_w_before + 0.25 * critic_w_after
    torch.testing.assert_close(next(updater.target_critic.q_head.parameters()), expected_target)

    # 3. Actor step modifies actor only
    a_loss, bc_loss = updater.update_actor(batch)
    assert np.isfinite(a_loss) and np.isfinite(bc_loss)
    assert not torch.equal(policy.delta_head.weight, actor_w_before)
    assert torch.equal(next(policy.q_head.parameters()), critic_w_after)

    # 4. Pool evaluation returns finite diagnostics and preserves training mode
    policy.train()
    metrics = evaluate_pool(policy, updater.target_critic, pool, norm, exec_horizon=exec_h, gamma=0.96)
    assert policy.training is True
    for key in ("critic_loss", "bc_loss", "q_succ", "q_fail", "q_gap", "hum_j_mae", "ai_j_mae", "step_max_deg"):
        assert key in metrics and np.isfinite(metrics[key])
