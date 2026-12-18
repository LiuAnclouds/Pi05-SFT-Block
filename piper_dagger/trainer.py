from __future__ import annotations

import dataclasses
import datetime
import json
import logging
import math
import os
from pathlib import Path
import shutil
import socket
import time
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from piper_dagger.checkpoint import (
    CheckpointMirror,
    atomic_write_json,
    export_deploy_checkpoint,
    pick_resume_file,
    read_reference_dtypes,
)
from piper_dagger.config import DaggerTrainConfig
from piper_dagger.ema import AsyncCpuFp32Ema
from piper_dagger.indexing import build_index_pools, build_scheme_pools
from piper_dagger.logger import log_ok
from piper_dagger.sampling import InfiniteStratifiedBatchSampler, InfiniteUniformBatchSampler
from piper_dagger.schedules import ema_decay_at_step, lr_at_step

logger = logging.getLogger("piper_dagger.trainer")


def collate_openpi(items: list[Any]) -> Any:
    first = items[0]
    if isinstance(first, dict):
        return {k: collate_openpi([d[k] for d in items]) for k in first.keys()}
    if isinstance(first, (list, tuple)):
        return type(first)(collate_openpi([x[i] for x in items]) for i in range(len(first)))
    if isinstance(first, np.ndarray):
        return torch.from_numpy(np.stack(items, axis=0))
    if torch.is_tensor(first):
        return torch.stack(items, dim=0)
    return torch.as_tensor(items)


def to_device_tree(obj: Any, device: str | torch.device) -> Any:
    if isinstance(obj, dict):
        return {k: to_device_tree(v, device) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(to_device_tree(v, device) for v in obj)
    if torch.is_tensor(obj):
        return obj.to(device, non_blocking=True)
    return obj


class DaggerTrainer:
    # Pi0.5 3.35B 全参数 HG-DAgger / IWR+SiriuS SFT 训练主控类
    def __init__(self, cfg: DaggerTrainConfig) -> None:
        cfg.validate()
        self.cfg = cfg
        self.work_dir = Path(cfg.work_dir)
        self.output_dir = Path(cfg.output_dir)
        self.local_ckpt_dir = self.work_dir / f"local_ckpt_scheme{cfg.scheme}"
        self.local_log_dir = self.work_dir / f"logs_scheme{cfg.scheme}"
        self.local_tb_dir = self.local_log_dir / "tensorboard"
        self.local_status_path = self.work_dir / f"status_scheme{cfg.scheme}.json"
        self.metrics_jsonl_path = self.local_log_dir / "metrics.jsonl"
        self.local_resume_path = self.local_ckpt_dir / "latest_resume.pt"
        self.mirror = CheckpointMirror(cfg.mirror_dir)

        for d in (self.work_dir, self.output_dir, self.local_ckpt_dir, self.local_log_dir, self.local_tb_dir):
            d.mkdir(parents=True, exist_ok=True)

    def sync_logs(self, writer: Any) -> None:
        try:
            writer.flush()
        except Exception:
            pass
        for src, rel in (
            (self.local_status_path, "status.json"),
            (self.metrics_jsonl_path, "metrics.jsonl"),
        ):
            if src.is_file():
                dst = self.output_dir / rel
                if dst.resolve() != src.resolve():
                    tmp = dst.with_suffix(dst.suffix + ".tmp")
                    shutil.copy2(src, tmp)
                    os.replace(tmp, dst)
                self.mirror.mirror_file(src, rel)
        if self.mirror.enabled:
            for tb_file in self.local_tb_dir.iterdir():
                if tb_file.is_file():
                    self.mirror.mirror_file(tb_file, f"tensorboard/{tb_file.name}")

    def run(self) -> Path:
        cfg = self.cfg
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
        os.environ.setdefault("JAX_PLATFORMS", "cpu")
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        if cfg.datasets_home:
            os.environ["HF_LEROBOT_HOME"] = cfg.datasets_home

        from omegaconf import OmegaConf
        from torch.utils.tensorboard import SummaryWriter
        import openpi.models.model as openpi_model
        import openpi.training.data_loader as openpi_data_loader
        from rlinf.models.embodiment.base_policy import ForwardType
        from rlinf.models.embodiment.openpi import get_model
        from rlinf.models.embodiment.openpi.dataconfig import get_openpi_config

        if cfg.resume and not self.metrics_jsonl_path.exists():
            fallback_metrics = self.output_dir / "metrics.jsonl"
            if fallback_metrics.is_file():
                shutil.copy2(fallback_metrics, self.metrics_jsonl_path)

        writer = SummaryWriter(log_dir=str(self.local_tb_dir))
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        vram_total_gb = (
            torch.cuda.get_device_properties(0).total_memory / (1024**3) if torch.cuda.is_available() else 0.0
        )
        logger.info("Starting Pi0.5 Full-Param DAgger SFT | %s | GPU=%s (%.1f GB)", cfg.scheme_label, gpu_name, vram_total_gb)

        # 1. 构建 OpenPI LeRobot v2.1 数据集并严格校验索引池
        openpi_cfg = get_openpi_config(
            cfg.model_name,
            model_path=cfg.ckpt_dir,
            batch_size=cfg.micro_batch_size,
            repo_id=cfg.repo_id,
            data_kwargs={"repo_id": cfg.repo_id, "norm_stats_path": cfg.norm_stats},
        )
        openpi_cfg = dataclasses.replace(openpi_cfg, num_workers=cfg.num_workers, seed=cfg.seed)
        data_config = openpi_cfg.data.create(openpi_cfg.assets_dirs, openpi_cfg.model)
        raw_dataset = openpi_data_loader.create_torch_dataset(
            data_config, action_horizon=openpi_cfg.model.action_horizon, model_config=openpi_cfg.model
        )
        pools = build_index_pools(raw_dataset, cfg.manifest, action_horizon=cfg.action_horizon)
        if cfg.expected_pool_counts:
            for key, expected_n in cfg.expected_pool_counts.items():
                actual_n = len(pools[key])
                if actual_n != int(expected_n):
                    raise ValueError(f"Pool count mismatch for {key!r}: expected {expected_n}, got {actual_n}")

        transformed_dataset = openpi_data_loader.transform_dataset(raw_dataset, data_config)
        scheme_pools, pool_summary, effective_size = build_scheme_pools(pools, cfg.scheme)
        steps_per_epoch = math.ceil(effective_size / cfg.global_batch_size)
        total_steps = steps_per_epoch * cfg.epochs
        target_steps = cfg.smoke_steps if cfg.smoke_steps > 0 else total_steps
        grad_accum = cfg.grad_accum_steps

        logger.info("Pool summary: %s", json.dumps(pool_summary))
        logger.info(
            "Schedule: effective=%d | steps/ep=%d | total(%dep)=%d | gbs=%d (%dx%d) | compile=%s",
            effective_size,
            steps_per_epoch,
            cfg.epochs,
            total_steps,
            cfg.global_batch_size,
            cfg.micro_batch_size,
            grad_accum,
            cfg.torch_compile,
        )

        # 2. 加载全参数 FP32 Pi0.5（use_rlt=False, is_lora=False）
        ref_dtypes = read_reference_dtypes(cfg.ckpt_dir)
        actor_model_cfg = OmegaConf.create(
            {
                "precision": "fp32",
                "model_type": "openpi",
                "is_lora": False,
                "pi05": True,
                "model_path": cfg.ckpt_dir,
                "num_action_chunks": 10,
                "action_dim": 7,
                "add_value_head": False,
                "num_steps": 5,
                "openpi_data": {"repo_id": cfg.repo_id, "norm_stats_path": cfg.norm_stats},
                "openpi": {
                    "embed_dtype": "bf16",
                    "task": "sft",
                    "config_name": cfg.model_name,
                    "num_images_in_input": 2,
                    "train_expert_only": False,
                    "action_horizon": cfg.action_horizon,
                    "action_chunk": 10,
                    "action_env_dim": 7,
                    "num_steps": 5,
                    "model_action_dim": 32,
                    "paligemma_variant": "gemma_2b",
                    "action_expert_variant": "gemma_300m",
                    "max_token_len": 200,
                    "discrete_state_input": True,
                    "use_rlt": False,
                    "torch_compile": bool(cfg.torch_compile),
                },
            }
        )
        model = get_model(actor_model_cfg).to("cuda")
        model.gradient_checkpointing_enable()
        model.train()

        trainable = [p for p in model.parameters() if p.requires_grad]
        n_params = sum(p.numel() for p in trainable)
        log_ok("Loaded %.3fB trainable FP32 params (fused AdamW + AsyncCpuFp32Ema)", n_params / 1e9, logger_name="piper_dagger.trainer")

        optimizer = torch.optim.AdamW(
            trainable,
            lr=cfg.lr,
            betas=(cfg.adam_beta1, cfg.adam_beta2),
            eps=cfg.adam_eps,
            weight_decay=cfg.weight_decay,
            fused=True,
        )
        ema_updater = AsyncCpuFp32Ema(model)

        start_step = 0
        ema_loss: float | None = None
        loss_min: float | None = None
        loss_history: list[float] = []
        saved_epochs: list[dict[str, Any]] = []
        last_resume: dict[str, Any] | None = None

        resume_path = pick_resume_file(self.local_resume_path, self.mirror.mirror_dir) if cfg.resume else None
        if resume_path is not None:
            logger.info("Resuming lossless training state from %s", resume_path)
            ck = torch.load(str(resume_path), map_location="cpu", weights_only=False)
            model.load_state_dict(ck["model"])
            optimizer.load_state_dict(ck["optimizer"])
            ema_updater.load_state_dict_inplace(ck["ema_cpu"])
            start_step = int(ck["step"])
            ema_loss = ck.get("ema_loss")
            loss_min = ck.get("loss_min")
            loss_history = list(ck.get("loss_history", []))[-60:]
            saved_epochs = list(ck.get("saved_epochs", []))
            last_resume = ck.get("last_resume")
            if "torch_rng_state" in ck:
                torch.set_rng_state(ck["torch_rng_state"])
            if "cuda_rng_state" in ck and torch.cuda.is_available():
                torch.cuda.set_rng_state(ck["cuda_rng_state"])
            if "numpy_rng_state" in ck:
                np.random.set_state(ck["numpy_rng_state"])
            del ck
            log_ok("Resumed cleanly at step=%d (ema_loss=%s)", start_step, ema_loss, logger_name="piper_dagger.trainer")

        run_cfg_payload = {
            **cfg.to_dict(),
            "scheme_label": cfg.scheme_label,
            "pool_summary": pool_summary,
            "steps_per_epoch": steps_per_epoch,
            "total_steps": total_steps,
            "trainable_params": n_params,
            "gpu_name": gpu_name,
        }
        atomic_write_json(self.output_dir / "run_config.json", run_cfg_payload)
        self.mirror.mirror_file(self.output_dir / "run_config.json", "run_config.json")

        # 3. 确定性采样器与 DataLoader
        start_micro_step = start_step * grad_accum
        if cfg.scheme == "B":
            batch_sampler = InfiniteStratifiedBatchSampler(
                pool_iv=scheme_pools["iv"],
                pool_anchor=scheme_pools["anchor"],
                micro_bs=cfg.micro_batch_size,
                seed=cfg.seed,
                start_micro_step=start_micro_step,
            )
        else:
            batch_sampler = InfiniteUniformBatchSampler(
                pool=scheme_pools["human"],
                micro_bs=cfg.micro_batch_size,
                seed=cfg.seed,
                start_micro_step=start_micro_step,
            )

        loader = DataLoader(
            transformed_dataset,
            batch_sampler=batch_sampler,
            num_workers=cfg.num_workers,
            collate_fn=collate_openpi,
            pin_memory=True,
            persistent_workers=(cfg.num_workers > 0),
            prefetch_factor=2 if cfg.num_workers > 0 else None,
        )
        data_iter = iter(loader)

        torch.cuda.reset_peak_memory_stats()
        t_run_start = time.time()
        started_at_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
        half_epoch_steps = max(1, steps_per_epoch // 2)
        step_sec_ema: float | None = None
        sync_mirror_epochs = set(cfg.sync_resume_mirror_epochs)

        def write_status(state_str: str, step: int, cur_lr: float, step_loss: float, grad_norm: float, decay: float, dt: float) -> None:
            eff_dt = step_sec_ema or max(dt, 1e-3)
            samp_s = cfg.global_batch_size / max(eff_dt, 1e-6)
            rem_total = max(0, target_steps - step)
            step_in_ep = step % steps_per_epoch
            rem_ep = steps_per_epoch - step_in_ep if step_in_ep > 0 else (steps_per_epoch if step < total_steps else 0)
            samples_seen = step * cfg.global_batch_size
            if cfg.scheme == "B":
                coverage = {
                    "iv_passes": round((samples_seen * 0.5) / len(scheme_pools["iv"]), 3),
                    "anchor_passes": round((samples_seen * 0.5) / len(scheme_pools["anchor"]), 3),
                }
            else:
                coverage = {"human_passes": round(samples_seen / effective_size, 3)}
            payload = {
                "state": state_str,
                "scheme": cfg.scheme,
                "scheme_label": cfg.scheme_label,
                "pid": os.getpid(),
                "host": socket.gethostname(),
                "gpu_name": gpu_name,
                "vram_alloc_gb": round(torch.cuda.memory_allocated() / (1024**3), 2),
                "vram_peak_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 2),
                "vram_total_gb": round(vram_total_gb, 2),
                "started_at": started_at_iso,
                "updated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "elapsed_sec": round(time.time() - t_run_start, 1),
                "step": step,
                "total_steps": target_steps,
                "steps_per_epoch": steps_per_epoch,
                "epochs_total": cfg.epochs,
                "epoch_float": round(step / steps_per_epoch, 4),
                "epoch_progress": round((step_in_ep / steps_per_epoch) if (step_in_ep > 0 or step == 0) else 1.0, 4),
                "global_batch_size": cfg.global_batch_size,
                "micro_batch_size": cfg.micro_batch_size,
                "samples_seen": samples_seen,
                "effective_frames": effective_size,
                "coverage": coverage,
                "loss": round(step_loss, 6),
                "loss_ema": round(ema_loss, 6) if ema_loss is not None else None,
                "loss_min": round(loss_min, 6) if loss_min is not None else None,
                "loss_history": [round(x, 5) for x in loss_history[-48:]],
                "grad_norm": round(grad_norm, 4),
                "lr": cur_lr,
                "lr_max": cfg.lr,
                "lr_min": cfg.min_lr,
                "ema_decay": round(decay, 5),
                "step_sec": round(dt, 2),
                "step_sec_ema": round(eff_dt, 2),
                "samples_per_sec": round(samp_s, 2),
                "eta_next_epoch_sec": round(rem_ep * eff_dt, 1),
                "eta_total_sec": round(rem_total * eff_dt, 1),
                "saved_epochs": saved_epochs,
                "last_resume": last_resume,
                "output_dir": str(self.output_dir),
                "pool_summary": pool_summary,
            }
            atomic_write_json(self.local_status_path, payload)

        def save_full_resume(
            cur_step: int,
            cur_lr: float,
            step_loss: float,
            grad_norm: float,
            decay: float,
            dt: float,
            *,
            sync_mirror: bool = False,
            ep_tag: int | None = None,
        ) -> None:
            nonlocal last_resume
            ema_updater.flush()
            write_status("saving_resume", cur_step, cur_lr, step_loss, grad_norm, decay, dt)
            t_rs = time.time()
            tmp_rs = self.local_resume_path.with_suffix(".pt.tmp")
            payload = {
                "step": cur_step,
                "scheme": cfg.scheme,
                "ema_loss": ema_loss,
                "loss_min": loss_min,
                "loss_history": loss_history[-60:],
                "saved_epochs": saved_epochs,
                "last_resume": last_resume,
                "model": {k: v.detach().to("cpu", dtype=torch.float32) for k, v in model.state_dict().items()},
                "optimizer": optimizer.state_dict(),
                "ema_cpu": ema_updater.ema_cpu,
                "torch_rng_state": torch.get_rng_state(),
                "cuda_rng_state": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
                "numpy_rng_state": np.random.get_state(),
            }
            torch.save(payload, str(tmp_rs))
            os.replace(tmp_rs, self.local_resume_path)
            dur = round(time.time() - t_rs, 1)
            sz_gb = round(self.local_resume_path.stat().st_size / (1024**3), 2)
            mirrored = False
            if sync_mirror:
                mirrored = self.mirror.mirror_resume_rotating(self.local_resume_path, step=cur_step, epoch_tag=ep_tag)
            last_resume = {
                "step": cur_step,
                "epoch_float": round(cur_step / steps_per_epoch, 2),
                "size_gb": sz_gb,
                "duration_sec": dur,
                "saved_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "mirrored": mirrored,
            }
            logger.info("Saved lossless resume state -> %s (%.2f GB in %.1fs)", self.local_resume_path, sz_gb, dur)
            write_status("training", cur_step, cur_lr, step_loss, grad_norm, decay, dt)
            self.sync_logs(writer)

        write_status("initializing", start_step, cfg.lr, 0.0, 0.0, 0.0, 0.0)
        cur_lr = cfg.lr
        step_loss_sum = 0.0
        grad_norm = 0.0
        decay = 0.0
        dt = 0.0

        for step in range(start_step + 1, target_steps + 1):
            t_step0 = time.time()
            cur_lr = lr_at_step(step - 1, cfg.lr, cfg.min_lr, cfg.warmup_steps, total_steps)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            optimizer.zero_grad(set_to_none=True)
            step_loss_sum = 0.0
            for _ in range(grad_accum):
                batch = to_device_tree(next(data_iter), "cuda")
                actions = batch.pop("actions").to(torch.float32)
                obs = openpi_model.Observation.from_dict(batch)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(forward_type=ForwardType.SFT, data=(obs, actions))
                    loss = (out["loss"] if isinstance(out, dict) else out) / grad_accum
                loss.backward()
                step_loss_sum += float(loss.detach().item())

            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, cfg.clip_grad).item())
            ema_updater.wait_before_opt_step()
            optimizer.step()

            decay = ema_decay_at_step(step, cfg.ema_decay)
            ema_updater.schedule_update(decay)
            torch.cuda.current_stream().synchronize()
            dt = time.time() - t_step0

            if step <= start_step + 2 or step == start_step + 3 or step_sec_ema is None:
                step_sec_ema = dt
            else:
                step_sec_ema = 0.85 * step_sec_ema + 0.15 * dt

            samp_s = cfg.global_batch_size / max(step_sec_ema, 1e-6)
            ema_loss = step_loss_sum if ema_loss is None else 0.95 * ema_loss + 0.05 * step_loss_sum
            loss_min = step_loss_sum if loss_min is None else min(loss_min, step_loss_sum)

            if step == start_step + 1 or step % cfg.log_every == 0 or step == target_steps:
                loss_history.append(ema_loss)
                if len(loss_history) > 60:
                    loss_history = loss_history[-60:]
                peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
                ep_float = step / steps_per_epoch
                eta_h = (target_steps - step) * step_sec_ema / 3600.0
                logger.info(
                    "Scheme %s | step %5d/%d (ep %.2f/%d) | loss=%.5f (ema=%.5f min=%.5f) | gnorm=%.3f | lr=%.2e | ema_d=%.4f | %.2fs/st (%.2f samp/s) | vram=%.1fGB | ETA=%.1fh",
                    cfg.scheme,
                    step,
                    target_steps,
                    ep_float,
                    cfg.epochs,
                    step_loss_sum,
                    ema_loss,
                    loss_min,
                    grad_norm,
                    cur_lr,
                    decay,
                    dt,
                    samp_s,
                    peak_gb,
                    eta_h,
                )
                writer.add_scalar("train/loss", step_loss_sum, step)
                writer.add_scalar("train/loss_ema", ema_loss, step)
                writer.add_scalar("train/grad_norm", grad_norm, step)
                writer.add_scalar("train/lr", cur_lr, step)
                writer.add_scalar("perf/samples_per_sec", samp_s, step)
                writer.add_scalar("perf/vram_peak_gb", peak_gb, step)
                with self.metrics_jsonl_path.open("a", encoding="utf-8") as mf:
                    mf.write(
                        json.dumps(
                            {
                                "ts": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                                "step": step,
                                "epoch": round(ep_float, 4),
                                "loss": round(step_loss_sum, 6),
                                "loss_ema": round(ema_loss, 6),
                                "grad_norm": round(grad_norm, 4),
                                "lr": cur_lr,
                                "step_sec": round(dt, 2),
                                "step_sec_ema": round(step_sec_ema, 2),
                                "samp_s": round(samp_s, 2),
                                "vram_peak_gb": round(peak_gb, 2),
                            }
                        )
                        + "\n"
                    )
                write_status("training", step, cur_lr, step_loss_sum, grad_norm, decay, dt)

            if cfg.smoke_steps == 0:
                is_epoch_end = step % steps_per_epoch == 0 or step == total_steps
                is_half_epoch = step % steps_per_epoch == half_epoch_steps
                if is_epoch_end:
                    ema_updater.flush()
                    ep_num = min(cfg.epochs, round(step / steps_per_epoch))
                    ep_name = f"epoch_{ep_num}_step_{step:06d}"
                    out_ep_dir = self.output_dir / ep_name
                    write_status(f"saving_epoch_{ep_num}", step, cur_lr, step_loss_sum, grad_norm, decay, dt)
                    t_sv = time.time()
                    meta = {
                        "scheme": cfg.scheme,
                        "scheme_label": cfg.scheme_label,
                        "epoch": ep_num,
                        "step": step,
                        "total_steps": total_steps,
                        "samples_seen": step * cfg.global_batch_size,
                        "loss": step_loss_sum,
                        "loss_ema": ema_loss,
                        "loss_min": loss_min,
                        "lr": cur_lr,
                        "ema_decay": cfg.ema_decay,
                        "global_batch_size": cfg.global_batch_size,
                    }
                    sz_gb = export_deploy_checkpoint(ema_updater.ema_cpu, ref_dtypes, cfg.ckpt_dir, cfg.norm_stats, out_ep_dir, meta)
                    self.mirror.mirror_tree(out_ep_dir, ep_name)
                    saved_epochs = [e for e in saved_epochs if e["epoch"] != ep_num]
                    saved_epochs.append(
                        {
                            "epoch": ep_num,
                            "step": step,
                            "size_gb": round(sz_gb, 2),
                            "saved_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                            "dir": ep_name,
                        }
                    )
                    saved_epochs.sort(key=lambda x: x["epoch"])
                    log_ok("Exported deployable EMA checkpoint -> %s (%.2f GB in %.1fs)", out_ep_dir, sz_gb, time.time() - t_sv, logger_name="piper_dagger.trainer")
                    write_status("training", step, cur_lr, step_loss_sum, grad_norm, decay, dt)

                if is_epoch_end or is_half_epoch:
                    ep_num_cur = min(cfg.epochs, round(step / steps_per_epoch)) if is_epoch_end else None
                    want_mirror = bool(is_epoch_end and ep_num_cur in sync_mirror_epochs)
                    save_full_resume(step, cur_lr, step_loss_sum, grad_norm, decay, dt, sync_mirror=want_mirror, ep_tag=ep_num_cur)

        ema_updater.flush()
        if cfg.smoke_steps > 0:
            sm_dir = self.output_dir / f"smoke_step_{target_steps:06d}"
            export_deploy_checkpoint(
                ema_updater.ema_cpu,
                ref_dtypes,
                cfg.ckpt_dir,
                cfg.norm_stats,
                sm_dir,
                {"scheme": cfg.scheme, "smoke": True, "step": target_steps},
            )
            save_full_resume(target_steps, cur_lr, step_loss_sum, grad_norm, decay, dt)
            log_ok("Smoke training complete -> %s (%.1fs)", sm_dir, time.time() - t_run_start, logger_name="piper_dagger.trainer")
            writer.close()
            return sm_dir

        write_status("completed", target_steps, cur_lr, step_loss_sum, grad_norm, decay, dt)
        self.sync_logs(writer)
        log_ok("Training complete for Scheme %s in %.2fh", cfg.scheme, (time.time() - t_run_start) / 3600.0, logger_name="piper_dagger.trainer")
        writer.close()
        return self.output_dir
