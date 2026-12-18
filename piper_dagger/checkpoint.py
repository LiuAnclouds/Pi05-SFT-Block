from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import shutil
import time
from typing import Any

import safetensors
import safetensors.torch
import torch

logger = logging.getLogger("piper_dagger.ckpt")

SAFETENSOR_DTYPE_MAP: dict[str, torch.dtype] = {
    "F32": torch.float32,
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F64": torch.float64,
    "I64": torch.int64,
    "I32": torch.int32,
}


def atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def read_reference_dtypes(ckpt_dir: str | Path) -> dict[str, torch.dtype]:
    model_file = Path(ckpt_dir) / "model.safetensors"
    if not model_file.is_file():
        raise FileNotFoundError(f"Base safetensors checkpoint not found: {model_file}")
    dtypes: dict[str, torch.dtype] = {}
    with safetensors.safe_open(str(model_file), framework="pt", device="cpu") as f:
        for k in f.keys():
            dt_str = f.get_slice(k).get_dtype()
            dtypes[k] = SAFETENSOR_DTYPE_MAP.get(dt_str, torch.bfloat16)
    return dtypes


def export_deploy_checkpoint(
    ema_cpu: dict[str, torch.Tensor],
    ref_dtypes: dict[str, torch.dtype],
    ckpt_src_dir: str | Path,
    norm_stats_src: str | Path,
    out_dir: Path,
    meta: dict[str, Any],
) -> float:
    # 按底座 checkpoint 原张量精度导出可部署的混合精度 safetensors 权重目录
    out_dir.mkdir(parents=True, exist_ok=True)
    export_sd: dict[str, torch.Tensor] = {}
    for k, v in ema_cpu.items():
        target_dtype = ref_dtypes.get(k, torch.bfloat16)
        export_sd[k] = v.detach().to(device="cpu", dtype=target_dtype).contiguous()

    tmp_file = out_dir / "model.safetensors.tmp"
    final_file = out_dir / "model.safetensors"
    safetensors.torch.save_file(export_sd, str(tmp_file))
    os.replace(tmp_file, final_file)

    cfg_src = Path(ckpt_src_dir) / "config.json"
    if cfg_src.is_file():
        shutil.copy2(cfg_src, out_dir / "config.json")
    ns_dst = out_dir / "local" / "piper_shape_sorting_combined_openpi_v21" / "norm_stats.json"
    ns_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(norm_stats_src, ns_dst)
    shutil.copy2(norm_stats_src, out_dir / "norm_stats.json")
    atomic_write_json(out_dir / "meta.json", meta)
    return final_file.stat().st_size / (1024**3)


def pick_resume_file(local_resume_path: Path, mirror_dir: Path | None = None, min_bytes: int = 1024**3) -> Path | None:
    if local_resume_path.is_file() and local_resume_path.stat().st_size >= min_bytes:
        return local_resume_path
    if mirror_dir is None or not mirror_dir.is_dir():
        return None
    candidates: list[Path] = list(mirror_dir.glob("resume_*.pt"))
    mirror_latest = mirror_dir / "latest_resume.pt"
    if mirror_latest.is_file():
        candidates.append(mirror_latest)
    valid = [p for p in candidates if p.is_file() and p.stat().st_size >= min_bytes]
    if not valid:
        return None
    valid.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return valid[0]


class CheckpointMirror:
    # 可选的远端/挂载目录镜像器（例如 NFS / Google Drive），与本地训练主流程完全解耦
    def __init__(self, mirror_dir: str | Path | None) -> None:
        self.mirror_dir = Path(mirror_dir) if mirror_dir else None
        if self.mirror_dir is not None:
            try:
                self.mirror_dir.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                logger.warning("Unable to initialize mirror directory %s: %s", self.mirror_dir, exc)

    @property
    def enabled(self) -> bool:
        return self.mirror_dir is not None

    def mirror_file(self, src: Path, rel_name: str) -> bool:
        if self.mirror_dir is None or not src.is_file():
            return False
        dst = self.mirror_dir / rel_name
        try:
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp_dst = dst.with_suffix(dst.suffix + ".tmp")
            shutil.copy2(src, tmp_dst)
            os.replace(tmp_dst, dst)
            return True
        except OSError as exc:
            logger.warning("Mirror copy failed for %s -> %s: %s", src.name, dst, exc)
            return False

    def mirror_tree(self, src_dir: Path, rel_name: str) -> bool:
        if self.mirror_dir is None or not src_dir.is_dir():
            return False
        dst = self.mirror_dir / rel_name
        try:
            if dst.exists():
                shutil.rmtree(dst, ignore_errors=True)
            shutil.copytree(src_dir, dst)
            return True
        except OSError as exc:
            logger.warning("Mirror directory sync failed for %s -> %s: %s", src_dir.name, dst, exc)
            return False

    def mirror_resume_rotating(self, local_resume: Path, *, step: int, epoch_tag: int | None = None) -> bool:
        if self.mirror_dir is None or not local_resume.is_file():
            return False
        tag = f"ep{epoch_tag}" if epoch_tag is not None else f"s{step}"
        dst = self.mirror_dir / f"resume_{tag}_step_{step:06d}.pt"
        t0 = time.monotonic()
        try:
            shutil.copy2(local_resume, dst)
            for old_p in list(self.mirror_dir.glob("resume_*.pt")) + [self.mirror_dir / "latest_resume.pt"]:
                if old_p != dst and old_p.exists():
                    old_p.unlink(missing_ok=True)
            logger.info("Mirrored resume state -> %s (%.1fs)", dst, time.monotonic() - t0)
            return True
        except OSError as exc:
            logger.warning("Resume mirror skipped (safe on local storage): %s", exc)
            return False
