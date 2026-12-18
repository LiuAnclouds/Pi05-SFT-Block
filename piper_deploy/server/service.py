"""Multi-GPU process-pool WebSocket coordinator with atomic Stage 2 hot-reload."""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import logging
import multiprocessing as mp
import os
from pathlib import Path
import signal
import subprocess
import threading
import time
import traceback
from typing import Any
import uuid

import cv2
import numpy as np

from piper_deploy.common.logging_utils import log_ok, style, use_ansi_color
from piper_deploy.config import ServerConfig
from piper_deploy.server.runner import CompiledStage1Runner
from piper_deploy.transport.codec import pack_msgpack, unpack_msgpack


def _extract_latest_obs_payload(req: dict[str, Any]) -> tuple[Any, Any]:
    """Extract the latest front and wrist camera payloads from an inference request.

    Supports single payloads, stacked history lists, and legacy ``head`` /
    ``left_wrist`` key aliases.

    Args:
        req: Unpacked msgpack request dictionary containing an ``"images"`` mapping.

    Returns:
        Tuple ``(front_raw, wrist_raw)`` ready for GPU worker image decoding.

    Raises:
        ValueError: If either required camera key is missing.
    """
    images = req["images"]
    front_raw = images.get("front", images.get("head"))
    wrist_raw = images.get("wrist", images.get("left_wrist"))
    if front_raw is None or wrist_raw is None:
        raise ValueError(f"Expected front+wrist images, got keys {list(images.keys())}")
    if isinstance(front_raw, list):
        front_raw = front_raw[-1]
    if isinstance(wrist_raw, list):
        wrist_raw = wrist_raw[-1]
    return front_raw, wrist_raw


def query_nvidia_gpus() -> list[dict[str, float | int]]:
    """Query physical GPU free and total VRAM via ``nvidia-smi``.

    Returns:
        List of dicts with keys ``index``, ``free_gb``, and ``total_gb``.
    """
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.free,memory.total", "--format=csv,noheader,nounits"],
        text=True,
    )
    gpus: list[dict[str, float | int]] = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 3:
            gpus.append(
                {
                    "index": int(parts[0]),
                    "free_gb": float(parts[1]) / 1024.0,
                    "total_gb": float(parts[2]) / 1024.0,
                }
            )
    return gpus


def resolve_target_gpus(devices_spec: str, min_free_gb: float) -> list[int]:
    """Select physical GPU indices according to an explicit list or ``"auto"`` filter.

    Args:
        devices_spec: Comma-separated GPU indices (e.g. ``"0,1,2"``) or ``"auto"``.
        min_free_gb: Minimum free VRAM in GiB when ``devices_spec == "auto"``.

    Returns:
        Ordered list of physical GPU indices.

    Raises:
        RuntimeError: If no GPUs satisfy the free-VRAM requirement.
    """
    if devices_spec.strip().lower() != "auto":
        return [int(tok.strip().replace("cuda:", "")) for tok in devices_spec.split(",") if tok.strip()]
    eligible = [int(g["index"]) for g in query_nvidia_gpus() if float(g["free_gb"]) >= float(min_free_gb)]
    if not eligible:
        raise RuntimeError(f"No GPUs found with >= {min_free_gb:.1f} GiB free VRAM.")
    return eligible


def _gpu_worker_main(phys_gpu: int, cfg: dict[str, Any], conn: Any) -> None:
    """Process entrypoint for an isolated single-GPU inference worker.

    Args:
        phys_gpu: Physical GPU index bound via ``CUDA_VISIBLE_DEVICES``.
        cfg: Worker configuration dictionary.
        conn: Multiprocessing pipe endpoint shared with the coordinator.
    """
    os.environ["CUDA_VISIBLE_DEVICES"] = str(phys_gpu)
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(cfg["compile_cache_dir"])
    os.environ["TORCHINDUCTOR_FX_GRAPH_CACHE"] = "1"
    cv2.setNumThreads(1)

    try:
        import torch

        torch.set_num_threads(4)
        if torch.cuda.device_count() < 1:
            raise RuntimeError(f"Worker for physical cuda:{phys_gpu} sees 0 CUDA devices.")
        runner = CompiledStage1Runner(phys_gpu, cfg)
        warm_info = runner.run_warmup()
        conn.send({"type": "ready", "ok": True, **warm_info})
    except Exception:
        conn.send({"type": "ready", "ok": False, "gpu": f"cuda:{phys_gpu}", "error": traceback.format_exc()})
        conn.close()
        return

    while True:
        try:
            task = conn.recv()
        except EOFError:
            break
        if task is None or task.get("op") == "shutdown":
            break
        try:
            conn.send(runner.handle_task(task))
        except Exception:
            conn.send({"ok": False, "gpu": f"cuda:{phys_gpu}", "error": traceback.format_exc()})
    conn.close()


@dataclass
class GPUWorkerHandle:
    """Handle tracking one isolated GPU worker process and its IPC pipe."""

    phys_gpu: int
    proc: mp.Process
    conn: Any
    warm_info: dict[str, Any]
    healthy: bool = True
    served_count: int = 0

    @property
    def gpu_label(self) -> str:
        """Human-readable CUDA device label (e.g. ``'cuda:0'``)."""
        return f"cuda:{self.phys_gpu}"


class MultiGPUPolicyService:
    """Async WebSocket policy server managing a pool of isolated GPU workers.

    Supports concurrent multi-GPU inference, automatic worker eviction on IPC
    timeout, per-request 10-step/5-step denoising hot-switching, and atomic
    multi-GPU ``reload_stage2`` weight swaps without dropping in-flight frames.
    """

    def __init__(self, cfg: ServerConfig) -> None:
        """Spawn and warm up all configured GPU workers.

        Args:
            cfg: Validated :class:`ServerConfig` instance.
        """
        cfg.validate()
        self.cfg = cfg
        self.compile_cache_dir = Path(cfg.compile_cache_dir)
        self.compile_cache_dir.mkdir(parents=True, exist_ok=True)
        Path(cfg.save_dir).mkdir(parents=True, exist_ok=True)
        Path(cfg.log_dir).mkdir(parents=True, exist_ok=True)

        self.target_gpus = resolve_target_gpus(cfg.devices, cfg.min_free_gb)
        logging.info(
            "POOL    | GPUs=%s | compile=%s | steps=s1:%d/s2:%d",
            [f"cuda:{i}" for i in self.target_gpus],
            cfg.compile_mode,
            cfg.stage1_num_steps,
            cfg.stage2_num_steps,
        )

        self.workers: list[GPUWorkerHandle] = []
        self._start_workers()

        self.worker_queue: asyncio.Queue[GPUWorkerHandle] | None = None
        self.reload_lock: asyncio.Lock | None = None
        self.worker_pool = ThreadPoolExecutor(max_workers=max(1, len(self.workers)))
        self.state_lock = threading.Lock()
        self.session: str | None = None
        self.ready_file: Path | None = None

        first_warm = self.workers[0].warm_info if self.workers else {}
        self.stage2_version = 1 if cfg.stage2_checkpoint else 0
        self.stage2_ckpt = cfg.stage2_checkpoint
        self.stage2_norm_mode = str(first_warm.get("stage2_norm_mode", "none"))
        self.stage2_step = first_warm.get("stage2_step")
        self.stage2_exp_name = first_warm.get("stage2_exp_name")
        self.stage2_act_span = first_warm.get("stage2_act_span")

        self.metadata: dict[str, Any] = {
            "protocol": "piper-rlt-stage2-v1",
            "config_name": cfg.config_name,
            "checkpoint": cfg.stage1_checkpoint,
            "norm_stats": cfg.norm_stats_path,
            "stage2_ckpt": self.stage2_ckpt,
            "stage2_norm_mode": self.stage2_norm_mode,
            "stage2_step": self.stage2_step,
            "stage2_exp_name": self.stage2_exp_name,
            "stage2_act_span": self.stage2_act_span,
            "stage2_version": self.stage2_version,
            "action_shape": [50, 7],
            "exec_horizon": cfg.exec_horizon,
            "z_dim": 2048,
            "units": "six joint positions in degrees; gripper width in mm (0..100)",
            "default_prompt": cfg.default_prompt,
            "num_steps": cfg.stage2_num_steps,
            "stage1_num_steps": cfg.stage1_num_steps,
            "compile_mode": cfg.compile_mode,
            "devices": [w.gpu_label for w in self.workers],
            "num_workers": len(self.workers),
            "warmup": {w.gpu_label: w.warm_info for w in self.workers},
        }

    def _spawn_one_worker(self, phys_gpu: int, worker_cfg: dict[str, Any]) -> GPUWorkerHandle:
        """Spawn a single isolated GPU worker process."""
        ctx = mp.get_context("spawn")
        parent_conn, child_conn = ctx.Pipe()
        prev_cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
        os.environ["CUDA_VISIBLE_DEVICES"] = str(phys_gpu)
        try:
            proc = ctx.Process(target=_gpu_worker_main, args=(phys_gpu, worker_cfg, child_conn), daemon=False)
            proc.start()
        finally:
            if prev_cvd is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = prev_cvd
        child_conn.close()
        return GPUWorkerHandle(phys_gpu=phys_gpu, proc=proc, conn=parent_conn, warm_info={})

    def _wait_worker_ready(self, handle: GPUWorkerHandle) -> None:
        """Block until a worker completes model load and CUDA Graph warmup."""
        msg = handle.conn.recv()
        if not msg.get("ok"):
            raise RuntimeError(f"Worker {handle.gpu_label} startup failed:\n{msg.get('error')}")
        handle.warm_info = msg
        log_ok(
            "WARMUP  | %s | warm1=%7.1fms | s1(%d)=%5.1fms | s2(%d)=%5.1fms | vram=%.2fGB | ok=%s",
            handle.gpu_label,
            msg["warm1_ms"],
            msg["stage1_num_steps"],
            msg["steady_s1_ms"],
            msg["num_steps"],
            msg["steady_s2_ms"],
            msg["vram_gb"],
            msg["finite"],
        )

    def _start_workers(self) -> None:
        """Start GPU workers, populating the compile cache once when cold."""
        worker_cfg = self.cfg.to_dict()
        cache_populated = any(self.compile_cache_dir.iterdir())
        try:
            if not cache_populated and len(self.target_gpus) > 1 and self.cfg.compile_mode != "none":
                first = self._spawn_one_worker(self.target_gpus[0], worker_cfg)
                self.workers.append(first)
                self._wait_worker_ready(first)
                rest = [self._spawn_one_worker(g, worker_cfg) for g in self.target_gpus[1:]]
                self.workers.extend(rest)
                for handle in rest:
                    self._wait_worker_ready(handle)
            else:
                handles = [self._spawn_one_worker(g, worker_cfg) for g in self.target_gpus]
                self.workers.extend(handles)
                for handle in handles:
                    self._wait_worker_ready(handle)
        except Exception:
            self.close()
            raise

    def init_async_primitives(self) -> None:
        """Initialize asyncio queues and locks inside the running event loop."""
        self.worker_queue = asyncio.Queue()
        for worker in self.workers:
            self.worker_queue.put_nowait(worker)
        self.reload_lock = asyncio.Lock()

    def _evict_worker(self, worker: GPUWorkerHandle, reason: str) -> None:
        """Remove and terminate a wedged or crashed GPU worker from the pool."""
        worker.healthy = False
        logging.error("EVICT   | removing unhealthy GPU worker %s (%s)", worker.gpu_label, reason)
        try:
            worker.conn.close()
        except Exception:
            pass
        try:
            if worker.proc.is_alive():
                worker.proc.terminate()
        except Exception:
            pass

    async def _run_on_gpu(self, payload: dict[str, Any], *, rpc_timeout: float = 10.0) -> tuple[dict[str, Any], float]:
        """Borrow an idle GPU worker, execute an RPC with timeout, and return it to the pool.

        Args:
            payload: IPC dictionary sent to the worker.
            rpc_timeout: Maximum seconds to wait for a worker response before eviction.

        Returns:
            Tuple ``(worker_response, queue_wait_ms)``.
        """
        assert self.worker_queue is not None
        if not any(w.healthy for w in self.workers):
            raise RuntimeError("No healthy GPU workers remaining in pool.")
        t_q0 = time.monotonic()
        worker = await self.worker_queue.get()
        queue_ms = 1000.0 * (time.monotonic() - t_q0)
        requeue = True
        try:
            if not worker.healthy or not worker.proc.is_alive():
                requeue = False
                self._evict_worker(worker, "worker exited")
                raise RuntimeError(f"GPU worker {worker.gpu_label} is not alive.")
            loop = asyncio.get_running_loop()

            def _rpc() -> dict[str, Any]:
                worker.conn.send(payload)
                if not worker.conn.poll(rpc_timeout):
                    raise TimeoutError(f"GPU worker {worker.gpu_label} timed out after {rpc_timeout:.1f}s")
                return worker.conn.recv()

            try:
                resp = await loop.run_in_executor(self.worker_pool, _rpc)
            except (TimeoutError, EOFError, BrokenPipeError, OSError) as exc:
                requeue = False
                self._evict_worker(worker, str(exc))
                raise RuntimeError(f"GPU worker {worker.gpu_label} transport error: {exc}") from exc

            if not resp.get("ok"):
                if not worker.proc.is_alive():
                    requeue = False
                    self._evict_worker(worker, "worker crashed during task")
                raise RuntimeError(f"GPU worker {worker.gpu_label} error:\n{resp.get('error')}")
            worker.served_count += 1
            return resp, queue_ms
        finally:
            if requeue and worker.healthy and worker.proc.is_alive():
                self.worker_queue.put_nowait(worker)

    def _health(self) -> dict[str, Any]:
        """Build a thread-safe server health snapshot."""
        with self.state_lock:
            return {
                "ok": True,
                "session": self.session,
                "devices": [w.gpu_label for w in self.workers if w.healthy],
                "num_workers": sum(1 for w in self.workers if w.healthy),
                "worker_counts": {w.gpu_label: w.served_count for w in self.workers},
                "compile_mode": self.cfg.compile_mode,
                "num_steps": self.cfg.stage2_num_steps,
                "stage1_num_steps": self.cfg.stage1_num_steps,
                "stage2_ckpt": self.stage2_ckpt,
                "stage2_norm_mode": self.stage2_norm_mode,
                "stage2_step": self.stage2_step,
                "stage2_exp_name": self.stage2_exp_name,
                "stage2_version": self.stage2_version,
            }

    async def _handle_reload_stage2(self, req: dict[str, Any]) -> dict[str, Any]:
        """Atomically drain all healthy GPUs and swap their Stage 2 weights in parallel.

        Args:
            req: Request dictionary containing ``"stage2_ckpt"``.

        Returns:
            Reload confirmation dictionary including version and per-GPU swap latency.
        """
        assert self.worker_queue is not None and self.reload_lock is not None
        ckpt_path = str(req.get("stage2_ckpt") or "").strip()
        if not ckpt_path or not Path(ckpt_path).is_file():
            raise FileNotFoundError(f"Stage 2 checkpoint not found: {ckpt_path!r}")

        t0 = time.monotonic()
        async with self.reload_lock:
            t_lock = time.monotonic()
            healthy_n = sum(1 for w in self.workers if w.healthy and w.proc.is_alive())
            if healthy_n == 0:
                raise RuntimeError("No healthy GPU workers available for reload_stage2.")
            acquired: list[GPUWorkerHandle] = []
            try:
                for _ in range(healthy_n):
                    acquired.append(await self.worker_queue.get())
                t_drain = time.monotonic()
                loop = asyncio.get_running_loop()

                def _rpc_reload(w: GPUWorkerHandle) -> dict[str, Any]:
                    w.conn.send({"op": "reload_stage2", "stage2_ckpt": ckpt_path})
                    if not w.conn.poll(30.0):
                        raise TimeoutError(f"reload_stage2 timed out on {w.gpu_label}")
                    return w.conn.recv()

                results = await asyncio.gather(
                    *(loop.run_in_executor(self.worker_pool, _rpc_reload, w) for w in acquired)
                )
            finally:
                for w in acquired:
                    if w.healthy and w.proc.is_alive():
                        self.worker_queue.put_nowait(w)

            t_done = time.monotonic()
            errors = [f"{r.get('gpu')}: {r.get('error')}" for r in results if not r.get("ok")]
            if errors:
                raise RuntimeError("Stage 2 reload failed: " + "; ".join(errors))

            first = results[0]
            with self.state_lock:
                self.stage2_version += 1
                self.stage2_ckpt = first["stage2_ckpt"]
                self.stage2_norm_mode = first["stage2_norm_mode"]
                self.stage2_step = first.get("stage2_step")
                self.stage2_exp_name = first.get("stage2_exp_name")
                self.stage2_act_span = first.get("stage2_act_span")
                self.metadata.update(
                    {
                        "stage2_ckpt": self.stage2_ckpt,
                        "stage2_norm_mode": self.stage2_norm_mode,
                        "stage2_step": self.stage2_step,
                        "stage2_exp_name": self.stage2_exp_name,
                        "stage2_act_span": self.stage2_act_span,
                        "stage2_version": self.stage2_version,
                    }
                )
                new_ver = self.stage2_version
                ready_path = self.ready_file
                snapshot = dict(self.metadata)

            if ready_path is not None:
                tmp = ready_path.with_suffix(".json.tmp")
                tmp.write_text(json.dumps({"pid": os.getpid(), **snapshot}, indent=2) + "\n", encoding="utf-8")
                tmp.replace(ready_path)

        total_ms = 1000.0 * (t_done - t0)
        log_ok(
            "RELOAD  | v=%d | total=%.1fms (drain=%.1fms swap=%.1fms) | ckpt=%s",
            new_ver,
            total_ms,
            1000.0 * (t_drain - t_lock),
            1000.0 * (t_done - t_drain),
            Path(ckpt_path).name,
        )
        return {
            "op": "reload_stage2",
            "ok": True,
            "stage2_version": new_ver,
            "stage2_ckpt": self.stage2_ckpt,
            "total_ms": round(total_ms, 2),
        }

    async def _handle_infer(self, req: dict[str, Any]) -> dict[str, Any]:
        """Execute one inference request with automatic 10-step/5-step routing.

        Args:
            req: Unpacked inference request containing ``images``, ``state``, and
                optional ``rlt_switch``, ``prompt``, ``noise_seed``, ``num_steps``.

        Returns:
            Inference response dictionary containing ``actions``, ``policy_source``,
            ``num_steps_used``, and ``server_timing``.
        """
        t0 = time.monotonic()
        front_raw, wrist_raw = _extract_latest_obs_payload(req)
        state = np.asarray(req["state"], dtype=np.float32).reshape(7)
        prompt = str(req.get("prompt") or self.cfg.default_prompt)
        rlt_switch = bool(req.get("rlt_switch", False))

        wresp, queue_ms = await self._run_on_gpu(
            {
                "op": "infer",
                "front_raw": front_raw,
                "wrist_raw": wrist_raw,
                "state": state,
                "prompt": prompt,
                "rlt_switch": rlt_switch,
                "noise_seed": req.get("noise_seed"),
                "num_steps": req.get("num_steps"),
            }
        )
        feat = wresp["feat"]
        actions = wresp["actions"]
        policy_source = str(wresp["policy_source"])
        used_steps = int(wresp["num_steps_used"])
        s2_ver = self.stage2_version
        timing = {
            "decode_ms": float(wresp["decode_ms"]),
            "infer_ms": float(wresp["infer_ms"]),
            "total_ms": 1000.0 * (time.monotonic() - t0),
            "queue_ms": float(queue_ms),
            "gpu": wresp["gpu"],
            "num_steps": used_steps,
            "stage2_version": s2_ver,
            "stage2_norm_mode": wresp.get("stage2_norm_mode", self.stage2_norm_mode),
        }
        c_en = use_ansi_color()
        src_badge = style(
            f"s2_v{s2_ver:<8}" if policy_source == "stage2_actor" else f"{policy_source:<12}",
            "1;92" if policy_source == "stage2_actor" else "96",
            color=c_en,
        )
        sw_badge = style("ON ", "1;93", color=c_en) if rlt_switch else style("OFF", "90", color=c_en)
        act0_str = ", ".join(f"{float(v):+.1f}" for v in actions[0])
        logging.info(
            "INFER   | %s | src=%s | sw=%s | st=%2d | total=%5.1fms (gpu=%5.1fms) | act0=[%s]",
            wresp["gpu"],
            src_badge,
            sw_badge,
            used_steps,
            timing["total_ms"],
            timing["infer_ms"],
            act0_str,
        )
        return {
            "op": "infer",
            "session": req.get("session", self.session),
            "episode_id": req.get("episode_id"),
            "chunk_id": req.get("chunk_id"),
            "actions": actions.astype(np.float32),
            "ref_chunk": feat["ref_chunk"].astype(np.float32),
            "policy_source": policy_source,
            "num_steps_used": used_steps,
            "z_rl_norm": float(np.linalg.norm(feat["z_rl"])),
            "server_timing": timing,
        }

    async def handle_request(self, req: dict[str, Any]) -> dict[str, Any]:
        """Dispatch an incoming WebSocket RPC dictionary by ``op`` name.

        Args:
            req: Unpacked msgpack request dictionary.

        Returns:
            Response dictionary ready for msgpack serialization.
        """
        op = str(req.get("op", "infer"))
        if op == "health":
            return self._health()
        if op == "reload_stage2":
            return await self._handle_reload_stage2(req)
        if op == "infer":
            return await self._handle_infer(req)
        raise ValueError(f"Unsupported op: {op!r}")

    async def connection(self, socket: Any) -> None:
        """Serve one persistent msgpack WebSocket client connection.

        Args:
            socket: Connected ``websockets`` server protocol instance.
        """
        try:
            with self.state_lock:
                self.session = uuid.uuid4().hex
                handshake = {**self.metadata, "session": self.session}
            await socket.send(pack_msgpack(handshake))
            async for message in socket:
                req = unpack_msgpack(message)
                resp = await self.handle_request(req)
                await socket.send(pack_msgpack(resp))
        except Exception:
            logging.exception("Policy WebSocket connection error")
            try:
                await socket.send(traceback.format_exc())
                await socket.close(code=1011)
            except Exception:
                pass

    def close(self) -> None:
        """Gracefully shut down all GPU worker processes and thread pools."""
        for w in self.workers:
            try:
                if w.proc.is_alive():
                    w.conn.send({"op": "shutdown"})
            except Exception:
                pass
            try:
                w.conn.close()
            except Exception:
                pass
        for w in self.workers:
            try:
                w.proc.join(timeout=3.0)
                if w.proc.is_alive():
                    w.proc.terminate()
                    w.proc.join(timeout=2.0)
                if w.proc.is_alive():
                    w.proc.kill()
            except Exception:
                pass
        if hasattr(self, "worker_pool"):
            self.worker_pool.shutdown(wait=False)

    async def serve_forever(self) -> None:
        """Start the WebSocket listener, publish ``server_ready.json``, and wait for SIGINT/SIGTERM."""
        from websockets.asyncio.server import serve

        self.init_async_primitives()
        ready_file = Path(self.cfg.log_dir) / "server_ready.json"
        self.ready_file = ready_file
        stop_event = asyncio.Event()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, stop_event.set)
            except NotImplementedError:
                pass
        try:
            async with serve(
                self.connection,
                self.cfg.host,
                self.cfg.port,
                compression=None,
                max_size=32 * 1024 * 1024,
                max_queue=16,
                ping_interval=None,
            ):
                ready_file.write_text(
                    json.dumps({"pid": os.getpid(), **self.metadata}, indent=2) + "\n",
                    encoding="utf-8",
                )
                log_ok(
                    "READY   | ws://%s:%d | workers=%d | steps=s1:%d/s2:%d | stage2=%s",
                    self.cfg.host,
                    self.cfg.port,
                    len(self.workers),
                    self.cfg.stage1_num_steps,
                    self.cfg.stage2_num_steps,
                    self.stage2_exp_name or "none",
                )
                await stop_event.wait()
        finally:
            ready_file.unlink(missing_ok=True)
            self.close()
