"""Crash-safe asynchronous episode writer with real-time H.264 video streaming.

Key durability guarantees:
  1. In-flight episodes stream BGR camera frames to dedicated background video
     encoder threads inside ``.pending/`` staging folders.
  2. Episode finalization writes ``data.parquet``, ``final_*.jpg``, and ``meta.json``,
     atomically renames the folder into ``episodes/episode_XXXXXX_<id>/``, and
     appends to ``episodes.jsonl`` with ``flush() + os.fsync()``.
  3. On startup, reconciles any published ``episode_*`` directories missing from
     ``episodes.jsonl`` and sweeps stale ``.pending/`` staging directories.
"""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
from queue import Empty, Full, Queue
import shutil
import threading
import time
from typing import Any, Callable
import uuid

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from piper_deploy.client.motion import FPS
from piper_deploy.client.types import EpisodeFrame

DEFAULT_VIDEO_ENCODING: dict[str, Any] = {
    "codec": "h264",
    "crf": 18,
    "preset": "veryfast",
    "gop": 2,
}


def _ensure_bgr(frame_or_bytes: Any) -> np.ndarray:
    """Convert a camera frame wrapper, BGR ndarray, or JPEG bytes to contiguous BGR uint8.

    Args:
        frame_or_bytes: Object with ``.image`` / ``.jpeg``, ``np.ndarray``, or JPEG ``bytes``.

    Returns:
        Contiguous uint8 BGR image ``[H, W, 3]``.
    """
    if hasattr(frame_or_bytes, "image") and frame_or_bytes.image is not None:
        arr = np.asarray(frame_or_bytes.image, dtype=np.uint8)
        if arr.ndim == 3 and arr.shape[2] == 3:
            return np.ascontiguousarray(arr)
    if isinstance(frame_or_bytes, np.ndarray):
        arr = np.asarray(frame_or_bytes, dtype=np.uint8)
        if arr.ndim == 3 and arr.shape[2] == 3:
            return np.ascontiguousarray(arr)
    raw = frame_or_bytes.jpeg if getattr(frame_or_bytes, "jpeg", None) is not None else bytes(frame_or_bytes)
    img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        raise ValueError("Failed to decode JPEG frame.")
    return np.ascontiguousarray(img)


def _encode_jpeg_bytes(frame_or_bytes: Any, quality: int = 85) -> bytes:
    """Encode an image or pass through pre-encoded JPEG bytes for terminal snapshots.

    Args:
        frame_or_bytes: Camera frame wrapper, BGR ndarray, or JPEG bytes.
        quality: JPEG compression quality in ``[1, 100]``.

    Returns:
        Raw JPEG byte buffer.
    """
    if getattr(frame_or_bytes, "jpeg", None) is not None:
        return bytes(frame_or_bytes.jpeg)
    if isinstance(frame_or_bytes, (bytes, bytearray, memoryview)):
        return bytes(frame_or_bytes)
    bgr = _ensure_bgr(frame_or_bytes)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("Failed to encode snapshot JPEG.")
    return buf.tobytes()


class StreamingVideoWriter:
    """Real-time background MP4 video writer (PyAV H.264 with OpenCV ``mp4v`` fallback)."""

    def __init__(
        self,
        path: Path,
        fps: int,
        shape: tuple[int, int, int],
        encoding: dict[str, Any] | None = None,
        name: str = "piper-video",
    ) -> None:
        """Start a dedicated background encoder thread for one camera stream.

        Args:
            path: Output ``.mp4`` path inside staging directory.
            fps: Target frame rate.
            shape: First frame shape ``(H, W, 3)`` (rounded down to even H/W for yuv420p).
            encoding: Optional codec settings overriding :data:`DEFAULT_VIDEO_ENCODING`.
            name: Thread name for diagnostics.
        """
        self.path = Path(path)
        self.fps = int(fps)
        h, w = int(shape[0]), int(shape[1])
        self.height = h - (h % 2)
        self.width = w - (w % 2)
        if self.height <= 0 or self.width <= 0:
            raise ValueError(f"Invalid video dimensions: {(h, w)}")
        self.encoding = {**DEFAULT_VIDEO_ENCODING, **(encoding or {})}
        self.queue: Queue[np.ndarray] = Queue(maxsize=max(120, self.fps * 6))
        self.sealed = threading.Event()
        self.cancelled = threading.Event()
        self.ready = threading.Event()
        self.error: BaseException | None = None
        self.frames = 0
        self.thread = threading.Thread(target=self._run, name=name, daemon=True)
        self.thread.start()
        self.ready.wait()
        if self.error is not None:
            raise self.error

    def append(self, image_bgr: np.ndarray) -> None:
        """Enqueue one BGR frame for asynchronous video encoding.

        Args:
            image_bgr: Contiguous uint8 BGR image ``[H, W, 3]``.
        """
        if self.error is not None:
            raise self.error
        if self.cancelled.is_set() or self.sealed.is_set():
            raise RuntimeError(f"VideoWriter {self.path.name} is already closed.")
        try:
            self.queue.put_nowait(image_bgr)
        except Full:
            self.queue.put(image_bgr, timeout=1.0)

    def seal(self) -> None:
        """Signal that no further frames will arrive and flush the encoder."""
        self.sealed.set()

    def cancel(self) -> None:
        """Abort encoding immediately and discard queued frames."""
        self.cancelled.set()
        self.sealed.set()

    def _prepare(self, img: np.ndarray) -> np.ndarray:
        """Resize if needed to match stream dimensions and ensure C-contiguity."""
        if img.shape[0] != self.height or img.shape[1] != self.width:
            img = cv2.resize(img, (self.width, self.height), interpolation=cv2.INTER_AREA)
        return np.ascontiguousarray(img)

    def _run_pyav(self) -> None:
        """Encode frames using PyAV H.264 zerolatency mode."""
        import av

        av.logging.set_level(av.logging.WARNING)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        output = av.open(str(self.path), "w")
        try:
            options = {
                "crf": str(self.encoding["crf"]),
                "g": str(self.encoding["gop"]),
                "preset": str(self.encoding["preset"]),
                "tune": "zerolatency",
            }
            stream = output.add_stream(str(self.encoding["codec"]), rate=self.fps, options=options)
            stream.height = self.height
            stream.width = self.width
            stream.pix_fmt = "yuv420p"
            stream.thread_count = 2
            stream.codec_context.max_b_frames = 0
            stream.codec_context.open()
            self.ready.set()
            while not self.cancelled.is_set():
                try:
                    img = self.queue.get(timeout=0.02)
                except Empty:
                    if self.sealed.is_set():
                        break
                    continue
                vframe = av.VideoFrame.from_ndarray(self._prepare(img), format="bgr24")
                for pkt in stream.encode(vframe):
                    output.mux(pkt)
                self.frames += 1
            if not self.cancelled.is_set():
                for pkt in stream.encode():
                    output.mux(pkt)
        finally:
            try:
                output.close()
            except Exception as exc:
                self.error = self.error or exc

    def _run_cv2(self) -> None:
        """Fallback MP4 encoder using OpenCV ``mp4v`` when PyAV is unavailable."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), float(self.fps), (self.width, self.height)
        )
        if not writer.isOpened():
            raise RuntimeError(f"Failed to open cv2.VideoWriter for {self.path}")
        self.ready.set()
        try:
            while not self.cancelled.is_set():
                try:
                    img = self.queue.get(timeout=0.02)
                except Empty:
                    if self.sealed.is_set():
                        break
                    continue
                writer.write(self._prepare(img))
                self.frames += 1
        finally:
            writer.release()

    def _run(self) -> None:
        """Select PyAV or OpenCV backend and drain the frame queue."""
        try:
            try:
                import av  # noqa: F401
                self._run_pyav()
            except ImportError:
                self._run_cv2()
        except BaseException as exc:
            self.error = exc
        finally:
            self.ready.set()
            while True:
                try:
                    self.queue.get_nowait()
                except Empty:
                    break

    def close(self, *, discard: bool = False) -> None:
        """Join the background encoder thread and propagate any non-discarded error.

        Args:
            discard: If ``True``, abort encoding immediately and suppress encoder errors.
        """
        if discard:
            self.cancelled.set()
        self.sealed.set()
        self.thread.join()
        if self.error is not None and not discard:
            raise self.error


class StreamingEpisode:
    """In-flight episode buffer holding numeric frames and dual camera encoders."""

    def __init__(
        self,
        *,
        episode_id: str,
        pending_root: Path,
        fps: int,
        encoding: dict[str, Any],
        prompt: str,
    ) -> None:
        """Initialize staging handle (directories and encoders are created lazily on first frame).

        Args:
            episode_id: Unique short episode identifier.
            pending_root: Staging directory root (``<output_dir>/.pending``).
            fps: Capture frame rate.
            encoding: Video encoder configuration dict.
            prompt: Task description stored in ``meta.json``.
        """
        self.episode_id = episode_id
        self.pending_dir = pending_root / f"{episode_id}_{uuid.uuid4().hex[:6]}"
        self.fps = int(fps)
        self.encoding = dict(encoding)
        self.prompt = prompt
        self.frames: list[EpisodeFrame] = []
        self.videos: dict[str, StreamingVideoWriter] = {}
        self._dir_created = False

    def append_frame(self, frame: EpisodeFrame, front_image: Any, wrist_image: Any) -> None:
        """Append one synchronized state/action frame and dual camera images.

        Args:
            frame: Numeric :class:`EpisodeFrame` record.
            front_image: Front camera frame or BGR array.
            wrist_image: Wrist camera frame or BGR array.
        """
        front_bgr = _ensure_bgr(front_image)
        wrist_bgr = _ensure_bgr(wrist_image)
        if not self._dir_created:
            self.pending_dir.mkdir(parents=True, exist_ok=True)
            self._dir_created = True
            self.videos["front"] = StreamingVideoWriter(
                self.pending_dir / "front.mp4", self.fps, front_bgr.shape, self.encoding, name="vid-front"
            )
            self.videos["wrist"] = StreamingVideoWriter(
                self.pending_dir / "wrist.mp4", self.fps, wrist_bgr.shape, self.encoding, name="vid-wrist"
            )
        self.videos["front"].append(front_bgr)
        self.videos["wrist"].append(wrist_bgr)
        self.frames.append(frame)

    def seal(self) -> None:
        """Seal all active video streams for finalization."""
        for video in self.videos.values():
            video.seal()

    def cancel(self) -> None:
        """Cancel all active video streams for discard."""
        for video in self.videos.values():
            video.cancel()


@dataclass
class _SaveJob:
    """Internal queue payload for background save or discard jobs."""

    job_id: int
    ep_num: int
    decision: str  # "save" | "discard"
    stream_ep: StreamingEpisode
    success: bool = False
    reward: float = 0.0
    terminated: bool = False
    truncated: bool = False
    final_state_deg_mm: np.ndarray | None = None
    final_front_img: Any = None
    final_wrist_img: Any = None
    exec_horizon: int = 10
    jpeg_quality: int = 85
    on_complete: Callable[[dict[str, Any]], None] | None = None


class AsyncEpisodeWriter:
    """Single-worker background episode serializer with atomic publish and crash reconciliation."""

    def __init__(
        self,
        output_dir: str | Path,
        *,
        prompt: str,
        fps: int = FPS,
        encoding: dict[str, Any] | None = None,
    ) -> None:
        """Initialize output directories, sweep orphaned staging dirs, and reconcile index.

        Args:
            output_dir: Dataset root directory containing ``episodes/`` and ``episodes.jsonl``.
            prompt: Default task prompt recorded in ``meta.json``.
            fps: Recording frame rate (default ``30``).
            encoding: Optional video encoding settings.
        """
        self.output_dir = Path(output_dir)
        self.episodes_dir = self.output_dir / "episodes"
        self.pending_dir = self.output_dir / ".pending"
        self.index_path = self.output_dir / "episodes.jsonl"
        self.prompt = str(prompt)
        self.fps = int(fps)
        self.encoding = {**DEFAULT_VIDEO_ENCODING, **(encoding or {})}

        self.episodes_dir.mkdir(parents=True, exist_ok=True)
        self.pending_dir.mkdir(parents=True, exist_ok=True)
        self._sweep_stale_pending()

        self._state_lock = threading.Lock()
        self._next_episode_index = 0
        self._next_global_index = 0
        self._saved_total = 0
        self._saved_success = 0
        self._saved_fail = 0
        self._job_seq = 0
        self._pending_jobs = 0
        self._reconcile_index()

        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="episode-writer")
        self._futures: list[Future[Any]] = []

    def _sweep_stale_pending(self) -> None:
        """Delete leftover ``.pending/`` staging folders from a prior interrupted process."""
        for child in list(self.pending_dir.iterdir()):
            shutil.rmtree(child, ignore_errors=True)

    def _reconcile_index(self) -> None:
        """Reconcile ``episodes.jsonl`` against published ``episodes/episode_*`` folders.

        If a prior process crashed after atomic directory rename but before
        appending ``episodes.jsonl``, appends the missing entry so indices stay monotonic.
        """
        indexed_names: set[str] = set()
        indexed_ids: set[int] = set()
        if self.index_path.is_file():
            for line in self.index_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                ep_idx = int(row["episode_index"])
                if ep_idx in indexed_ids:
                    continue
                indexed_ids.add(ep_idx)
                if "dir_name" in row:
                    indexed_names.add(str(row["dir_name"]))
                self._next_episode_index = max(self._next_episode_index, ep_idx + 1)
                self._next_global_index += int(row.get("num_frames", 0))
                self._saved_total += 1
                if row.get("success"):
                    self._saved_success += 1
                else:
                    self._saved_fail += 1

        missing_rows: list[dict[str, Any]] = []
        for ep_dir in sorted(self.episodes_dir.glob("episode_*")):
            if not ep_dir.is_dir() or ep_dir.name in indexed_names:
                continue
            meta_file = ep_dir / "meta.json"
            if not meta_file.is_file():
                continue
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            if int(meta["episode_index"]) in indexed_ids:
                continue
            meta.setdefault("dir_name", ep_dir.name)
            missing_rows.append(meta)

        if missing_rows:
            with self.index_path.open("a", encoding="utf-8") as fh:
                for row in missing_rows:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    self._next_episode_index = max(self._next_episode_index, int(row["episode_index"]) + 1)
                    self._next_global_index += int(row.get("num_frames", 0))
                    self._saved_total += 1
                    if row.get("success"):
                        self._saved_success += 1
                    else:
                        self._saved_fail += 1
                fh.flush()
                os.fsync(fh.fileno())
            logging.warning("Reconciled %d published episode(s) missing from episodes.jsonl.", len(missing_rows))

    def stats(self) -> dict[str, int]:
        """Return thread-safe counters of saved episodes and queued background jobs.

        Returns:
            Dict with keys ``saved_total``, ``saved_success``, ``saved_fail``,
            ``next_episode_index``, and ``pending_jobs``.
        """
        with self._state_lock:
            return {
                "saved_total": self._saved_total,
                "saved_success": self._saved_success,
                "saved_fail": self._saved_fail,
                "next_episode_index": self._next_episode_index,
                "pending_jobs": self._pending_jobs,
            }

    def begin_episode(self, episode_id: str) -> StreamingEpisode:
        """Create a new in-flight :class:`StreamingEpisode` handle.

        Args:
            episode_id: Unique short episode identifier.

        Returns:
            Unstarted :class:`StreamingEpisode` (no disk writes occur until first frame).
        """
        return StreamingEpisode(
            episode_id=episode_id,
            pending_root=self.pending_dir,
            fps=self.fps,
            encoding=self.encoding,
            prompt=self.prompt,
        )

    def submit_save(
        self,
        stream_ep: StreamingEpisode,
        *,
        ep_num: int,
        success: bool,
        reward: float,
        terminated: bool,
        truncated: bool,
        final_state_deg_mm: np.ndarray,
        final_front_img: Any,
        final_wrist_img: Any,
        exec_horizon: int = 10,
        jpeg_quality: int = 85,
        on_complete: Callable[[dict[str, Any]], None] | None = None,
    ) -> int:
        """Seal an episode and enqueue background finalization without blocking the control loop.

        Args:
            stream_ep: Active :class:`StreamingEpisode`.
            ep_num: Display episode number.
            success: Operator success label.
            reward: Terminal scalar reward.
            terminated: Terminal RL flag.
            truncated: Truncated RL flag.
            final_state_deg_mm: Terminal follower pose ``[6 deg, 1 mm]``.
            final_front_img: Terminal front camera snapshot.
            final_wrist_img: Terminal wrist camera snapshot.
            exec_horizon: Action horizon used for terminal reward window assignment.
            jpeg_quality: Snapshot JPEG quality.
            on_complete: Optional callback invoked upon job completion.

        Returns:
            Monotonic background job ID.
        """
        stream_ep.seal()
        with self._state_lock:
            self._job_seq += 1
            job_id = self._job_seq
            self._pending_jobs += 1
        job = _SaveJob(
            job_id=job_id,
            ep_num=ep_num,
            decision="save",
            stream_ep=stream_ep,
            success=success,
            reward=reward,
            terminated=terminated,
            truncated=truncated,
            final_state_deg_mm=np.asarray(final_state_deg_mm, dtype=np.float32).reshape(7).copy(),
            final_front_img=final_front_img,
            final_wrist_img=final_wrist_img,
            exec_horizon=int(exec_horizon),
            jpeg_quality=int(jpeg_quality),
            on_complete=on_complete,
        )
        self._futures.append(self._executor.submit(self._execute_job, job))
        return job_id

    def submit_discard(
        self,
        stream_ep: StreamingEpisode | None,
        *,
        ep_num: int,
        on_complete: Callable[[dict[str, Any]], None] | None = None,
    ) -> int | None:
        """Cancel encoding and remove staging files for a discarded recording.

        Args:
            stream_ep: Active :class:`StreamingEpisode` or ``None``.
            ep_num: Display episode number.
            on_complete: Optional completion callback.

        Returns:
            Background job ID, or ``None`` if ``stream_ep`` was ``None``.
        """
        if stream_ep is None:
            return None
        stream_ep.cancel()
        with self._state_lock:
            self._job_seq += 1
            job_id = self._job_seq
            self._pending_jobs += 1
        job = _SaveJob(job_id=job_id, ep_num=ep_num, decision="discard", stream_ep=stream_ep, on_complete=on_complete)
        self._futures.append(self._executor.submit(self._execute_job, job))
        return job_id

    def _execute_job(self, job: _SaveJob) -> dict[str, Any]:
        """Run on the single background worker thread to finalize or clean up one episode."""
        t0 = time.monotonic()
        info: dict[str, Any] = {"job_id": job.job_id, "ep_num": job.ep_num, "decision": job.decision, "ok": False}
        ep = job.stream_ep
        try:
            if job.decision == "discard":
                for video in ep.videos.values():
                    video.close(discard=True)
                shutil.rmtree(ep.pending_dir, ignore_errors=True)
                info["ok"] = True
                return info

            for video in ep.videos.values():
                video.close(discard=False)

            n_frames = len(ep.frames)
            if n_frames == 0:
                shutil.rmtree(ep.pending_dir, ignore_errors=True)
                info["error"] = "zero frames"
                return info

            # Assign sparse terminal reward over the last exec_horizon frames
            term_start = max(0, n_frames - job.exec_horizon)
            for idx in range(term_start, n_frames):
                ep.frames[idx].reward = float(job.reward) if job.success else 0.0
                ep.frames[idx].terminated = bool(job.terminated)
                ep.frames[idx].truncated = bool(job.truncated)
                ep.frames[idx].done = True

            with self._state_lock:
                ep_idx = self._next_episode_index
                g_idx0 = self._next_global_index

            table = pa.table(
                {
                    "action": [f.action_deg_mm.tolist() for f in ep.frames],
                    "observation.state": [f.state_deg_mm.tolist() for f in ep.frames],
                    "complementary_info.policy_action": [f.policy_action_deg_mm.tolist() for f in ep.frames],
                    "complementary_info.is_intervention": [float(f.is_intervention) for f in ep.frames],
                    "complementary_info.state": [f.state_deg_mm.tolist() for f in ep.frames],
                    "complementary_info.rlt_switch": [float(f.rlt_switch) for f in ep.frames],
                    "complementary_info.record_transition": [1.0 for _ in ep.frames],
                    "complementary_info.chunk_id": [int(f.chunk_id) for f in ep.frames],
                    "complementary_info.collector_policy_id": [str(f.collector_policy_id) for f in ep.frames],
                    "next.reward": [float(f.reward) for f in ep.frames],
                    "next.done": [bool(f.done) for f in ep.frames],
                    "next.terminated": [bool(f.terminated) for f in ep.frames],
                    "next.truncated": [bool(f.truncated) for f in ep.frames],
                    "timestamp": [float(f.timestamp) for f in ep.frames],
                    "frame_index": list(range(n_frames)),
                    "episode_index": [ep_idx] * n_frames,
                    "index": list(range(g_idx0, g_idx0 + n_frames)),
                    "task_index": [0] * n_frames,
                }
            )
            pq.write_table(table, ep.pending_dir / "data.parquet")
            (ep.pending_dir / "final_front.jpg").write_bytes(_encode_jpeg_bytes(job.final_front_img, job.jpeg_quality))
            (ep.pending_dir / "final_wrist.jpg").write_bytes(_encode_jpeg_bytes(job.final_wrist_img, job.jpeg_quality))

            dir_name = f"episode_{ep_idx:06d}_{ep.episode_id}"
            meta = {
                "episode_index": ep_idx,
                "episode_id": ep.episode_id,
                "dir_name": dir_name,
                "task": ep.prompt,
                "fps": ep.fps,
                "num_frames": n_frames,
                "num_intervene_frames": int(sum(1 for f in ep.frames if f.is_intervention > 0.5)),
                "num_rlt_switch_frames": int(sum(1 for f in ep.frames if f.rlt_switch > 0.5)),
                "success": bool(job.success),
                "reward": float(job.reward),
                "terminated": bool(job.terminated),
                "truncated": bool(job.truncated),
                "final_state_deg_mm": job.final_state_deg_mm.tolist() if job.final_state_deg_mm is not None else None,
                "created_at": time.time(),
            }
            (ep.pending_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

            final_dir = self.episodes_dir / dir_name
            os.replace(ep.pending_dir, final_dir)

            with self.index_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(meta, ensure_ascii=False) + "\n")
                fh.flush()
                os.fsync(fh.fileno())

            with self._state_lock:
                self._next_episode_index = ep_idx + 1
                self._next_global_index = g_idx0 + n_frames
                self._saved_total += 1
                if job.success:
                    self._saved_success += 1
                else:
                    self._saved_fail += 1

            info.update(
                {
                    "ok": True,
                    "episode_index": ep_idx,
                    "dir_name": dir_name,
                    "num_frames": n_frames,
                    "elapsed_s": round(time.monotonic() - t0, 3),
                    "success": bool(job.success),
                }
            )
            return info
        except Exception as exc:
            logging.exception("Episode finalization failed (job #%d): %s", job.job_id, exc)
            shutil.rmtree(ep.pending_dir, ignore_errors=True)
            info["error"] = str(exc)
            return info
        finally:
            with self._state_lock:
                self._pending_jobs = max(0, self._pending_jobs - 1)
            if job.on_complete is not None:
                try:
                    job.on_complete(info)
                except Exception:
                    pass

    def wait_all(self) -> None:
        """Block until all queued background save and discard jobs complete."""
        for fut in list(self._futures):
            fut.result()
        self._futures.clear()

    def close(self) -> None:
        """Flush all pending background save jobs and shut down the worker executor."""
        try:
            self.wait_all()
        finally:
            self._executor.shutdown(wait=True)
