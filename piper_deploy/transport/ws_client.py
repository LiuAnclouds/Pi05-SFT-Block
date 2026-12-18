"""Thread-safe stateless MessagePack WebSocket RPC client with timeout recovery.

Shared cleanly by the robot rollout client, the background online RL learner,
and the CLI Stage 2 hot-reload script without creating cross-package coupling.
"""
from __future__ import annotations

import threading
from typing import Any

from websockets.sync.client import connect

from piper_deploy.transport.codec import pack_msgpack, unpack_msgpack


class PiperWSClient:
    """Synchronous MessagePack WebSocket client talking to ``MultiGPUPolicyService``.

    Closes any socket that times out or errors so late server replies can never
    desynchronize subsequent request/response pairs.
    """

    def __init__(self, url: str, recv_timeout: float = 5.0) -> None:
        """Connect to the inference server and verify handshake metadata.

        Args:
            url: WebSocket endpoint URL (e.g. ``"ws://127.0.0.1:8001"``).
            recv_timeout: Default per-request receive timeout in seconds.
        """
        self.url = str(url)
        self.recv_timeout = float(recv_timeout)
        self._lock = threading.Lock()
        self._ws: Any = None
        self.metadata: dict[str, Any] = {}
        self._connect_locked()

    def _connect_locked(self) -> None:
        """Open a WebSocket connection and read initial handshake metadata."""
        ws = connect(
            self.url,
            compression=None,
            max_size=32 * 1024 * 1024,
            open_timeout=30,
            ping_timeout=60,
        )
        try:
            meta = unpack_msgpack(ws.recv(timeout=10.0))
            if not isinstance(meta, dict) or "session" not in meta:
                raise RuntimeError(f"Unexpected server handshake metadata: {meta!r}")
        except Exception:
            try:
                ws.close()
            except Exception:
                pass
            raise
        self._ws = ws
        self.metadata = meta

    def call(self, payload: dict[str, Any], *, timeout: float | None = None) -> dict[str, Any]:
        """Execute one synchronous MessagePack RPC and return the unpacked dict.

        Args:
            payload: Request dictionary (e.g. ``{"op": "infer", ...}``).
            timeout: Optional per-call timeout override in seconds.

        Returns:
            Unpacked server response dictionary.

        Raises:
            TimeoutError: If no response arrives within ``timeout``.
            RuntimeError: If the server returns an error string or non-dict payload.
        """
        eff_timeout = self.recv_timeout if timeout is None else float(timeout)
        with self._lock:
            if self._ws is None:
                self._connect_locked()
            assert self._ws is not None
            try:
                self._ws.send(pack_msgpack(payload))
                raw = self._ws.recv(timeout=eff_timeout)
            except TimeoutError:
                self._drop_socket_locked()
                raise TimeoutError(f"Inference server timeout (>{eff_timeout:.1f}s)")
            except Exception:
                self._drop_socket_locked()
                raise

        if isinstance(raw, str):
            raise RuntimeError(f"Server returned error:\n{raw}")
        resp = unpack_msgpack(raw)
        if not isinstance(resp, dict):
            raise RuntimeError(f"Unexpected server response type: {type(resp)}")
        return resp

    def health(self, *, timeout: float = 5.0) -> dict[str, Any]:
        """Query server health, active workers, and Stage 2 metadata.

        Args:
            timeout: RPC timeout in seconds.

        Returns:
            Health telemetry dictionary.
        """
        return self.call({"op": "health"}, timeout=timeout)

    def reload_stage2(self, stage2_ckpt: str, *, timeout: float = 30.0) -> dict[str, Any]:
        """Trigger an atomic multi-GPU Stage 2 checkpoint swap on the live server.

        Args:
            stage2_ckpt: Checkpoint path visible to the inference server host.
            timeout: Reload RPC timeout in seconds.

        Returns:
            Reload confirmation dict containing ``stage2_version`` and ``total_ms``.
        """
        return self.call({"op": "reload_stage2", "stage2_ckpt": str(stage2_ckpt)}, timeout=timeout)

    def _drop_socket_locked(self) -> None:
        """Close and clear the active WebSocket handle while holding ``self._lock``."""
        if self._ws is not None:
            try:
                self._ws.close()
            except Exception:
                pass
            self._ws = None

    def close(self) -> None:
        """Close the WebSocket connection cleanly."""
        with self._lock:
            self._drop_socket_locked()

RLTWSClient = PiperWSClient
