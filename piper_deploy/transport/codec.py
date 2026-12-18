"""MessagePack serializer with NumPy ndarray support compatible with ``openpi_client``.

Kept independent of WebSocket libraries so both async servers and sync clients
share one wire representation with zero duplication.
"""
from __future__ import annotations

from typing import Any

import msgpack
import numpy as np


def _encode_numpy_fallback(obj: Any) -> Any:
    """Encode NumPy arrays and scalars into OpenPI-compatible msgpack dicts."""
    if isinstance(obj, np.ndarray):
        return {
            b"__ndarray__": True,
            b"data": obj.tobytes(),
            b"dtype": obj.dtype.str,
            b"shape": obj.shape,
        }
    if isinstance(obj, np.generic):
        return {
            b"__npgeneric__": True,
            b"data": obj.item(),
            b"dtype": obj.dtype.str,
        }
    return obj


def _decode_numpy_fallback(obj: dict[Any, Any]) -> Any:
    """Reconstruct NumPy arrays and scalars tagged with ``__ndarray__`` / ``__npgeneric__``."""
    if obj.get(b"__ndarray__") or obj.get("__ndarray__"):
        data = obj.get(b"data", obj.get("data"))
        dtype = obj.get(b"dtype", obj.get("dtype"))
        shape = obj.get(b"shape", obj.get("shape"))
        return np.frombuffer(data, dtype=np.dtype(dtype)).reshape(shape).copy()
    if obj.get(b"__npgeneric__") or obj.get("__npgeneric__"):
        data = obj.get(b"data", obj.get("data"))
        dtype = obj.get(b"dtype", obj.get("dtype"))
        return np.dtype(dtype).type(data)
    return obj


def pack_msgpack(obj: Any) -> bytes:
    """Serialize a Python object containing NumPy arrays into binary MessagePack.

    Args:
        obj: Dictionary, list, or nested structure containing primitives and/or NumPy arrays.

    Returns:
        Binary MessagePack payload compatible with ``openpi_client.msgpack_numpy``.
    """
    try:
        from openpi_client import msgpack_numpy

        return msgpack_numpy.packb(obj)
    except ImportError:
        return msgpack.packb(obj, default=_encode_numpy_fallback, use_bin_type=True)


def unpack_msgpack(raw: bytes) -> Any:
    """Deserialize binary MessagePack (including NumPy arrays) into Python objects.

    Args:
        raw: Binary MessagePack payload.

    Returns:
        Unpacked Python structure with reconstructed ``np.ndarray`` values.
    """
    try:
        from openpi_client import msgpack_numpy

        return msgpack_numpy.unpackb(raw)
    except ImportError:
        return msgpack.unpackb(
            raw,
            object_hook=_decode_numpy_fallback,
            raw=False,
            strict_map_key=False,
        )
