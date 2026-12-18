"""Unit tests for piper_deploy.transport.codec wire compatibility with openpi_client.msgpack_numpy."""
from __future__ import annotations

import msgpack
import numpy as np

from piper_deploy.transport.codec import pack_msgpack, unpack_msgpack


def test_pack_unpack_roundtrip_with_arrays_scalars_and_bytes() -> None:
    """Round-trip nested inference payloads containing arrays, NumPy scalars, and JPEG bytes."""
    payload = {
        "op": "infer",
        "rlt_switch": True,
        "state": np.array([1.5, 62.0, -48.5, 0.25, 59.0, -81.0, 35.0], dtype=np.float32),
        "actions": np.arange(70, dtype=np.float32).reshape(10, 7),
        "images": {"front": b"\xff\xd8\xff\xe0fakejpeg", "wrist": np.zeros((8, 8, 3), dtype=np.uint8)},
        "z_rl_norm": np.float32(12.25),
        "step_idx": np.int64(42),
    }
    raw = pack_msgpack(payload)
    decoded = unpack_msgpack(raw)

    assert decoded["op"] == "infer"
    assert decoded["rlt_switch"] is True
    assert decoded["images"]["front"] == b"\xff\xd8\xff\xe0fakejpeg"
    assert isinstance(decoded["z_rl_norm"], np.float32)
    assert decoded["z_rl_norm"] == np.float32(12.25)
    assert isinstance(decoded["step_idx"], np.int64)
    assert decoded["step_idx"] == np.int64(42)
    np.testing.assert_array_equal(decoded["state"], payload["state"])
    np.testing.assert_array_equal(decoded["actions"], payload["actions"])
    np.testing.assert_array_equal(decoded["images"]["wrist"], payload["images"]["wrist"])


def test_unpack_and_pack_openpi_wire_compatibility() -> None:
    """Codec matches openpi_client.msgpack_numpy wire tags (__ndarray__ and __npgeneric__) both ways."""
    expected = np.linspace(-10.0, 10.0, 21, dtype=np.float32).reshape(3, 7)
    legacy_wire = msgpack.packb(
        {
            "op": "infer",
            "actions": {
                b"__ndarray__": True,
                b"data": expected.tobytes(),
                b"dtype": expected.dtype.str,
                b"shape": expected.shape,
            },
            "state": {
                "__ndarray__": True,
                "data": expected[0].tobytes(),
                "dtype": expected.dtype.str.encode("ascii"),
                "shape": expected[0].shape,
            },
            "scalar_f32": {
                b"__npgeneric__": True,
                b"data": 3.5,
                b"dtype": "<f4",
            },
        },
        use_bin_type=True,
    )
    decoded = unpack_msgpack(legacy_wire)
    assert decoded["op"] == "infer"
    np.testing.assert_allclose(decoded["actions"], expected, atol=0.0)
    np.testing.assert_allclose(decoded["state"], expected[0], atol=0.0)
    assert isinstance(decoded["scalar_f32"], np.float32)
    assert decoded["scalar_f32"] == np.float32(3.5)

    # Also verify our encoded bytes carry the exact OpenPI __npgeneric__ wire tag
    raw_out = pack_msgpack({"v": np.float32(3.5)})
    raw_unpacked = msgpack.unpackb(raw_out, raw=False, strict_map_key=False)
    assert raw_unpacked["v"][b"__npgeneric__"] is True
    assert raw_unpacked["v"][b"dtype"] == np.dtype(np.float32).str
    assert raw_unpacked["v"][b"data"] == 3.5
