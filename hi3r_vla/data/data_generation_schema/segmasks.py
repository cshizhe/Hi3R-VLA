"""LMDB codec for per-camera segmentation entity-id maps in ``segmasks/``.

Keys are ``lmdb_key(episode, frame)`` = ``"<converted episode>-<frame>"`` (ASCII).
Values are msgpack dictionaries with ``shape: [H, W]`` and camera names mapped to
zlib-compressed uint16 HxW bytes. ``aux_<cam>`` stores the auxiliary render pass;
``SEGMASKS_NONE`` denotes no entity.
"""
from __future__ import annotations

import zlib
from pathlib import Path
from typing import Iterable

import lmdb
import msgpack
import numpy as np

SEGMASKS_NONE = 0  # no entity / background label

MASK_DTYPE = np.uint16
ZLIB_LEVEL = 3
AUX_PREFIX = "aux_"
SHAPE_KEY = "shape"
DEFAULT_MAP_SIZE = 1 << 40  # 1 TiB virtual; LMDB only uses what is written


# ----------------------------------------------------------------------------- keys / envs
def lmdb_key(episode: int, frame: int) -> bytes:
    return f"{int(episode)}-{int(frame)}".encode("ascii")


def open_lmdb(path: Path, readonly: bool = True, map_size: int = DEFAULT_MAP_SIZE) -> lmdb.Environment:
    if readonly:
        return lmdb.open(str(path), readonly=True, lock=False, readahead=False)
    return lmdb.open(str(path), map_size=int(map_size))


# ----------------------------------------------------------------------------- segmasks
def pack_segmasks(masks: dict[str, np.ndarray]) -> bytes:
    """``{"<cam>": uint16 HxW, "aux_<cam>": uint16 HxW}`` -> LMDB value. All maps share one shape."""
    shapes = {tuple(m.shape) for m in masks.values()}
    if len(shapes) != 1:
        raise ValueError(f"segmasks with different shapes: {shapes}")
    (h, w), = shapes
    return msgpack.packb({
        SHAPE_KEY: [int(h), int(w)],
        **{k: zlib.compress(np.ascontiguousarray(v, dtype=MASK_DTYPE).tobytes(), ZLIB_LEVEL) for k, v in masks.items()},
    })


def unpack_segmasks(blob: bytes) -> dict[str, np.ndarray]:
    p = msgpack.unpackb(bytes(blob), raw=False)
    h, w = p[SHAPE_KEY]
    return {k: np.frombuffer(zlib.decompress(v), dtype=MASK_DTYPE).reshape(h, w) for k, v in p.items() if k != SHAPE_KEY}


def read_segmasks(env: lmdb.Environment, episode: int, frame: int) -> dict[str, np.ndarray]:
    with env.begin() as txn:
        raw = txn.get(lmdb_key(episode, frame))
    if raw is None:
        raise KeyError(f"{env.path()}: missing key {episode}-{frame}")
    return unpack_segmasks(raw)


def entity_mask(masks: dict[str, np.ndarray], cam: str, entity_id: int) -> np.ndarray:
    """Boolean HxW mask of one entity in one camera (``SEGMASKS_NONE`` -> all False)."""
    if int(entity_id) == SEGMASKS_NONE:
        return np.zeros(masks[cam].shape, dtype=bool)
    return masks[cam] == int(entity_id)


# ----------------------------------------------------------------------------- batched writes
def write_values(env: lmdb.Environment, items: Iterable[tuple[bytes, bytes]], commit_every: int = 50) -> int:
    """Put ``(key, value)`` pairs in write transactions of ``commit_every`` entries; on failure the
    transaction is aborted and every key already committed by this call is deleted."""
    written: list[bytes] = []
    txn = env.begin(write=True)
    since_commit = 0
    try:
        for key, value in items:
            txn.put(key, value)
            written.append(key)
            since_commit += 1
            if commit_every > 0 and since_commit >= commit_every:
                txn.commit()
                txn = env.begin(write=True)
                since_commit = 0
        txn.commit()
    except Exception:
        txn.abort()
        with env.begin(write=True) as cleanup:
            for key in written:
                cleanup.delete(key)
        raise
    return len(written)
