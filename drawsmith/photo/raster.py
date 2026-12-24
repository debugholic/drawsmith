"""모델을 화소에 덮고 윤곽을 찾는다. 셈은 raster.cpp가 한다 (ARCHITECTURE.md D-33)."""
from __future__ import annotations

import ctypes as C
from pathlib import Path

import numpy as np

from drawsmith.light import engine

_LIB: C.CDLL | None = None


def cover(p: np.ndarray, faces: np.ndarray, w: int, h: int, on=None) -> tuple[np.ndarray, np.ndarray]:
    """화소 자리와 깊이 (n, 3) → 화소마다 깊이와 삼각형 번호(-1이면 빈 곳)."""
    global _LIB
    if _LIB is None:
        _LIB = C.CDLL(str(engine.build(Path(__file__).with_name("raster.cpp"))))
    p, faces = np.ascontiguousarray(p, "f4"), np.ascontiguousarray(faces, "i4")
    on = None if on is None else np.ascontiguousarray(on, "u1")
    depth, face = np.empty((h, w), "f4"), np.empty((h, w), "i4")
    ptr = lambda a: None if a is None else a.ctypes.data_as(C.c_void_p)
    _LIB.cover(len(faces), ptr(p), ptr(faces), ptr(on), w, h, ptr(depth), ptr(face))
    return depth, face


def edges(depth: np.ndarray, face: np.ndarray, jump: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """앞의 것이 뒤의 것이나 빈 곳을 가리는 자리. (자리, 바깥 방향, 앞 삼각형 번호, 빈 곳과 닿는지)"""
    out = []
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        h, w = depth.shape
        me = (slice(max(-dy, 0), h - max(dy, 0)), slice(max(-dx, 0), w - max(dx, 0)))
        by = (slice(max(dy, 0), h - max(-dy, 0)), slice(max(dx, 0), w - max(-dx, 0)))
        y, x = np.nonzero((face[me] >= 0) & (depth[by] - depth[me] > jump))
        y, x = y + me[0].start, x + me[1].start
        out.append((np.stack([x + dx / 2, y + dy / 2], 1), np.tile([float(dx), float(dy)], (len(x), 1)), face[y, x], face[y + dy, x + dx] < 0))
    return tuple(np.concatenate([o[k] for o in out]) for k in range(4))
