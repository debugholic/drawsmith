"""입히기 셈(drape.cpp)을 부르는 다리 (ARCHITECTURE.md D-32)."""
from __future__ import annotations

import ctypes as C
from pathlib import Path

import numpy as np

from drawsmith.light import engine

SOURCE = Path(__file__).with_name("drape.cpp")
WORK = np.dtype([(k, "f4") for k in ("weight", "stretch", "shear", "stiff", "friction", "crease", "seconds", "space", "thick", "root", "bend_x", "bend_z")] + [("lift", "f4", 2), ("rest", "f4", (2, 2)), ("root_band", "f4", 2), ("bend_band", "f4", 2), ("seat", "f4"), ("slow", "f4")])
"""셈의 값. drape.cpp의 Work와 차례와 크기가 같아야 한다."""
_LIB: C.CDLL | None = None


def library() -> C.CDLL:
    global _LIB
    if _LIB is None:
        _LIB = C.CDLL(str(engine.build(SOURCE)))
    return _LIB


def drape(x, faces, sheet, kind, grow, field, work: dict, lead=None) -> tuple[np.ndarray, dict]:
    """천을 입힌 꼭짓점 자리와 셈의 결과. field = (시작 자리와 칸 크기, 칸 수, 거리). lead = 꼭짓점마다 손으로 이끌 가로 자리(NaN은 두는 곳)."""
    w = np.zeros(1, WORK)
    for k, v in work.items():
        w[k] = v
    lo, size, S = np.float32(field[0]), np.int32(field[1]), np.ascontiguousarray(field[2], "f4")
    x, out = np.array(x, "f4", order="C"), np.zeros(5, "f4")
    faces, sheet, kind, grow = np.ascontiguousarray(faces, "i4"), np.ascontiguousarray(sheet, "f4"), np.ascontiguousarray(kind, "i4"), np.ascontiguousarray(grow, "f4")
    lead = np.ascontiguousarray(np.full(len(x), 1e9) if lead is None else np.nan_to_num(lead, nan=1e9), "f4")
    p = engine.ptr
    library().drape(p(w), len(x), len(faces), p(x), p(faces), p(sheet), p(kind), p(grow), p(lead), p(lo), p(size), p(S), p(out))
    return x.astype(float), {"speed": float(out[0]), "stretch": [round(float(v), 3) for v in out[1:4]], "inside": int(out[4])}
