"""품질을 맡는 붓 (ARCHITECTURE.md D-47): 결을 따르고, 스스로 잘게 나뉘고, 밑색을 머금고, 빛과 그늘의 경계를 지킨다.

칠할 색(aim)은 형태와 빛에서 온다. 붓은 큰 것부터 내려가며 아직 색이 다른 곳에만 획을 더하므로,
넓은 면은 큰 획 몇 개로 끝나고 변화가 많은 곳은 화소에 가까운 획까지 내려간다."""
from __future__ import annotations

import ctypes as C
from pathlib import Path

import numpy as np

from .engine import build, ptr
from .image import blur, wide

SET = {"radius": 8.0, "long": 7.0, "full": 1.6, "ink": 0.6, "pick": 0.03, "near": 0.35, "edge": 0.3, "easy": 0.04, "hair": 0.05, "vary": 0.03, "hue": 0.0}
"""radius 반지름(폭의 천분율), long 길이(반지름의 배수), full 촘촘함, ink 짙기, pick 밑색을 머금는 정도, near 자리마다의 색을 따르는 몫,
edge 넘지 않을 색 차이, easy 그냥 둘 색 차이, hair 털자국, vary 획마다의 밝기 흔들림, hue 획마다의 빛깔 흔들림(붉은 살, 누런 살, 풀빛 그늘)."""
LAYERS = [
    {"radius": 9.0, "long": 6, "full": 1.6, "ink": 0.75, "near": 0.1, "edge": 0.34, "easy": 0.0, "hair": 0.10, "vary": 0.08},
    {"radius": 4.5, "long": 8, "full": 1.6, "ink": 0.6, "near": 0.15, "edge": 0.3, "easy": 0.03, "hair": 0.10, "vary": 0.06},
    {"radius": 2.2, "long": 10, "full": 1.6, "ink": 0.55, "near": 0.25, "edge": 0.26, "easy": 0.04, "hair": 0.10, "vary": 0.05},
    {"radius": 1.1, "long": 14, "full": 1.4, "ink": 0.5, "near": 0.35, "edge": 0.24, "easy": 0.045, "hair": 0.11, "vary": 0.03},
    {"radius": 0.5, "long": 22, "full": 1.0, "ink": 0.45, "near": 0.5, "edge": 0.3, "easy": 0.022, "hair": 0.06, "vary": 0.03},
]
_LIB: C.CDLL | None = None


def library() -> C.CDLL:
    global _LIB
    if _LIB is None:
        _LIB = C.CDLL(str(build(Path(__file__).with_name("brush.cpp"))))
        _LIB.swell.restype = C.c_int64
        _LIB.swell.argtypes = [C.c_int, C.c_int] + [C.c_void_p] * 7 + [C.c_int64]
        _LIB.mingle.restype = C.c_int64
        _LIB.mingle.argtypes = [C.c_int, C.c_int] + [C.c_void_p] * 4 + [C.c_int64]
    return _LIB


def lay(img: np.ndarray, aim: np.ndarray, way: np.ndarray, on: np.ndarray, layers: list[dict] = LAYERS, seed: int = 1) -> np.ndarray:
    """img 위에 aim을 붓으로 옮긴다. way = 화소마다의 결(크기 1), on = 칠할 자리(0~1)."""
    h, w = on.shape
    img, aim, way, on = (np.ascontiguousarray(a, "f4") for a in (img, aim, way, on))
    img = img.copy()
    for i, given in enumerate(layers):
        p = {**SET, **given}
        r = p["radius"] * w / 1000
        weight = np.maximum(blur(on, r * 0.6), 1e-3)[..., None]
        near = np.ascontiguousarray(blur(aim * on[..., None], r * 0.6) / weight, "f4")
        busy = np.ascontiguousarray(blur(np.abs(aim - near).sum(-1) * on, r * 0.6), "f4")
        now = np.array([r, *(p[k] for k in ("long", "full", "ink", "pick", "near", "edge", "easy", "hair", "vary", "hue"))], "f4")
        library().swell(w, h, ptr(img), ptr(aim), ptr(near), ptr(busy), ptr(way), ptr(on), ptr(now), seed + i)
    return img


def blend(img: np.ndarray, way: np.ndarray, on: np.ndarray, layers: list[dict], seed: int = 1) -> np.ndarray:
    """이미 칠한 색끼리 섞는다. 새 물감은 얹지 않는다. on = 섞을 정도(0~1). radius는 화소."""
    h, w = on.shape
    img, way, on = (np.ascontiguousarray(a, "f4") for a in (img, way, on))
    img = img.copy()
    for i, p in enumerate(layers):
        now = np.array([max(p["radius"], 1.0), *(p[k] for k in ("long", "full", "move", "pick", "edge", "turn"))], "f4")
        library().mingle(w, h, ptr(img), ptr(way), ptr(on), ptr(now), seed + i)
    return img


def along(t: np.ndarray, n: np.ndarray, size: float) -> np.ndarray:
    """붓이 갈 방향. 밝기와 겉이 가장 덜 바뀌는 쪽이다. 자리마다 단위 벡터."""
    xx = yy = xy = 0
    for v, k in ((t, 1.0), (n[..., 0], 0.5), (n[..., 1], 0.5), (n[..., 2], 0.5)):
        gy, gx = np.gradient(blur(v.astype("f4"), max(size / 4, 1)))
        xx, yy, xy = xx + k * gx * gx, yy + k * gy * gy, xy + k * gx * gy
    xx, yy, xy = (wide(v[..., None].astype("f4"), size)[..., 0] for v in (xx, yy, xy))
    a = 0.5 * np.arctan2(2 * xy, xx - yy) + np.pi / 2
    return np.stack([np.cos(a), np.sin(a)], -1).astype("f4")


def crisp(img: np.ndarray, on: np.ndarray, much: np.ndarray, step: float = 0.4, turns: int = 10, size: float = 1.5) -> np.ndarray:
    """면과 면 사이의 경계를 자리마다 다른 굳기로 조인다. much(0~1)가 0이면 무른 채로 둔다. 색을 이웃에서 옮겨 올 뿐이라 테두리가 생기지 않는다."""
    out = np.asarray(img, "f4").copy()
    gate = (np.asarray(on, "f4") * much)[..., None] * step
    luma = np.float32([0.3, 0.59, 0.11])
    for _ in range(turns):
        l = blur(out @ luma, size)
        gy, gx = np.gradient(l)
        gyy = np.gradient(gy, axis=0)
        gxy, gxx = np.gradient(gx)
        n2 = gx * gx + gy * gy + 1e-9
        bend = (gxx * gx * gx + 2 * gxy * gx * gy + gyy * gy * gy) / n2
        side = np.tanh(bend / 4e-4)[..., None]
        p = np.pad(out, ((1, 1), (1, 1), (0, 0)), "edge")
        side4 = np.stack([p[1:-1, 2:], p[1:-1, :-2], p[2:, 1:-1], p[:-2, 1:-1]])
        nl = side4 @ luma
        lo = np.take_along_axis(side4, nl.argmin(0)[None, ..., None], 0)[0]
        hi = np.take_along_axis(side4, nl.argmax(0)[None, ..., None], 0)[0]
        goal = np.where(side > 0, lo, hi)
        out += gate * np.abs(side) * (goal - out)
    return out
