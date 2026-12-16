"""폴리곤 합집합 바깥선. 마스크에 채우고 흐린 뒤 0.5 등고선을 딴다 (numpy, Pillow만).

`geometry.clip.union`은 정확한 합집합이지만 고리 수백 개를 합치면 느리고 이음매에 잔 꺾임이 남는다.
덩어리 바깥선은 조금 둥글게 합친 선이 쓸모 있어서 마스크 방식을 쓴다. blur는 픽셀 단위다.
"""
from __future__ import annotations

import numpy as np

from drawsmith.figure.curve import as_points, resample

# 칸 모서리 비트: 왼위 8, 오위 4, 오아래 2, 왼아래 1. 값: 이어지는 변 쌍 (T 위, R 오른쪽, B 아래, L 왼쪽)
_TABLE = {1: [("L", "B")], 2: [("B", "R")], 3: [("L", "R")], 4: [("T", "R")], 6: [("T", "B")],
          7: [("L", "T")], 8: [("L", "T")], 9: [("T", "B")], 11: [("T", "R")], 12: [("L", "R")],
          13: [("B", "R")], 14: [("L", "B")]}


def union_outline(polys, ss: int = 4, blur: float = 1.2, step: float = 3.0, blends=(), info: dict | None = None) -> np.ndarray:
    """폴리곤 합집합 바깥선. blends는 [(A 폴리곤 목록, B 폴리곤 목록, 반지름 px)]: 두 묶음이 모두 반지름 안에 있는
    오목한 자리를 smooth-min으로 메운다 (D-23). info를 주면 메운 칸 수(원래 픽셀 기준)를 info["filled"]에 더한다."""
    from PIL import Image, ImageDraw, ImageFilter

    polys = [as_points(p) for p in polys if len(p) >= 3]
    if not polys:
        raise ValueError("합칠 폴리곤이 없습니다.")
    allp = np.concatenate(polys)
    pad = 12 + max([float(r) for _, _, r in blends] + [0.0])
    lo = np.floor(allp.min(0)) - pad
    hi = np.ceil(allp.max(0)) + pad
    w, h = (int(v) for v in (hi - lo) * ss)

    def raster(ps, k=ss, size=(w, h)):
        im = Image.new("L", size, 0)
        dr = ImageDraw.Draw(im)
        for p in ps:
            p = as_points(p)
            if len(p) >= 3:
                dr.polygon([tuple(q) for q in (p - lo) * k], fill=255)
        return im

    im = raster(polys)
    if blends:
        # 거리장은 원래 픽셀 크기(1배)로 계산하고 메운 칸만 ss배로 키운다 (메움은 흐림 전에 더해져 계단이 남지 않음)
        size1 = (int(np.ceil(w / ss)), int(np.ceil(h / ss)))
        U1 = np.asarray(raster(polys, 1, size1)) > 127
        add1 = np.zeros_like(U1)
        for pa, pb, r in blends:
            add1 |= smooth_fill(np.asarray(raster(pa, 1, size1)) > 127, np.asarray(raster(pb, 1, size1)) > 127, float(r))
        add1 &= ~U1
        if info is not None:
            info["filled"] = info.get("filled", 0) + int(add1.sum())
        up = Image.fromarray((add1 * 255).astype(np.uint8)).resize((size1[0] * ss, size1[1] * ss), Image.BILINEAR)
        big = np.asarray(up)[:h, :w] > 127
        im = Image.fromarray(((np.asarray(im) > 127) | big).astype(np.uint8) * 255)
    if blur > 0:
        im = im.filter(ImageFilter.GaussianBlur(blur * ss))
    Z = np.asarray(im, dtype=np.float64) / 255.0
    return resample(largest_contour(Z, 0.5) / ss + lo, step, closed=True)


def band_distance(mask: np.ndarray, r: float) -> np.ndarray:
    """마스크 밖 칸에서 마스크까지 유클리드 거리. r 안에서는 정확하고, 그보다 먼 칸은 r보다 큰 값(r + 1 이상)."""
    big = float(r) + 1.0
    H, W = mask.shape
    # 열 방향 1D 거리: 위에서 아래, 아래에서 위로 누적 최소
    idx = np.arange(H, dtype=np.float64)[:, None]
    last = np.where(mask, idx, -np.inf)
    down = idx - np.maximum.accumulate(last, axis=0)
    nxt = np.where(mask, idx, np.inf)
    up = np.minimum.accumulate(nxt[::-1], axis=0)[::-1] - idx
    g = np.minimum(np.minimum(down, up), big)
    # 행 방향: 반지름 안의 가로 이동만 본다 (그보다 먼 거리는 필요 없음)
    k = int(np.ceil(r))
    d2 = g * g
    gp = np.pad(d2, ((0, 0), (k, k)), constant_values=big * big)
    for dx in range(-k, k + 1):
        if dx:
            d2 = np.minimum(d2, gp[:, k + dx:k + dx + W] + dx * dx)
    return np.sqrt(d2)


def smooth_fill(A: np.ndarray, B: np.ndarray, r: float) -> np.ndarray:
    """두 마스크의 다항 smooth-min 합집합에서 원래 합집합 밖으로 더해지는 칸 (D-23)."""
    if r <= 0 or not A.any() or not B.any():
        return np.zeros_like(A)
    ys, xs = np.nonzero(A | B)
    k = int(np.ceil(r)) + 2
    y0, y1 = max(ys.min() - k, 0), min(ys.max() + k + 1, A.shape[0])
    x0, x1 = max(xs.min() - k, 0), min(xs.max() + k + 1, A.shape[1])
    a, b = A[y0:y1, x0:x1], B[y0:y1, x0:x1]
    da, db = band_distance(a, r), band_distance(b, r)
    hh = np.maximum(r - np.abs(da - db), 0.0) / r
    sub = (np.minimum(da, db) - hh * hh * r / 4.0) < 0
    out = np.zeros_like(A)
    out[y0:y1, x0:x1] = sub & ~(a | b)
    return out


def largest_contour(Z: np.ndarray, level: float) -> np.ndarray:
    """마칭 스퀘어. 가장 긴 등고선을 (x, y) 점으로 돌려준다. 칸 좌표는 배열 번호와 같다."""
    Z = np.pad(np.asarray(Z, dtype=np.float64), 1)
    b = Z > level
    case = b[:-1, :-1] * 8 + b[:-1, 1:] * 4 + b[1:, 1:] * 2 + b[1:, :-1] * 1
    centre = (Z[:-1, :-1] + Z[:-1, 1:] + Z[1:, 1:] + Z[1:, :-1]) / 4 > level
    adj: dict = {}
    ii, jj = np.nonzero((case > 0) & (case < 15))
    for i, j in zip(ii.tolist(), jj.tolist()):
        c = int(case[i, j])
        sides = {"T": ("h", i, j), "R": ("v", i, j + 1), "B": ("h", i + 1, j), "L": ("v", i, j)}
        if c == 5:
            pairs = [("L", "T"), ("B", "R")] if centre[i, j] else [("T", "R"), ("L", "B")]
        elif c == 10:
            pairs = [("T", "R"), ("L", "B")] if centre[i, j] else [("L", "T"), ("B", "R")]
        else:
            pairs = _TABLE[c]
        for a, d in pairs:
            adj.setdefault(sides[a], []).append(sides[d])
            adj.setdefault(sides[d], []).append(sides[a])
    seen: set = set()
    best: list = []
    for start in adj:
        if start in seen:
            continue
        loop, prev, cur = [start], None, start
        seen.add(start)
        while True:
            nxt = [k for k in adj[cur] if k != prev and k not in seen]
            if not nxt:
                break
            prev, cur = cur, nxt[0]
            seen.add(cur)
            loop.append(cur)
        if len(loop) > len(best):
            best = loop

    def point(key):
        kind, i, j = key
        if kind == "h":
            a, c = Z[i, j], Z[i, j + 1]
            return (j + (level - a) / (c - a), i)
        a, c = Z[i, j], Z[i + 1, j]
        return (j, i + (level - a) / (c - a))

    return np.array([point(k) for k in best], dtype=np.float64) - 1.0
