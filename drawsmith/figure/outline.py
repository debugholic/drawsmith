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


def union_outline(polys, ss: int = 4, blur: float = 1.2, step: float = 3.0) -> np.ndarray:
    from PIL import Image, ImageDraw, ImageFilter

    polys = [as_points(p) for p in polys if len(p) >= 3]
    if not polys:
        raise ValueError("합칠 폴리곤이 없습니다.")
    allp = np.concatenate(polys)
    lo = np.floor(allp.min(0)) - 12
    hi = np.ceil(allp.max(0)) + 12
    w, h = (int(v) for v in (hi - lo) * ss)
    im = Image.new("L", (w, h), 0)
    dr = ImageDraw.Draw(im)
    for p in polys:
        dr.polygon([tuple(q) for q in (p - lo) * ss], fill=255)
    if blur > 0:
        im = im.filter(ImageFilter.GaussianBlur(blur * ss))
    Z = np.asarray(im, dtype=np.float64) / 255.0
    return resample(largest_contour(Z, 0.5) / ss + lo, step, closed=True)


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
