"""2D 기하 연산 (ARCHITECTURE.md D-09, D-10). 측정식(`check/expr.py`)이 쓴다.

좌표는 픽셀 좌표(x 오른쪽, y 아래)다. 같은 입력이면 같은 값이다 (난수 없음, 순서 고정).
"""
from __future__ import annotations

import math

import numpy as np

from drawsmith.geometry import clip


def distance(a, b) -> float:
    return float(np.hypot(*(np.asarray(b, dtype=np.float64) - np.asarray(a, dtype=np.float64))))


def offset(p, a, b) -> float:
    """점 p가 a → b 직선에서 벗어난 수직 거리(부호 있음). a → b 방향을 화면에서 시계 방향으로 90° 돌린 쪽이 +다
    (위로 향한 직선이면 화면 오른쪽이 +). a와 b가 같으면 ValueError."""
    a = np.asarray(a, dtype=np.float64)
    d = np.asarray(b, dtype=np.float64) - a
    n = float(np.hypot(*d))
    if n == 0:
        raise ValueError("두 점이 같아 직선이 없습니다.")
    v = np.asarray(p, dtype=np.float64) - a
    return float((v[1] * d[0] - v[0] * d[1]) / n)


def direction_deg(a, b) -> float:
    """a → b 방향각(도). 0 = 화면 오른쪽, 90 = 화면 위. 범위 (-180, 180]. 두 점이 같으면 ValueError."""
    d = np.asarray(b, dtype=np.float64) - np.asarray(a, dtype=np.float64)
    if not np.any(d):
        raise ValueError("두 점이 같아 방향이 없습니다.")
    deg = math.degrees(math.atan2(-d[1], d[0]))
    return 180.0 if deg == -180.0 else deg


def interior_deg(a, at, b) -> float:
    """at에서 a와 b 사이 각(도), 0~180. at이 a나 b와 같으면 ValueError."""
    u = np.asarray(a, dtype=np.float64) - np.asarray(at, dtype=np.float64)
    v = np.asarray(b, dtype=np.float64) - np.asarray(at, dtype=np.float64)
    nu, nv = float(np.hypot(*u)), float(np.hypot(*v))
    if nu == 0 or nv == 0:
        raise ValueError("꼭짓점이 다른 점과 같아 각이 없습니다.")
    c = float(np.clip(np.dot(u, v) / (nu * nv), -1.0, 1.0))
    return math.degrees(math.acos(c))


def point_along(points, t: float) -> np.ndarray:
    """폴리라인 위 호 길이 비율 t(0~1) 자리의 점."""
    P = np.asarray(points, dtype=np.float64)
    if len(P) == 1:
        return P[0].copy()
    seg = np.hypot(*(P[1:] - P[:-1]).T)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    if cum[-1] == 0:
        return P[0].copy()
    s = float(t) * cum[-1]
    k = int(np.clip(np.searchsorted(cum, s, side="right") - 1, 0, len(seg) - 1))
    f = 0.0 if seg[k] == 0 else (s - cum[k]) / seg[k]
    return P[k] + (P[k + 1] - P[k]) * f


def centroid(points, weights) -> np.ndarray:
    """가중 중심. 가중치 합이 0 이하면 ValueError."""
    P = np.asarray(points, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    total = float(w.sum())
    if total <= 0:
        raise ValueError("가중치 합이 0보다 커야 합니다.")
    return (P * w[:, None]).sum(0) / total


def hull(points) -> np.ndarray:
    """볼록 껍질 (Andrew 단조 사슬). 일직선 위 점은 뺀다. 화면에서 시계 방향(부호 면적 > 0).

    서로 다른 점이 3개 미만이거나 모두 한 줄 위에 있으면 ValueError.
    """
    P = np.unique(np.asarray(points, dtype=np.float64), axis=0)   # x, y 순으로 정렬
    if len(P) < 3:
        raise ValueError("볼록 껍질에는 서로 다른 점이 3개 이상 필요합니다.")

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in P:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in P[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    ring = np.array(lower[:-1] + upper[:-1])
    if len(ring) < 3:
        raise ValueError("점이 모두 한 줄 위에 있어 볼록 껍질이 없습니다.")
    return ring if signed_area(ring) > 0 else ring[::-1].copy()


def signed_area(poly) -> float:
    P = np.asarray(poly, dtype=np.float64)
    return 0.5 * float(np.dot(P[:, 0], np.roll(P[:, 1], -1)) - np.dot(P[:, 1], np.roll(P[:, 0], -1)))


def area(poly) -> float:
    return abs(signed_area(poly))


def contains_all(poly, points) -> bool:
    """모든 점이 다각형 안에 있는지 (짝홀 규칙, `clip.contains`)."""
    return bool(np.all(clip.contains(np.asarray(poly, dtype=np.float64), points)))


def overlap_area(a, b) -> float:
    """두 다각형이 겹친 넓이(px²) = 넓이(a) + 넓이(b) − 넓이(합집합). 합집합은 `clip.union`(구멍은 음수 면적)."""
    rings = clip.union([np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)])
    joined = sum(signed_area(r) for r in rings)
    return max(0.0, area(a) + area(b) - joined)


def bbox(points) -> list[float]:
    P = np.asarray(points, dtype=np.float64)
    return [float(P[:, 0].min()), float(P[:, 1].min()), float(P[:, 0].max()), float(P[:, 1].max())]
