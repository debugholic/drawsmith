"""평면의 선: 고르게 나누기, 방향, 가까운 점 찾기."""
from __future__ import annotations

import numpy as np


def spread(p, step: float, closed: bool = False) -> np.ndarray:
    """꺾은 선을 같은 간격의 점으로 다시 나눈다. 닫힌 선은 끝점을 되풀이하지 않는다."""
    p = np.asarray(p, float)
    if closed:
        p = np.r_[p, p[:1]]
    far = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    keep = np.r_[True, np.diff(far) > 1e-9]
    p, far = p[keep], far[keep]
    n = max(int(round(far[-1] / step)), 2 + closed)
    at = np.linspace(0, far[-1], n + 1)[: n if closed else n + 1]
    return np.stack([np.interp(at, far, p[:, k]) for k in (0, 1)], 1)


def normal(p: np.ndarray, closed: bool = False) -> np.ndarray:
    """점마다 선에 수직인 방향. 이웃 넷을 보아 작은 꺾임에 흔들리지 않는다."""
    k = min(2, (len(p) - 1) // 2) or 1
    if closed:
        t = np.roll(p, -k, 0) - np.roll(p, k, 0)
    else:
        i = np.arange(len(p))
        t = p[np.minimum(i + k, len(p) - 1)] - p[np.maximum(i - k, 0)]
    n = np.stack([-t[:, 1], t[:, 0]], 1)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)


def outward(p: np.ndarray, closed: bool = False, inside=None) -> np.ndarray | None:
    """물체 바깥을 향한 수직 방향. 닫힌 선은 스스로 알고, 열린 선은 물체 쪽의 점 하나(inside)가 있어야 한다."""
    n = normal(p, closed)
    if closed:
        x, y = p.T
        return n * -np.sign((x * np.roll(y, -1) - np.roll(x, -1) * y).sum())
    if inside is None:
        return None
    j = nearest(np.atleast_2d(np.asarray(inside, float)), p)[0][0]
    return n * -np.sign((inside - p[j]) @ n[j] or 1.0)


def nearest(a: np.ndarray, b: np.ndarray, block: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """a의 점마다 가장 가까운 b의 번호와 거리."""
    at, far = np.empty(len(a), int), np.empty(len(a))
    for i in range(0, len(a), block):
        d = ((a[i:i + block, None] - b[None]) ** 2).sum(-1)
        at[i:i + block] = j = d.argmin(1)
        far[i:i + block] = np.sqrt(d[np.arange(len(j)), j])
    return at, far
