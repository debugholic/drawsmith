"""옷본 위의 선: 점 사이 잇기, 나란히 옮기기, 가까운 자리 찾기."""
from __future__ import annotations

import numpy as np

from drawsmith.light.engine import Points

STEP = 0.0005                # 촘촘한 선의 점 사이(m)


def length(p: np.ndarray) -> np.ndarray:
    """점마다 처음부터 잰 길이."""
    return np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]


def even(p, n: int) -> np.ndarray:
    """꺾은선을 n개의 고른 점으로."""
    p = np.asarray(p, float)
    d = length(p)
    s = np.linspace(0, d[-1], n)
    return np.stack([np.interp(s, d, p[:, i]) for i in range(p.shape[1])], -1)


def dense(p) -> np.ndarray:
    return even(p, max(2, round(length(np.asarray(p, float))[-1] / STEP) + 1))


def smooth(points) -> np.ndarray:
    """점들을 지나는 매끈한 선(단조 세제곱 보간이라 점 사이에서 넘치지 않는다). 점이 둘이면 곧은 선."""
    p = np.asarray(points, float)
    if len(p) == 2:
        return dense(p)
    d = length(p)
    h, m = np.diff(d)[:, None], np.diff(p, axis=0) / np.diff(d)[:, None]
    w1, w2 = 2 * h[1:] + h[:-1], h[1:] + 2 * h[:-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        mid = np.where(m[:-1] * m[1:] > 0, (w1 + w2) / (w1 / m[:-1] + w2 / m[1:]), 0)

    def end(h0, h1, m0, m1):
        k = ((2 * h0 + h1) * m0 - h0 * m1) / (h0 + h1)
        k = np.where(np.sign(k) != np.sign(m0), 0, k)
        return np.where((np.sign(m0) != np.sign(m1)) & (np.abs(k) > 3 * np.abs(m0)), 3 * m0, k)

    k = np.concatenate([[end(h[0], h[1], m[0], m[1])], mid, [end(h[-1], h[-2], m[-1], m[-2])]])
    s = np.linspace(0, d[-1], 800)
    i = np.clip(np.searchsorted(d, s, "right") - 1, 0, len(h) - 1)
    t, g = ((s - d[i]) / h[i, 0])[:, None], h[i]
    return dense((1 + 2 * t) * (1 - t) ** 2 * p[i] + t * (1 - t) ** 2 * g * k[i] + t * t * (3 - 2 * t) * p[i + 1] + t * t * (t - 1) * g * k[i + 1])


def shift(c: np.ndarray, by: float) -> np.ndarray:
    """나아가는 방향의 왼쪽으로 by만큼 옮긴 선."""
    t = np.gradient(c, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-12
    return dense(c + np.c_[-t[:, 1], t[:, 0]] * by)


def near(c: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """자리마다 선까지의 (거리, 선을 따라 잰 길이)."""
    d, i = Points(np.c_[c, np.zeros(len(c))]).near(np.c_[q, np.zeros(len(q))])
    return d, i * STEP


def inside(poly: np.ndarray, q: np.ndarray) -> np.ndarray:
    """다각형 안에 든 점."""
    out = np.zeros(len(q), bool)
    a, b = poly, np.roll(poly, -1, 0)
    for (x0, y0), (x1, y1) in zip(a, b):
        if y0 == y1:
            continue
        hit = (y0 > q[:, 1]) != (y1 > q[:, 1])
        out ^= hit & (q[:, 0] < (x1 - x0) * (q[:, 1] - y0) / (y1 - y0) + x0)
    return out


def blur(a: np.ndarray, sigma: float) -> np.ndarray:
    """줄마다 이웃과 고르게(가우스). 끝은 끝값으로 잇는다."""
    r = max(1, round(sigma * 4))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    p = np.concatenate([np.repeat(a[:1], r, 0), a, np.repeat(a[-1:], r, 0)])
    return np.stack([np.convolve(p[:, i], k, "valid") for i in range(a.shape[1])], -1)


def step(d, w: float = 0.0012):
    """d가 0을 지나며 0에서 1로 바뀌는 비탈. w = 비탈의 반폭."""
    return np.clip(0.5 + d / (2 * w), 0, 1)


def ease(a, b, x):
    q = np.clip((x - a) / (b - a), 0, 1)
    return q * q * (3 - 2 * q)
