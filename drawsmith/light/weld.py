"""따로 지은 두 겉을 잇기 (D-50).

머리와 몸처럼 따로 지은 메시는 만나는 자리가 몇 mm씩 어긋나, 옷으로 덮지 않으면 이음매가 드러난다.
한쪽 겉의 아래 끝을 다른 쪽의 겉 위로 옮겨 붙이고, 위로 가며 서서히 제 모양으로 돌려보낸다. 파일은 그대로 두고 이 장면에서만 한다.
"""

from __future__ import annotations

import numpy as np

from .engine import LightError, Points

LIFT = 0.0005          # 붙인 겉을 이만큼 띄운다(m). 두 겉이 한 자리에 겹치면 서로 그늘이 진다
REACH = 0.015          # 이보다 먼 겉에는 덜 붙는다(m). 앞으로 나와 있을 뿐인 곳이 끌려가지 않게
MORE = 0.8             # 아래로 내려갈수록 더 멀리까지 붙인다. 아래 끝에서 벌어진 자락도 앉게


def side(p: np.ndarray) -> np.ndarray:
    """세 점씩 한 면인 점들의 바깥쪽."""
    n = np.cross(p[1::3] - p[::3], p[2::3] - p[::3])
    return (n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)).repeat(3, 0)


def weld(q: np.ndarray, bend: np.ndarray | None, p: np.ndarray, low: float, high: float, where: str) -> tuple[np.ndarray, np.ndarray | None]:
    """점 q(세 점이 한 면)에서 높이가 high 아래인 것을 겉 p(세 점이 한 면)로 옮긴다. low 아래는 꼭 붙는다. (옮긴 점, 옮긴 자리의 방향)."""
    n = side(p)
    near = (p[:, 2] > low - 0.15) & (p[:, 2] < high + 0.05)
    p, n = p[near], n[near]
    if len(p) < 32:
        raise LightError("onto의 겉이 그 높이에 없습니다.", where)
    at = q[:, 2] < high
    q, bend = q.copy(), None if bend is None else bend.copy()
    if not at.any():
        return q, bend
    here = q[at]
    d, i = Points(p).near(here, min(24, len(p)))
    k = np.exp(-(d / np.maximum(d[:, 8:9], 1e-6)) ** 2 * 3) * (np.clip((n[i] * side(q)[at][:, None]).sum(-1), 0, 1) + 1e-6)     # 같은 쪽을 보는 겉에만 붙인다. 안쪽 겹은 버린다
    k /= k.sum(1, keepdims=True)
    on, up = (k[..., None] * p[i]).sum(1), (k[..., None] * n[i]).sum(1)
    up /= np.maximum(np.linalg.norm(up, axis=1, keepdims=True), 1e-9)
    deep = high - here[:, 2:]
    t = np.clip(deep / (high - low), 0, 1)
    t = t * t * (3 - 2 * t) * np.clip(2 - d[:, :1] / (REACH + MORE * deep), 0, 1)
    q[at] = here + t * up * ((on + up * LIFT - here) * up).sum(1, keepdims=True)          # 겉에 수직인 쪽으로만 옮겨 점들이 뭉치지 않게 한다
    if bend is not None:
        was = bend[at]
        new = was * (1 - t) + up * t * np.where((was * up).sum(1, keepdims=True) < 0, -1, 1)
        bend[at] = new / np.maximum(np.linalg.norm(new, axis=1, keepdims=True), 1e-9)
    return q, bend
