"""두 마디 해석적 IK (ARCHITECTURE.md D-03 `ik`).

사슬 [뿌리, 가운데, 끝]의 뿌리 위치는 정해져 있고, 끝을 목표점으로 보낸다. 뼈 길이는 바꾸지 않는다.
- `pole`은 가운데 관절이 나갈 방향 힌트다 (점이 아니라 방향). 뿌리 → 목표 축에 수직인 성분만 쓴다.
- 목표가 닿지 않으면 (l1 + l2)·0.9995까지, 너무 가까우면 |l1 − l2|·1.0005까지 거리를 맞추고 알린다.
  완전히 펴거나 접힌 사슬은 굽힘 평면이 없어 다음 계산이 불안정해지므로 아주 조금 남긴다.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

REACH = 0.9995
FOLD = 1.0005
EPS = 1e-9


@dataclass(frozen=True)
class TwoBone:
    mid: np.ndarray
    end: np.ndarray
    normal: np.ndarray
    """굽힘 평면의 법선. 위 뼈 방향을 이 축으로 양수만큼 돌리면 아래 뼈 방향 쪽으로 간다."""
    notes: tuple[str, ...]


def two_bone(root, target, l1: float, l2: float, pole, fallback_dir) -> TwoBone:
    """`fallback_dir`: 목표가 뿌리와 같거나 pole이 축과 나란할 때 쓸 방향 (지금 자세의 위 뼈 방향)."""
    root, target = np.asarray(root, float), np.asarray(target, float)
    pole, fallback_dir = np.asarray(pole, float), np.asarray(fallback_dir, float)
    notes: list[str] = []
    v = target - root
    dist = float(np.linalg.norm(v))
    if dist < EPS:
        u = _unit(fallback_dir)
        notes.append("목표점이 사슬 뿌리와 같은 위치라 지금 뼈 방향으로 폈습니다.")
    else:
        u = v / dist
    far, near = (l1 + l2) * REACH, abs(l1 - l2) * FOLD
    d = dist
    if dist > far:
        d = far
        notes.append(f"목표점이 닿지 않습니다 (거리 {dist:.4f}, 사슬 길이 {l1 + l2:.4f}). 목표 쪽으로 폈습니다.")
    elif dist < near:
        d = near
        notes.append(f"목표점이 너무 가깝습니다 (거리 {dist:.4f}, 최소 {abs(l1 - l2):.4f}). 끝이 목표에 닿지 않습니다.")
    d = max(d, EPS)
    w = pole - np.dot(pole, u) * u
    if np.linalg.norm(w) < 1e-6:
        w = fallback_dir - np.dot(fallback_dir, u) * u
        if np.linalg.norm(w) < 1e-6:
            w = _any_perpendicular(u)
        notes.append("pole이 뿌리 → 목표 축과 나란해 굽힘 방향을 지금 자세에서 정했습니다.")
    w = _unit(w)
    a = (l1 * l1 + d * d - l2 * l2) / (2 * d)
    h = float(np.sqrt(max(l1 * l1 - a * a, 0.0)))
    mid = root + u * a + w * h
    end = root + u * d
    return TwoBone(mid, end, _unit(np.cross(w, u)), tuple(notes))


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def _any_perpendicular(u: np.ndarray) -> np.ndarray:
    axis = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 0.0, 1.0])
    return axis - np.dot(axis, u) * u
