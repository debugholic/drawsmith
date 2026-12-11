"""3D 벡터 도구 (ARCHITECTURE.md D-02, D-03).

좌표는 인물 기준 오른손 좌표계다: +y 위, +z 인물이 보는 앞, +x 인물의 왼쪽. 단위는 머리 길이(H).
벡터는 마지막 축 길이가 3인 float64 numpy 배열이다. 함수는 (..., 3) 묶음도 받는다.
"""
from __future__ import annotations

import numpy as np

EPS = 1e-12

X = np.array([1.0, 0.0, 0.0])
Y = np.array([0.0, 1.0, 0.0])
Z = np.array([0.0, 0.0, 1.0])


def vec(x: float, y: float, z: float) -> np.ndarray:
    return np.array([x, y, z], dtype=np.float64)


def as_vec(v: np.typing.ArrayLike) -> np.ndarray:
    """float64 (..., 3) 배열로 바꾼다. 모양이 틀리거나 NaN·무한대가 있으면 오류."""
    a = np.asarray(v, dtype=np.float64)
    if a.shape[-1:] != (3,):
        raise ValueError(f"3D 벡터가 아닙니다: 모양 {a.shape}")
    if not np.all(np.isfinite(a)):
        raise ValueError("벡터에 NaN 또는 무한대가 있습니다.")
    return a


def norm(v: np.typing.ArrayLike) -> np.ndarray:
    return np.linalg.norm(as_vec(v), axis=-1)


def unit(v: np.typing.ArrayLike) -> np.ndarray:
    """단위 벡터. 길이가 0에 가까우면 방향이 없으므로 오류."""
    a = as_vec(v)
    n = np.linalg.norm(a, axis=-1, keepdims=True)
    if np.any(n < EPS):
        raise ValueError("길이가 0인 벡터는 방향이 없습니다.")
    return a / n


def dot(a: np.typing.ArrayLike, b: np.typing.ArrayLike) -> np.ndarray:
    return np.sum(as_vec(a) * as_vec(b), axis=-1)


def cross(a: np.typing.ArrayLike, b: np.typing.ArrayLike) -> np.ndarray:
    return np.cross(as_vec(a), as_vec(b))


def reject(v: np.typing.ArrayLike, axis: np.typing.ArrayLike) -> np.ndarray:
    """v에서 axis 방향 성분을 뺀 나머지 (axis에 수직인 성분)."""
    u = unit(axis)
    a = as_vec(v)
    return a - np.sum(a * u, axis=-1, keepdims=True) * u


def angle_deg(a: np.typing.ArrayLike, b: np.typing.ArrayLike) -> np.ndarray:
    """두 벡터 사이 각도 (도, 0~180). atan2를 써서 거의 평행할 때도 정확하다."""
    ua, ub = unit(a), unit(b)
    s = np.linalg.norm(np.cross(ua, ub), axis=-1)
    c = np.sum(ua * ub, axis=-1)
    return np.degrees(np.arctan2(s, c))
