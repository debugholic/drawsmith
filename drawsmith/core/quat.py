"""쿼터니언과 해부학 축 회전 (ARCHITECTURE.md D-03).

쿼터니언은 (w, x, y, z) 순서의 float64 배열이다. 각도는 도 단위로 받는다 (자세 파일 단위).

해부학 축 규칙 (관절 로컬 좌표, core에서 고정)
- 관절 로컬 +y는 뼈가 뻗는 방향이다. twist는 이 축을 도는 회전이다.
- flex는 로컬 +x 축 회전, abduct는 로컬 +z 축 회전이다.
- 합성 순서는 R = R_flex · R_abduct · R_twist 다. 뼈를 먼저 제 축으로 비틀고, 옆으로 벌린 뒤,
  굽힌다. 그래서 twist 값을 바꿔도 뼈가 향하는 방향은 바뀌지 않는다.
- 양수 방향은 오른손 법칙을 따른다. 관절마다 "굽힘이 양수"가 되도록 로컬 축을 어떻게 놓을지는
  체형 파일(model, t14)이 정한다. core는 관절 이름을 모른다.
"""
from __future__ import annotations

import numpy as np

from drawsmith.core.vec import EPS, X, Y, Z, as_vec

FLEX_AXIS, ABDUCT_AXIS, TWIST_AXIS = X, Z, Y


def identity() -> np.ndarray:
    return np.array([1.0, 0.0, 0.0, 0.0])


def _as_quat(q: np.typing.ArrayLike) -> np.ndarray:
    a = np.asarray(q, dtype=np.float64)
    if a.shape[-1:] != (4,):
        raise ValueError(f"쿼터니언이 아닙니다: 모양 {a.shape}")
    if not np.all(np.isfinite(a)):
        raise ValueError("쿼터니언에 NaN 또는 무한대가 있습니다.")
    return a


def normalize(q: np.typing.ArrayLike) -> np.ndarray:
    a = _as_quat(q)
    n = np.linalg.norm(a, axis=-1, keepdims=True)
    if np.any(n < EPS):
        raise ValueError("길이가 0인 쿼터니언은 회전이 아닙니다.")
    return a / n


def from_axis_angle(axis: np.typing.ArrayLike, deg: float) -> np.ndarray:
    a = as_vec(axis)
    n = np.linalg.norm(a)
    if n < EPS:
        raise ValueError("회전 축 길이가 0입니다.")
    h = np.radians(float(deg)) / 2
    return np.concatenate([[np.cos(h)], np.sin(h) * a / n])


def mul(a: np.typing.ArrayLike, b: np.typing.ArrayLike) -> np.ndarray:
    """해밀턴 곱 a·b. 점에 적용하면 b를 먼저, a를 나중에 돌린다."""
    a, b = _as_quat(a), _as_quat(b)
    w1, x1, y1, z1 = np.moveaxis(a, -1, 0)
    w2, x2, y2, z2 = np.moveaxis(b, -1, 0)
    return np.stack([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], axis=-1)


def conj(q: np.typing.ArrayLike) -> np.ndarray:
    """켤레. 단위 쿼터니언이면 역회전이다."""
    return _as_quat(q) * np.array([1.0, -1.0, -1.0, -1.0])


def to_matrix(q: np.typing.ArrayLike) -> np.ndarray:
    """3×3 회전 행렬. 입력은 정규화해서 쓴다."""
    w, x, y, z = normalize(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def rotate(q: np.typing.ArrayLike, v: np.typing.ArrayLike) -> np.ndarray:
    """벡터 v (..., 3)를 q로 돌린다."""
    return as_vec(v) @ to_matrix(q).T


def from_anatomical(flex: float = 0.0, abduct: float = 0.0, twist: float = 0.0) -> np.ndarray:
    """해부학 축 각도(도) → 관절 로컬 회전. 순서는 R_flex · R_abduct · R_twist (모듈 설명 참고)."""
    return mul(mul(from_axis_angle(FLEX_AXIS, flex), from_axis_angle(ABDUCT_AXIS, abduct)),
               from_axis_angle(TWIST_AXIS, twist))


def angle_deg(q: np.typing.ArrayLike) -> float:
    """회전 크기 (도, 0~180). q와 -q는 같은 회전이라 같은 값이 나온다."""
    w, x, y, z = normalize(q)
    return float(np.degrees(2 * np.arctan2(np.sqrt(x * x + y * y + z * z), abs(w))))
