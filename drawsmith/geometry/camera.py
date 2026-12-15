"""카메라 투영 (ARCHITECTURE.md D-01 B안, D-02).

직교 투영이다. 카메라는 목표점 둘레를 돌고, 방향은 yaw(수평 회전)와 pitch(높이 각)로 정한다.
- yaw 0은 인물 정면이다. yaw가 +면 카메라가 인물의 왼쪽(+x)으로 돈다.
- pitch가 +면 카메라가 위에서 내려다보고, -면 아래에서 올려다본다. |pitch| < 90.
- 시점 이름의 left/right는 인물 기준이다. `three_quarter_left`는 인물의 왼쪽 앞이 카메라를 향한다.

투영 결과는 화면 평면 좌표(u 오른쪽, v 위, 단위 H, 목표점이 원점)와 깊이(시선 방향 거리, 클수록 멀다)다.
화면 기준 좌우는 이 모듈 안에서만 계산한다 (D-02). 밖으로는 좌표만 내보내고 좌우 라벨은 만들지 않는다.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from drawsmith.core.vec import Y, as_vec, cross, dot, norm, unit

VIEWS: dict[str, tuple[float, float]] = {
    "front": (0.0, 0.0),
    "three_quarter_left": (45.0, 0.0),
    "three_quarter_right": (-45.0, 0.0),
    "side_left": (90.0, 0.0),
    "side_right": (-90.0, 0.0),
    "top": (0.0, 45.0),
    "bottom": (0.0, -45.0),
}
"""시점 이름 → (yaw, pitch) 기본값, 단위 도."""

DEFAULT_TARGET = (0.0, 0.0, 0.0)
"""카메라가 바라보는 점의 기본값. 원점. 그림에 맞는 점은 호출자가 `target`으로 정한다."""


@dataclass(frozen=True)
class Camera:
    yaw: float = 0.0
    pitch: float = 0.0
    target: tuple[float, float, float] = DEFAULT_TARGET
    forward: np.ndarray = field(init=False, repr=False, compare=False)
    right: np.ndarray = field(init=False, repr=False, compare=False)
    up: np.ndarray = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        if not (math.isfinite(self.yaw) and math.isfinite(self.pitch)):
            raise ValueError("yaw, pitch는 유한한 수여야 합니다.")
        if not -90.0 < self.pitch < 90.0:
            raise ValueError(f"pitch는 -90과 90 사이여야 합니다: {self.pitch}")
        y, p = math.radians(self.yaw), math.radians(self.pitch)
        to_cam = np.array([math.cos(p) * math.sin(y), math.sin(p), math.cos(p) * math.cos(y)])
        fwd = -to_cam
        rt = unit(cross(fwd, Y))
        upv = cross(rt, fwd)
        object.__setattr__(self, "target", tuple(float(c) for c in as_vec(self.target)))
        object.__setattr__(self, "forward", fwd)
        object.__setattr__(self, "right", rt)
        object.__setattr__(self, "up", upv)

    @classmethod
    def from_view(cls, view: str, pitch: float | None = None, target=DEFAULT_TARGET) -> "Camera":
        if view not in VIEWS:
            raise ValueError(f"모르는 시점입니다: {view!r}. 가능한 값: {', '.join(VIEWS)}")
        yaw, p = VIEWS[view]
        return cls(yaw=yaw, pitch=p if pitch is None else float(pitch), target=target)

    @classmethod
    def from_spec(cls, spec: dict) -> "Camera":
        """자세 파일의 `camera` 항목을 읽는다. 예: {"view": "three_quarter_left", "pitch": -5}"""
        unknown = set(spec) - {"view", "pitch", "target"}
        if unknown:
            raise ValueError(f"camera에 모르는 키가 있습니다: {sorted(unknown)}")
        return cls.from_view(spec.get("view", "front"), spec.get("pitch"), spec.get("target", DEFAULT_TARGET))

    def project(self, points) -> tuple[np.ndarray, np.ndarray]:
        """(..., 3) 점 → (화면 좌표 (..., 2) [u 오른쪽, v 위], 깊이 (...)). 단위 H."""
        d = as_vec(points) - np.asarray(self.target)
        uv = np.stack([dot(d, self.right), dot(d, self.up)], axis=-1)
        return uv, dot(d, self.forward)

    def foreshortening(self, a, b) -> np.ndarray:
        """부위 축 a→b의 투영 길이 / 실제 길이 (0~1). 1이면 화면과 나란하고, 0이면 카메라를 똑바로 향한다."""
        axis = as_vec(b) - as_vec(a)
        length = norm(axis)
        if np.any(length < 1e-12):
            raise ValueError("길이가 0인 부위 축입니다.")
        c = dot(axis, self.forward) / length
        return np.sqrt(np.clip(1.0 - c * c, 0.0, 1.0))

    def to_pixels(self, points, scale: float, origin_px) -> tuple[np.ndarray, np.ndarray]:
        """(..., 3) 점 → (픽셀 좌표 (..., 2) [x 오른쪽, y 아래], 깊이). scale은 1H당 픽셀, origin_px는 목표점의 픽셀 위치."""
        if not (math.isfinite(scale) and scale > 0):
            raise ValueError(f"scale은 양수여야 합니다: {scale}")
        uv, depth = self.project(points)
        ox, oy = (float(c) for c in origin_px)
        px = np.stack([ox + uv[..., 0] * scale, oy - uv[..., 1] * scale], axis=-1)
        return px, depth
