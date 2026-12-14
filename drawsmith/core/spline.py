"""3D 스플라인: 동세 곡선 (ARCHITECTURE.md D-03).

구심(centripetal) Catmull-Rom을 쓴다 (alpha = 0.5).
- 곡선이 모든 제어점을 지난다. 자세 파일의 점이 그대로 곡선 위에 놓인다.
- 제어점 간격이 고르지 않아도 꼬임이나 고리가 생기지 않는다. SP-6에서 쓴 균일 Catmull-Rom은
  짧은 구간 옆에 긴 구간이 오면 넘쳐서 고리를 만들 수 있다.
- 양 끝은 첫·끝 구간을 반대로 뻗은 가상 점(2·P0 − P1)으로 잇는다.

위치는 호 길이 비율 s ∈ [0, 1]로 묻는다. 곡선 위 관절 배치(D-03 `curves`, `skeleton/solve.py`)는
이 위치를 촘촘히 찍어 앞 관절에서 뼈 길이만큼 떨어진 점을 찾는다 (SP-4, 뼈 길이 유지).
호 길이는 구간마다 고정 개수로 잘라 잰다. 표본 수가 고정이라 결과가 결정적이다.
"""
from __future__ import annotations

import numpy as np

from drawsmith.core.vec import EPS, as_vec

ALPHA = 0.5
SAMPLES_PER_SEGMENT = 64
MIN_GAP = 1e-9


class Spline3:
    def __init__(self, points: np.typing.ArrayLike, alpha: float = ALPHA,
                 samples_per_segment: int = SAMPLES_PER_SEGMENT):
        P = as_vec(points)
        if P.ndim != 2 or len(P) < 2:
            raise ValueError("동세 곡선에는 3D 점이 2개 이상 필요합니다.")
        gaps = np.linalg.norm(np.diff(P, axis=0), axis=1)
        if np.any(gaps < MIN_GAP):
            i = int(np.argmax(gaps < MIN_GAP))
            raise ValueError(f"동세 곡선의 {i}번과 {i + 1}번 점이 같은 위치입니다.")
        self.points = P
        self.alpha = float(alpha)
        self.segments = len(P) - 1
        self._ext = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
        d = np.linalg.norm(np.diff(self._ext, axis=0), axis=1) ** self.alpha
        self._knots = np.concatenate([[0.0], np.cumsum(d)])
        n = int(samples_per_segment)
        self._u = np.arange(self.segments * n + 1) / n          # 구간 번호 + 구간 안 비율
        pts = self._eval(self._u)
        self._s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        self.length = float(self._s[-1])

    def _eval(self, u: np.ndarray) -> np.ndarray:
        """구간 매개변수 u (0 ~ segments)의 점. Barry–Goldman 피라미드로 계산한다."""
        u = np.asarray(u, dtype=np.float64)
        i = np.clip(np.floor(u).astype(np.int64), 0, self.segments - 1)
        f = (u - i)[..., None]
        k, E = self._knots, self._ext
        t0, t1, t2, t3 = (k[i + j][..., None] for j in range(4))
        p0, p1, p2, p3 = (E[i + j] for j in range(4))
        t = t1 + f * (t2 - t1)
        a1 = ((t1 - t) * p0 + (t - t0) * p1) / (t1 - t0)
        a2 = ((t2 - t) * p1 + (t - t1) * p2) / (t2 - t1)
        a3 = ((t3 - t) * p2 + (t - t2) * p3) / (t3 - t2)
        b1 = ((t2 - t) * a1 + (t - t0) * a2) / (t2 - t0)
        b2 = ((t3 - t) * a2 + (t - t1) * a3) / (t3 - t1)
        return ((t2 - t) * b1 + (t - t1) * b2) / (t2 - t1)

    def _u_at(self, s: np.typing.ArrayLike) -> np.ndarray:
        s = np.asarray(s, dtype=np.float64)
        if not np.all(np.isfinite(s)) or np.any((s < 0) | (s > 1)):
            raise ValueError("호 길이 비율은 0 이상 1 이하여야 합니다.")
        return np.interp(s * self.length, self._s, self._u)

    def at(self, s: np.typing.ArrayLike) -> np.ndarray:
        """호 길이 비율 s (0 = 첫 점, 1 = 끝 점)의 위치. s가 배열이면 (..., 3)."""
        return self._eval(self._u_at(s))

    def tangent(self, s: np.typing.ArrayLike) -> np.ndarray:
        """호 길이 비율 s의 단위 접선 (곡선이 나아가는 방향)."""
        u = self._u_at(s)
        h = 1e-4
        d = self._eval(np.clip(u + h, 0, self.segments)) - self._eval(np.clip(u - h, 0, self.segments))
        return d / np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), EPS)

    def sample(self, n: int) -> np.ndarray:
        """호 길이로 같은 간격인 점 n개 (양 끝 포함)."""
        if n < 2:
            raise ValueError("표본 점은 2개 이상이어야 합니다.")
        return self.at(np.linspace(0.0, 1.0, int(n)))
