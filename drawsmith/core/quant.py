"""좌표 양자화 (ARCHITECTURE.md D-06).

래스터화 직전에 좌표를 1/1024 픽셀 격자에 맞춰 부동소수점 끝자리 차이를 흡수한다.
1/1024는 2의 거듭제곱이라 float64로 정확히 표현된다.
"""
from __future__ import annotations

import numpy as np

SUBPIXELS = 1024


def quantize(coords: np.typing.ArrayLike) -> np.ndarray:
    """좌표를 1/1024 픽셀 단위로 반올림한다 (반값은 짝수 쪽, numpy 기본). float64로 돌려준다."""
    a = np.asarray(coords, dtype=np.float64)
    if not np.all(np.isfinite(a)):
        raise ValueError("좌표에 NaN 또는 무한대가 있습니다.")
    return np.round(a * SUBPIXELS) / SUBPIXELS


def to_fixed(coords: np.typing.ArrayLike) -> np.ndarray:
    """양자화한 좌표를 1/1024 픽셀 단위 정수(int64)로 돌려준다."""
    a = np.asarray(coords, dtype=np.float64)
    if not np.all(np.isfinite(a)):
        raise ValueError("좌표에 NaN 또는 무한대가 있습니다.")
    return np.round(a * SUBPIXELS).astype(np.int64)
