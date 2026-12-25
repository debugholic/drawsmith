"""기계처럼 고르지 않게 하는 결: 씨앗이 같으면 늘 같은 매끈한 흔들림 (ARCHITECTURE.md D-45)."""
from __future__ import annotations

import numpy as np

SIDE = 257


def noise(q: np.ndarray, often, seed: int) -> np.ndarray:
    """자리(…, 2)마다 0을 가운데로 흔들리는 값(대개 -1~1). often = 1 m에 몇 번 바뀌는가(가로, 세로)."""
    r = np.random.default_rng(seed).normal(0, 1, (SIDE, SIDE))
    p = np.asarray(q, float) * np.asarray(often, float) + [37.3, 91.7]
    i = np.floor(p).astype(int)
    f = p - i
    u, v = np.moveaxis(f * f * f * (f * (6 * f - 15) + 10), -1, 0)
    at = lambda a, b: r[(i[..., 0] + a) % SIDE, (i[..., 1] + b) % SIDE]
    return (at(0, 0) * (1 - u) + at(1, 0) * u) * (1 - v) + (at(0, 1) * (1 - u) + at(1, 1) * u) * v
