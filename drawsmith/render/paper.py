"""종이 (ARCHITECTURE.md D-04, D-07).

그림 파일의 `canvas.paper`로 종이 RGB(0~1, float64, (h, w, 3))를 만든다.
- `texture: false`: 바탕색 한 가지.
- `texture: true`: 바탕색 + 픽셀마다 가우시안 결. 난수는 `seed` 문자열에서만 나온다 (빼면 "paper").
  선 ID 시드와 섞이지 않도록 접두값을 따로 쓴다.
값은 크로키 시제품 종이와 같다.
"""
from __future__ import annotations

import hashlib

import numpy as np

PAPER_RGB = (0.955, 0.93, 0.875)
"""종이 바탕색."""

GRAIN_SIGMA = 0.018
"""종이 결 세기 (가우시안 표준편차, 0~1 밝기 단위)."""

DEFAULT_SEED = "paper"


def paper_seed(seed: str) -> int:
    """종이 시드 문자열 → 64비트 시드. 실행, 프로세스와 무관하게 같다."""
    if not isinstance(seed, str):
        raise ValueError(f"종이 시드는 문자열이어야 합니다: {seed!r}")
    digest = hashlib.blake2b(seed.encode("utf-8"), digest_size=8, person=b"drawsmith-paper").digest()
    return int.from_bytes(digest, "little")


def paper_rgb(width: int, height: int, paper: dict) -> np.ndarray:
    """종이 RGB 배열 (height, width, 3)."""
    base = np.broadcast_to(np.array(PAPER_RGB, dtype=np.float64), (int(height), int(width), 3))
    if not paper.get("texture", False):
        return base.copy()
    g = np.random.Generator(np.random.PCG64(paper_seed(paper.get("seed", DEFAULT_SEED))))
    grain = g.normal(0.0, GRAIN_SIGMA, (int(height), int(width)))
    return np.clip(base + grain[:, :, None], 0.0, 1.0)
