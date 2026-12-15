"""지우개 획 적용 (ARCHITECTURE.md D-15).

지우개 획은 폴리라인, 굵기(px, 지름), 세기(0~1, 빼면 1), 대상 레이어를 갖는다.
덮임은 선 래스터라이저(D-05)로 계산하고(진하기 1), 대상 레이어 잉크에 `잉크 × (1 − 덮임 × 세기)`로 적용한다.
레이어 안에서 선과 지우개 획은 `order` 순서대로 처리하므로, 지우개 획은 자기보다 먼저 그은 선에만 작용한다.
덮임이 0인 픽셀은 값이 정확히 그대로다 (국소성). 난수를 쓰지 않는다.

지운 자국(`mark: true`, 기본 끔): 지운 자리의 종이를 흰색 쪽으로 조금 밝힌다. 잉크 값은 바꾸지 않는다.
"""
from __future__ import annotations

import numpy as np

from drawsmith.render.raster import InkCanvas, stroke_coverage

MARK_LIFT = 0.3
"""지운 자국 세기. 덮임 × 세기가 1인 곳에서 종이 색을 흰색 쪽으로 이만큼 옮긴다 (임시 값, 2026-12-15)."""


def coverage(e, width: int, height: int):
    """지우개 획의 덮임 × 세기. 반환은 `stroke_coverage`와 같다: (cov, (y0, x0)) 또는 (None, (0, 0))."""
    p = np.asarray(e["points"], dtype=np.float64)
    n = len(p)
    widths = np.full(n, float(e["width"]))
    cov, origin = stroke_coverage(p, widths, np.ones(n), width, height)
    if cov is None:
        return None, origin
    return cov * float(e.get("strength", 1.0)), origin


def erase(canvas: InkCanvas, e) -> None:
    """레이어 잉크에 지우개 획 하나를 적용한다. 잉크 = 1 − 투과율이므로 T ← T + k(1 − T)."""
    k, (y0, x0) = coverage(e, canvas.width, canvas.height)
    if k is None:
        return
    tile = canvas.transmittance[y0:y0 + k.shape[0], x0:x0 + k.shape[1]]
    tile += k * (1.0 - tile)


def mark_coverage(erasers, width: int, height: int) -> np.ndarray | None:
    """`mark`를 켠 지우개 획들의 자국 덮임 (h, w), 0~1. 하나도 없으면 None."""
    marked = [e for e in erasers if e.get("mark", False)]
    if not marked:
        return None
    keep = np.ones((height, width), dtype=np.float64)
    for e in sorted(marked, key=lambda e: e["order"]):
        k, (y0, x0) = coverage(e, width, height)
        if k is not None:
            keep[y0:y0 + k.shape[0], x0:x0 + k.shape[1]] *= 1.0 - k
    return 1.0 - keep


def apply_marks(paper: np.ndarray, mark: np.ndarray | None) -> np.ndarray:
    """종이 RGB (h, w, 3)에 지운 자국을 얹는다."""
    if mark is None:
        return paper
    lift = (MARK_LIFT * mark)[:, :, None]
    return paper + (1.0 - paper) * lift
