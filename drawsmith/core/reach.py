"""선이 닿는 범위 (ARCHITECTURE.md D-05, D-07).

선(또는 지우개 획)이 원래 꼭짓점들의 바운딩 박스 밖으로 덮임을 남길 수 있는 최대 거리를 구한다.
그림 파일 편집(`drawing`)의 바뀐 범위와 렌더(`render`)의 출처 조회 거르기가 같은 값을 쓰도록 core에 둔다.

브러시 흔들림의 조절점(간격, 값)도 여기서 뽑는다. `render/brush.py`는 같은 함수로 같은 순서의 난수를 뽑으므로
여기서 구한 최대 비켜남은 실제로 그려지는 흔들림과 정확히 같다.
"""
from __future__ import annotations

import math

import numpy as np

from drawsmith.core.ids import stroke_rng

MAX_PASSES = 8
MAX_WOBBLE_PX = 20.0
WOBBLE_SPACING_PX = (90.0, 0.5, 30.0, 300.0)
"""흔들림 조절점 간격: 로그정규 중앙값, 시그마, 최소, 최대 (px)."""
JITTER_WIDTH_GAIN_MAX = 2.0
"""필압 떨림이 굵기에 곱하는 값의 상한."""
AA_PX = 0.5
"""래스터라이저 안티에일리어싱 폭 (px). 반지름 + 이 값보다 먼 픽셀 중심은 덮임이 0이다."""
SLACK_PX = 0.01
"""양자화 여유 (px)."""


def stroke_reach(stroke_id: str, points, widths, *, wobble: float = 0.0, passes: int = 1,
                 jitter: float = 0.0) -> float:
    """원래 꼭짓점 바운딩 박스 밖으로 닿을 수 있는 최대 거리 (px). 덮임이 0보다 큰 픽셀은 모두 이 안이다.

    흔들림 최대 비켜남(선 ID 난수의 조절점 값으로 정확히) + 최대 반지름(필압 떨림이 있으면
    굵기 × JITTER_WIDTH_GAIN_MAX) + 안티에일리어싱 + 양자화 여유. 브러시 값은 검사를 마친 값이어야 한다.
    """
    p = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    w = float(np.max(np.asarray(widths, dtype=np.float64)))
    gain = JITTER_WIDTH_GAIN_MAX if jitter > 0.0 else 1.0
    shift = 0.0
    if wobble > 0.0 and len(p) > 1:
        length = float(np.hypot(*(p[1:] - p[:-1]).T).sum())
        if length > 0.0:
            for k in range(passes):
                seeds = stroke_rng(stroke_id, k).integers(0, 2 ** 63, size=2)
                g = np.random.Generator(np.random.PCG64(int(seeds[1])))
                _, vals = wobble_knots(g, length)
                shift = max(shift, wobble * float(np.abs(vals).max()))
    return shift + 0.5 * w * gain + AA_PX + SLACK_PX


def item_reach(item: dict) -> float:
    """그림 파일의 선 또는 지우개 획 객체 하나의 닿는 범위 (px).

    브러시 키는 렌더할 때 검사한다 (D-04). 여기서는 숫자가 아니거나 범위 밖인 값을 가능한 범위로 줄여
    계산이 멈추지 않게만 한다. 그런 그림 파일은 렌더 단계에서 오류가 난다.
    """
    brush = item.get("brush") if isinstance(item.get("brush"), dict) else {}
    w = item["width"]
    widths = w if isinstance(w, list) else [w]
    passes = brush.get("passes", 1)
    passes = passes if isinstance(passes, int) and not isinstance(passes, bool) else 1
    return stroke_reach(item["id"], item["points"], widths,
                        wobble=_number(brush.get("wobble"), 0.0, MAX_WOBBLE_PX),
                        passes=min(max(passes, 1), MAX_PASSES),
                        jitter=_number(brush.get("jitter"), 0.0, 1.0))


def wobble_knots(g, length):
    """흔들림 조절점 위치와 값."""
    return knots(g, length, lambda r: lognormal_spacing(r, *WOBBLE_SPACING_PX), 0.5)


def knots(g, length, spacing, sigma):
    """조절점 위치와 값. 난수는 간격들, 값들 순서로 뽑는다."""
    out = [0.0]
    while out[-1] <= length:
        out.append(out[-1] + float(spacing(g)))
    out = np.array(out)
    return out, g.normal(0.0, sigma, len(out))


def lognormal_spacing(g, median, sigma, lo, hi):
    return min(max(median * math.exp(sigma * g.standard_normal()), lo), hi)


def _number(v, lo, hi) -> float:
    if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
        return min(max(float(v), lo), hi)
    return 0.0
