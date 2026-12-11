"""고정 선 묶음 (t06 결정성 검사, t07 회귀 검사 대상).

사람 그림이 생기기 전(M0)에 래스터라이저의 여러 경로를 지나게 하는 시험용 선 묶음이다.
모든 무작위 값은 선 ID 난수(core.ids.stroke_rng)에서만 나온다.
이 파일을 바꾸면 결정성 검사의 입력과 회귀 기준 이미지가 함께 바뀐다.
"""
from __future__ import annotations

import numpy as np

from drawsmith.core.ids import make_stroke_id, stroke_rng
from drawsmith.render.raster import rasterize

WIDTH, HEIGHT = 600, 800

FIXTURE_IDS = [make_stroke_id("line", part, kind, i)
               for part in ("arm.left.upper", "arm.right.upper", "torso", "leg.left.lower")
               for kind in ("outer", "inner")
               for i in range(3)]


def fixture_strokes():
    """(points, widths, alphas) 목록.

    곡선, 불규칙한 굵기·진하기, 선끼리 겹침, 자기 겹침, 16px보다 긴 마디, 점 하나,
    캔버스 밖으로 나가는 선을 함께 넣는다.
    """
    strokes = []
    for k, sid in enumerate(FIXTURE_IDS):
        g = stroke_rng(sid)
        n = int(g.integers(8, 60))
        t = np.linspace(0.0, 1.0, n)
        cx, cy = g.uniform(-40, WIDTH + 40), g.uniform(-40, HEIGHT + 40)
        r = g.uniform(20, 260)
        a0, sweep = g.uniform(0, 2 * np.pi), g.uniform(0.5, 7.0)
        ang = a0 + sweep * t
        rad = r * (1.0 + 0.2 * np.sin(3.0 * ang + g.uniform(0, 6)))
        pts = np.stack([cx + rad * np.cos(ang), cy + rad * np.sin(ang)], axis=1)
        pts += g.normal(0.0, 0.7, pts.shape)
        widths = np.clip(g.uniform(0.3, 9.0) * (0.4 + 0.6 * g.random(n)), 0.0, None)
        alphas = np.clip(0.3 + 0.7 * g.random(n), 0.0, 1.0)
        strokes.append((pts, widths, alphas))
        if k % 7 == 0:
            strokes.append((pts[:1].copy(), widths[:1].copy(), alphas[:1].copy()))
    return strokes


def render_fixture() -> np.ndarray:
    """고정 선 묶음의 잉크 농도 배열 (HEIGHT, WIDTH)."""
    return rasterize(fixture_strokes(), WIDTH, HEIGHT)
