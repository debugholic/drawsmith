"""선 출처 조회의 픽셀 계산 (ARCHITECTURE.md D-11, t22). `drawsmith trace` 본체.

- 선 ID: 그 선을 덮은 지우개 획을 찾는다. "덮었다"는 같은 레이어를 대상으로 하고, `order`가 더 크고,
  선의 덮임과 지우개 획의 덮임이 둘 다 0보다 큰 픽셀이 하나 이상 있다는 뜻이다 (바운딩 박스 어림 아님).
- 지우개 획 ID: 거꾸로, 그 지우개 획이 덮은 선을 찾는다.
- `--at x y`: 렌더(`compose._ink`)와 같은 순서로 그 픽셀을 다시 계산해, 선마다 남긴 잉크를 나눈다.
  레이어 안: 선을 그으면 잉크가 `투과율 × 선 덮임`만큼 늘고, 지우개 획은 그때까지의 잉크를 `1 − 덮임 × 세기`배 한다.
  레이어끼리: 레이어 잉크에 앞 레이어들의 투과율을 곱한다. 선마다 남긴 잉크의 합은 렌더 잉크 값과 같다.
  보일 레이어는 렌더 기본과 같다 (그림 파일의 `visible`).

선 덮임은 브러시 패스(`compose.stroke_passes`)를 모두 그은 결과 `1 − Π(1 − 패스 덮임)`이다.

빠르게 거르기: 선과 지우개 획마다 닿는 범위 박스(원래 꼭짓점 바운딩 박스 ± `brush.reach`)를 먼저 구하고,
픽셀 중심이나 상대 박스가 그 밖이면 래스터화하지 않는다. 박스 밖 픽셀의 덮임은 0이므로 결과는 거르지 않을 때와 같다.
"""
from __future__ import annotations

import math

import numpy as np

from drawsmith.drawing import provenance
from drawsmith.drawing.document import DrawingError
from drawsmith.render import eraser
from drawsmith.render.brush import reach
from drawsmith.render.compose import check_brushes, stroke_passes, visible_layers
from drawsmith.render.raster import stroke_coverage


def trace_id(doc, item_id: str) -> dict:
    """선 ID면 덮은 지우개 획(`erasers`), 지우개 획 ID면 덮은 선(`strokes`)을 붙인다."""
    check_brushes(doc)
    kind, item = provenance.find(doc, item_id)
    out = provenance.record(doc, kind, item)
    w, h = doc["canvas"]["width"], doc["canvas"]["height"]
    if kind == "stroke":
        box = _stroke_box(item)
        cov = None
        hits = []
        for e in sorted(doc["erasers"], key=lambda e: e["order"]):
            if item["layer"] in e["layers"] and e["order"] > item["order"] and _meet(box, _eraser_box(e)):
                if cov is None:
                    cov = _stroke_tile(item, w, h)
                n = _overlap(cov, eraser.coverage(e, w, h))
                if n:
                    hits.append({**provenance.record(doc, "eraser", e), "pixels": n})
        out["erasers"] = hits
    else:
        box = _eraser_box(item)
        k = None
        hits = []
        for s in sorted(doc["strokes"], key=lambda s: s["order"]):
            if s["layer"] in item["layers"] and s["order"] < item["order"] and _meet(box, _stroke_box(s)):
                if k is None:
                    k = eraser.coverage(item, w, h)
                n = _overlap(_stroke_tile(s, w, h), k)
                if n:
                    hits.append({**provenance.record(doc, "stroke", s), "pixels": n})
        out["strokes"] = hits
    return out


def trace_at(doc, x: float, y: float, *, _prefilter: bool = True) -> dict:
    """픽셀 (floor(x), floor(y))에 덮임을 남긴 선 목록. 남긴 잉크(`ink`)가 큰 순, 같으면 `order` 순.

    `_prefilter=False`는 검사용이다: 모든 선을 래스터화해 거른 결과와 같은지 본다.
    """
    check_brushes(doc)
    w, h = doc["canvas"]["width"], doc["canvas"]["height"]
    if not (math.isfinite(x) and math.isfinite(y)):
        raise DrawingError("좌표는 유한한 수여야 합니다.", "--at")
    ix, iy = math.floor(x), math.floor(y)
    if not (0 <= ix < w and 0 <= iy < h):
        raise DrawingError(f"캔버스 밖 픽셀입니다: ({ix}, {iy}), 캔버스 {w}×{h}", "--at")
    centre = (ix + 0.5, iy + 0.5, ix + 0.5, iy + 0.5)

    shown = visible_layers(doc)
    found = []
    before = 1.0  # 앞 레이어들의 투과율 곱
    for lid in shown:
        items = [(s["order"], False, s) for s in doc["strokes"] if s["layer"] == lid]
        items += [(e["order"], True, e) for e in doc["erasers"] if lid in e["layers"]]
        t = 1.0
        layer_hits = []
        for _, is_eraser, item in sorted(items, key=lambda x: x[0]):
            if _prefilter and not _meet(centre, _eraser_box(item) if is_eraser else _stroke_box(item)):
                continue
            if is_eraser:
                k = _pixel(eraser.coverage(item, w, h), ix, iy)
                if k > 0.0:
                    t = t + k * (1.0 - t)
                    for hit in layer_hits:
                        hit["ink"] *= 1.0 - k
                        hit["erased_by"].append(item["id"])
                continue
            keep = 1.0
            for points, widths, alphas in stroke_passes(item):
                keep *= 1.0 - _pixel(stroke_coverage(points, widths, alphas, w, h), ix, iy)
            if keep < 1.0:
                layer_hits.append({**provenance.record(doc, "stroke", item), "coverage": 1.0 - keep,
                                   "ink": t * (1.0 - keep), "erased_by": []})
                t *= keep
        for hit in layer_hits:
            hit["ink"] *= before
        found += layer_hits
        before *= t
    found.sort(key=lambda r: (-r["ink"], r["order"]))
    return {"pixel": [ix, iy], "ink": 1.0 - before, "layers": shown, "strokes": found}


def _stroke_box(s):
    """선이 덮임을 남길 수 있는 박스 (x0, y0, x1, y1): 원래 꼭짓점 바운딩 박스 ± `brush.reach`."""
    p = np.asarray(s["points"], dtype=np.float64)
    widths = np.broadcast_to(np.asarray(s["width"], dtype=np.float64), (len(p),))
    return _grow(p, reach(s["id"], p, widths, s.get("brush")))


def _eraser_box(e):
    """지우개 획이 덮임을 남길 수 있는 박스. 브러시가 없으므로 반지름 + 안티에일리어싱 0.5 px + 여유."""
    return _grow(np.asarray(e["points"], dtype=np.float64), 0.5 * float(e["width"]) + 0.5 + 0.01)


def _grow(p, r: float):
    return (float(p[:, 0].min()) - r, float(p[:, 1].min()) - r, float(p[:, 0].max()) + r, float(p[:, 1].max()) + r)


def _meet(a, b) -> bool:
    """두 박스가 겹치거나 맞닿는가."""
    return a[0] <= b[2] and b[0] <= a[2] and a[1] <= b[3] and b[1] <= a[3]


def _stroke_tile(s, w: int, h: int):
    """선 하나(모든 패스)의 덮임 (cov, (y0, x0)). 캔버스 밖이면 (None, (0, 0))."""
    tiles = [stroke_coverage(p, ww, a, w, h) for p, ww, a in stroke_passes(s)]
    tiles = [t for t in tiles if t[0] is not None]
    if not tiles:
        return None, (0, 0)
    y0 = min(o[0] for _, o in tiles)
    x0 = min(o[1] for _, o in tiles)
    y1 = max(o[0] + c.shape[0] for c, o in tiles)
    x1 = max(o[1] + c.shape[1] for c, o in tiles)
    keep = np.ones((y1 - y0, x1 - x0))
    for c, (ty, tx) in tiles:
        keep[ty - y0:ty - y0 + c.shape[0], tx - x0:tx - x0 + c.shape[1]] *= 1.0 - c
    return 1.0 - keep, (y0, x0)


def _overlap(a, b) -> int:
    """두 덮임 타일이 둘 다 0보다 큰 픽셀 수."""
    (ca, (ay, ax)), (cb, (by, bx)) = a, b
    if ca is None or cb is None:
        return 0
    y0, x0 = max(ay, by), max(ax, bx)
    y1 = min(ay + ca.shape[0], by + cb.shape[0])
    x1 = min(ax + ca.shape[1], bx + cb.shape[1])
    if y0 >= y1 or x0 >= x1:
        return 0
    pa = ca[y0 - ay:y1 - ay, x0 - ax:x1 - ax]
    pb = cb[y0 - by:y1 - by, x0 - bx:x1 - bx]
    return int(np.count_nonzero((pa > 0.0) & (pb > 0.0)))


def _pixel(tile, ix: int, iy: int) -> float:
    cov, (y0, x0) = tile
    if cov is None:
        return 0.0
    i, j = iy - y0, ix - x0
    if 0 <= i < cov.shape[0] and 0 <= j < cov.shape[1]:
        return float(cov[i, j])
    return 0.0
