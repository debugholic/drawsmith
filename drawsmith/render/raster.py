"""선 래스터라이저 (ARCHITECTURE.md D-05, D-06, D-07).

선 하나는 폴리라인 꼭짓점 (n, 2), 꼭짓점별 굵기(px, 지름), 꼭짓점별 진하기(0~1)로 준다.
픽셀 중심에서 폴리라인까지의 거리를 덮임 비율로 바꾸고, 굵기와 진하기는 마디 안에서 선형 보간한다.
필압, 강세, 끝 가늘어짐은 선 단계가 꼭짓점 값으로 정해 넘긴다. 이 모듈은 난수를 쓰지 않는다.

합성 규칙
- 한 선 안의 마디는 최댓값으로 합친다. 마디 이음새나 같은 선의 자기 겹침이 진해지지 않는다.
- 선끼리는 종이 투과율을 곱한다: T ← T × (1 − 덮임). 겹친 선은 진하기가 쌓인다.
- 선이 닿지 않은 픽셀은 1.0을 곱하므로 값이 정확히 그대로다 (국소성).

계산은 선의 바운딩 박스 안에서만 한다. 한 선의 모든 마디 픽셀을 한 번에 계산한다 (SP-5 batch 방식).
좌표는 계산 직전에 1/1024 픽셀로 양자화한다 (D-06).
"""
from __future__ import annotations

import numpy as np

from drawsmith.core.quant import quantize

MAX_SEGMENT_PX = 16.0
"""이보다 긴 마디는 나눠 계산한다. 긴 비스듬한 마디 하나가 큰 박스를 만들어 메모리를 많이 쓰는 문제 대응 (SP-5)."""

CHUNK_PIXELS = 1 << 20
"""한 번에 계산하는 픽셀 표본 수 상한. 메모리 사용을 대략 100MB 아래로 묶는다."""


class InkCanvas:
    """인물 잉크 레이어. 내부에는 종이가 비치는 비율(투과율, 1.0 = 빈 종이)을 둔다."""

    def __init__(self, width: int, height: int):
        if int(width) <= 0 or int(height) <= 0:
            raise ValueError(f"캔버스 크기는 1 이상이어야 합니다: {width}×{height}")
        self.width = int(width)
        self.height = int(height)
        self.transmittance = np.ones((self.height, self.width), dtype=np.float64)

    def draw(self, points, widths, alphas) -> None:
        """선 하나를 긋는다. 인자 형식은 `stroke_coverage`와 같다."""
        cov, (y0, x0) = stroke_coverage(points, widths, alphas, self.width, self.height)
        if cov is None:
            return
        tile = self.transmittance[y0:y0 + cov.shape[0], x0:x0 + cov.shape[1]]
        tile *= 1.0 - cov

    def ink(self) -> np.ndarray:
        """잉크 농도 (0 = 종이, 1 = 완전한 먹). 새 배열을 돌려준다."""
        return 1.0 - self.transmittance


def rasterize(strokes, width: int, height: int) -> np.ndarray:
    """(points, widths, alphas) 묶음들을 차례로 그어 잉크 농도 배열 (height, width)을 돌려준다."""
    canvas = InkCanvas(width, height)
    for points, widths, alphas in strokes:
        canvas.draw(points, widths, alphas)
    return canvas.ink()


def stroke_coverage(points, widths, alphas, width: int, height: int):
    """선 하나의 덮임 × 진하기를 바운딩 박스 크기 배열로 돌려준다.

    반환: (cov, (y0, x0)). cov[i, j]는 캔버스 픽셀 (y0 + i, x0 + j)의 값이다.
    선이 캔버스 밖에 있으면 (None, (0, 0)).

    points: (n, 2) 픽셀 좌표 (x, y). n = 1이면 점 하나를 찍는다.
    widths: (n,) 지름(px), 0 이상.  alphas: (n,) 0~1.
    """
    p, w, a = _validate(points, widths, alphas)
    p, w, a = _split_long_segments(p, w, a)
    p = quantize(p)

    pad = 0.5 * float(w.max()) + 1.0
    sx0 = max(int(np.floor(p[:, 0].min() - pad)), 0)
    sx1 = min(int(np.ceil(p[:, 0].max() + pad)) + 1, width)
    sy0 = max(int(np.floor(p[:, 1].min() - pad)), 0)
    sy1 = min(int(np.ceil(p[:, 1].max() + pad)) + 1, height)
    if sx0 >= sx1 or sy0 >= sy1:
        return None, (0, 0)

    xa, ya, xb, yb = p[:-1, 0], p[:-1, 1], p[1:, 0], p[1:, 1]
    x0 = np.clip(np.floor(np.minimum(xa, xb) - pad).astype(np.int64), sx0, sx1)
    x1 = np.clip(np.ceil(np.maximum(xa, xb) + pad).astype(np.int64) + 1, sx0, sx1)
    y0 = np.clip(np.floor(np.minimum(ya, yb) - pad).astype(np.int64), sy0, sy1)
    y1 = np.clip(np.ceil(np.maximum(ya, yb) + pad).astype(np.int64) + 1, sy0, sy1)
    bw, bh = x1 - x0, y1 - y0
    n = np.where((bw > 0) & (bh > 0), bw * bh, 0)

    sw, sh = sx1 - sx0, sy1 - sy0
    buf = np.zeros(sh * sw, dtype=np.float64)
    ends = np.cumsum(n)
    start = 0
    while start < len(n):
        base = ends[start] - n[start]
        stop = max(int(np.searchsorted(ends, base + CHUNK_PIXELS, side="right")), start + 1)
        _accumulate(buf, sw, sx0, sy0, start, stop, n, x0, y0, bw,
                    xa, ya, xb, yb, w, a)
        start = stop
    return buf.reshape(sh, sw), (sy0, sx0)


def _accumulate(buf, sw, sx0, sy0, start, stop, n, x0, y0, bw, xa, ya, xb, yb, w, a):
    """마디 start..stop-1의 박스 픽셀을 계산해 buf에 최댓값으로 합친다."""
    nn = n[start:stop]
    total = int(nn.sum())
    if total == 0:
        return
    seg = np.repeat(np.arange(start, stop), nn)
    off = np.arange(total) - np.repeat(np.cumsum(nn) - nn, nn)
    ix = x0[seg] + off % bw[seg]
    iy = y0[seg] + off // bw[seg]
    v = _coverage(ix + 0.5, iy + 0.5, xa[seg], ya[seg], (xb - xa)[seg], (yb - ya)[seg],
                  0.5 * w[:-1][seg], 0.5 * (w[1:] - w[:-1])[seg],
                  a[:-1][seg], (a[1:] - a[:-1])[seg])
    np.maximum.at(buf, (iy - sy0) * sw + (ix - sx0), v)


def _coverage(px, py, x0, y0, dx, dy, r0, dr, a0, da):
    """픽셀 중심에서 마디까지의 거리로 만든 덮임 × 진하기. 반지름이 0.5 미만이면 최대 덮임을 2r로 줄인다."""
    ll = dx * dx + dy * dy
    t = np.clip(((px - x0) * dx + (py - y0) * dy) / np.maximum(ll, 1e-12), 0.0, 1.0)
    ex = px - (x0 + t * dx)
    ey = py - (y0 + t * dy)
    dist = np.sqrt(ex * ex + ey * ey)
    rad = r0 + dr * t
    cov = np.clip(np.minimum(rad + 0.5 - dist, 2.0 * rad), 0.0, 1.0)
    return cov * (a0 + da * t)


def _validate(points, widths, alphas):
    p = np.asarray(points, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 2 or len(p) < 1:
        raise ValueError(f"points는 (n, 2) 배열이어야 합니다 (n ≥ 1): {p.shape}")
    if not np.all(np.isfinite(p)):
        raise ValueError("points에 NaN 또는 무한대가 있습니다.")
    w = np.asarray(widths, dtype=np.float64)
    al = np.asarray(alphas, dtype=np.float64)
    if w.shape != (len(p),) or al.shape != (len(p),):
        raise ValueError(f"widths, alphas는 꼭짓점 수와 같은 길이여야 합니다: "
                         f"points {len(p)}, widths {w.shape}, alphas {al.shape}")
    if not (np.all(np.isfinite(w)) and np.all(w >= 0)):
        raise ValueError("widths는 0 이상의 유한한 값이어야 합니다.")
    if not (np.all(np.isfinite(al)) and np.all((al >= 0) & (al <= 1))):
        raise ValueError("alphas는 0~1 사이여야 합니다.")
    if len(p) == 1:
        p, w, al = np.repeat(p, 2, axis=0), np.repeat(w, 2), np.repeat(al, 2)
    return p, w, al


def _split_long_segments(p, w, a):
    """MAX_SEGMENT_PX보다 긴 마디를 같은 길이로 나눈다. 굵기와 진하기는 선형 보간."""
    d = np.hypot(p[1:, 0] - p[:-1, 0], p[1:, 1] - p[:-1, 1])
    k = np.maximum(np.ceil(d / MAX_SEGMENT_PX).astype(np.int64), 1)
    if np.all(k == 1):
        return p, w, a
    seg = np.repeat(np.arange(len(k)), k)
    frac = (np.arange(int(k.sum())) - np.repeat(np.cumsum(k) - k, k)) / k[seg]

    def lerp(v):
        inner = v[:-1][seg] + (v[1:] - v[:-1])[seg] * (frac[:, None] if v.ndim == 2 else frac)
        return np.concatenate([inner, v[-1:]])

    return lerp(p), lerp(w), lerp(a)
