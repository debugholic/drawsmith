"""SP-5 선 래스터라이저 속도 스파이크 (ARCHITECTURE.md D-05).

방식: 폴리라인까지의 거리 → 덮임 비율. 꼭짓점마다 반지름과 진하기를 보간한다.
한 선 안의 마디는 최댓값으로 합쳐 이음새가 겹쳐 진해지지 않게 하고,
선끼리는 곱셈 합성(1 - (1-a)(1-b))으로 쌓는다. 계산은 마디 바운딩 박스 안에서만 한다.

두 구현을 비교한다.
  A. loop  : 마디마다 numpy 슬라이스 계산 (파이썬 반복 = 마디 수)
  B. batch : 한 선의 모든 마디 픽셀을 한 번에 계산 (파이썬 반복 = 선 수)

실행: PYTHONPATH=. python3 spikes/sp5_raster_bench.py
출력: out/spikes/sp5_strokes.png, 시간 JSON (표준 출력)
엔진 코드가 아니다. 채택한 방식은 t05에서 drawsmith/render/raster.py로 옮긴다.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
from PIL import Image

from drawsmith.core.ids import stroke_rng
from drawsmith.core.quant import quantize

W, H = 1500, 2000


def coverage(px, py, x0, y0, dx, dy, r0, dr, a0, da):
    """픽셀 중심 (px, py)에서 마디까지의 덮임 × 진하기."""
    ll = dx * dx + dy * dy
    t = np.clip(((px - x0) * dx + (py - y0) * dy) / np.maximum(ll, 1e-12), 0.0, 1.0)
    ex, ey = px - (x0 + t * dx), py - (y0 + t * dy)
    dist = np.sqrt(ex * ex + ey * ey)
    r = r0 + dr * t
    cov = np.clip(np.minimum(r + 0.5 - dist, 2.0 * r), 0.0, 1.0)
    return cov * (a0 + da * t)


def _prep(pts, widths, alphas):
    p = quantize(pts)
    r = np.asarray(widths, np.float64) * 0.5
    a = np.asarray(alphas, np.float64)
    pad = float(r.max()) + 1.0
    sx0 = max(int(np.floor(p[:, 0].min() - pad)), 0); sx1 = min(int(np.ceil(p[:, 0].max() + pad)) + 1, W)
    sy0 = max(int(np.floor(p[:, 1].min() - pad)), 0); sy1 = min(int(np.ceil(p[:, 1].max() + pad)) + 1, H)
    return p, r, a, pad, sx0, sx1, sy0, sy1


def stroke_loop(canvas, pts, widths, alphas):
    p, r, a, pad, sx0, sx1, sy0, sy1 = _prep(pts, widths, alphas)
    if sx0 >= sx1 or sy0 >= sy1:
        return
    buf = np.zeros((sy1 - sy0, sx1 - sx0))
    for i in range(len(p) - 1):
        (xa, ya), (xb, yb) = p[i], p[i + 1]
        x0 = max(int(np.floor(min(xa, xb) - pad)), sx0); x1 = min(int(np.ceil(max(xa, xb) + pad)) + 1, sx1)
        y0 = max(int(np.floor(min(ya, yb) - pad)), sy0); y1 = min(int(np.ceil(max(ya, yb) + pad)) + 1, sy1)
        if x0 >= x1 or y0 >= y1:
            continue
        px = np.arange(x0, x1, dtype=np.float64)[None, :] + 0.5
        py = np.arange(y0, y1, dtype=np.float64)[:, None] + 0.5
        v = coverage(px, py, xa, ya, xb - xa, yb - ya, r[i], r[i + 1] - r[i], a[i], a[i + 1] - a[i])
        sub = buf[y0 - sy0:y1 - sy0, x0 - sx0:x1 - sx0]
        np.maximum(sub, v, out=sub)
    tile = canvas[sy0:sy1, sx0:sx1]
    tile[...] = 1.0 - (1.0 - tile) * (1.0 - buf)


def stroke_batch(canvas, pts, widths, alphas):
    p, r, a, pad, sx0, sx1, sy0, sy1 = _prep(pts, widths, alphas)
    if sx0 >= sx1 or sy0 >= sy1:
        return
    xa, ya, xb, yb = p[:-1, 0], p[:-1, 1], p[1:, 0], p[1:, 1]
    x0 = np.clip(np.floor(np.minimum(xa, xb) - pad).astype(np.int64), sx0, sx1)
    x1 = np.clip(np.ceil(np.maximum(xa, xb) + pad).astype(np.int64) + 1, sx0, sx1)
    y0 = np.clip(np.floor(np.minimum(ya, yb) - pad).astype(np.int64), sy0, sy1)
    y1 = np.clip(np.ceil(np.maximum(ya, yb) + pad).astype(np.int64) + 1, sy0, sy1)
    bw, bh = x1 - x0, y1 - y0
    n = np.where((bw > 0) & (bh > 0), bw * bh, 0)
    total = int(n.sum())
    if total == 0:
        return
    seg = np.repeat(np.arange(len(n)), n)
    off = np.arange(total) - np.repeat(np.cumsum(n) - n, n)
    ix = x0[seg] + off % bw[seg]
    iy = y0[seg] + off // bw[seg]
    v = coverage(ix + 0.5, iy + 0.5, xa[seg], ya[seg], (xb - xa)[seg], (yb - ya)[seg],
                 r[:-1][seg], (r[1:] - r[:-1])[seg], a[:-1][seg], (a[1:] - a[:-1])[seg])
    sw = sx1 - sx0
    flat = (iy - sy0) * sw + (ix - sx0)
    buf = np.zeros((sy1 - sy0) * sw)
    np.maximum.at(buf, flat, v)
    tile = canvas[sy0:sy1, sx0:sx1]
    tile[...] = 1.0 - (1.0 - tile) * (1.0 - buf.reshape(sy1 - sy0, sw))


def make_strokes(count=300):
    """시험용 선. 각 선의 모양은 자기 선 ID에서 나온 난수로만 정한다."""
    strokes = []
    for k in range(count):
        sid = f"line/bench.s{k:03d}/outer/0"
        g = stroke_rng(sid)
        n = int(g.integers(40, 121))
        length = float(g.uniform(80, 520))
        cx, cy = g.uniform(80, W - 80), g.uniform(420, H - 80)
        ang0, bend = g.uniform(0, 2 * np.pi), g.uniform(-2.2, 2.2)
        t = np.linspace(0.0, 1.0, n)
        ang = ang0 + bend * (t - 0.5) + 0.25 * np.sin(t * g.uniform(2, 7) + g.uniform(0, 6))
        step = length / (n - 1)
        xy = np.cumsum(np.c_[np.cos(ang), np.sin(ang)] * step, axis=0)
        xy += np.array([cx, cy]) - xy.mean(axis=0)
        xy += g.normal(0, 0.25, xy.shape)                       # 손 떨림
        base = float(g.uniform(0.8, 4.0))
        press = 0.75 + 0.25 * np.sin(np.pi * t) + 0.08 * g.normal(size=n).cumsum() / np.sqrt(n)
        taper = np.minimum(1.0, np.minimum(t, 1 - t) / 0.18) ** 0.7
        widths = np.clip(base * press * (0.25 + 0.75 * taper), 0.3, None)
        alphas = np.clip(float(g.uniform(0.35, 0.95)) * (0.55 + 0.45 * taper), 0.0, 1.0)
        strokes.append((xy, widths, alphas))
    return strokes


def specimen():
    """위쪽 견본 줄: 굵기 변화, 끝 가늘어짐, 필압, 진하기, 겹침."""
    out = []
    t = np.linspace(0, 1, 160)
    xs = 100 + 1300 * t
    for row, (wfn, afn) in enumerate([
        (lambda t: np.full_like(t, 1.0), lambda t: np.full_like(t, 0.9)),             # 가는 일정 선
        (lambda t: 0.5 + 7.5 * t, lambda t: np.full_like(t, 0.9)),                    # 굵기 증가
        (lambda t: 0.4 + 5 * np.sin(np.pi * t) ** 0.6, lambda t: 0.3 + 0.65 * np.sin(np.pi * t)),  # 양끝 가늘어짐 + 진하기
        (lambda t: 1.5 + 2.5 * (0.5 + 0.5 * np.sin(t * 18)), lambda t: np.full_like(t, 0.85)),     # 필압 떨림
    ]):
        y = 80 + row * 75 + 18 * np.sin(t * np.pi * 2 + row)
        out.append((np.c_[xs, y], wfn(t), afn(t)))
    for k in range(6):                                                                  # 겹침: 진하기 쌓임
        a = np.linspace(-0.7, 0.7, 60)
        out.append((np.c_[750 + 260 * a + k * 6, 360 + 30 * np.sin(a * 4 + k)], np.full(60, 2.2), np.full(60, 0.35)))
    return out


def render(fn, strokes):
    canvas = np.zeros((H, W))
    t0 = time.perf_counter()
    for s in strokes:
        fn(canvas, *s)
    return canvas, time.perf_counter() - t0


def main():
    strokes = specimen() + make_strokes(300)
    nseg = sum(len(s[0]) - 1 for s in strokes)
    res = {"strokes": len(strokes), "segments": nseg, "size": [W, H]}
    out = {}
    for name, fn in (("loop", stroke_loop), ("batch", stroke_batch)):
        times = []
        for _ in range(3):
            c, dt = render(fn, strokes)
            times.append(round(dt, 3))
        out[name] = c
        res[f"{name}_s"] = times
    res["loop_vs_batch_maxdiff"] = float(np.abs(out["loop"] - out["batch"]).max())
    again, _ = render(stroke_batch, strokes)
    res["batch_repeat_identical"] = bool(np.array_equal(again, out["batch"]))
    os.makedirs("out/spikes", exist_ok=True)
    ink = np.clip(out["batch"], 0, 1)
    img = (255 - np.round(ink * 255)).astype(np.uint8)
    Image.fromarray(img, "L").save("out/spikes/sp5_strokes.png", optimize=True)
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
