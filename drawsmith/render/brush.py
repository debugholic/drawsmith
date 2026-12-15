"""브러시 (ARCHITECTURE.md D-05, D-06).

선 하나(꼭짓점, 굵기, 진하기)와 브러시 설정을 받아, 래스터라이저에 넘길 패스 목록을 만든다.
패스 하나는 `(points, widths, alphas)`이고 `render/raster.py`의 `InkCanvas.draw` 인자와 같다.

브러시 키 (모두 선택, 빼면 효과 없음)
- `taper`: [시작, 끝]. 선 길이에 대한 비율(0~1, 합 1 이하). 그 구간에서 굵기가 0까지 가늘어진다.
- `jitter`: 필압 떨림 세기(0~1). 굵기와 진하기를 불규칙하게 흔든다.
- `passes`: 여러 번 긋기 횟수(1~8). 패스마다 떨림과 흔들림이 다르고, 겹친 진하기가 원래 `alpha`가 되게 나눈다.
- `wobble`: 선 흔들림 크기(px, 0~20). 선과 수직 방향으로 느리게 비켜 간다.

필압 떨림은 일정한 간격으로 반복되지 않는다. 느린 강약의 조절점 간격, 짧은 떨림 간격, 힘이 들어가는 곳의
위치·폭·세기를 모두 선 ID와 패스 번호의 난수(core.ids)로 뽑는다. 간격은 px 단위라 꼭짓점 수와 무관하다.
같은 선 ID, 같은 꼭짓점, 같은 설정이면 같은 값이다. 다른 선의 난수와는 독립이다.

강세와 맺음을 어디에 둘지, 앞뒤에 따라 굵기를 어떻게 할지는 그리는 쪽이 `width`, `alpha`로 정한다.
이 모듈은 인체, 자세, 규칙을 모른다.
"""
from __future__ import annotations

import math

import numpy as np

from drawsmith.core.ids import stroke_rng

BRUSH_KEYS = ("taper", "jitter", "passes", "wobble")
MAX_PASSES = 8
MAX_WOBBLE_PX = 20.0

RESAMPLE_PX = 2.0
"""브러시를 쓰면 마디를 이 길이 이하로 나눈다. 원래 꼭짓점은 그대로 남아 꺾인 곳이 깎이지 않는다."""

SLOW_SPACING_PX = (30.0, 0.55, 8.0, 140.0)
"""느린 강약 조절점 간격: 로그정규 중앙값, 시그마, 최소, 최대 (px)."""
TREMOR_SPACING_PX = (3.0, 10.0)
"""짧은 떨림 조절점 간격: 균등 분포 최소, 최대 (px)."""
WOBBLE_SPACING_PX = (90.0, 0.5, 30.0, 300.0)
"""흔들림 조절점 간격: 로그정규 중앙값, 시그마, 최소, 최대 (px)."""
ACCENT_EVERY_PX = 220.0
"""힘이 들어가는 곳의 평균 간격 (px). 개수는 포아송 분포로 뽑는다."""
JITTER_WIDTH_GAIN_MAX = 2.0
"""필압 떨림이 굵기에 곱하는 값의 상한. 선이 닿는 범위(`reach`) 계산에도 쓴다."""


class BrushError(ValueError):
    """브러시 설정 오류. `path`는 브러시 객체 안의 키 경로다."""

    def __init__(self, message: str, path: str = "brush"):
        super().__init__(f"{path}: {message}")
        self.message = message
        self.path = path


def check_brush(brush, path: str = "brush") -> dict:
    """브러시 설정을 검사하고 기본값을 채운 사본을 돌려준다. 틀리면 BrushError."""
    if brush is None:
        brush = {}
    if not isinstance(brush, dict):
        raise BrushError("객체여야 합니다.", path)
    unknown = sorted(set(brush) - set(BRUSH_KEYS))
    if unknown:
        raise BrushError(f"모르는 키입니다: {', '.join(unknown)} (가능: {', '.join(BRUSH_KEYS)})", path)
    out = {"taper": (0.0, 0.0), "jitter": 0.0, "passes": 1, "wobble": 0.0}
    if "taper" in brush:
        t = brush["taper"]
        if not (isinstance(t, (list, tuple)) and len(t) == 2 and all(_is_number(v) for v in t)):
            raise BrushError("[시작, 끝] 숫자 2개여야 합니다.", f"{path}.taper")
        a, b = float(t[0]), float(t[1])
        if not (0.0 <= a <= 1.0 and 0.0 <= b <= 1.0 and a + b <= 1.0):
            raise BrushError(f"각각 0~1이고 합이 1 이하여야 합니다: [{a}, {b}]", f"{path}.taper")
        out["taper"] = (a, b)
    if "jitter" in brush:
        out["jitter"] = _number_in(brush["jitter"], 0.0, 1.0, f"{path}.jitter")
    if "passes" in brush:
        p = brush["passes"]
        if isinstance(p, bool) or not isinstance(p, int) or not 1 <= p <= MAX_PASSES:
            raise BrushError(f"1~{MAX_PASSES} 정수여야 합니다: {p!r}", f"{path}.passes")
        out["passes"] = p
    if "wobble" in brush:
        out["wobble"] = _number_in(brush["wobble"], 0.0, MAX_WOBBLE_PX, f"{path}.wobble")
    return out


def expand_stroke(stroke_id: str, points, widths, alphas, brush=None) -> list:
    """선 하나를 브러시로 풀어 패스 목록 [(points, widths, alphas), ...]을 돌려준다.

    widths, alphas는 꼭짓점 수와 같은 길이의 배열이다. 브러시가 없거나 모든 값이 기본값이면
    입력을 그대로 담은 패스 하나를 돌려준다 (래스터라이저에 바로 넘긴 것과 같은 픽셀).
    """
    b = check_brush(brush)
    p = np.asarray(points, dtype=np.float64)
    w = np.asarray(widths, dtype=np.float64)
    a = np.asarray(alphas, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 2 or len(p) < 1:
        raise ValueError(f"points는 (n, 2) 배열이어야 합니다 (n ≥ 1): {p.shape}")
    if w.shape != (len(p),) or a.shape != (len(p),):
        raise ValueError(f"widths, alphas는 꼭짓점 수와 같은 길이여야 합니다: "
                         f"points {len(p)}, widths {w.shape}, alphas {a.shape}")
    if b["taper"] == (0.0, 0.0) and b["jitter"] == 0.0 and b["passes"] == 1 and b["wobble"] == 0.0:
        return [(p, w, a)]

    p, w, a, s = _resample(p, w, a)
    length = float(s[-1])
    a_pass = 1.0 - (1.0 - np.clip(a, 0.0, 1.0)) ** (1.0 / b["passes"])
    taper = _taper(s, length, *b["taper"])
    normals = _normals(p)
    out = []
    for k in range(b["passes"]):
        g = stroke_rng(stroke_id, k)
        seeds = g.integers(0, 2 ** 63, size=2)
        pp = p
        if b["wobble"] > 0.0 and length > 0.0:
            off = b["wobble"] * _wobble(np.random.Generator(np.random.PCG64(int(seeds[1]))), s, length)
            pp = p + normals * off[:, None]
        ww = w * taper
        aa = a_pass
        if b["jitter"] > 0.0:
            n = _pressure_noise(np.random.Generator(np.random.PCG64(int(seeds[0]))), s, length)
            ww = ww * np.clip(1.0 + b["jitter"] * n, 0.1, JITTER_WIDTH_GAIN_MAX)
            aa = np.clip(aa * (1.0 + 0.5 * b["jitter"] * n), 0.0, 1.0)
        out.append((pp, ww, aa))
    return out


def reach(stroke_id: str, points, widths, brush=None) -> float:
    """선이 원래 꼭짓점들의 바운딩 박스 밖으로 닿을 수 있는 최대 거리 (px). 덮임이 0보다 큰 픽셀은 모두 이 안이다.

    브러시 패스를 그리지 않고 구한다: 흔들림 최대 비켜남(선 ID 난수의 조절점 값으로 정확히) + 최대 반지름
    (필압 떨림이 있으면 굵기 × JITTER_WIDTH_GAIN_MAX) + 래스터라이저 안티에일리어싱 0.5 px + 양자화 여유.
    다시 샘플한 꼭짓점은 원래 꺾은선 위에 있으므로 원래 바운딩 박스 안이다.
    """
    b = check_brush(brush)
    p = np.asarray(points, dtype=np.float64)
    w = float(np.max(np.asarray(widths, dtype=np.float64)))
    gain = JITTER_WIDTH_GAIN_MAX if b["jitter"] > 0.0 else 1.0
    shift = 0.0
    if b["wobble"] > 0.0 and len(p) > 1:
        length = float(np.hypot(*(p[1:] - p[:-1]).T).sum())
        if length > 0.0:
            for k in range(b["passes"]):
                seeds = stroke_rng(stroke_id, k).integers(0, 2 ** 63, size=2)
                g = np.random.Generator(np.random.PCG64(int(seeds[1])))
                _, vals = _wobble_knots(g, length)
                shift = max(shift, b["wobble"] * float(np.abs(vals).max()))
    return shift + 0.5 * w * gain + 0.5 + 0.01


def pressure_profile(stroke_id: str, s, pass_index: int = 0) -> np.ndarray:
    """호 길이 위치 s(px, 오름차순)에서의 필압 떨림 값 (평균 0 근처, 대략 −1~1).

    `expand_stroke`가 jitter = 1일 때 굵기에 곱하는 값은 `1 + 이 값`이다. 검사와 견본용으로 공개한다.
    """
    s = np.asarray(s, dtype=np.float64)
    g = stroke_rng(stroke_id, pass_index)
    seeds = g.integers(0, 2 ** 63, size=2)
    return _pressure_noise(np.random.Generator(np.random.PCG64(int(seeds[0]))), s, float(s[-1]) if len(s) else 0.0)


def _pressure_noise(g: np.random.Generator, s: np.ndarray, length: float) -> np.ndarray:
    """느린 강약 + 짧은 떨림 + 힘이 들어가는 곳. 난수는 이 순서로만 뽑는다."""
    sub = g.integers(0, 2 ** 63, size=3)
    g_slow, g_tremor, g_accent = (np.random.Generator(np.random.PCG64(int(x))) for x in sub)
    slow = _knot_noise(g_slow, s, length, lambda r: _lognormal_spacing(r, *SLOW_SPACING_PX), 0.32)
    tremor = _knot_noise(g_tremor, s, length, lambda r: r.uniform(*TREMOR_SPACING_PX), 0.07)
    accent = np.zeros_like(s)
    for _ in range(int(g_accent.poisson(max(length, 1.0) / ACCENT_EVERY_PX)) + 1):
        c = g_accent.uniform(0.0, max(length, 1.0))
        width = g_accent.uniform(8.0, 45.0)
        amp = g_accent.uniform(0.15, 0.5) * (1.0 if g_accent.random() < 0.75 else -0.6)
        accent += amp * np.exp(-0.5 * ((s - c) / width) ** 2)
    return slow + tremor + accent


def _wobble(g: np.random.Generator, s: np.ndarray, length: float) -> np.ndarray:
    return _interpolate(s, *_wobble_knots(g, length))


def _wobble_knots(g, length):
    return _knots(g, length, lambda r: _lognormal_spacing(r, *WOBBLE_SPACING_PX), 0.5)


def _knot_noise(g, s, length, spacing, sigma):
    """간격이 제각각인 조절점에 정규 난수를 두고 코사인 보간한 값."""
    return _interpolate(s, *_knots(g, length, spacing, sigma))


def _knots(g, length, spacing, sigma):
    """조절점 위치와 값. 난수는 간격들, 값들 순서로 뽑는다."""
    knots = [0.0]
    while knots[-1] <= length:
        knots.append(knots[-1] + float(spacing(g)))
    knots = np.array(knots)
    return knots, g.normal(0.0, sigma, len(knots))


def _interpolate(s, knots, vals):
    """코사인 보간. 결과는 이웃 조절점 값 사이에 있다."""
    i = np.clip(np.searchsorted(knots, s, side="right") - 1, 0, len(knots) - 2)
    f = (s - knots[i]) / (knots[i + 1] - knots[i])
    f = 0.5 - 0.5 * np.cos(np.pi * f)
    return vals[i] + (vals[i + 1] - vals[i]) * f


def _lognormal_spacing(g, median, sigma, lo, hi):
    return min(max(median * math.exp(sigma * g.standard_normal()), lo), hi)


def _taper(s, length, start, end):
    f = np.ones_like(s)
    if length <= 0.0:
        return f
    if start > 0.0:
        f = np.minimum(f, np.clip(s / (start * length), 0.0, 1.0) ** 0.7)
    if end > 0.0:
        f = np.minimum(f, np.clip((length - s) / (end * length), 0.0, 1.0) ** 0.7)
    return f


def _resample(p, w, a):
    """마디를 RESAMPLE_PX 이하로 나눈다. 원래 꼭짓점은 남긴다. 반환: 꼭짓점, 굵기, 진하기, 호 길이."""
    if len(p) == 1:
        return p, w, a, np.zeros(1)
    seg = np.hypot(*(p[1:] - p[:-1]).T)
    k = np.maximum(np.ceil(seg / RESAMPLE_PX).astype(np.int64), 1)
    idx = np.repeat(np.arange(len(seg)), k)
    frac = (np.arange(int(k.sum())) - np.repeat(np.cumsum(k) - k, k)) / np.repeat(k, k)
    lerp = lambda v: np.concatenate([v[idx] + (v[idx + 1] - v[idx]) * (frac if v.ndim == 1 else frac[:, None]), v[-1:]])
    s0 = np.concatenate([[0.0], np.cumsum(seg)])
    return lerp(p), lerp(w), lerp(a), lerp(s0)


def _normals(p):
    if len(p) < 2:
        return np.zeros_like(p)
    d = np.gradient(p, axis=0)
    n = np.hypot(d[:, 0], d[:, 1])
    n = np.where(n > 1e-12, n, 1.0)
    return np.c_[-d[:, 1] / n, d[:, 0] / n]


def _is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _number_in(v, lo, hi, path):
    if not _is_number(v) or not lo <= float(v) <= hi:
        raise BrushError(f"{lo:g}~{hi:g} 숫자여야 합니다: {v!r}", path)
    return float(v)
