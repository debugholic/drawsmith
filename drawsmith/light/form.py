"""몸처럼 굴곡이 완만한 것을 그림으로 옮길 때의 명암과 선 (ARCHITECTURE.md D-31).

빛을 다 계산한 그림에서는 하늘빛과 살 속으로 번진 빛이 굴곡을 묻는다. 여기서는 면의 방향으로 명암을 다시 세우고, 오목하게 접힌 골짜기를 선으로 긋는다.
길이는 모두 장면의 mm라, 그림 크기를 바꿔도 같은 근육에 같은 선이 간다.
"""
from __future__ import annotations

import numpy as np

from .engine import gather
from .image import blur, read, wide

FOLD = 4.7                                   # 이만한 폭(mm)의 골짜기를 선으로 본다
FINE = 2.1                                   # 얼굴과 손처럼 잔 곳에서 보는 폭
HOLLOW = (3.1, 7.3, 13.6)                    # 오목한 곳을 어둡게 할 때 보는 폭들
DARK, LIT = np.float32([0.36, 0.29, 0.31]), np.float32([1.12, 1.15, 1.16])
"""가장 어두운 곳과 가장 밝은 곳에서 바탕색에 곱하는 빛."""
INK = np.float32([0.36, 0.22, 0.20])         # 근육의 선은 바탕색을 이만큼 짙고 붉게 한 빛깔이다
STEPS = (0.24, 0.45, 0.66, 0.86)             # 명암을 끊는 자리


def ramp(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def alone(cells: np.ndarray, spot: np.ndarray, boxes) -> np.ndarray:
    """boxes(낮은 모서리, 높은 모서리) 안에 있는 것만 남긴 값. 뒤의 땅이나 벽의 방향이 몸 가장자리로 섞여 들지 않는다. spot = 화소마다의 자리."""
    here = np.zeros(cells.shape[:2], bool)
    for low, high in boxes:
        here |= ((spot > low) & (spot < high)).all(-1)
    here = (blur(here[..., None].astype("f4"), 1.0) > 0.5) & (cells[..., 3:4] > 0.05)    # 가장자리의 톱니를 고른다
    return np.concatenate([cells[..., :3], cells[..., 3:4] * here, cells[..., 4:7], cells[..., 7:10] * here, cells[..., 10:]], -1)


def facing(cells: np.ndarray, size: float) -> tuple[np.ndarray, np.ndarray]:
    """size(화소)만큼 고른 면의 방향과, 고르기 전에 얼마나 가지런했는지(1이면 매끈한 면)."""
    n = wide(cells[..., 7:10].astype("f4"), size)
    long, on = np.linalg.norm(n, axis=-1), wide(np.linalg.norm(cells[..., 7:10], axis=-1)[..., None].astype("f4"), size)[..., 0]
    return n / np.maximum(long, 1e-3)[..., None], long / np.maximum(on, 1e-3)


def bend(n: np.ndarray, right, down):
    """그림 위에서 면이 휜 정도의 세 값 (가로, 세로, 엇갈림). 볼록하면 +."""
    a, b = n @ np.float32(right), n @ np.float32(down)
    (ay, ax), (by, bx) = np.gradient(a), np.gradient(b)
    return ax, by, (ay + bx) / 2


def valleys(cells: np.ndarray, size: float, low: float, high: float, thick: float, right, down) -> tuple[np.ndarray, np.ndarray]:
    """(골짜기의 가운데 줄 0~1, 가지런한 정도). 가운데를 화소보다 잘게 찾고, 깊을수록 굵게(thick 화소까지) 그어 끝이 가늘게 빠진다."""
    n, calm = facing(cells, size)
    ax, by, m = bend(n, right, down)
    deep = blur((np.sqrt(((ax - by) / 2) ** 2 + m ** 2) - (ax + by) / 2)[..., None].astype("f4"), size / 3)[..., 0] * size
    turn, step = 0.5 * np.arctan2(2 * m, ax - by) + np.pi / 2, max(size / 3, 1)
    y, x = np.mgrid[:deep.shape[0], :deep.shape[1]]
    dx, dy = np.cos(turn) * step, np.sin(turn) * step                                   # 골짜기를 가로지르는 쪽
    a, b = read(deep, x + dx, y + dy), read(deep, x - dx, y - dy)
    peak = np.minimum((a + b - 2 * deep) / step ** 2, -1e-7)
    off = np.abs((a - b) / (2 * step) / peak)
    w = thick * ramp(deep, low, high)
    return np.clip(w / 2 + 0.5 - off, 0, 1) * np.minimum(w, 1), calm


def folds(cells: np.ndarray, mm: float, thick: float, right, down) -> np.ndarray:
    """근육이 갈라지는 자리의 선(0~1). mm = 화소 하나의 폭, thick = 가장 굵은 선(화소). 이목구비처럼 잔 곳은 좁은 폭으로 본 선만 남긴다."""
    big, calm = valleys(cells, max(FOLD / mm, 1.2), 0.022, 0.13, thick, right, down)
    small, _ = valleys(cells, max(FINE / mm, 1.0), 0.10, 0.45, thick * 0.75, right, down)
    _, calm = facing(cells, max(4 * FOLD / mm, 2))
    inside = wide(cells[..., 3:4].astype("f4"), 2 * thick)[..., 0] > 0.985
    return np.maximum(big * ramp(calm, 0.93, 0.97), small) * inside


def shade(cells: np.ndarray, got: np.ndarray, sun, mm: float, right, down) -> np.ndarray:
    """면의 방향으로 세운 명암(0~1). got = 계산한 빛의 양. 해가 가려진 자리(드리운 그림자)는 거기서 읽는다."""
    on = cells[..., 3] > 0.9
    n, _ = facing(cells, max(2.5 / mm, 0.8))
    face = np.clip(n @ np.float32(sun), 0, 1)
    sky = np.median(got[on & (face < 0.02)]) if (on & (face < 0.02)).sum() > 50 else np.percentile(got[on], 3)
    strong = on & (face > 0.4)
    full = np.percentile((got[strong] - sky) / face[strong], 75) if strong.sum() > 50 else 1.0
    seen = np.where(face > 0.12, (got - sky) / np.maximum(full * face, 1e-4), 1)
    seen = gather(np.concatenate([np.clip(seen, 0, 1)[..., None] / 0.5, n / 0.5], -1).astype("f4"), 5, 1.0, 3)[..., 0] * 0.5
    seen = ramp(seen, 0.25, 0.6)
    hollow = 0
    for size in HOLLOW:
        ax, by, _ = bend(facing(cells, max(size / mm, 0.8))[0], right, down)
        hollow = hollow + blur(((ax + by) / 2)[..., None].astype("f4"), max(size / mm / 3, 0.3))[..., 0] * max(size / mm, 0.8)
    level = np.log(0.30 + 0.95 * face * (0.25 + 0.75 * seen)) + 1.5 * np.clip(hollow, -0.35, 0.35) * on
    v = np.clip((level + 0.97) / 1.37, 0, 1)
    v = gather((v[..., None] / 0.35).astype("f4"), 5, 1.0, 3)[..., 0] * 0.35
    return 0.55 * sum(ramp(v, c - 0.03, c + 0.03) for c in STEPS) / len(STEPS) + 0.45 * v
