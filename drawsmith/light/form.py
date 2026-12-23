"""몸처럼 굴곡이 완만한 것을 그림으로 옮길 때의 명암과 선 (ARCHITECTURE.md D-31).

빛을 다 계산한 그림에서는 하늘빛과 살 속으로 번진 빛이 굴곡을 묻는다. 여기서는 면의 방향으로 명암을 다시 세우고, 오목하게 접힌 골짜기를 선으로 긋는다.
길이는 모두 장면의 mm라, 그림 크기를 바꿔도 같은 근육에 같은 선이 간다.
"""
from __future__ import annotations

import numpy as np

from . import stroke
from .engine import gather
from .image import blur, wide

FOLD = 4.7                                   # 이만한 폭(mm)의 골짜기를 선으로 본다
FINE = 2.1                                   # 얼굴과 손처럼 잔 곳에서 보는 폭
HOLLOW = (3.1, 7.3, 13.6)                    # 오목한 곳을 어둡게 할 때 보는 폭들
DARK, LIT = np.float32([0.36, 0.29, 0.31]), np.float32([1.12, 1.15, 1.16])
"""가장 어두운 곳과 가장 밝은 곳에서 바탕색에 곱하는 빛."""
RIM = 0.7                                    # 근육의 선에 견준 윤곽의 굵기. 윤곽이 굵으면 몸이 오려 붙인 듯 도드라진다
SHORT = 12                                   # 작은 그림에서도 이보다 짧은(화소) 토막은 긋지 않는다
INK = np.float32([0.90, 0.82, 0.80])         # 몸의 선은 그 자리의 색을 이만큼 짙고 붉게 한 빛깔이다. 굴곡은 명암이 말하므로 선은 거들기만 한다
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


def valleys(cells: np.ndarray, size: float, right, down) -> tuple[np.ndarray, np.ndarray]:
    """(오목하게 접힌 깊이, 골짜기가 뻗은 쪽). 깊이는 그림 크기와 무관하다."""
    ax, by, m = bend(facing(cells, size)[0], right, down)
    deep = wide((np.sqrt(((ax - by) / 2) ** 2 + m ** 2) - (ax + by) / 2)[..., None].astype("f4"), size / 2)[..., 0] * size
    turn = 0.5 * np.arctan2(2 * m, ax - by)
    return deep, np.stack([np.cos(turn), np.sin(turn)], -1)


def rims(cells: np.ndarray) -> np.ndarray:
    """몸의 가장자리의 세기(0~1)."""
    gy, gx = np.gradient(blur(cells[..., 3:4].astype("f4"), 0.8)[..., 0])
    return blur(ramp(np.hypot(gx, gy), 0.05, 0.25)[..., None].astype("f4"), 1.2)[..., 0]


def laps(cells: np.ndarray) -> np.ndarray:
    """손가락 사이처럼 몸이 앞뒤로 겹쳐 거리가 뚝 끊기는 자리의 세기(0~1). 비스듬한 면의 고른 기울기는 양옆의 기울기를 빼서 지운다."""
    inside = cells[..., 3] > 0.9
    far = np.where(inside, np.log(np.maximum(cells[..., 11] / np.maximum(cells[..., 3], 1e-3), 1e-3)), 0).astype("f4")
    step = np.zeros_like(far)
    for axis in (0, 1):
        at = {k: np.roll(far, -k, axis) for k in (-5, -2, 1, 4)}
        whole = np.logical_and.reduce([np.roll(inside, -k, axis) for k in range(-5, 5)])
        step = np.maximum(step, whole * (np.abs(at[1] - at[-2]) - 1.5 * np.maximum(np.abs(at[-2] - at[-5]), np.abs(at[4] - at[1]))))
    step = blur(np.clip(step, 0, 0.006)[..., None], 1.5)[..., 0]
    return step / (step + 0.0006)


def along(edge: np.ndarray) -> np.ndarray:
    """등마루가 뻗은 쪽. 가장 덜 휜 쪽이다."""
    (yy, yx), (_, xx) = (np.gradient(g) for g in np.gradient(blur(edge[..., None], 1.0)[..., 0]))
    turn = 0.5 * np.arctan2(2 * yx, xx - yy)
    return np.stack([np.cos(turn), np.sin(turn)], -1)


def seams(cells: np.ndarray) -> np.ndarray:
    """몸과 천처럼 바탕색이 갈리는 자리의 세기(0~1)."""
    paint = blur((cells[..., 4:7] / np.maximum(cells[..., 3:4], 1e-3) * (cells[..., 3:4] > 0.5)).astype("f4"), 1.0)
    dy, dx = np.gradient(paint, axis=(0, 1))
    return blur((ramp(np.sqrt((dx ** 2 + dy ** 2).sum(-1)), 0.05, 0.12) * ramp(blur(cells[..., 3:4].astype("f4"), 1.5)[..., 0], 0.9, 0.99))[..., None].astype("f4"), 1.2)[..., 0]


def outlines(cells: np.ndarray, mm: float, thick: float, dark: np.ndarray) -> np.ndarray:
    """윤곽의 덮임(0~1). 그늘 쪽(dark = 화면에서 해의 반대쪽)은 굵게, 몸 안에서 겹친 자리는 가늘게 긋는다."""
    rim, lap, seam = rims(cells), laps(cells), seams(cells)
    lap = lap * (1 - ramp(blur(seam[..., None], 2.0)[..., 0], 0.02, 0.15))                          # 천의 두께가 낸 단은 천의 경계선이 대신한다
    gy, gx = np.gradient(blur(cells[..., 3:4].astype("f4"), 2.0)[..., 0])
    out = []
    for line in [
            *stroke.trace(rim, along(rim), 0.5, 0.2, 3 / mm, 8 / mm), *stroke.trace(lap, along(lap), 0.6, 0.35, 4 / mm, max(10 / mm, SHORT)),
            *stroke.trace(seam, along(seam), 0.5, 0.2, 3 / mm, max(60 / mm, 3 * SHORT))]:
        line = stroke.ease(line, 3 / mm)
        x, y = np.int32(line[:, 0] + 0.5), np.int32(line[:, 1] + 0.5)
        fall = np.hypot(gx[y, x], gy[y, x])
        away = -(gx[y, x] * dark[0] + gy[y, x] * dark[1]) / np.maximum(fall, 0.02)
        away, outer = stroke.even(np.stack([away, ramp(fall, 0.02, 0.05)], -1), 12 / mm).T
        ends = stroke.taper(len(line), 14 / mm)
        out.append((line[:, :2], thick * (outer * (1.0 + 0.45 * away) * (0.25 + 0.75 * ends) + (1 - outer) * 0.6 * ends)))
    return stroke.draw(cells.shape[:2], out)


def folds(cells: np.ndarray, mm: float, thick: float, right, down) -> np.ndarray:
    """근육의 선의 덮임(0~1). 이목구비와 손가락처럼 면이 잘게 바뀌는 곳은 좁은 폭으로 본 선만 남긴다."""
    calm = facing(cells, max(4 * FOLD / mm, 2))[1]
    inner = ramp(wide(cells[..., 3:4].astype("f4"), FOLD / mm)[..., 0], 0.90, 0.98)                  # 가장자리에서는 흐린 면 방향이 몸 밖과 섞여 없는 골짜기가 생긴다
    out = []
    for size, where, start, low, high, gap, short, turn, soft, heavy in (
            (FOLD, ramp(calm, 0.93, 0.97) * inner, 0.045, 0.02, 0.14, 12, 24, 13, 10, thick),
            (FINE, 1 - ramp(calm, 0.95, 0.98), 0.30, 0.20, 0.50, 2, 7, 0, 2.5, thick * 0.8)):
        deep, way = valleys(cells, max(size / mm, 1.0), right, down)
        for line in stroke.trace(deep * where, way, start, low, gap / mm, max(short / mm, SHORT), turn / mm):
            line = stroke.ease(line, soft / mm)
            out.append((line[:, :2], heavy * (0.45 + 0.55 * ramp(line[:, 2], low, high)) * stroke.taper(len(line), 0.35 * len(line))))
    return stroke.draw(cells.shape[:2], out)


def lines(cells: np.ndarray, mm: float, thick: float, sun, right, down) -> tuple[np.ndarray, np.ndarray]:
    """(근육의 선, 몸의 윤곽) 저마다의 덮임(0~1). mm = 화소 하나의 폭, thick = 가장 굵은 선(화소)."""
    dark = -np.array([np.dot(sun, right), np.dot(sun, down)])
    rim = outlines(cells, mm, thick * RIM, dark / max(np.linalg.norm(dark), 1e-6))
    inside = ramp(wide(cells[..., 3:4].astype("f4"), max(2 * thick, 1.5))[..., 0], 0.6, 0.9)
    fold = folds(cells, mm, thick, right, down)
    return fold * inside * (1 - ramp(wide(rim[..., None], max(0.8 * thick, 1.0))[..., 0], 0.02, 0.12)), rim   # 윤곽에 나란히 붙은 골짜기는 윤곽이 대신한다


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
