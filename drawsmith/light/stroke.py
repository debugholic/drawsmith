"""골짜기와 윤곽을 한 획으로 잇는다 (ARCHITECTURE.md D-31).

화소마다 선인지 아닌지를 정하면 계산의 작은 흔들림이 그대로 떨림이 된다. 여기서는 등마루를 따라 걸어 한 줄로 잇고, 줄 전체를 매끄럽게 편 뒤, 굵기를 고르게 바꾸며 긋는다.
"""
from __future__ import annotations

import numpy as np

from .image import read

ASIDE = np.arange(-2.0, 2.01, 1.0)           # 걸을 때 옆으로 살피는 자리(화소)


def walk(field: np.ndarray, way: np.ndarray, at, head, low: float, gap: float, turn: float, step: float = 1.5) -> list:
    """at에서 head 쪽으로 등마루를 따라간다. low보다 낮은 곳이 gap(화소)보다 길게 이어지거나 길이 꺾이면 멈춘다. turn(화소)을 가는 동안 40도 넘게 휘면 갈림길에서 옆 골짜기로 샌 것이므로 휘기 앞에서 끊는다(0이면 보지 않는다)."""
    h, w = field.shape
    path, p, d, lost = [], np.array(at, float), np.array(head, float), 0.0
    past, reach = [d], int(turn / step)
    for _ in range(4000):
        q = p + d * step
        side = np.array([-d[1], d[0]])
        spots = q + ASIDE[:, None] * side
        if not (3 < q[0] < w - 4 and 3 < q[1] < h - 4):
            break
        high = read(field, spots[:, 0], spots[:, 1])
        i = int(high.argmax())
        q = spots[i]
        if 0 < i < len(ASIDE) - 1:
            bow = high[i - 1] - 2 * high[i] + high[i + 1]
            q = q + side * (0.5 * (high[i - 1] - high[i + 1]) / bow if bow < -1e-9 else 0)
        lost = 0.0 if high[i] >= low else lost + step
        if lost > gap:
            break
        t = way[int(q[1] + 0.5), int(q[0] + 0.5)]
        t = t if t @ d >= 0 else -t
        if lost == 0 and t @ d < 0.35:
            break
        if lost == 0:
            d = 0.6 * d + 0.4 * t
            d = d / np.linalg.norm(d)
        p = q
        path.append((q[0], q[1], high[i]))
        past.append(d)
        if reach and len(past) > reach and past[-1 - reach] @ d < 0.75:
            return path[:len(path) - reach // 2]
    return path[:len(path) - int(lost / step)] if lost else path


def trace(field: np.ndarray, way: np.ndarray, start: float, low: float, gap: float, short: float, turn: float = 0) -> list[np.ndarray]:
    """field의 등마루를 센 곳부터 따라가 줄로 잇는다. way = 화소마다 등마루가 뻗은 쪽. short(화소)보다 짧은 것은 버린다. 줄 = (n, 3): x, y, 세기."""
    h, w = field.shape
    used, lines = np.zeros((h, w), bool), []
    ys, xs = np.nonzero(field > start)
    for i in np.argsort(-field[ys, xs], kind="stable"):
        x, y = int(xs[i]), int(ys[i])
        if used[y, x]:
            continue
        d = way[y, x]
        back, ahead = (walk(field, way, (x, y), s * d, low, gap, turn) for s in (-1, 1))
        line = np.array(back[::-1] + [(x, y, field[y, x])] + ahead)
        fresh = ~used[np.int32(line[:, 1] + 0.5), np.int32(line[:, 0] + 0.5)]
        runs = np.flatnonzero(np.diff(np.r_[False, fresh, False].astype(int))).reshape(-1, 2)          # 이미 그은 줄과 겹친 토막은 뺀다
        for a in range(-3, 4):
            for b in range(-3, 4):
                used[np.clip(np.int32(line[:, 1] + 0.5) + a, 0, h - 1), np.clip(np.int32(line[:, 0] + 0.5) + b, 0, w - 1)] = True
        used[max(y - 1, 0):y + 2, max(x - 1, 0):x + 2] = True
        for a, b in runs:
            piece = line[a:b]
            if len(piece) > 3 and np.hypot(*np.diff(piece[:, :2], axis=0).T).sum() >= short:
                lines.append(piece)
    return lines


def even(v: np.ndarray, size: float) -> np.ndarray:
    """(n, k)를 첫째 축을 따라 size(점의 수)만큼 고르게 편다. 양 끝은 제자리에 둔다."""
    size = min(size, len(v) / 6)
    r = min(int(size * 3), len(v) - 1)
    if r < 1:
        return v
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / size) ** 2)
    long = np.concatenate([2 * v[:1] - v[r:0:-1], v, 2 * v[-1:] - v[-2:-r - 2:-1]])                  # 끝점을 중심으로 뒤집어 이어 끝이 오그라들지 않게 한다
    return np.stack([np.convolve(long[:, i], k / k.sum(), "valid") for i in range(v.shape[1])], -1)


def ease(line: np.ndarray, size: float) -> np.ndarray:
    """줄을 0.5화소 간격으로 다시 나누고 size(화소)만큼 매끄럽게 편다."""
    far = np.r_[0, np.cumsum(np.hypot(*np.diff(line[:, :2], axis=0).T))]
    s = np.arange(0, far[-1], 0.5)
    return even(np.stack([np.interp(s, far, line[:, k]) for k in range(3)], -1), size * 2)


def draw(shape: tuple[int, int], lines: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    """(줄, 자리마다의 굵기)들을 그은 덮임(0~1)."""
    out = np.zeros(shape, "f4")
    for line, thick in lines:
        r = int(np.ceil(thick.max() / 2 + 1))
        a = np.arange(-r, r + 1)
        x, y = np.int32(line[:, 0] + 0.5), np.int32(line[:, 1] + 0.5)
        X, Y = x[:, None, None] + a[None, None, :], y[:, None, None] + a[None, :, None]
        X, Y = np.broadcast_arrays(X, Y)
        far = np.hypot(X - line[:, 0, None, None], Y - line[:, 1, None, None])
        ink = np.clip(thick[:, None, None] / 2 + 0.5 - far, 0, 1) * np.minimum(thick, 1)[:, None, None]
        ok = (X >= 0) & (Y >= 0) & (X < shape[1]) & (Y < shape[0])
        np.maximum.at(out, (Y[ok], X[ok]), ink[ok])
    return out


def taper(n: int, ends: float) -> np.ndarray:
    """양 끝 ends(점의 수)에서 0으로 빠지는 굵기."""
    i = np.arange(n)
    t = np.clip(np.minimum(i, n - 1 - i) / max(min(ends, n / 2), 1), 0, 1)
    return np.sin(t * np.pi / 2) ** 0.8
