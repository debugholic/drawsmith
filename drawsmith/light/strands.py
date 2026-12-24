"""올이 누운 결을 따라 빛을 고른다 (ARCHITECTURE.md D-33, D-35). 빛줄기 수가 적으면 가는 올은 화소마다 따로 반짝여 모래알처럼 보인다."""
from __future__ import annotations

import numpy as np

from .image import blur

LUMA = np.float32([0.2126, 0.7152, 0.0722])


def smooth(a: float, b: float, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def thickness(share: np.ndarray) -> float:
    """덩어리의 두께(화소). 넓이의 네 배를 둘레로 나눈 값이라 둥근 것은 지름, 긴 것은 폭의 두 배가 된다."""
    gy, gx = np.gradient(blur(share.astype("f4"), 1.0))
    return 4 * float(share.sum()) / max(float(np.hypot(gx, gy).sum()), 1.0)


def comb(x: np.ndarray, weight: np.ndarray, way: np.ndarray, reach: float) -> np.ndarray:
    """결을 따라 앞뒤로 reach(화소)만큼 고른다. 결을 가로질러서는 섞지 않아 다발의 갈래가 남는다."""
    turn = 0.5 * np.arctan2(way[..., 1], way[..., 0])
    way = np.cos(turn), np.sin(turn)
    h, w = x.shape
    y0, x0 = np.mgrid[0:h, 0:w].astype("f4")
    total, sum_ = (x * weight).astype("f8"), weight.astype("f8")
    for side in (1, -1):
        y, xx, dx, dy = y0.copy(), x0.copy(), side * way[0], side * way[1]
        for i in range(1, max(int(reach), 1) + 1):
            xx, y = np.clip(xx + dx, 0, w - 1), np.clip(y + dy, 0, h - 1)
            j, k = np.rint(y).astype(int), np.rint(xx).astype(int)
            flip = np.where(way[0][j, k] * dx + way[1][j, k] * dy < 0, -1, 1)
            dx, dy = way[0][j, k] * flip, way[1][j, k] * flip
            f = weight[j, k] * np.exp(-2 * (i / reach) ** 2)
            total += x[j, k] * f
            sum_ += f
    return (total / np.maximum(sum_, 1e-6)).astype("f4")


def sleek(color: np.ndarray, way: np.ndarray, p: dict) -> np.ndarray:
    """올이 촘촘히 덮은 자리의 빛을 결 따라 고른다. way = Scene.flow가 준 것, p = 사진 마무리의 comb, strand, deep. 성긴 올과 올이 아닌 것은 그대로 둔다."""
    cover = way[..., 2].astype("f4")
    if not p["comb"] or cover.max() < 0.5:
        return color
    hold, turn = cover * (cover > 0.3), blur(way[..., :2].astype("f4"), 1.0)
    reach = max(thickness(cover) * p["comb"] / 1000, 1.5)
    light = color @ LUMA + 1e-4
    soft = comb(np.log(light), hold, turn, reach)                         # 밝은 점 하나가 다발을 물들이지 않게 로그로 고른다
    middle = np.median(soft[cover > 0.8]) if (cover > 0.8).any() else 0
    soft = np.exp((middle + (soft - middle) * p["deep"]) * (1 - p["strand"]) + np.log(light) * p["strand"])
    tint = np.stack([comb(color[..., i] / light, hold, turn, reach) for i in range(3)], -1)
    k = smooth(0.35, 0.8, cover)[..., None]
    return (color * (1 - k) + tint * soft[..., None] * k).astype("f4")


def trace(at: np.ndarray, way: np.ndarray, cover: np.ndarray, length: np.ndarray, over: float, seed: np.random.Generator, edge: float = 0.3, count: int = 7, rim: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """자리마다 결을 따라 앞뒤로 걸은 길 (획, 점, 2)과 점마다 붓이 눌린 정도(0~1). 덮은 곳(cover가 edge보다 큰 곳)을 벗어나면 마지막 쪽으로 over(획 길이의 몫)까지만 더 뻗고 가늘어진다. rim(화소마다 바깥으로 향한 쪽)을 주면 둘레를 비스듬히 스치는 획은 거기서 멈추고, 곧게 나가는 획만 뻗는다."""
    h, w = cover.shape
    turn = 0.5 * np.arctan2(way[..., 1], way[..., 0])
    n, step = len(at), length / (2 * count)
    halves = []
    for side in (1, -1):
        p, spare = at.copy(), over * length * seed.uniform(0.2, 1, n)
        d, out, gone, out_ = None, [], np.zeros(n), np.zeros(n, bool)
        for _ in range(count):
            j, i = np.clip(np.rint(p[:, 1]).astype(int), 0, h - 1), np.clip(np.rint(p[:, 0]).astype(int), 0, w - 1)
            inside, a = cover[j, i] > edge, turn[j, i]
            new = np.stack([np.cos(a), np.sin(a)], 1)
            if d is None:
                d = new * side
            else:
                new *= np.where((new * d).sum(1) < 0, -1, 1)[:, None]
                d = np.where(inside[:, None], new, d)
            if rim is not None:
                left = ~inside & (spare > 0) & ~out_
                spare = np.where(left, spare * smooth(0.5, 0.9, (d * rim[j, i]).sum(1)), spare)
                out_ |= ~inside
            go = np.where(inside, step, np.minimum(step, np.maximum(spare, 0)))
            spare = np.where(inside, spare, spare - go)
            p = p + d * go[:, None]
            gone = gone + go
            out.append((p, gone))
        halves.append(out)
    path = np.stack([q for q, _ in halves[1][::-1]] + [at] + [q for q, _ in halves[0]], 1)
    far = np.stack([g / np.maximum(halves[1][-1][1], 1e-3) for _, g in halves[1][::-1]] + [np.zeros(n)] + [g / np.maximum(halves[0][-1][1], 1e-3) for _, g in halves[0]], 1)
    return path.astype("f4"), np.sqrt(np.clip(1 - far ** 2, 0, 1)).astype("f4")
