"""천을 다른 것 뒤로 물리기 (ARCHITECTURE.md D-49).

따로 지은 천을 한 장면에 놓으면, 천을 쥐거나 누르는 것이 그 천에 파묻혀 보이지 않는다.
장면의 press에 무엇을(part) 무엇의 뒤로(under) 물릴지 적으면, 보는 쪽에서 앞을 가리는 천만 눌려 들어간다.

    "press": [{"part": "scarf", "under": "fit.glove", "gap": 0.01, "slope": 0.8, "keep": 0.12}]

gap = 겉에서 얼마나 뒤로(m), within = [[x, y, z], 반지름] 안의 것만 앞세운다(한쪽 손만), slope = 둘레의 천이 다시 올라오는 기울기, deep = 가장 앞선 곳에서 이보다 더 깊이는 누르지 않는다(m), keep = 눌린 곳에 남기는 굴곡의 몫, from = 보는 자리(적지 않으면 카메라).
천이 눌리는 셈은 하지 않는다. 가려진 것을 드러내는 만큼만 옮긴다.
"""
from __future__ import annotations

import numpy as np

from .engine import LightError
from .shape import unit

LOOK = {"gap": 0.01, "slope": 1.5, "keep": 0.12, "deep": 1.0, "within": []}
CELL = 0.002                                 # 자리를 나누는 칸(m)
SOFT = 0.004                                 # 눌린 곳과 그대로인 곳이 이어지는 폭(m)


def _spread(a: np.ndarray, fall: float) -> np.ndarray:
    """이웃 칸에서 fall씩 낮아지며 번지게 한다."""
    p, out = np.pad(a, 1, constant_values=-np.inf), a
    for y in (-1, 0, 1):
        for x in (-1, 0, 1):
            if y or x:
                out = np.maximum(out, p[1 + y:p.shape[0] - 1 + y, 1 + x:p.shape[1] - 1 + x] - fall * np.hypot(y, x))
    return out


def field(under: np.ndarray, part: np.ndarray, eye: np.ndarray, look: dict):
    """자리 → 거기서 천이 물러날 거리. 물러나는 쪽도 함께 준다."""
    away = unit((under.reshape(-1, 3).min(0) + under.reshape(-1, 3).max(0)) / 2 - eye)
    side = unit(np.cross(away, [0, 0, 1]))
    axes = np.stack([side, np.cross(side, away)])
    dots = np.concatenate([under.reshape(-1, 3), under.mean(1)])
    if look["within"]:
        dots = dots[np.linalg.norm(dots - look["within"][0], axis=1) < look["within"][1]]
    flat = part.reshape(-1, 3) @ axes.T
    low, size = flat.min(0) - 5 * CELL, np.ceil(np.ptp(flat, axis=0) / CELL).astype(int) + 12
    at = np.round((dots @ axes.T - low) / CELL).astype(int)
    on = ((at >= 0) & (at < size)).all(1)
    front = np.full(size, np.inf)
    np.minimum.at(front, tuple(at[on].T), (dots @ away)[on])
    wall = np.where(np.isfinite(front), np.minimum(front, front.min() + look["deep"]) + look["gap"], -np.inf)
    for _ in range(int(max(size))):
        new = _spread(wall, look["slope"] * CELL)
        if np.array_equal(new, wall):
            break
        wall = new
    if not np.isfinite(wall).any():
        return away, lambda p: np.zeros(len(p))
    for _ in range(12):
        q = np.pad(wall, 1, mode="edge")
        wall = (q[:-2, 1:-1] + q[2:, 1:-1] + q[1:-1, :-2] + q[1:-1, 2:] + 4 * wall) / 8

    def push(p: np.ndarray) -> np.ndarray:
        g = np.clip((p @ axes.T - low) / CELL, 0, size - 1.001)
        i, t = g.astype(int), g % 1
        w = sum(wall[i[:, 0] + a, i[:, 1] + b] * (t[:, 0] if a else 1 - t[:, 0]) * (t[:, 1] if b else 1 - t[:, 1]) for a in (0, 1) for b in (0, 1))
        return (1 - look["keep"]) * SOFT * np.logaddexp(0, (w - p @ away) / SOFT)
    return away, push


def press(made: list[dict], asks, eye, where: str = "press") -> None:
    """모양들({재질: (삼각형, 면 값, 꼭짓점 방향과 색)})에서 적힌 재질을 물린다. made를 그 자리에서 고친다."""
    for i, ask in enumerate(asks):
        if not isinstance(ask, dict) or not {"part", "under"} <= set(ask) or set(ask) - {"part", "under", "from", "note"} - set(LOOK):
            raise LightError(f"part, under를 적고 {', '.join(LOOK)}, from만 더 적을 수 있습니다.", f"{where}[{i}]")
        solid = lambda name: [(s, name) for s in made if name in s and not isinstance(s[name], np.ndarray)]
        over, under = solid(ask["part"]), solid(ask["under"])
        if not over or not under:
            raise LightError(f"장면에 없는 재질: {ask['under'] if over else ask['part']}", f"{where}[{i}]")
        away, push = field(np.concatenate([s[m][0] for s, m in under]), np.concatenate([s[m][0] for s, m in over]),
                           np.asarray(ask.get("from", eye), float), {**LOOK, **{k: v for k, v in ask.items() if k in LOOK}})
        for s, m in over:
            tri, value, bend = s[m]
            p = tri.reshape(-1, 3)
            move = push(p)
            if bend is not None:                                     # 겉의 방향도 눌린 만큼 돌린다
                slope = np.stack([push(p + e) - push(p - e) for e in np.eye(3) * CELL], 1) / (2 * CELL)
                n = bend[:, :9].reshape(-1, 3)
                n = unit(n - (n @ away / np.maximum(1 + slope @ away, 0.05))[:, None] * slope)
                bend = np.concatenate([n.reshape(-1, 9), bend[:, 9:]], 1)
            s[m] = (p + move[:, None] * away).reshape(-1, 3, 3), value, bend
