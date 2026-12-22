"""아파트 한 채 (ARCHITECTURE.md D-29): 치수표에서 벽, 창, 발코니, 살림살이, 지붕을 짓는다.

앞면은 x축을 따라 서고 -y를 보며, 안쪽이 +y, 높이가 z이다. 단위는 m.
방마다 불이 켜지는 때를 면에 적어 두어 저녁이 깊을수록 하나씩 켜진다.
"""
from __future__ import annotations

import math

import numpy as np

from .engine import LightError
from .shape import Model, grid

KINDS = {
    "pink": {"floors": 9, "front": "BB P BB W4 BB P BB W4 BB", "upper": [0.355, 0.247, 0.220], "lower": [0.605, 0.520, 0.452], "change": 2, "tile": (0.1015, 0.272),
             "panel": [0.37, 0.338, 0.292], "pillar": [0.41, 0.345, 0.275], "attic": 1.9, "seed": 3, "old": 0.18},
    "brick": {"floors": 5, "front": "W2 B W2 B W4 B W2 B W2", "upper": [0.47, 0.43, 0.37], "lower": [0.47, 0.43, 0.37], "change": 0, "tile": (0.26, 0.085),
              "panel": [0.42, 0.41, 0.38], "pillar": [0.45, 0.41, 0.34], "attic": 0.7, "seed": 5, "old": 0.35},
    "tower": {"floors": 14, "front": "BB W2 P W2 BB", "upper": [0.56, 0.57, 0.56], "lower": [0.56, 0.57, 0.56], "change": 0, "tile": (0.21, 0.21),
              "panel": [0.30, 0.37, 0.42], "pillar": [0.50, 0.50, 0.48], "attic": 2.3, "seed": 8, "old": 0.08},
    "ochre": {"floors": 9, "front": "W4 BB W2 P W2 BB W4", "upper": [0.50, 0.37, 0.20], "lower": [0.58, 0.53, 0.45], "change": 6, "tile": (0.15, 0.15),
              "panel": [0.46, 0.43, 0.37], "pillar": [0.50, 0.45, 0.36], "attic": 1.6, "seed": 11, "old": 0.15},
}
"""건물 종류. front = 앞면을 왼쪽부터 이어 붙인 토막: W4·W2 창 네·두 줄 벽, BB·B 발코니 두·한 칸, P 빗물관.
upper·lower·panel·pillar = 위쪽 벽, 아래쪽 벽, 발코니 판, 기둥의 바탕색, change = 색이 바뀌는 층, tile = 타일 크기, attic = 지붕 밑 벽의 높이, old = 옛 나무 창의 비율."""
FLOOR, BASE, GABLE, DEPTH = 2.9, 1.3, 12.4, 12.0
"""층 높이, 밑단 높이, 옆면 그림의 너비, 건물의 깊이."""
FRONT, INNER = -0.38, 0.95
"""발코니 앞면과 발코니 안쪽 벽의 y. 벽의 앞면이 0이다."""
WINDOW = 1.3


class Plan:
    """치수표를 앞면의 자리로 푼 것."""

    def __init__(self, name: str):
        if name not in KINDS:
            raise LightError(f"없는 건물입니다: {name!r} (쓸 수 있는 것: {', '.join(KINDS)})", "building")
        self.name, self.kind = name, KINDS[name]
        self.walls, self.bays, self.pipes, self.pillars, x = [], [], [], [], 0
        for part in self.kind["front"].split():
            if part[0] == "W":
                n = int(part[1])
                self.walls.append((x, x + 3.08 * n, [x + 0.92 + 3.08 * i for i in range(n)]))        # 벽의 처음과 끝, 창마다의 왼쪽
                x += 3.08 * n
            elif part[0] == "B":
                n = len(part)
                self.pillars.append((x, x + 0.42))
                self.bays += [(x + 0.45 + 3.22 * i, x + 0.42 + 3.22 * (i + 1) - 0.03) for i in range(n)]
                x += 0.84 + 3.22 * n
                self.pillars.append((x - 0.42, x))
            else:
                self.pipes.append(x + 0.25)
                x += 0.5
        self.width = x
        self.levels = [BASE + self.kind["floors"] * FLOOR - f * FLOOR for f in range(self.kind["floors"])]       # 층마다의 천장 높이, 위부터
        self.top, self.roof = self.levels[0], self.levels[0] + self.kind["attic"]


def around(axis: str, angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]] if axis == "x" else [[c, -s, 0], [s, c, 0], [0, 0, 1]])


class Builder:
    """건물 한 채를 짓는 동안 상자, 막대, 네모, 유리를 모은다."""

    DARK = (0.0, 0.0)

    def __init__(self, plan: Plan):
        self.plan, self.r, self.model = plan, np.random.default_rng(plan.kind["seed"] + 40), Model()
        self.boxes, self.tubes, self.quads, self.panes, self.lamp = {}, {}, {}, [], self.DARK

    # ---------- 낱낱의 모양
    def switch(self, chance: float = 0.9) -> None:
        """이제부터 짓는 방의 불을 정한다: (켜지는 때, 전구색). 때가 0이면 켜지지 않는다."""
        self.lamp = (float(self.r.uniform(0.01, 0.99)) if self.r.random() < chance else 0.0, float(self.r.random()))

    def box(self, m, x0, x1, y0, y1, z0, z1) -> None:
        self.boxes.setdefault(m, []).append(((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2, abs(x1 - x0), abs(y1 - y0), abs(z1 - z0)))

    def tube(self, m, a, b, radius) -> None:
        self.tubes.setdefault(m, []).append((a, b, radius))

    def quad(self, m, *corners, lit=True) -> None:
        self.quads.setdefault(m, {}).setdefault(self.lamp if lit else self.DARK, []).append(corners)

    def sheet(self, m, x0, x1, z0, z1, y, lit=True) -> None:
        """앞을 보는 네모 한 장."""
        self.quad(m, (x0, y, z0), (x1, y, z0), (x1, y, z1), (x0, y, z1), lit=lit)

    def pane(self, x0, x1, z0, z1, y) -> None:
        """유리 한 장. 조금씩 기울어야 장마다 비치는 하늘이 달라진다."""
        a, b = self.r.normal(0, 0.0045, 2)
        w, h = (x1 - x0) / 2, (z1 - z0) / 2
        clear = self.r.uniform(0.24, 0.46) if y > 0 else self.r.uniform(0.16, 0.38)
        self.panes.append(([(x0, y - a * w - b * h, z0), (x1, y + a * w - b * h, z0), (x1, y + a * w + b * h, z1), (x0, y - a * w + b * h, z1)], clear))

    def drape(self, m, x0, x1, z0, z1, y, folds=9.0, deep=0.03, lit=True) -> None:
        """주름진 천."""
        deep = deep * self.r.uniform(0.2, 0.75)
        folds = folds * self.r.uniform(0.6, 1.3)
        n, phase = max(12, int((x1 - x0) * 34)), self.r.uniform(0, 6)
        u = np.linspace(0, 1, n)
        wave = np.sin(u * folds * 2 * np.pi + phase + 1.3 * np.sin(u * 7 + phase))
        rows = [np.stack([x0 + (x1 - x0) * u, y + deep * wave * (0.45 + 0.55 * t), np.full(n, z1 + (z0 - z1) * t)], -1) for t in (0, 0.5, 1)]
        self.model.add(m, np.concatenate(rows), grid(3, n), lamp=self.lamp if lit else self.DARK)

    def frame(self, m, x0, x1, z0, z1, y, w=0.065, d=0.07) -> None:
        """창틀."""
        self.box(m, x0, x0 + w, y, y + d, z0, z1)
        self.box(m, x1 - w, x1, y, y + d, z0, z1)
        self.box(m, x0 + w, x1 - w, y, y + d, z0, z0 + w)
        self.box(m, x0 + w, x1 - w, y, y + d, z1 - w, z1)

    def tunnel(self, m, x0, x1, z0, z1, y0, y1, lit=True) -> None:
        """안으로 들어간 네 벽: 왼쪽, 오른쪽, 아래, 위."""
        self.quad(m, (x0, y0, z0), (x0, y1, z0), (x0, y1, z1), (x0, y0, z1), lit=lit)
        self.quad(m, (x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1), lit=lit)
        self.quad(m, (x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0), lit=lit)
        self.quad(m, (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1), lit=lit)

    def room(self, m, x0, x1, z0, z1, y, deep) -> None:
        self.sheet(m, x0, x1, z0, z1, y + deep)
        self.tunnel(m, x0, x1, z0, z1, y, y + deep)

    def plate(self, m, x0, x1, z0, z1, holes, y, deep) -> None:
        """구멍(x0, x1, z0, z1)이 뚫린 벽 한 장."""
        xs = sorted({x0, x1, *(v for h in holes for v in h[:2])})
        zs = sorted({z0, z1, *(v for h in holes for v in h[2:])})
        for a, b in zip(xs, xs[1:]):
            for c, e in zip(zs, zs[1:]):
                if not any(h[0] <= a and b <= h[1] and h[2] <= c and e <= h[3] for h in holes):
                    self.sheet(m, a, b, c, e, y, lit=False)
        for h in holes:
            self.tunnel(m, *h, y, y + deep, lit=False)

    def ragged(self, m, x0, x1, z, high, y0, y1, rough=0.02) -> None:
        """삐뚤빼뚤한 가로 띠. 역청을 바른 지붕 끝이나 깨진 슬래브 끝."""
        n = int((x1 - x0) / 0.12) + 2
        x, back = np.linspace(x0, x1, n), np.full(n, y1)
        shake = lambda a: np.convolve(self.r.normal(0, a, n + 4), [0.25, 0.5, 0.25, 0.3, 0.2], "same")[2:-2]
        low, up, face = z + shake(rough), z + high + shake(rough * 0.6), y0 + shake(rough * 0.7)
        self.model.add(m, np.concatenate([np.stack(row, -1) for row in ((x, back, up), (x, face, up), (x, face, low), (x, back, low))]), grid(4, n))

    # ---------- 붙은 것
    def cooler(self, x, z, side) -> None:
        """실외기."""
        self.box("ac", x - 0.4, x + 0.4, -0.40, -0.10, z - 0.28, z + 0.28)
        a = np.arange(16) * math.pi / 8
        rim = [tuple(p) for p in np.stack([x - 0.13 * side + 0.225 * np.cos(a), np.full(16, -0.404), z + 0.225 * np.sin(a)], -1)]
        for i in range(1, 14, 2):
            self.quad("grill", rim[0], rim[i], rim[i + 1], rim[i + 2], lit=False)
        for u in (-0.28, 0.28):
            self.box("steel", x + u - 0.02, x + u + 0.02, -0.42, 0, z - 0.325, z - 0.28)

    def dish(self, x, z, radius, yaw, pitch) -> None:
        """접시 안테나."""
        around_, rings = 20, 5
        a = np.arange(around_) * 2 * np.pi / around_
        t = np.arange(rings)[:, None] / (rings - 1)
        bowl = np.stack([radius * t * np.cos(a), np.repeat(-0.3 * radius * t ** 2, around_, 1), radius * t * np.sin(a)], -1).reshape(-1, 3)
        pose, at = around("z", yaw) @ around("x", pitch), np.array([x, FRONT - 0.42, z])
        i = np.arange(rings * around_).reshape(rings, around_)
        j = np.roll(i, -1, 1)
        self.model.add("dish", bowl @ pose.T + at, np.stack([i[:-1], j[:-1], j[1:], i[1:]], -1).reshape(-1, 4))
        put = lambda *c: tuple(pose @ np.array(c, float) + at)
        self.tube("steel", put(0, -0.02, -radius * 0.95), put(0, -radius * 1.05, -0.06), 0.014)
        self.tube("grill", put(-0.09, -radius * 1.1, -0.05), put(0.09, -radius * 1.1, -0.05), 0.04)
        self.tube("steel", put(0, 0, 0), (x, FRONT, z - 0.25), 0.022)

    # ---------- 큰 부분
    def window(self, a, b, z0, z1) -> None:
        """벽에 난 창 하나와 그 안의 방."""
        r = self.r
        self.switch()
        y, old = 0.075, r.random() < self.plan.kind["old"]
        m, w = ("gray", 0.05) if old else ("pvc", 0.068)
        middle = a + WINDOW * (0.34 if old else r.choice([0.40, 0.47, 0.5]))
        self.frame(m, a + 0.012, b - 0.012, z0 + 0.02, z1 - 0.012, y, w)
        self.box(m, middle - 0.04, middle + 0.04, y - 0.012, y + 0.06, z0 + 0.02, z1 - 0.012)
        if old:
            self.box(m, a + 0.05, middle, y, y + 0.05, z1 - 0.42, z1 - 0.37)
        else:
            self.frame(m, middle + 0.03, b - 0.07, z0 + 0.08, z1 - 0.07, y - 0.008, 0.045, 0.06)
        self.box("steel" if r.random() < 0.35 or old else "pvc", a - 0.035, b + 0.035, -0.055, 0.09, z0 - 0.022, z0 + 0.012)      # 물받이
        self.room("room", a - 0.7, b + 0.7, z0 - 0.6, z1 + 0.4, 0.16, 2.6)
        self.pane(a + 0.05, middle - 0.03, z0 + 0.05, z1 - 0.05, y + 0.03)
        self.pane(middle + 0.03, b - 0.05, z0 + 0.05, z1 - 0.05, y + 0.03)
        left = r.choice(["screen", "curtain0", "blind", "open", "film"], p=[0.42, 0.24, 0.13, 0.06, 0.15])
        right = r.choice(["curtain0", "curtain3", "lace", "blind", "open", "film", "curtain1", "curtain2"], p=[0.25, 0.13, 0.20, 0.15, 0.07, 0.08, 0.08, 0.04])
        for kind, x0, x1 in ((str(left), a + 0.05, middle), (str(right), middle, b - 0.04)):
            if kind == "screen":
                self.sheet(kind, x0, x1, z0 + 0.05, z1 - 0.05, y + 0.045)
            elif kind in ("blind", "film"):
                self.sheet(kind, x0, x1, z0 + 0.05 + (r.uniform(0.2, 0.7) if kind == "blind" else 0), z1 - 0.05, y + 0.09)
            elif kind != "open":
                self.drape(kind, x0, x1, z0 - 0.05, z1, y + 0.17, r.integers(4, 8), 0.028)
        if r.random() < 0.13:
            self.cooler(a + r.choice([-0.05, 1.0]), z0 - 0.42, r.choice([-1, 1]))

    def wall(self, x0, x1, windows) -> None:
        p = self.plan
        vents = [(a + 0.5, a + 0.76, p.top + 0.45, p.top + 0.71) for a in windows] if p.kind["attic"] > 1.2 else []
        self.plate("wall", x0, x1, p.top, p.roof, vents, self.r.normal(0, 0.007), 0.2)
        for h in vents:
            self.sheet("dark", *h, 0.2, lit=False)
        for level in p.levels:
            holes = [(a, a + WINDOW, level - 2.04, level - 0.54) for a in windows]
            self.plate("wall", x0, x1, level - FLOOR, level, holes, self.r.normal(0, 0.007), 0.14)
            for h in holes:
                self.window(*h)
        self.plate("conc", x0, x1, -1, p.levels[-1] - FLOOR, [], -0.03, 0.1)

    def balcony(self, column, x0, x1, level) -> None:
        r = self.r
        self.switch(0.8)
        top, sill, foot = level - 0.10, level - 1.70, level - 2.76
        y = FRONT + r.normal(0, 0.012)
        self.box("conc", x0 + 0.006, x1 - 0.006, y, y + 0.10, foot, sill)
        self.ragged("slab", x0 - 0.03, x1 + 0.03, foot - 0.19, 0.15, y + 0.05, 1.0, 0.012)
        self.ragged("tar", x0, x1, foot - 0.024, 0.016, y + 0.03, 0.6, 0.008)
        self.ragged("tar" if r.random() < 0.6 else "steel", x0, x1, top - 0.005, 0.028, y - 0.025, 0.6, 0.006)
        self.room("inner", x0 + 0.05, x1 - 0.05, foot, level - 0.02, y + 0.12, INNER - y - 0.12)
        door = x0 + r.uniform(0.7, 1.1)
        for a, b, z in ((door, door + 0.72, foot + 0.05), (door + 0.72, door + 1.55, sill - 0.05)):      # 안쪽 문과 창
            self.frame("pvc" if r.random() < 0.7 else "gray", a, b, z, top - 0.28, INNER - 0.07, 0.075, 0.05)
            self.sheet("room", a, b, z, top - 0.28, INNER - 0.02)
        for _ in range(int(r.integers(2, 6))):                                                               # 살림살이
            w = r.uniform(0.12, 0.5)
            x, high, back = r.uniform(x0 + 0.1, x1 - 0.1 - w), r.uniform(0.2, 1.1), r.uniform(FRONT + 0.25, 0.55)
            self.box(str(r.choice(["goods0", "goods1", "goods2", "goods3", "goods3", "goods3", "goods4", "goods6"])), x, x + w, back, back + 0.2, sill - 0.2, sill + high)
        if r.random() < 0.09:                                                                                # 창을 달지 않은 발코니의 빨래
            for _ in range(4):
                w = r.uniform(0.25, 0.5)
                a = r.uniform(x0 + 0.1, x1 - 0.6)
                self.drape(str(r.choice(["curtain0", "curtain1", "curtain3"])), a, a + w, top - r.uniform(0.7, 1.0), top - 0.26, y + 0.35, 2, 0.02, lit=False)
            return
        self.glazing(column, x0, x1, sill, top, y + 0.02)
        if r.random() < 0.05:
            self.dish(r.uniform(x0 + 0.6, x1 - 0.6), sill - 0.3, r.uniform(0.36, 0.5), r.uniform(0.1, 0.7), -0.28)

    def glazing(self, column, x0, x1, z0, z1, y) -> None:
        """발코니에 단 창. 집집마다 모양과 색이 다르다."""
        r = self.r
        kind = str(r.choice(["four", "tee", "gray", "wood", "lace", "red", "blue"], p=[0.36, 0.25, 0.13, 0.08, 0.10, 0.04, 0.04]))
        m = kind if kind in ("wood", "gray", "red", "blue") else "pvc"
        w = 0.075 if m == "pvc" else 0.058
        self.frame(m, x0 + 0.03, x1 - 0.03, z0, z1 - 0.01, y, w, 0.06)
        if m == "pvc":
            self.box("pvc", x0, x1, y - 0.05, y + 0.03, z0 - 0.03, z0 + 0.015)
        xs = np.linspace(x0 + 0.03 + w / 2, x1 - 0.03 - w / 2, 5)
        if kind == "tee":
            xs = np.array([xs[0], xs[0] + 0.92, (xs[0] + xs[-1]) / 2, xs[-1] - 0.92, xs[-1]])
        elif r.random() < 0.35 and m == "pvc":
            xs = np.linspace(xs[0], xs[-1], 6)
        bar = z1 - (0.36 if kind == "tee" else 0.44)
        for u in xs[1:-1]:
            self.box(m, u - w / 2, u + w / 2, y - 0.004, y + 0.055, z0 + w, z1 - w)
        if kind != "four":
            a, b = (xs[1], xs[3]) if kind == "tee" else (xs[0], xs[-1])
            self.box(m, a, b, y, y + 0.05, bar - w / 2, bar + w / 2)
        side = r.choice(["frost", "film", "clear", "curtain0"], p=[0.32, 0.26, 0.24, 0.18])
        middle = "clear" if kind == "tee" else r.choice(["clear", "frost", "curtain0", "curtain1"], p=[0.50, 0.16, 0.22, 0.12])
        gone = r.integers(0, 4) if kind in ("gray", "wood") and r.random() < 0.4 else -1                    # 떨어져 나간 유리
        for n, (a, b) in enumerate(zip(xs, xs[1:])):
            behind = str(side if n in (0, len(xs) - 2) else middle)
            if kind == "four" and column % 5 == 1 and n == 0:
                self.box("pvc", a, b, y + 0.01, y + 0.05, z0, z1 - 0.03)
                continue
            if kind in ("wood", "gray"):
                behind = str(r.choice(["clear", "curtain0", "curtain1", "film", "clear"]))
            if n != gone:
                self.pane(a + 0.02, b - 0.02, z0 + 0.03, z1 - 0.05, y + 0.025)
            if kind == "tee" and 0 < n < 3:
                self.frame("pvc", a + 0.03, b - 0.03, z0 + 0.07, bar - 0.03, y - 0.012, 0.055, 0.05)
            if behind in ("frost", "film"):
                self.sheet(behind, a, b, z0 + 0.04, z1 - 0.05, y + 0.05)
            elif behind in ("curtain0", "curtain1"):
                self.drape(behind, a, b, z0 - 0.1, z1 - 0.05, y + 0.12, r.integers(3, 6), 0.03)
        if kind == "lace":
            self.drape("lace", xs[0], xs[-1], z0 + 0.12, z1 - 0.05, y + 0.14, 14, 0.035)

    def pillars(self) -> None:
        """발코니 사이의 기둥과 발코니 위의 지붕."""
        p, r = self.plan, self.r
        for a, b in p.pillars:
            self.box("plas", a, b, FRONT + 0.09, FRONT + 0.89, -1, p.top + 0.02)
            for level in p.levels:
                self.ragged("tar", a, b, level - 2.80 + r.normal(0, 0.03), 0.022, FRONT + 0.08, 0.2, 0.012)
                self.ragged("slab", a, b, level - 1.72 + r.normal(0, 0.03), 0.03, FRONT + 0.07, 0.2, 0.01)
        for (a, _), (_, b) in zip(p.pillars[::2], p.pillars[1::2]):
            self.box("conc", a, b, FRONT + 0.05, 1.2, -1, p.levels[-1] - FLOOR + 0.14)
            self.ragged("tar", a - 0.05, b + 0.05, p.top + 0.03, 0.09, FRONT - 0.10, 1.2, 0.022)
            self.ragged("tar", a, b, p.top - 0.07, 0.05, FRONT - 0.02, 1.2, 0.02)
            self.plate("wall", a, b, p.top, p.roof - 0.05, [], 0.62, 0.2)
            self.ragged("tar", a, b, p.roof - 0.07, 0.05, 0.56, 1.5, 0.012)
        for x0, x1, _ in p.walls:
            self.ragged("tar", x0 - 0.05, x1 + 0.05, p.roof - 0.01, 0.055, -0.06, 1.5, 0.012)

    def pipe(self, x) -> None:
        """빗물관. 위쪽은 녹슬었고 아래는 토막마다 조금씩 어긋난다."""
        p, r = self.plan, self.r
        self.box("plas", x - 0.3, x + 0.3, FRONT + 0.3, FRONT + 0.4, -1, p.top)
        self.box("wall", x - 0.3, x + 0.3, 0.60, 0.7, p.top, p.roof)
        z = p.top - r.uniform(0, 5)
        for q in np.arange(p.top, z, -1.4):
            self.box("rust", x - 0.1 + r.normal(0, 0.02), x + 0.1, FRONT - 0.02, FRONT + 0.2, q - 1.25, q)
        while z > -1:
            h = r.uniform(1.35, 1.6)
            self.box("steel", x - 0.18 + r.normal(0, 0.006), x + 0.18, FRONT - 0.19 + r.normal(0, 0.006), FRONT + 0.12, z - h + 0.012, z)
            self.box("grill", x - 0.17, x + 0.17, FRONT - 0.18, FRONT + 0.1, z - h, z - h + 0.012)
            z -= h

    def shell(self) -> None:
        """옆면과 뒷면, 지붕과 그 위의 것들."""
        p, r = self.plan, self.r
        w, d, top, flat = p.width, DEPTH, p.roof, p.roof - 0.35
        ends = [[(x, d if (x > 0) == (k in (1, 2)) else 0, z) for k, z in enumerate((-1, -1, top, top))] for x in (0, w)]
        self.model.add("wall", np.array(ends, float).reshape(-1, 3), np.arange(8).reshape(2, 4), side=1.0)
        self.quad("wall", (w, d, -1), (0, d, -1), (0, d, top), (w, d, top), lit=False)
        self.quad("deck", (0, 0.6, flat), (w, 0.6, flat), (w, d, flat), (0, d, flat), lit=False)
        for x0, x1, y0, y1 in ((0, w, d - 0.25, d), (0, 0.25, 0.6, d), (w - 0.25, w, 0.6, d)):
            self.box("slab", x0, x1, y0, y1, top - 0.4, top)
        for x0, x1, y0, y1 in ((-0.04, w + 0.04, d - 0.3, d + 0.05), (-0.04, 0.3, 0, d), (w - 0.3, w + 0.04, 0, d)):
            self.box("tar", x0, x1, y0, y1, top, top + 0.05)
        for x in np.arange(7, w - 5, 14):                                                     # 옥상 계단실
            self.box("conc", x, x + 3.2, 5, 9.5, top - 0.4, top + 2.3)
            self.box("tar", x - 0.15, x + 3.35, 4.85, 9.65, top + 2.3, top + 2.42)
            self.box("dark", x + 1, x + 1.9, 4.97, 5, top - 0.3, top + 1.6)
        for x in np.arange(3, w - 2, 4.6):                                                    # 굴뚝
            y = r.uniform(3, 10)
            self.box("slab", x, x + 0.9, y, y + 0.6, top - 0.4, top + r.uniform(0.5, 1.0))
            if r.random() < 0.5:
                self.box("tar", x - 0.1, x + 1, y - 0.1, y + 0.7, top + 1.0, top + 1.08)
        for _ in range(int(w / 4)):                                                           # 안테나
            x, y, h = r.uniform(1, w - 1), r.uniform(1.5, 10), r.uniform(1.5, 3.6)
            self.tube("grill", (x, y, top - 0.4), (x, y, top + h), 0.022)
            for half, down in ((0.5, 0.1), (0.4, 0.35), (0.3, 0.6)):
                if r.random() < 0.7:
                    self.tube("grill", (x - half, y, top + h - down), (x + half, y, top + h - down), 0.014)

    def build(self) -> dict:
        for wall in self.plan.walls:
            self.wall(*wall)
        for i, (x0, x1) in enumerate(self.plan.bays):
            for level in self.plan.levels:
                self.balcony(i, x0, x1, level)
        self.pillars()
        for x in self.plan.pipes:
            self.pipe(x)
        self.shell()
        for m, items in self.boxes.items():
            self.model.boxes(m, items)
        for m, items in self.tubes.items():
            self.model.tubes(m, items, 6)
        for m, by_lamp in self.quads.items():
            for lamp, items in by_lamp.items():
                self.model.add(m, items, np.arange(4 * len(items)).reshape(-1, 4), lamp=lamp)
        self.model.add("glass", [p[0] for p in self.panes], np.arange(4 * len(self.panes)).reshape(-1, 4), [p[1] for p in self.panes])
        painted = ("wall", "conc", "plas")
        return {(f"{self.plan.name}-{m}" if m in painted else m): v for m, v in self.model.triangles().items()}


def building(kind: str = "pink") -> dict:
    """재질마다 (삼각형, 면 값, None). 벽(wall), 발코니 판(conc), 기둥(plas)에는 facade.py의 그림이 붙는다."""
    return Builder(Plan(kind)).build()
