"""높은 곳에서 내려다보는 동네 (ARCHITECTURE.md D-29): 건물 네 종류를 수백 채 심고 길, 차, 나무, 가로등, 먼 산을 놓는다.

카메라가 (0, 0, 36) 언저리에서 북쪽(+y)을 본다고 보고 앞쪽일수록 촘촘히 채운다.
"""
from __future__ import annotations

import math

import numpy as np

from .building import KINDS, Plan, building
from .engine import LightError
from .shape import Model, grid
from .tree import tree

ROADS = [((-160, 84), (170, 66), 7.5), ((-6, 75), (-2, 420), 6), ((-190, 232), (210, 222), 7), ((-300, 380), (300, 392), 9), ((98, 70), (118, 420), 6), ((-104, 80), (-112, 420), 6)]
"""길마다 (처음, 끝, 너비)."""
NEAR = [("pink", -38, 118, 10), ("brick", 31, 104, -7), ("tower", 76, 150, -14), ("ochre", 4, 186, 3), ("tower", -86, 196, 16), ("brick", -64, 262, 4), ("pink", 74, 250, -6),
        ("tower", 22, 292, 5), ("tower", 47, 300, 5), ("ochre", -24, 330, 0), ("pink", 130, 205, -32), ("brick", -130, 150, 38)]
"""눈에 가까운 건물: (종류, x, y, 돌린 각)."""
TREES = [(3, 11, 0.95), (4, 12.5, 0.8), (5, 9.5, 1.1), (9, 13, 0.7), (12, 10.5, 1.0)]
"""나무마다 (무작위 씨앗, 높이, 벌어짐)."""
CARS, BLOCKS, WOODS = 7, 330, 2600


def waves(x, y, seed: int, octaves: int = 3):
    """부드럽게 굽이치는 값(-1~1). 나무가 모이는 곳과 산 능선에 쓴다."""
    r, out, size = np.random.default_rng(seed).random((64, 64)) * 2 - 1, 0, 1.0
    for _ in range(octaves):
        i, j = np.floor(x).astype(int), np.floor(y).astype(int)
        s, t = (f * f * (3 - 2 * f) for f in (x - i, y - j))
        at = lambda a, b: r[(i + a) % 64, (j + b) % 64]
        out = out + size * ((at(0, 0) * (1 - s) + at(1, 0) * s) * (1 - t) + (at(0, 1) * (1 - s) + at(1, 1) * s) * t)
        x, y, size = x * 2.1 + 5.3, y * 2.1 + 1.7, size * 0.5
    return out


def car(color: int = 0) -> dict:
    """승용차 한 대. 앞이 +x를 본다. color = 0~6."""
    if color not in range(CARS):
        raise LightError(f"color는 0~{CARS - 1}이어야 합니다.", "car")
    model, body = Model(), f"car{color}"
    rows = []
    for x, top, half in zip([-2.15, -2.1, -1.35, -0.75, 0.75, 1.55, 2.1, 2.15], [0.65, 0.88, 0.95, 0.98, 0.98, 0.92, 0.75, 0.55], [0.78, 0.84, 0.87, 0.88, 0.88, 0.87, 0.82, 0.72]):
        rows += [(x, -half, 0.3), (x, -half, top * 0.8), (x, -half * 0.9, top), (x, half * 0.9, top), (x, half, top * 0.8), (x, half, 0.3)]
    model.add(body, rows, np.concatenate([grid(8, 6), [[0, 1, 4, 5], [1, 2, 3, 4], [42, 43, 46, 47], [43, 44, 45, 46]]]))
    rows = []
    for x, top, half in zip([-1.75, -1.05, 0.35, 1.15], [0.94, 1.42, 1.44, 0.96], [0.72, 0.60, 0.60, 0.74]):
        out = half + 0.08 * (1.45 - top)
        rows += [(x, -out, 0.9), (x, -half, top), (x, half, top), (x, out, 0.9)]
    model.add("car_glass", rows, grid(4, 4))
    model.boxes(body, [(-0.35, 0, 1.445, 1.35, 1.16, 0.03)])
    model.boxes("car_tail", [(-2.17, s * 0.62, 0.72, 0.03, 0.26, 0.12) for s in (-1, 1)])
    model.boxes("car_head", [(2.13, s * 0.6, 0.6, 0.05, 0.26, 0.12) for s in (-1, 1)])
    n, angle = 14, np.arange(14) * 2 * np.pi / 14
    for y in (-0.78, 0.78):
        for x in (-1.3, 1.35):
            model.tubes("tire", [((x, y - 0.1, 0.32), (x, y + 0.1, 0.32), 0.32)], n)
            for e in (-0.1, 0.1):
                rim = np.stack([x + 0.32 * np.cos(angle), np.full(n, y + e), 0.32 + 0.32 * np.sin(angle)], -1)
                model.add("tire", np.concatenate([rim, [(x, y + e, 0.32)]]), [(i, (i + 1) % n, n, n) for i in range(n)])
    return model.triangles()


def lamps(model: Model, items) -> list:
    """가로등을 세우고 빛이 나는 자리를 돌려준다. items = [(x, y)]"""
    if len(items):
        model.tubes("pole", [((x, y, 0), (x, y, 8.2), 0.07) for x, y in items], 8)
        model.boxes("lamp", [(x, y - 0.4, 8.2, 0.5, 0.8, 0.12) for x, y in items])
    return [(x, y - 0.5, 7.9) for x, y in items]


def ground(seed: int) -> Model:
    """풀밭, 길과 보도, 먼 산."""
    model = Model()
    model.add("grass", [(-7000, -1500, 0), (7000, -1500, 0), (7000, 7500, 0), (-7000, 7500, 0)], [[0, 1, 2, 3]])
    for m, wider, z in (("concrete", 4, 0.02), ("asphalt", 0, 0.05)):
        strips = []
        for a, b, width in ROADS:
            a, d = np.array(a, float), np.subtract(b, a, dtype=float)
            side = np.array([-d[1], d[0]]) / np.linalg.norm(d) * (width + wider) / 2
            strips += [(*(a - side), z), (*(a + d - side), z), (*(a + d + side), z), (*(a + side), z)]
        model.add(m, strips, np.arange(len(strips)).reshape(-1, 4))
    x, y = np.meshgrid(np.linspace(-7000, 7000, 500), np.linspace(-1, 1, 24))
    ridge = waves(x / 1500 + 9, 0 * x + 3.7, seed, 6) * 120 + 170
    model.add("hill", np.stack([x, 6200 + y * 900, ridge * (1 - y ** 2) - 5], -1), grid(24, 500))
    return model


def town(seed: int = 77) -> tuple[list, list, list]:
    """(모양들, 심을 자리 [(모양 번호, x, y, z, 각, 크기, 무작위 수)], 가로등 자리)."""
    r, names = np.random.default_rng(seed), list(KINDS)
    width = {n: Plan(n).width for n in names}
    first_car, first_tree = len(names), len(names) + CARS
    places, spots = [], []

    def build(name, x, y, turn):
        a = math.radians(turn)
        c, s, half = math.cos(a), math.sin(a), width[name] / 2
        places.append((names.index(name), x - half * c + 6 * s, y - half * s - 6 * c, 0, a, 1, r.random()))
        spots.append((x, y, half, 6.0, a))

    def free(x, y, pad):
        return all(abs((x - u) * math.cos(a) + (y - v) * math.sin(a)) > w + pad or abs(-(x - u) * math.sin(a) + (y - v) * math.cos(a)) > d + pad for u, v, w, d, a in spots)

    for spot in NEAR:
        build(*spot)
    for _ in range(20000):
        if len(spots) >= BLOCKS:
            break
        y = 300 * math.exp(r.uniform(0.05, 2.35))
        x, name = r.uniform(-0.72, 0.72) * y, str(r.choice(names, p=[0.33, 0.22, 0.25, 0.20]))
        turn = r.choice([0, 0, 0, 90, 4, -6]) + r.normal(0, 2) + (8 if x < 0 else -8)
        reach = width[name] / 2 + 9
        if all((x - u) ** 2 + (y - v) ** 2 > (reach + w * 0.6) ** 2 for u, v, w, _, _ in spots):
            build(name, x, y, turn)

    roads = []
    for a, b, w in ROADS:
        a, d = np.array(a, float), np.subtract(b, a, dtype=float)
        long = float(np.linalg.norm(d))
        roads.append((a, d / long, np.array([-d[1], d[0]]) / long, long, w))
    for a, d, side, long, w in roads:                                              # 길가에 세운 차
        u = r.uniform(0, 8)
        while u < long:
            for s in (-1, 1):
                if r.random() < 0.42:
                    p = a + d * u + side * s * (w / 2 - 1.1)
                    places.append((first_car + int(r.integers(CARS)), *p, 0.05, math.atan2(d[1], d[0]) + math.pi * (s > 0), 1, r.random()))
            u += r.uniform(5.2, 9)

    def on_road(x, y):
        for a, d, _, long, w in roads:
            p = np.array([x, y]) - a
            if np.linalg.norm(p - d * np.clip(p @ d, 0, long)) < w / 2 + 4.5:
                return True
        return False

    count = 0
    for _ in range(9000):                                                          # 나무는 무리 지어 선다
        y = 60 * math.exp(r.uniform(0, 3.3))
        x = r.uniform(-0.75, 0.75) * y
        if count < WOODS and free(x, y, 4.0) and not on_road(x, y) and waves(np.array(x / 45), np.array(y / 45), 2) > 0.02:
            places.append((first_tree + int(r.integers(len(TREES))), x, y, 0, r.uniform(0, 6.28), r.uniform(0.5, 0.95), r.random()))
            count += 1

    posts = []
    for i, (a, d, side, long, w) in enumerate(roads[:4]):
        line = a + d * np.arange(12, long, 30)[:, None] + side * (-1 if i == 1 else 1) * (w / 2 + 1.2)
        posts += [tuple(p) for p in line if free(*p, 1.5)]
    land = ground(seed)
    glow = [p for p in lamps(land, posts) if p[1] < 260]                           # 먼 가로등은 보이기만 하고 비추지 않는다
    places.append((first_tree + len(TREES), 0, 0, 0, 0, 1, 0.5))
    return [building(n) for n in names] + [car(k) for k in range(CARS)] + [tree(*t) for t in TREES] + [land.triangles()], places, glow
