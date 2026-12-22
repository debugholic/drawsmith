"""건물 겉면에 붙일 그림 (ARCHITECTURE.md D-29): 타일, 줄눈, 빗물 자국, 금을 메운 자국을 숫자로 그린다.

건물 종류마다 벽(wall), 발코니 판(conc), 기둥(plas) 세 장이고, 가로가 앞면의 x, 세로가 높이 z이다.
처음 쓸 때 한 번 그려 `$DRAW_WORK/light/`에 둔다.
"""
from __future__ import annotations

import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from .building import FLOOR, GABLE, WINDOW, Plan
from .engine import cache

PARTS = ("wall", "conc", "plas")
SCALE = 64          # 1m에 놓는 화소의 수


def ramp(x, a, b):
    """a에서 0, b에서 1로 매끄럽게 오르는 값."""
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


class Canvas:
    """한 장을 그리는 자리. color는 선형 빛의 반사율, high는 겉면의 높낮이."""

    def __init__(self, plan: Plan):
        self.plan = plan
        self.x0, self.x1, self.z0, self.z1 = bounds(plan)[:4]
        self.w, self.h = int((self.x1 - self.x0) * SCALE), int((self.z1 - self.z0) * SCALE)
        self.x = np.broadcast_to((self.x0 + (np.arange(self.w, dtype="f4") + 0.5) / SCALE)[None], (self.h, self.w))
        self.z = np.broadcast_to((self.z1 - (np.arange(self.h, dtype="f4") + 0.5) / SCALE)[:, None], (self.h, self.w))
        self.color, self.high = np.zeros((self.h, self.w, 3), "f4"), np.zeros((self.h, self.w), "f4")

    def col(self, x) -> int:
        return int(round((x - self.x0) * SCALE))

    def row(self, z) -> int:
        return int(round((self.z1 - z) * SCALE))

    def noise(self, cell, octaves=4, wide=1.0, tall=1.0, seed=0, rows=slice(0, None)) -> np.ndarray:
        """얼룩. cell = 가장 큰 얼룩의 크기(m), wide·tall = 가로와 세로로 늘린 정도, rows = 그릴 줄(온 그림의 그 자리와 같다)."""
        r = np.random.default_rng(int(seed) + 1000 * self.plan.kind["seed"])
        first, last, _ = rows.indices(self.h)
        out, a, total = np.zeros((last - first, self.w), "f4"), 1.0, 0.0
        for k in range(octaves):
            c = cell / 2 ** k * SCALE
            g = r.normal(0, 1, (max(2, int(self.h / (c * tall)) + 2), max(2, int(self.w / (c * wide)) + 2))).astype("f4")
            box = (0, first * g.shape[0] / self.h, g.shape[1], last * g.shape[0] / self.h)
            out += a * np.asarray(Image.fromarray(g).resize((self.w, last - first), Image.Resampling.BICUBIC, box))
            total, a = total + a * a, a * 0.6
        out /= total ** 0.5
        return out

    def lay(self, mask, color, where=slice(None)) -> None:
        """mask만큼 color로 덮는다."""
        k = np.asarray(mask, "f4")[..., None]
        self.color[where] = self.color[where] * (1 - k) + np.asarray(color, "f4") * k

    def streaks(self, items, seed) -> np.ndarray:
        """흘러내린 자국. items = [(x, 위쪽 z, 길이, 너비, 세기)]"""
        m = np.zeros((self.h, self.w), "f4")
        for x, z, long, wide, strong in items:
            n, k, u, v = int(long * SCALE), int(wide * SCALE * 3) + 2, self.col(x), self.row(z)
            if v < 0 or v + n >= self.h or u - k < 0 or u + k >= self.w:
                continue
            down, across = np.linspace(0, 1, n)[:, None], np.arange(-k, k)[None] / SCALE
            at = (slice(v, v + n), slice(u - k, u + k))
            m[at] = np.maximum(m[at], strong * (1 - down) ** 1.3 * np.exp(-(across / wide) ** 2) * np.minimum(1, down * 12))
        return m * np.clip(0.75 + 0.45 * self.noise(0.05, 3, 1, 14, seed), 0, 1.4)

    def crack(self, points, wide) -> tuple[tuple, np.ndarray]:
        """꺾은선을 따라 메운 자국. (자리, 덮는 정도). wide = 굵기(화소)."""
        p, pad = np.array([(self.col(x), self.row(z)) for x, z in points], float), int(wide) + 8
        (u0, v0), (u1, v1) = np.maximum(p.min(0) - pad, 0).astype(int), np.minimum(p.max(0) + pad, [self.w, self.h]).astype(int)
        q = np.stack(np.meshgrid(np.arange(u0, u1), np.arange(v0, v1)), -1).astype(float)
        far = np.full(q.shape[:2], 1e9)
        for a, b in zip(p, p[1:]):
            d = b - a
            t = np.clip((q - a) @ d / max(d @ d, 1e-9), 0, 1)
            far = np.minimum(far, np.linalg.norm(q - a - t[..., None] * d, axis=-1))
        return (slice(v0, v1), slice(u0, u1)), np.clip(0.5 - (far - wide / 2) / 5, 0, 1)


def bounds(plan: Plan) -> tuple:
    """그림이 덮는 x0, x1, z0, z1과 옆면 그림이 시작되는 x."""
    return -1.0, plan.width + GABLE + 3, -1.0, plan.roof + 1, plan.width + 1.0


def tiles(c: Canvas) -> None:
    """타일 벽: 타일마다 조금씩 다른 색, 줄눈, 빗물, 층 이음매, 금을 메운 자국."""
    k, levels = c.plan.kind, c.plan.levels
    left, right = 0.0, c.plan.width + GABLE + 2
    wide, tall = k["tile"]
    many = (right - left) / 12.6                                                # 자국의 수를 벽의 너비에 맞춘다
    top = np.zeros(c.h)
    for level in levels:
        top = np.where(c.z[:, 0] < level, level, top)
    down = np.where(top[:, None] > 0, top[:, None] - 0.08 - c.z, 30 - c.z)         # 이음매에서 아래로 잰 거리
    row, floor = np.floor(down / tall).astype(int), np.searchsorted(-np.array(levels), -c.z[:, 0])[:, None]
    u = (c.x + 0.006 * c.noise(1.5, 2, seed=3) - left) / wide
    col = np.floor(u).astype(int)
    fu, fv = u - col, down / tall - row
    r = np.random.default_rng(5)
    table = r.normal(0, 1, 4096).astype("f4")
    pick = lambda a, b, s: table[(a * 73 + b * 179 + s * 911) % 4096]
    upper = (c.z > (levels[k["change"]] if k["change"] else -9))[..., None]
    c.color = np.where(upper, np.float32(k["upper"]), np.float32(k["lower"]))
    v = 1 + 0.035 * pick(col, row + floor * 17, 1) + 0.03 * pick(col // 6, row + floor * 17, 2) + 0.035 * pick(col // 30, floor, 3)
    v += 0.04 * c.noise(2.5, 4, seed=11) + 0.018 * c.noise(0.12, 3, seed=12)
    warm = pick(col, row, 4)
    c.color *= np.stack([v * (1 + 0.012 * warm), v, v * (1 - 0.02 * warm)], -1).astype("f4")
    # 줄눈: 세로는 가늘고 가로는 갈색으로 굵게, 자리마다 진하기가 다르다
    gu, gv = (np.exp(-((np.minimum(f, 1 - f) * size) / thick) ** 2) for f, size, thick in ((fu, wide, 0.0062), (fv, tall, 0.0085)))
    c.lay(gu * np.clip(0.62 + 0.3 * c.noise(0.8, 4, seed=21), 0.1, 1) * 0.9, np.where(upper, np.float32([0.135, 0.085, 0.07]), np.float32([0.20, 0.155, 0.12])))
    c.lay(gv * np.clip(0.62 + 0.33 * c.noise(0.9, 4, 3, 0.3, seed=22), 0.1, 1) * 0.95, np.where(upper, np.float32([0.13, 0.075, 0.055]), np.float32([0.20, 0.125, 0.08])))
    c.high = -np.maximum(gu * 0.7, gv).astype("f4")

    windows = [(a, a + WINDOW, z - 2.04) for z in levels for _, _, w in c.plan.walls for a in w]
    marks = []
    for x0, x1, z in windows:
        marks += [(x + r.normal(0, 0.03), z - 0.02, r.uniform(0.5, 1.4), r.uniform(0.03, 0.08), r.uniform(0.3, 0.7)) for x in (x0 - 0.03, x1 + 0.03)]
        marks += [(r.uniform(x0, x1), z - 0.02, r.uniform(0.2, 0.8), r.uniform(0.02, 0.06), r.uniform(0.05, 0.28)) for _ in range(5)]
    for z in levels:
        marks += [(r.uniform(left, right), z - 0.1, r.uniform(0.15, 1.4), r.uniform(0.015, 0.09), r.uniform(0.03, 0.22)) for _ in range(int(26 * many))]
    c.lay(np.clip(c.streaks(marks, 31), 0, 0.7), [0.20, 0.165, 0.13])
    c.lay(0.42 * ramp(c.noise(1.6, 5, 0.7, 2.2, seed=33), 0.3, 2.3), [0.22, 0.19, 0.15])
    for n, z in enumerate(levels):
        seam(c, n, z, left, right, many, r)

    coarse, fine, sway = c.noise(0.35, 5, seed=81), c.noise(0.09, 3, seed=82), 0.012 * c.noise(1.2, 3, seed=83)
    r2 = np.random.default_rng(k["seed"])
    joints = [(x, 0.03 + 0.08 * (r2.random() < 0.45)) for a, b, w in c.plan.walls for x in [a + 0.04, b - 0.03] + ([(a + b) / 2] if len(w) == 4 else [])]
    for x, half in joints + [(c.plan.width + 1 + GABLE / 2, 0.08)]:                 # 세로 이음매를 시멘트로 메운 띠
        at = (slice(None), slice(max(0, c.col(x - 0.35)), max(0, c.col(x + 0.35))))
        m = ramp(half * (1 + 0.28 * coarse[at]) - abs(c.x[at] - x + sway[at]), 0, 0.012)
        c.lay(m, np.float32([0.40, 0.385, 0.355]) * (1 + 0.12 * fine[at] + 0.07 * coarse[at])[..., None], at)
        c.high[at] = np.where(m > 0.5, 0.9 + 0.8 * fine[at], c.high[at])
    for x0, x1, z in windows:                                                      # 창 모서리에서 뻗은 금
        if r.random() >= 0.62:
            continue
        side = r.choice([-1, 1])
        points = [np.array([x0 if side < 0 else x1, z - 0.05])]
        for _ in range(int(r.integers(4, 9))):
            points.append(points[-1] + [(-side if r.random() < 0.8 else side) * r.uniform(0.05, 0.17), -r.uniform(0.05, 0.16)])
        at, m = c.crack(points, int(r.integers(5, 13)) * SCALE / 100)
        m = ramp(m + 0.13 * fine[at], 0.35, 0.6)
        c.lay(m, np.float32([0.43, 0.41, 0.38]) * (1 + 0.08 * fine[at])[..., None], at)
        c.high[at] = np.where(m > 0.5, 0.9 + 0.6 * fine[at], c.high[at])


def seam(c: Canvas, n, z, left, right, many, r) -> None:
    """층 이음매: 붉은 띠 두 줄과 사이를 메운 시멘트. 군데군데 떨어져 있다."""
    at = slice(max(0, c.row(z + 0.35)), c.row(z - 0.35))
    q = c.z[at] - z + 0.012 * c.noise(0.5, 3, seed=50 + n, rows=at)
    left_on = ramp(c.noise(0.7, 3, 3, 1, seed=60 + n, rows=at), -1.5, -1.1)
    ragged = c.noise(0.12, 3, seed=70 + n, rows=at)
    c.lay(ramp(0.085 - abs(q), 0, 0.01), [0.42, 0.27, 0.18], at)
    for middle, color, half in ((0.060, [0.30, 0.075, 0.035], 0.022), (-0.055, [0.27, 0.075, 0.04], 0.024)):
        m = ramp(half * (1 + 0.28 * ragged) - abs(q - middle), 0, 0.008) * left_on
        c.lay(m, color, at)
        c.high[at] -= m * 1.2
    for _ in range(r.integers(1, 4) * max(1, int(many * 0.7))):                      # 시멘트로 덧바른 구간
        x, half, e = r.uniform(left, right), r.uniform(0.5, 1.8), c.noise(0.3, 4, seed=int(r.integers(1e6)), rows=at)
        m = ramp(half - abs(c.x[at] - x) + 0.12 * e, 0, 0.05) * ramp(0.10 + 0.035 * e - abs(q), 0, 0.015)
        c.lay(m, np.float32([0.40, 0.385, 0.36]) * (1 + 0.09 * e[..., None]), at)
        c.high[at] = np.maximum(c.high[at], m * (1 + 0.5 * e))


def panels(c: Canvas) -> None:
    """발코니 판: 판마다 다른 시멘트 빛, 도드라진 아랫단, 검은 물때, 녹물."""
    coarse, fine, middle = c.noise(1.1, 5, seed=101), c.noise(0.10, 4, seed=102), c.noise(0.35, 5, seed=103)
    c.color = np.float32(c.plan.kind["panel"]) * (1 + 0.06 * coarse + 0.05 * fine + 0.05 * middle)[..., None]
    c.high, r, pick, dark, pale = 0.25 * fine, np.random.default_rng(9), np.random.default_rng(c.plan.kind["seed"] + 1), [], []
    for x0, x1 in c.plan.bays:
        for level in c.plan.levels:
            z0, z1, kind = level - 2.76, level - 1.70, pick.choice(["raw", "peel", "plaster"], p=[0.86, 0.08, 0.06])
            at = (slice(max(0, c.row(z1)), min(c.h, c.row(z0))), slice(max(0, c.col(x0)), min(c.w, c.col(x1))))
            size, long, high = (at[0].stop - at[0].start, at[1].stop - at[1].start), x1 - x0, z1 - z0
            z = np.broadcast_to(np.linspace(high, 0, size[0])[:, None], size)
            x = np.broadcast_to(np.linspace(0, long, size[1])[None], size)
            light, hue = r.normal(0, 0.085), r.normal(0, 0.022)
            c.color[at] *= np.float32([1 + light + hue, 1 + light, 1 + light - hue * 1.5])
            if kind == "plaster":
                c.color[at] = np.float32([0.60, 0.56, 0.49]) * (1 + 0.03 * fine[at] + 0.03 * coarse[at])[..., None]
            else:
                if kind == "peel":
                    c.lay(0.85 * ramp(middle[at] + 0.5 * fine[at] + 0.6 * (z / high - 0.5), -0.1, 0.35), [0.52, 0.51, 0.46], at)
                end = np.minimum(x, long - x)
                step = z - np.where(end < 0.62, np.clip(0.30 - (0.62 - end) * 0.55, 0.14, 0.30), 0.30)       # 도드라진 아랫단의 선
                c.lay(0.42 * np.exp(-(step / 0.014) ** 2), [0.13, 0.12, 0.10], at)
                c.lay(0.34 * np.exp(-((step + 0.03) / 0.02) ** 2), [0.55, 0.53, 0.48], at)
                c.high[at] += 2.2 * ramp(-step, -0.012, 0.012)
                c.color[at] *= (1 - 0.05 * ramp(-step, 0, 0.02))[..., None].astype("f4")
            dark += [(r.uniform(x0 + 0.03, x1 - 0.03), z1 - 0.01, r.uniform(0.15, 1.0), r.uniform(0.015, 0.10), r.uniform(0.08, 0.55)) for _ in range(26)]
            pale += [(r.uniform(x0 + 0.03, x1 - 0.03), z1 - r.uniform(0, 0.3), r.uniform(0.3, 0.8), r.uniform(0.01, 0.05), r.uniform(0.05, 0.25)) for _ in range(7)]
            rim = np.minimum(np.minimum(x, long - x), np.minimum(z, high - z))
            c.lay(0.45 * np.exp(-(rim / (0.022 * (1 + 0.4 * fine[at].clip(-1, 2)))) ** 1.2), [0.12, 0.105, 0.085], at)
            for _ in range(r.integers(0, 4)):                                       # 녹물
                u, v = r.uniform(0.1, long - 0.1), r.uniform(0.05, high - 0.1)
                m = np.exp(-((x - u) / 0.012) ** 2) * ramp(v - z, -0.01, 0.0) * np.exp(-np.maximum(v - z, 0) / 0.05)
                c.lay(0.75 * m, [0.20, 0.085, 0.035], at)
    c.lay(np.clip(c.streaks(dark, 111), 0, 0.6), [0.16, 0.145, 0.12])
    c.lay(np.clip(c.streaks(pale, 112), 0, 0.5), [0.55, 0.53, 0.48])
    c.lay(0.33 * ramp(c.noise(0.8, 5, 0.8, 1.5, seed=113), 0.6, 2.2), [0.19, 0.175, 0.145])


def plaster(c: Canvas) -> None:
    """기둥: 물때가 앉고 군데군데 덧바르거나 벗겨진 미장."""
    fine, stain = c.noise(0.08, 4, seed=202), c.noise(0.4, 5, 0.5, 3, seed=203)
    c.color = np.float32(c.plan.kind["pillar"]) * (1 + 0.06 * c.noise(0.9, 5, 0.6, 2, seed=201) + 0.04 * fine)[..., None]
    c.lay(0.75 * ramp(stain, 0, 1.6), [0.25, 0.22, 0.17])
    c.lay(0.6 * ramp(c.noise(0.5, 5, 0.6, 1.5, seed=204) + 0.3 * fine, 0.55, 0.85), [0.40, 0.385, 0.35])
    c.lay(0.7 * ramp(c.noise(0.35, 5, 0.6, 1.5, seed=205) + 0.25 * fine, 1.35, 1.6), [0.62, 0.58, 0.47])
    c.high = 0.6 * fine + ramp(stain, 0.3, 1)


def draw(name: str, part: str) -> tuple[np.ndarray, np.ndarray]:
    """그림 한 장: (sRGB 색 8비트, 높낮이 8비트)."""
    c = Canvas(Plan(name))
    {"wall": tiles, "conc": panels, "plas": plaster}[part](c)
    v = np.clip(c.color, 0.01, 0.9)
    return np.uint8((1.055 * v ** (1 / 2.4) - 0.055) * 255), np.uint8(np.clip(c.high * 40 + 100, 0, 255))


def kept(names) -> dict[str, tuple]:
    """재질 이름(예: pink-wall) → (색, 높낮이, 덮는 자리). 없는 것만 그려 남긴다."""
    here = Path(__file__)
    mark = hashlib.sha1(str(SCALE).encode() + b"".join(here.with_name(f).read_bytes() for f in ("facade.py", "building.py"))).hexdigest()[:10]
    jobs = [(n, p) for n in names for p in PARTS]

    def one(job):
        file = cache() / f"facade-{mark}-{job[0]}-{job[1]}.png"
        if not file.exists():
            color, high = draw(*job)
            part = file.with_suffix(f".{os.getpid()}.part")
            Image.fromarray(np.dstack([color, high]), "RGBA").save(part, "PNG", compress_level=1)
            os.replace(part, file)
        return np.array(Image.open(file))

    with ThreadPoolExecutor(min(3, os.cpu_count() or 1)) as pool:
        done = list(pool.map(one, jobs))
    return {f"{n}-{p}": (np.ascontiguousarray(a[..., :3]), np.ascontiguousarray(a[..., 3]), bounds(Plan(n))) for (n, p), a in zip(jobs, done)}
