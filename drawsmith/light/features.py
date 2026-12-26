"""얼굴의 이목구비를 붓으로 그린다 (ARCHITECTURE.md D-48). 손질 파일의 `features`가 이것을 부른다.

자리는 손으로 적지 않는다. 눈꺼풀이 벌어진 모양은 눈알이 보이는 화소에서, 홍채는 눈알이 보는 쪽에서, 눈썹과 코와 입은 얼굴의 기준점 68개에서 읽는다.
그래서 돌리거나 숙인 얼굴에도 그대로 맞는다. 정하는 것은 색과 굵기뿐이다. 색은 그 자리 살의 밝기에 맞춰 어두워지므로 그늘 속의 눈이 혼자 희게 뜨지 않는다.
선으로 두르지 않는다. 눈꺼풀도 입술 사이도 굵기가 바뀌는 어두운 면이다.
"""
from __future__ import annotations

import numpy as np

from . import body, brush
from .image import blur
from .touch import cover, curve
from .wash import pressed

LOOK = {"white": [214, 186, 170], "iris": [[58, 38, 30], [156, 104, 62]], "dark": [36, 20, 20], "lid": [112, 58, 48], "brow": [66, 40, 34], "upper": [140, 56, 50], "lower": [196, 92, 74],
        "shine": [255, 236, 208], "warm": [176, 88, 72], "from": [-0.6, -0.8], "thick": 1.0, "line": 1.0, "full": 0.0, "lashes": 1.0, "nose": 1.0, "again": 0.5, "soft": 1.0, "strength": 1.0}
"""white 흰자, iris [위쪽, 아래쪽], dark 눈동자와 윗눈꺼풀의 어둠, lid 쌍꺼풀과 아랫눈꺼풀의 그늘, brow 눈썹, upper·lower 두 입술, shine 비친 빛, warm 눈구석과 콧구멍 둘레의 붉은 기,
from = 빛이 오는 쪽(그림의 오른쪽, 아래), thick = 눈썹의 굵기, line = 윗눈꺼풀을 따라가는 그늘의 굵기, full = 입술의 두께를 더하는 몫, lashes·nose = 속눈썹과 코의 세기, again = 다 그린 뒤 살의 붓을 한 번 더 지나가게 해 붓자국을 잇는 몫(눈은 거의 그대로 둔다), soft = 가장자리의 무름, strength = 모두의 세기."""
BRIGHT = 0.78                                    # 색들을 고른 살의 밝기. 이보다 어두운 살 위에서는 그만큼 눌러 칠한다


def placing(scene, t: dict):
    """세워 지은 얼굴의 자리(m) → 장면의 자리. 자세(posed)와 놓은 자리를 함께 따른다."""
    r, move = scene.place(t)
    lean = t.get("posed", {"turn": np.eye(3), "move": [0, 0, 0]})
    turn, by = np.array(lean["turn"], float), np.array(lean["move"], float)
    return lambda p: (np.asarray(p, float) @ turn.T + by) @ r.T + move


def seen(scene, p: np.ndarray, part=(0, 0, 1, 1)) -> np.ndarray:
    """장면의 자리(m) → 그림의 자리(part의 0~1)."""
    eye = np.asarray(p, float) - scene.at
    d, s, v = np.linalg.solve(np.stack([scene.corner, scene.across, scene.down], 1), eye.reshape(-1, 3).T)
    q = np.stack([(s / d - part[0]) / (part[2] - part[0]), (v / d - part[1]) / (part[3] - part[1])], -1)
    return q.reshape(*eye.shape[:-1], 2)


def spots(scene, part) -> dict | None:
    """얼굴의 기준점과 눈알이 그림에서 놓인 자리(그림의 0~1). 기준점과 눈이 적힌 얼굴이 하나일 때만."""
    found = [(i, t) for i, t in enumerate(scene.d["things"]) if t["use"] == "mesh" and len(t.get("marks", [])) == 68 and len(t.get("eyes", [])) == 2]
    if len(found) != 1:
        return None
    i, t = found[0]
    size = t.get("unit", 0.24)
    put = placing(scene, t)
    p = put(body.turned(np.asarray(scene.mesh(t["file"])["vertices"], float))[t["marks"]] * size)
    a, b = np.radians(t.get("gaze", [0, 0]))
    go = np.array([np.sin(a) * np.cos(b), -np.cos(a) * np.cos(b), -np.sin(b)])
    side = np.cross(go, [0, 0, 1.0])
    side /= np.linalg.norm(side)
    up, turn = np.cross(side, go), np.linspace(0, 2 * np.pi, 33)[:-1]
    rings = []
    for c, r in body.eyes_of(t, size, f"things[{i}].eyes"):
        c, r = np.asarray(c) / 100, r / 100
        wide = r * 0.376 * (t.get("iris") or {}).get("size", 1)
        rim = c + go * np.sqrt(r * r - wide * wide) + (np.cos(turn)[:, None] * side + np.sin(turn)[:, None] * up) * wide
        rings.append(np.concatenate([rim, [c + go * r]]))
    return {"skin": t.get("material", "skin"), "marks": np.float32(seen(scene, p, part)), "rings": np.float32([seen(scene, put(q), part) for q in rings])}


class Hand:
    """이 그림 위에 면을 얹는 손. 자리와 무름은 모두 화소."""

    def __init__(self, img: np.ndarray):
        self.img, self.clip, self.much, self.dim, self.soft = img, None, 1.0, 1.0, 1.0

    def spot(self, shape, soft: float):
        q, soft = np.asarray(shape, float), soft * self.soft
        h, w = self.img.shape[:2]
        pad = 3 * soft + 3
        x0, y0 = np.clip(np.floor(q.min(0) - pad).astype(int), 0, [w, h])
        x1, y1 = np.clip(np.ceil(q.max(0) + pad).astype(int), 0, [w, h])
        if x1 - x0 < 2 or y1 - y0 < 2:
            return None, None
        box = slice(y0, y1), slice(x0, x1)
        m = cover((y1 - y0, x1 - x0), q - [x0, y0], soft)
        return box, (m if self.clip is None else m * self.clip[box])[..., None]

    def fill(self, shape, color, much: float = 1.0, soft: float = 1.0, lit: bool = True) -> None:
        """색 한 겹. lit = 그 자리 살의 밝기만큼 눌러 칠한다."""
        box, m = self.spot(shape, soft)
        if box:
            c = np.float32(color) / 255 * (self.dim if lit else 1)
            self.img[box] += (np.minimum(c, 1) - self.img[box]) * m * min(much * self.much, 1)

    def round(self, points, *a, **kw) -> None:
        p = np.asarray(points, float)
        self.fill(curve(np.concatenate([p, p[:1]]), 1.0), *a, **kw)

    def shade(self, points, by, much: float = 1.0, soft: float = 3.0) -> None:
        """밑의 붓자국을 남기고 어둡게만 누른다."""
        p = np.asarray(points, float)
        box, m = self.spot(curve(np.concatenate([p, p[:1]]), 1.0), soft)
        if box:
            self.img[box] *= 1 + (np.float32(by) - 1) * m * min(much * self.much, 1)

    def hair(self, points, wide: float, color, much: float) -> None:
        self.fill(pressed(curve(points, 0.7), wide, 0.25), color, much, 0.35)


def band(line: np.ndarray, up, down) -> np.ndarray:
    """줄을 따라 위로 up, 아래로 down만큼 두꺼운 면."""
    z = np.zeros(len(line))
    return np.concatenate([line - np.stack([z, z + up], 1), (line + np.stack([z, z + down], 1))[::-1]])


def lids(on: np.ndarray, ring: np.ndarray, inner: float) -> tuple[np.ndarray, np.ndarray] | None:
    """눈알이 보이는 화소에서 읽은 (윗눈꺼풀, 아랫눈꺼풀). 안쪽 눈구석에서 눈꼬리로 11점씩."""
    mid, r = ring[:-1].mean(0), float(np.ptp(ring[:-1], axis=0).max()) / 2
    h, w = on.shape
    x0, y0 = np.clip((mid - [5 * r, 3 * r]).astype(int), 0, [w, h])
    x1, y1 = np.clip((mid + [5 * r, 3 * r]).astype(int), 0, [w, h])
    m = on[y0:y1, x0:x1] > 0.5
    cols = np.flatnonzero(m.sum(0) > 1)
    if len(cols) < 6:
        return None
    runs = np.split(cols, np.flatnonzero(np.diff(cols) > 2) + 1)
    cols = max(runs, key=len)                                          # 눈구석 밖에 떨어진 점은 버린다
    if len(cols) < 6:
        return None
    top = np.array([np.flatnonzero(m[:, x])[0] for x in cols], float)
    low = np.array([np.flatnonzero(m[:, x])[-1] + 1 for x in cols], float)
    u, at = np.linspace(-1, 1, len(cols)), np.linspace(-1, 1, 11)
    x = np.interp(at, u, cols + x0 + 0.5)
    t, b = (np.stack([x, np.polyval(np.polyfit(u, v, 4), at) + y0], 1) for v in (top, low))
    for i in (0, -1):
        t[i] = b[i] = (t[i] + b[i]) / 2
    return (t[::-1], b[::-1]) if abs(x[0] - inner) > abs(x[-1] - inner) else (t, b)


def eye(hand: Hand, top, low, ring, look: dict, skin) -> None:
    rim, pupil = ring[:-1], ring[-1]
    c = rim.mean(0)
    s = float(np.linalg.norm(rim - c, axis=1).mean()) / 17                # 홍채의 반지름을 17로 보는 자
    R, d = 17 * s, float(np.sign(top[-1, 0] - top[0, 0]))
    here = np.concatenate([top, low[::-1]])
    lx, ly = look["from"]
    grow = np.concatenate([top - [0, 3 * s], (low + [0, 3 * s])[::-1]])
    grow = c + (grow - grow.mean(0)) * [1.22, 1.05] + (grow.mean(0) - c)
    hand.fill(grow, skin, 0.7, 2.5 * s, lit=False)                         # 눈꺼풀 틈에 낀 어둠을 살빛으로 덮고 시작한다
    hand.clip = cover(hand.img.shape[:2], here, 0.8 * s)
    white = np.float32(look["white"])
    hand.fill(here, white, 1, 0.8 * s)
    hand.fill(np.concatenate([top, (top * 0.6 + low * 0.4)[::-1]]), white * 0.6, 0.6, 3 * s)
    for a, much in ((-1, 0.6), (1, 0.6)):                                 # 눈알이 둥글게 돌아가며 어두워지는 양 끝과, 빛 받는 쪽
        f = 1.13 if a * lx > 0 else 0.98
        hand.round([(c[0] + a * R * 2.1, c[1]), (c[0] + a * R, c[1] - R * 0.2), (c[0] + a * R * 0.95, c[1] + R * 0.8), (c[0] + a * R * 1.6, c[1] + R * 0.8)], white * f, much, 3 * s)
    e = top[0]
    hand.round([(e[0] - d * s, e[1] - 2 * s), (e[0] + d * 7 * s, e[1] - s), (e[0] + d * 7 * s, e[1] + 5 * s), (e[0], e[1] + 4 * s)], look["warm"], 0.7, 1.8 * s)
    ringed = lambda g: c + (rim - c) * g
    up, down = np.float32(look["iris"][0]), np.float32(look["iris"][1])
    hand.fill(ringed(1.05), up * 0.55, 0.9, 1.8 * s)
    hand.fill(ringed(0.90), up, 1, 1.8 * s)
    hand.round([(c[0] - lx * R * a, c[1] + R * b) for a, b in ((-0.75, 0.42), (0.0, 0.34), (0.6, 0.12), (0.82, 0.30), (0.48, 0.76), (-0.1, 0.84), (-0.6, 0.68))], down * 0.85, 0.95, 1.8 * s)     # 빛은 들어온 반대쪽 아래에 고인다
    hand.round([(c[0] - lx * R * a, c[1] + R * b) for a, b in ((0.1, 0.5), (0.62, 0.30), (0.62, 0.58), (0.15, 0.72))], np.minimum(down * 1.35, 255), 0.8, 1.3 * s)
    hand.fill(pupil + (rim - c) * 0.40, np.float32(look["dark"]) * 0.3, 1, 1.3 * s)
    dark = np.float32(look["dark"])
    hand.fill(np.concatenate([top, (top * 0.72 + low * 0.28)[::-1]]), dark, 0.62, 3 * s)                 # 윗눈꺼풀이 드리운 그늘
    g = c + np.array([lx * 0.55, ly * 0.42]) * R
    hand.round([g + np.array(v) * R for v in ((-0.14, -0.02), (0.06, -0.13), (0.15, 0.08), (-0.05, 0.15))], look["shine"], 0.9, 0.9 * s, lit=False)
    hand.clip = None
    aside = np.clip((np.linalg.norm(top[-1] - top[0]) / s - 45) / 20, 0, 1)                  # 돌아가 좁아진 눈의 속눈썹은 눈에 묻힌다
    t = np.linspace(0, 1, len(top))
    thick = np.interp(t, [0, 0.3, 0.75, 1], [0.4, 1.7, 3.2, 1.3]) * s * look["line"]
    tail = top[-1] + [d * 4 * s, -1.4 * s]
    hand.fill(np.concatenate([top + [0, 1.4 * s], [tail], (top - np.stack([0 * t, thick * 1.7], 1))[::-1]]), look["lid"], 0.5, 2.6 * s)
    hand.fill(np.concatenate([top[1:] + [0, s], [tail] if aside else top[-1:], (top - np.stack([0 * t, thick], 1))[1:][::-1]]), dark, 0.85, 1.5 * s)
    hand.fill(band(low[2:-1], 0, 2.6 * s), np.minimum(white * [1.1, 0.95, 0.85], 255), 0.35, 1.6 * s)
    hand.fill(np.concatenate([low[5:] + [0, s], [low[-1] + [d * 3 * s, s]], (low[5:] + [0, 4 * s])[::-1]]), look["lid"], 0.45, 2 * s)
    fold = top - np.stack([0 * t, np.interp(t, [0, 0.25, 0.7, 1], [2.5, 7, 9.5, 8]) * s], 1)
    hand.fill(band(fold[1:], np.interp(t, [0, 0.5, 1], [0.6, 2.0, 0.8])[1:] * s, 0), look["lid"], 0.42, 2.2 * s)
    for u, long, a in ((0.80, 5, -0.62), (0.90, 7, -0.46), (0.99, 7, -0.24)) if look["lashes"] else ():
        b = np.array([np.interp(u, t, top[:, 0]), np.interp(u, t, top[:, 1])])
        v = np.array([d * np.cos(a), np.sin(a)]) * long * s * 1.15
        hand.hair([b, b + v * 0.55 + [0, 1.2 * s], b + v], 1.6 * s, dark, 0.7 * look["lashes"] * aside)


def brow(hand: Hand, line: np.ndarray, s: float, look: dict, rng) -> None:
    """눈썹. line = 안쪽에서 꼬리로 다섯 점. 덩어리 하나를 놓고 올은 가장자리에서만 보인다."""
    go = np.diff(line[:, 0])
    turn = np.flatnonzero(go * np.sign(go[1]) < 1.5 * s)                    # 얼굴의 가장자리 너머로 돌아간 꼬리는 긋지 않는다
    line = line[: max(turn[turn > 1].min() + 1, 3)] if (turn > 1).any() else line
    p = curve(line + np.array([[0, 5], [0, 8], [0, 10], [0, 9], [0, 8]])[: len(line)] * s, 1.0)
    t = np.linspace(0, 1, len(p))
    h = np.interp(t, [0, 0.12, 0.55, 1], [0.55, 1, 0.85, 0.12]) * 14 * s * look["thick"]
    full = band(p, h * 0.55, h * 0.45)
    color = np.float32(look["brow"])
    hand.fill(full, color * 1.35, 0.6, 3 * s)
    i, n = int(len(p) * 0.16), len(p)
    hand.fill(band(p[i:], h[i:] * 0.5, h[i:] * 0.4), color * 0.85, 0.55, 2.2 * s)
    for _ in range(int(90 * look["thick"])):
        u = rng.beta(1.05, 1.15)
        j = int(u * (n - 1))
        b = p[j] + [0, h[j] * (0.45 - rng.random())]
        g = p[min(j + 5, n - 1)] - p[max(j - 5, 0)]
        g = g / max(np.hypot(*g), 1e-6) + [0, -np.interp(u, [0, 0.3, 1], [0.45, 0.25, -0.10]) * rng.uniform(0.5, 1.2)]
        long = rng.uniform(5, 10) * s
        hand.hair([b, b + g * long * 0.5, b + g * long + [0, rng.uniform(0, 1.4) * s]], rng.uniform(0.7, 1.3) * s, color * 0.75, rng.uniform(0.35, 0.75) * np.interp(u, [0, 0.15], [0.5, 1]))


def nose(hand: Hand, p: np.ndarray, s: float, look: dict) -> None:
    """콧방울 밑의 그늘, 콧구멍, 코끝과 콧등의 빛. p = 기준점 27~35."""
    top, tip, right, under, left = p[1], p[3], p[4], p[6], p[8]
    much, dark = look["nose"], np.float32(look["dark"])
    near = left if abs(left[0] - tip[0]) > abs(right[0] - tip[0]) else right               # 이쪽에서 더 보이는 콧방울
    far = right if near is left else left
    a = float(np.sign(near[0] - far[0])) or 1.0
    at = lambda q, x, y: (q[0] + a * x * s, q[1] + y * s)
    hand.shade([at(far, -1, -7), at(under, -3, -8), at(under, 8, -9), at(near, 3, -9), at(near, -1, -1), at(under, 4, 1), at(far, 2, -1)], (0.76, 0.58, 0.54), 0.5 * much, 3 * s)
    for a_, b_, much_ in ((under * 0.45 + near * 0.55, 1.0, 0.7), (under * 0.4 + far * 0.6, 0.6, 0.5)):          # 콧구멍은 코 밑 가운데와 콧방울 사이에서 조금 위다
        c = a_ - [0, 7 * s]
        hand.round([(c[0] + b_ * x * s, c[1] + y * s) for x, y in ((-7, 1), (-2, -3), (5, -2), (8, 1.5), (1, 2.5))], dark * 1.5, much_ * much, 1.6 * s)
    hand.shade([at(near, 1, -26), at(near, 9, -20), at(near, 13, -9), at(near, 8, -1), at(near, 1, 1), at(near, 5, -9), at(near, 3, -18)], (0.84, 0.70, 0.66), 0.5 * much, 3.2 * s)
    warm = (np.float32(look["shine"]) + np.float32(look["white"])) / 2
    hand.round([at(tip, -5, -6), at(tip, 2, -9), at(tip, 5, -1), at(tip, -1, 4)], warm, 0.4 * much, 3.2 * s)
    hand.round([at(top, 1, -14), at(top, 5, -12), at(tip, 9, -16), at(tip, 3, -10), at(top, -1, 14)], warm, 0.25 * much, 3.4 * s)


def mouth(hand: Hand, p: np.ndarray, s: float, look: dict) -> None:
    """두 입술. p = 기준점 48~67. 윗입술은 그늘, 아랫입술은 빛이고, 그 사이는 가운데와 입꼬리에서 굵어지는 어둠이다."""
    out, inner, dark = p[:12].copy(), p[12:], np.float32(look["dark"])
    seam = curve([out[0], (inner[1] + inner[7]) / 2, (inner[2] + inner[6]) / 2 + [0, 0.8 * s], (inner[3] + inner[5]) / 2, out[6]], 1.0)
    level = np.interp(out[:, 0], *(seam[np.argsort(seam[:, 0])].T))
    full = np.where(np.arange(12) < 7, 0.72, 0.70) + look["full"]
    out[:, 1] = level + (out[:, 1] - level) * full
    mid, wide = (out[0] + out[6]) / 2, float(np.linalg.norm(out[6] - out[0]))
    top, low = curve(out[:7], 1.0), curve(np.concatenate([out[6:], out[:1]]), 1.0)
    hand.fill(np.concatenate([top, seam[::-1]]), look["upper"], 0.55, 2.4 * s)
    hand.fill(np.concatenate([low, seam]), look["lower"], 0.48, 2.8 * s)
    base = out[9, 1]
    lx = look["from"][0]
    warm = np.float32(look["lower"]) * 0.45 + np.float32(look["shine"]) * 0.55
    hand.round([(mid[0] + wide * (x + lx * 0.12), base + y * s) for x, y in ((-0.17, -8), (0.05, -10), (0.17, -7), (0.02, -4), (-0.13, -5))], warm, 0.5, 2.2 * s)
    t = np.linspace(0, 1, len(seam))
    h = np.interp(t, [0, 0.1, 0.35, 0.5, 0.65, 0.9, 1], [0.3, 1.3, 1.0, 1.9, 1.0, 1.2, 0.2]) * s
    hand.fill(band(seam, h * 0.6, h * 0.6), dark * 1.4, 0.85, 1.2 * s)
    hand.shade([(mid[0] + wide * x, base + y * s) for x, y in ((-0.26, 2), (0, 4), (0.28, 1), (0.2, 8), (-0.1, 9))], (0.84, 0.70, 0.66), 0.6, 3 * s)


def draw(img: np.ndarray, at: dict, on: np.ndarray, look: dict, seed: int = 1, skin: np.ndarray | None = None) -> np.ndarray:
    """img(0~1) 위에 이목구비를 그린다. at = spots가 준 자리(0~1), on = 눈알이 보이는 몫, skin = 살이 보이는 몫(적으면 그 밖으로 넘치지 않는다)."""
    if lost := sorted(set(look) - set(LOOK)):
        raise ValueError(f"look에 적을 수 있는 항목: {', '.join(LOOK)} (모르는 항목: {', '.join(lost)})")
    look = {**LOOK, **look}
    h, w = img.shape[:2]
    marks, rings = (np.asarray(v, float) * [w, h] for v in (at["marks"], at["rings"]))
    img = img.copy()
    hand, rng, unit = Hand(img[..., :3]), np.random.default_rng(seed), []
    hand.much, hand.soft = look["strength"], look["soft"]
    first = img[..., :3].copy()

    def dim(q) -> float:                                              # 이 자리 살의 밝기
        x0, y0 = np.clip(q.min(0).astype(int), 0, [w - 1, h - 1])
        x1, y1 = np.clip(q.max(0).astype(int) + 1, 1, [w, h])
        a = first[y0:y1, x0:x1].reshape(-1, 3) @ np.float32([0.3, 0.59, 0.11])
        return float(np.clip(np.percentile(a, 60) / BRIGHT, 0.45, 1.15)) if len(a) else 1.0

    def tint(q) -> np.ndarray:                                        # 이 자리 살의 빛깔. 눈두덩의 그늘만큼 조금 어둡다
        x0, y0 = np.clip((q.min(0) - 8 * s).astype(int), 0, [w - 1, h - 1])
        x1, y1 = np.clip((q.max(0) + 8 * s).astype(int) + 1, 1, [w, h])
        return np.median(first[y0:y1, x0:x1].reshape(-1, 3), 0) * 0.92 * 255

    pairs = {}
    for ring in rings:                                                # 눈알마다 가까운 기준점의 무리를 찾는다
        n = min((36, 42), key=lambda i: np.linalg.norm(marks[i:i + 6].mean(0) - ring[:-1].mean(0)))
        pairs[n] = ring
        unit.append(float(np.linalg.norm(ring[:-1] - ring[:-1].mean(0), axis=1).mean()) / 17)
    s = max(unit)
    for n, ring in pairs.items():
        q = marks[n:n + 6]
        hand.dim = dim(q + [0, 12 * s])
        got = lids(on, ring, marks[39 if n == 36 else 42][0])
        if got is not None:
            eye(hand, *got, ring, look, tint(q))
        line = marks[[21, 20, 19, 18, 17]] if n == 36 else marks[[22, 23, 24, 25, 26]]
        hand.dim = dim(line)
        brow(hand, line, s, look, rng)
    hand.dim = dim(marks[27:36])
    nose(hand, marks[27:36], s, look)
    hand.dim = dim(marks[48:60])
    mouth(hand, marks[48:68], s, look)
    if skin is not None:
        out = np.clip(1 - skin - on, 0, 1)[..., None]
        img[..., :3] = img[..., :3] * (1 - out) + first * out
    if look["again"]:
        x0, y0 = np.clip((marks[17:].min(0) - 60 * s).astype(int), 0, [w, h])
        x1, y1 = np.clip((marks.max(0) + 60 * s).astype(int), 0, [w, h])
        box = slice(y0, y1), slice(x0, x1)
        a = np.ascontiguousarray(img[box][..., :3], "f4")
        room = np.ones(a.shape[:2], "f4") if skin is None else np.float32(skin[box])
        way = brush.along(blur(a @ np.float32([0.3, 0.59, 0.11]), 1.5 * s), np.zeros((*a.shape[:2], 3), "f4") + np.float32([0, 0, 1]), 8 * s).astype("f4")
        layers = [{"radius": r * s * 1000 / a.shape[1], "long": n, "full": 1.5, "ink": i, "near": 0.3, "edge": 0.2, "easy": e, "vary": v} for r, n, i, e, v in ((3.4, 6, 0.55, 0, 0.035), (1.9, 8, 0.5, 0.02, 0.025))]
        done = brush.lay(a, a, way, room, layers, seed)
        kept = np.clip(blur(np.float32(on[box]), 4.5 * s) * 4, 0, 1)[..., None]
        img[box][..., :3] += (done - a) * room[..., None] * look["again"] * (1 - np.clip(kept, 0, 0.9))
    return img
