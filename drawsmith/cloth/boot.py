"""발에서 장화를 짓고, 목의 가죽을 남는 길이만큼 제 무게로 발목에 주저앉힌다 (ARCHITECTURE.md D-56). gear.py의 make "boot".

    {"make": "boot", "material": "boot", "joints": {"above": "knee.left", "hinge": "ankle.left", "heel": "heel.left", "toe": "toe.left", "ball": ["ball_big.left", "ball_small.left"]},
     "high": 46,            목의 높이
     "room": 0.75,          목이 다리에서 뜬 틈
     "slump": 0.062,        목의 가죽에 남기는 길이의 몫. 클수록 발목에 깊게 주저앉는다
     "bend": 0.75,          가죽이 접히지 않으려는 힘
     "seed": 1,
     "cuff": 재질, "inside": 재질, "welt": 재질, "sole": 재질}

길이는 cm이고 뒤꿈치 관절에서 발끝 관절까지가 26.5인 사람의 값이다. 발이 크거나 작으면 장화 전체가 함께 커지고 작아진다. 발이 바닥(높이 0)을 디딘 자세에서 짓는다.
"""
from __future__ import annotations

import numpy as np

from drawsmith.light import engine

from .garment import GarmentError
from .hang import LINK, library
from .uneven import noise

FOOT = 26.5                                  # 값을 적은 발의 뒤꿈치에서 발끝까지(관절 사이)
N, FINE, MORE = 96, 192, 8                    # 둘레의 칸, 고운 둘레의 칸, 고리 사이를 나누는 수
TURN = np.linspace(-np.pi, np.pi, N, endpoint=False)
LOOK = np.linspace(-np.pi, np.pi, 180, endpoint=False)
SHAFT, HEEL, FORE = 44, 24, 30               # 목, 발등이 꺾이는 자리, 발의 고리 수
BASE = 13.5                                  # 목이 끝나고 발등이 시작하는 높이
UP = np.array([0, 0, 1.0])


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def even(a: np.ndarray, k: int, axis: int, mode: str = "edge") -> np.ndarray:
    w = np.hanning(2 * k + 3)[1:-1]
    pad = [(0, 0)] * a.ndim
    pad[axis] = (k, k)
    return np.apply_along_axis(lambda v: np.convolve(v, w / w.sum(), "valid"), axis, np.pad(a, pad, mode=mode))


def ease(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def hull(q: np.ndarray, c: np.ndarray) -> np.ndarray:
    """c에서 본 볼록한 둘레의 반지름."""
    far = np.max((q - c) @ np.stack([np.cos(LOOK), np.sin(LOOK)]), axis=0)
    turn = np.cos(TURN[:, None] - LOOK[None])
    return np.where(turn > 0.08, far / np.maximum(turn, 0.08), np.inf).min(1)


def finer(a: np.ndarray, k: int, axis: int) -> np.ndarray:
    m = a.shape[axis]
    q = np.linspace(0, m - 1, (m - 1) * k + 1)
    i = np.minimum(q.astype(int), m - 2)
    w = (q - i).reshape([-1 if d == axis else 1 for d in range(a.ndim)])
    return np.take(a, i, axis) * (1 - w) + np.take(a, i + 1, axis) * w


def spline(a: np.ndarray, q: np.ndarray, axis: int, wrap: bool) -> np.ndarray:
    """성긴 칸의 값을 고운 자리 q에서 매끈하게 읽는다."""
    a = np.moveaxis(a, axis, 0)
    i = np.floor(q).astype(int)
    t = (q - i)[:, None, None]
    at = (lambda j: a[j % len(a)]) if wrap else (lambda j: a[np.clip(j, 0, len(a) - 1)])
    w = (1 - t)**3 / 6, (3 * t**3 - 6 * t * t + 4) / 6, (-3 * t**3 + 3 * t * t + 3 * t + 1) / 6, t**3 / 6
    return np.moveaxis(sum(w[b] * at(i + b - 1) for b in range(4)), 0, axis)


class Foot:
    """한쪽 다리의 살과 관절, 발이 향한 쪽. 길이는 발의 길이를 FOOT으로 맞춘 cm."""

    def __init__(self, fig, joints: dict):
        need = ("above", "hinge", "heel", "toe", "ball")
        if lost := [k for k in need if k not in joints]:
            raise GarmentError(f"필요한 항목이 없습니다: {', '.join(lost)}", "boot.joints")
        j = {k: fig.joint(joints[k]) * 100 for k in need[:4]}
        ball = np.mean([fig.joint(k) * 100 for k in joints["ball"]], 0)
        self.scale = np.linalg.norm(j["toe"] - j["heel"]) / FOOT
        self.knee, self.ankle, self.heel = (j[k] / self.scale for k in ("above", "hinge", "heel"))
        self.front = unit((ball / self.scale - self.heel) * [1, 1, 0])
        self.side = np.array([self.front[1], -self.front[0], 0])
        out = []
        for v, t in fig.parts.values():                                                     # 이 다리의 살. 다른 다리와 살이 닿아 있어도 겉은 이어지지 않는다
            v = v * 100 / self.scale
            low = v[:, 2] < self.knee[2] + 2
            t = t[low[t].all(1)]
            if not len(t):
                continue
            used, on = np.unique(t), np.zeros(len(v), bool)
            on[used[np.linalg.norm(v[used] - self.ankle, axis=1).argmin()]] = True
            while True:
                more = on.copy()
                more[t[on[t].any(1)]] = True
                if (more == on).all():
                    break
                on = more
            out.append(v[on])
        if not out or len(np.concatenate(out)) < 500:
            raise GarmentError("신을 발의 살을 찾지 못했습니다. 관절의 이름을 확인하십시오.", "boot.joints")
        self.skin = np.concatenate(out)

    def out(self, p):
        return np.asarray(p, float) * self.scale


def shape(f: Foot, high: float, room: float) -> tuple:
    """장화의 바탕 겉: (고운 겉, 고리의 가운데, 고리의 반지름, 목의 높이들, 앞코의 자리, 성긴 겉)."""
    skin, F, A = f.skin, f.front, f.side
    tip = ((skin[skin[:, 2] < 13] - f.ankle) @ F).max() + 1.1
    bend = f.ankle + F * 8.2
    bend[2] = BASE

    def ring(o, up, thick, grow, mask=True):
        """o를 지나 옆과 up으로 펼친 평면의 둘레."""
        m = (np.abs((skin - o) @ np.cross(A, up)) < thick) & mask
        if m.sum() < 8:
            raise GarmentError("장화를 지을 자리에 살이 모자랍니다. 발이 바닥을 디딘 자세인지 확인하십시오.", "boot")
        q = np.stack([(skin[m] - o) @ A, (skin[m] - o) @ up], 1)
        c = (q.min(0) + q.max(0)) / 2
        return o + c[0] * A + c[1] * up, hull(q, c) + grow, up

    rings, hs = [], np.linspace(high, BASE, SHAFT)
    for h in hs:
        o = f.ankle + (f.knee - f.ankle) * np.clip((h - f.ankle[2]) / (f.knee[2] - f.ankle[2]), 0, 1)
        o[2] = h
        rings.append(ring(o, F, 0.7, 0.55 + room * ease(max((h - 10) / 6, 0.45))))
    for a in np.radians(np.linspace(0, 90, HEEL)[1:]):
        rings.append(ring(bend, np.cos(a) * F + np.sin(a) * UP, 0.7, 0.55 + 0.25 * np.sin(2 * a) + room * 0.75 * np.cos(a)**2, skin[:, 2] < 16))
    for x in np.linspace(8.2, tip + 0.5, FORE)[1:]:                                           # 앞코는 살을 따르지 않고 둥글게 맺는다
        near = min(x, tip - 3.7)
        c, r, up = ring((f.ankle + F * near) * [1, 1, 0], UP, 0.9, 0.6, skin[:, 2] < 11.8)
        k = np.sqrt(max(1 - np.clip((x - (tip - 6.2)) / 6.7, 0, 1)**2.15, 0.0004))
        c = c + F * (x - near)
        rings.append((c - UP * (c[2] - 1.2) * (1 - k) * 0.85, r * k, up))
    c, r, up = (np.array(v) for v in zip(*rings))
    r, m = even(even(r, 4, 1, "wrap"), 3, 0), len(hs)
    wide = np.maximum.accumulate(r[:m][::-1], 0)[::-1]                                       # 목은 위로 가며 좁아지지 않는다
    k = 0.8 * np.clip((hs - (high - 16)) / 8, 0, 1)[:, None]
    r[:m] = even(r[:m] * (1 - k) + wide * k, 3, 0)
    c = even(c, 3, 0)
    x = c[:, None] + r[..., None] * (np.cos(TURN)[None, :, None] * A + np.sin(TURN)[None, :, None] * up[:, None])
    x[:m, :, 2] += (1.5 * np.sin(TURN) - 0.25 * np.cos(2 * TURN)) * np.clip((hs - (high - 12)) / 12, 0, 1)[:, None]**2     # 목의 끝은 앞이 높다
    x[..., 2] = np.maximum(x[..., 2], 0.15)
    first = m + HEEL - 1 - 6
    for i in range(first, len(x)):                                                          # 발가락 위에 앞코의 높이를 세운다
        s, z = (c[i] - f.ankle) @ F, x[i, :, 2]
        want = (4.5 + 2.4 * np.clip((tip - 3 - s) / 8, 0, 1)**1.3) * np.sqrt(max(1 - np.clip((s - (tip - 6.2)) / 6.7, 0, 1)**2.15, 0.0004)) + 0.3
        x[i, :, 2] = 0.3 + (z - 0.3) * np.where(z > 0.3, 1 + np.clip((i - first) / 8, 0, 1) * (max(want / z.max(), 1) - 1), 1)
    fine = finer(finer(np.concatenate([x, x[:, :1]], 1), FINE // N, 1)[:, :-1], MORE, 0)
    return even(even(fine, 3, 0), 3, 1, "wrap"), c, r, hs, tip, x


def slump(f: Foot, fine, c, r, hs, more: float, stiff: float, seed: int) -> np.ndarray:
    """목의 가죽에 세로로 남는 길이를 주고 놓는다. 다리에 부딪히며 스스로 접힌 겉을 같은 짜임으로 돌려준다."""
    last, high = MORE * (SHAFT - 1), hs[0]
    rows, cols = np.arange(0, last + 13 * MORE + 1, 5), np.arange(0, FINE, 2)
    x = fine[rows][:, cols]
    m, k = x.shape[:2]
    h = np.where(rows <= last, high - rows * (high - BASE) / last, BASE)
    flat, ids, ties = x.reshape(-1, 3), np.arange(m * k).reshape(m, k), []
    side = lambda n: np.roll(ids, -n, 1)

    def tie(a, b, long, pull, push):
        a, b, long = a.ravel(), b.ravel(), np.broadcast_to(long, a.shape).ravel()
        row = np.zeros(len(a), LINK)
        row["a"], row["b"], row["pull"], row["push"] = a, b, pull, push
        row["rest"] = np.linalg.norm(flat[a] - flat[b], axis=1) * long / 100
        ties.append(row)

    long = 1 + (more * np.clip((high - 10 - h) / 8, 0, 1) * np.clip((h - BASE + 0.3) / 1.5, 0, 1))[:, None]
    tie(ids[:-1], ids[1:], long[:-1], 1, 1)
    tie(ids, side(1), 1, 1, 0.9)
    for n in (1, -1):
        tie(ids[:-1], side(n)[1:], 1 + (long[:-1] - 1) * 0.62, 0.9, 0.8)
    for n in (2, 4):
        tie(ids[:-n], ids[n:], long[:-n], stiff / n * 2, stiff / n * 2)
        tie(ids, side(n), 1, stiff / n, stiff / n)
    link = np.concatenate(ties)
    link = link[np.random.default_rng(1).permutation(len(link))]                            # 한쪽부터 풀면 그쪽으로 쏠린다
    pin = np.where(h <= BASE, 1, np.where(h > high - 6, 0.03 + 0.12 * np.clip((h - high + 6) / 6, 0, 1), 0))
    pin[rows > last] = 1
    pin = np.repeat(pin, k).astype("f4")

    q, way = flat * 0.06, unit(x - x.mean(1)[:, None])
    rough = noise(np.c_[q[:, 0] + 3 * seed, q[:, 1] + q[:, 2] * 2.2], (9, 14), seed) * 0.55 + noise(np.c_[q[:, 0], q[:, 1] + q[:, 2] * 1.1], (12, 16), seed + 1) * 0.35
    start = x + way * (rough.reshape(m, k) * (np.clip((h - 14) / 3, 0, 1) * np.clip((high - 8 - h) / 8, 0, 1))[:, None])[..., None]

    cell, lo, hi = 0.5, start.reshape(-1, 3).min(0) - 3, start.reshape(-1, 3).max(0) + 3      # 다리까지의 거리
    size = np.ceil((hi - lo) / cell).astype(int) + 1
    g = np.stack(np.meshgrid(*[lo[i] + cell * np.arange(size[i]) for i in range(3)], indexing="ij"), -1)
    z = np.clip(g[..., 2], BASE, high)
    d = g[..., :2] - np.stack([np.interp(z, hs[::-1], c[:SHAFT][::-1, i]) for i in (0, 1)], -1)
    at = np.interp(z, hs[::-1], np.arange(SHAFT)[::-1])
    i = np.minimum(at.astype(int), SHAFT - 2)
    j = (np.arctan2(d @ f.front[:2], d @ f.side[:2]) + np.pi) / (2 * np.pi) * N
    j0 = np.floor(j).astype(int)
    read = lambda i: r[i, j0 % N] * (1 - j + j0) + r[i, (j0 + 1) % N] * (j - j0)
    leg = read(i) * (1 - at + i) + read(i + 1) * (at - i) - 0.95 * np.clip((z - 14) / 3, 0.3, 1)
    far = np.float32(np.where(g[..., 2] < BASE + 0.7, 3, np.linalg.norm(d, axis=-1) - leg) / 100)

    y, p = np.array(start.reshape(-1, 3) / 100, "f4", order="C"), engine.ptr
    field = np.float32(np.r_[lo / 100, cell / 100]), np.int32(size), np.ascontiguousarray(far)
    library().hang(p(np.array([1.6, 0.0042, 0.35, 3.0], "f4")), m * k, len(link), p(y), p(pin), p(np.full(m * k, 0.001, "f4")), p(link), *map(p, field), p(np.zeros(1, "f4")))
    if not np.isfinite(y).all():
        raise GarmentError("장화 목의 셈이 흩어졌습니다. slump를 낮추십시오.", "boot.slump")
    moved = y.astype(float).reshape(m, k, 3) * 100 - x
    for _ in range(3):                                                                      # 그물눈만 한 떨림만 고른다
        for t in (0.5, -0.53):
            near = np.roll(moved, 1, 1) + np.roll(moved, -1, 1) + np.concatenate([moved[:1], moved[:-1]]) + np.concatenate([moved[1:], moved[-1:]])
            moved = moved + t * (near / 4 - moved)
    out, n = fine.copy(), rows[-1] + 1
    out[:n] += spline(spline(moved, np.arange(n) / 5, 0, False), np.arange(FINE) / 2, 1, True)
    return out


def leather(f: Foot, x: np.ndarray, c: np.ndarray, tip: float) -> tuple[np.ndarray, np.ndarray]:
    """겉과 그 방향. 앞판과 뒤꿈치의 겹친 조각, 박음 자리의 골, 옆 솔기, 발등이 꺾이는 잔주름이 돋을새김으로 들어 있다."""
    c = finer(c, MORE, 0)
    c = np.where((np.arange(len(x)) < MORE * (SHAFT - 1) - 4)[:, None], x.mean(1), c)
    n = unit(np.cross(np.gradient(x, axis=0), np.roll(x, -1, 1) - np.roll(x, 1, 1)))
    n = n * np.sign(((x - c[:, None]) * n).sum(-1).mean())
    s, z, step = (x - f.ankle) @ f.front, x[..., 2], lambda e, w=0.1: 1 / (1 + np.exp(np.clip(-e / w, -50, 50)))
    low = step(13 - z, 0.8)
    shaft = s - (-1.9 + 0.6 * z + 0.02 * z**2)                                               # 0보다 크면 앞코 위에 겹친 쪽
    behind = (5.3 - 0.075 * (z - 0.5)**2) - (s - (f.heel - f.ankle) @ f.front)
    d = x - c[:, None]
    back = 0.95 - np.abs(d @ f.side) - 9 * (d @ f.front > 0) - 9 * (z < 8.2)
    lift = 0.17 * step(shaft) * low + 0.15 * step(behind) * (z < 9) + 0.13 * step(back, 0.07)
    lift -= 0.09 * np.exp(-((np.abs(shaft - 0.42)) / 0.15)**2) * low + 0.09 * np.exp(-((behind - 0.42) / 0.15)**2) * (z < 8.6)
    around = np.arange(FINE) / FINE * 2 * np.pi - np.pi
    for a in (0, np.pi):
        d = np.abs((around - a + np.pi) % (2 * np.pi) - np.pi) * 5.6
        lift += (0.1 * step(0.42 - d, 0.05) - 0.06 * np.exp(-((d - 0.62) / 0.1)**2))[None] * np.clip((z - 12.5) / 1.5, 0, 1)
    for at, deep in ((tip - 10.2, 0.12), (tip - 8.7, 0.08)):
        lift -= deep * np.exp(-((s - at - 0.5 * np.sin(((x - f.ankle) @ f.side) * 0.7 + at)) / 0.42)**2) * np.clip((z - 2.6) / 2, 0, 1) * low
    return x + n * lift[..., None], n


def soles(f: Foot, x: np.ndarray, part: dict, add) -> float:
    """대다리, 밑창, 굽. 뒤꿈치 끝의 자리를 돌려준다."""
    foot = x[SHAFT:].reshape(-1, 3)
    foot = foot[foot[:, 2] < 4.5]
    q = np.stack([(foot - f.ankle) @ f.side, (foot - f.ankle) @ f.front], 1)
    ys = np.linspace(q[:, 1].min(), q[:, 1].max(), 46)                                       # 발자국은 볼록하지 않으므로 앞뒤로 잘라 폭을 잰다
    cut = [q[np.abs(q[:, 1] - y) < 0.9, 0] for y in ys]
    left, right = (even(np.array(v), 2, 0) for v in ([v.min() for v in cut], [v.max() for v in cut]))
    centre, long = (ys[0] + ys[-1]) / 2, (ys[-1] - ys[0]) / 2 + 0.3
    y = centre + long * np.sin(np.linspace(-1, 1, 70) * np.pi / 2)
    round_ = np.where(y > centre, 5.6, 4.0)
    end = np.sqrt(np.clip(1 - np.clip((np.abs(y - centre) - (long - round_)) / round_, 0, 1)**2.15, 0, 1))
    mid, half = np.interp(y, ys, (left + right) / 2), (np.interp(y, ys, (right - left) / 2) + 0.12) * end
    line = np.concatenate([np.stack([mid + half, y], 1), np.stack([mid - half, y], 1)[::-1]])

    def inset(o, k):
        c = o.mean(0)
        return c + (o - c) * (1 - k / np.linalg.norm(o - c, axis=1, keepdims=True))

    def slab(o, low, top, material, edge):
        low, c = np.broadcast_to(low, len(o))[:, None], o.mean(0)
        at = lambda o, z: f.ankle * [1, 1, 0] + o[:, :1] * f.side + o[:, 1:] * f.front + z * UP
        core = c + (o - c) * 0.02
        add(material, [at(core, top), at(inset(o, edge), top), at(inset(o, edge * 0.3), top - edge * 0.3), at(o, top - edge), at(o, low + edge), at(inset(o, edge), low), at(core, -1.0)])

    slab(line, 0.02, 0.42, part.get("welt", part["material"]), 0.12)
    slab(inset(line, 0.14), -0.45 - 0.12 * ease((line[:, 1] - ys[0] - 8.6) / 4), 0.06, part.get("sole", part["material"]), 0.1)
    m = y < ys[0] + 6.9
    slab(np.concatenate([np.stack([mid + half - 0.1, y], 1)[m], np.stack([mid - half + 0.1, y], 1)[::-1][m[::-1]]]), -1.5, -0.4, part.get("sole", part["material"]), 0.1)
    return ys[0]


def boot(fig, part: dict) -> list:
    f, parts = Foot(fig, part["joints"]), []
    high = part.get("high", 46)
    if not BASE + 18 <= high / f.scale <= f.knee[2]:
        raise GarmentError(f"high는 {(BASE + 18) * f.scale:.0f}과 위 관절(above)의 높이 {f.knee[2] * f.scale:.0f} 사이여야 합니다.", "boot.high")
    add = lambda material, rows: parts.append((material, np.asarray(rows, float)))
    fine, c, r, hs, tip, x = shape(f, high / f.scale, part.get("room", 0.75))
    fine = slump(f, fine, c, r, hs, part.get("slump", 0.062), part.get("bend", 0.75), part.get("seed", 1))
    skin, n = leather(f, fine, c, tip)
    end = skin[-1].mean(0)
    add(part["material"], np.concatenate([skin, [end + (skin[-1] - end) * 0.55 + f.front * 0.08, end + (skin[-1] - end) * 0.02 + f.front * 0.1]]))
    u = np.linspace(-1, 1, 15)                                                               # 목의 끝을 접어 박은 단
    fold = np.sqrt(np.clip(1 - np.abs(u)**7, 0, 1))
    hem = skin[:15] + n[:15] * (0.17 * fold - 0.12 * (fold == 0))[:, None, None]
    rim = [skin[0] - n[0] * (0.15 - 0.15 * np.cos(a)) + n[0] * 0.12 * (a < 1) + UP * 0.17 * np.sin(a) for a in np.linspace(0, np.pi, 7)]
    add(part.get("cuff", part["material"]), np.concatenate([rim[::-1], hem]))
    add(part.get("inside", part["material"]), [skin[i] - n[i] * 0.3 for i in (0, 8, 24, 48, 90)])
    heel = soles(f, x, part, add)
    out = []
    for material, rows in parts:                                                             # 앞쪽은 굽의 높이만큼 바닥으로 내려온다
        rows[..., 2] -= 0.93 * ease(((rows - f.ankle) @ f.front - heel - 6.5) / 8.5) * np.clip(1 - rows[..., 2] / 11, 0, 1)
        rows = f.out(rows)
        out.append({"make": "net", "material": material, "rows": np.round(np.concatenate([rows, rows[:, :1]], 1), 3).tolist()})
    return out
