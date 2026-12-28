"""찬 것에 눌리거나 끼운 옷의 손질: 띠가 누른 자리(press), 장화 목에 넣은 바짓단(stuff) (ARCHITECTURE.md D-56).

    {"do": "press", "gear": "belt.gear.json", "deep": 0.0045, "beyond": 1.05, "soft": 0.032, "puff": 0.003, "bands": {"sling": {"soft": 0.024, "puff": 0.0012}}}
gear의 띠(band)마다 옷을 감싼 둘레에서 deep(m)만큼 안으로 조인다. beyond = 다 눌린 폭이 띠 폭의 몇 배인가, soft = 눌린 자리가 풀리는 폭(m), puff = 그 곁이 부푸는 높이(m).
from = [낮은, 높은]이면 그 높이 위에서만 누른다. bands로 띠마다 값을 달리한다. 겉옷 밑의 옷은 겉옷을 --over로 주고 더 깊게 누르면 비어져 나오지 않는다.

    {"do": "stuff", "into": "boots.json", "material": "boot", "extra": 0.007, "top": 0.88, "girth": 0.9, "flare": 0.18, "pleat": [0.0035, 0.04], "bend": 0.6, "seconds": 1.3}
into = 사물 파일의 장화. material의 겉에서 목의 둘레를 읽는다. extra = 목 위로 남겨 걸치게 할 길이(m), top = 이 높이부터 아래의 천만 움직인다, girth = 목에 넣는 자락의 둘레를 목 안쪽 둘레의 몇 배로 줄이는가,
flare = 목 끝에서 제 통으로 돌아오는 높이(m), pleat = [모인 주름의 깊이, 흩어지는 높이], bend = 천이 접히지 않으려는 힘.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from drawsmith.light import engine, object as thing
from drawsmith.light.engine import Points

from .carry import Carry
from .garment import GarmentError, read_json
from .hang import LINK, library, ties
from .line import ease
from .mesh import edges
from .uneven import noise
from .worn import Worn

TURN = np.linspace(-np.pi, np.pi, 96, endpoint=False)
WALL = 0.003                                 # 장화 목의 두께(m)
INSIDE = 0.0055                              # 겉에서 자락이 놓이는 자리까지(m)


class Along(Carry):
    """성긴 천이 옮겨 간 만큼 그 둘레의 겉면을 옮긴다. 옮김을 기울기까지 이어, 크게 옮긴 자리에도 그물눈이 비치지 않는다."""
    COUNT, MANY = 16, 60000

    def __init__(self, was: np.ndarray, now: np.ndarray, normal: np.ndarray):
        self.was, self.shift, self.normal, self.near = was, now - was, normal, Points(was)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x, out = np.asarray(x, float), np.zeros((len(x), 3))
        for a in range(0, len(x), self.MANY):
            q = x[a:a + self.MANY]
            d, i = self.near.near(q, self.COUNT)
            far = d[:, -1:] * 1.02 + 1e-9
            w, unit = (1 - (d / far)**2)**2, 1 / far[:, 0]
            m = np.concatenate([np.ones((*i.shape, 1)), (self.was[i] - q[:, None]) * unit[:, None, None]], 2)
            n, all_ = self.normal[i[:, 0]], w.sum(1)[:, None, None]
            left = np.einsum("nki,nk,nkj->nij", m, w, m)
            left[:, 1:, 1:] += (0.02 * np.eye(3) + n[:, :, None] * n[:, None]) * all_          # 옷 겉을 따라서만 기울기를 잰다
            out[a:a + self.MANY] = np.linalg.solve(left, np.einsum("nki,nk,nkj->nij", m, w, self.shift[i]))[:, 0]
        return x + out


def moved(w: Worn, to: np.ndarray) -> None:
    w.arrays, w.x = Along(w.x, to, w.normals).whole(w.arrays), to
    w.arrays["drape_x"] = to.astype("f4")


def press(w: Worn, step: dict, folder: Path, over: list[Worn]) -> dict:
    from .gear import CM, Band, check
    d = check(read_json(folder / step["gear"]), str(step["gear"]))
    cloth = np.concatenate([o.arrays[k].reshape(-1, 3)[::5] for o in (w, *over) for k in o.arrays if k.startswith("tri:")]).astype(float) * CM
    done, x = [], w.x * CM
    for i, part in enumerate(d["parts"]):
        if part["make"] != "band":
            continue
        name = part.get("name", str(i))
        s = {**step, **step.get("bands", {}).get(name, {})}
        b = Band(cloth, {**part, "sink": 0}, f"{step['gear']}.parts[{i}]")
        half, soft, puff = b.half * s.get("beyond", 1.05), s.get("soft", 0.032) * CM, s.get("puff", 0.003) * CM
        q = x - b.c
        t = q @ b.n
        spoke = q - t[:, None] * b.n
        r = np.linalg.norm(spoke, axis=1)
        most = b.radius(np.arctan2(q @ b.v, q @ b.u), 0) - s.get("deep", 0.0045) * CM
        k = ease(half, half + soft, np.abs(t))
        near = r > most * 0.8                                                                # 안쪽의 다른 겹이나 곁의 소매는 두고 겉의 천만 누른다
        to = np.where(near, np.minimum(r, most) * (1 - k) + r * k + puff * np.exp(-((np.abs(t) - half - soft * 0.75) / (soft * 0.45))**2), r)
        if "from" in s:
            to = r + (to - r) * ease(s["from"][0] * CM, s["from"][1] * CM, x[:, 2])
        done.append({"name": name, "deep": round(float((r - to).max() / CM * 1000), 1)})
        x = x + spoke / np.maximum(r, 1e-6)[:, None] * (to - r)[:, None]
    if not done:
        raise GarmentError("띠(band)가 없습니다.", "press.gear")
    moved(w, x / CM)
    return {"bands": done}


class Shaft:
    """장화 목 하나: 높이마다의 가운데와 둘레, 끝의 높낮이. 길이는 m."""

    def __init__(self, rows: np.ndarray):
        rows = rows[:, :-1] if np.abs(rows[:, 0] - rows[:, -1]).max() < 1e-6 else rows
        high = rows[..., 2].mean(1)
        rows = rows[: np.argmax(high < high[0] - 0.3)] if (high < high[0] - 0.3).any() else rows
        rows = rows[::8]
        top = rows[0]
        way = top - top.mean(0)
        front = way[top[:, 2].argmax(), :2]                                                  # 끝이 가장 높은 쪽이 앞이다
        self.f = front / np.linalg.norm(front)
        self.s = np.array([self.f[1], -self.f[0]])
        self.z, self.c = rows[..., 2].mean(1), rows.mean(1)[:, :2]
        order = np.argsort(self.z)
        self.z, self.c = self.z[order], self.c[order]
        self.r = np.array([self.around(rows[i], self.c[k], 1) for k, i in enumerate(order)])
        self.edge = self.around(top, top.mean(0)[:2], 2)
        self.top = float(top[:, 2].mean())

    def around(self, p, c, what) -> np.ndarray:
        d = p[:, :2] - c
        a, v = np.arctan2(d @ self.f, d @ self.s), np.linalg.norm(d, axis=1) if what == 1 else p[:, 2]
        o = np.argsort(a)
        return np.interp(TURN, a[o], v[o], period=2 * np.pi)

    def centre(self, h):
        return np.stack([np.interp(h, self.z, self.c[:, i]) for i in (0, 1)], -1)

    def polar(self, p):
        d = p[..., :2] - self.centre(p[..., 2])
        return np.arctan2(d @ self.f, d @ self.s), np.linalg.norm(d, axis=-1), d

    def rim(self, a):
        return np.interp(a, TURN, self.edge, period=2 * np.pi)

    def radius(self, a, h):
        i = np.clip(np.searchsorted(self.z, h) - 1, 0, len(self.z) - 2)
        u = np.clip((h - self.z[i]) / (self.z[i + 1] - self.z[i]), 0, 1)
        j = (a + np.pi) / (2 * np.pi) * len(TURN)
        k = np.floor(j).astype(int)
        read = lambda i: self.r[i, k % len(TURN)] * (1 - j + k) + self.r[i, (k + 1) % len(TURN)] * (j - k)
        return read(i) * (1 - u) + read(i + 1) * u


def shafts(path: Path, material: str) -> list[Shaft]:
    d = thing.read(path)
    found = [np.array(p["rows"], float) * d.get("unit", 0.01) for p in d["parts"] if p["make"] == "net" and p["material"] == material]
    if not found:
        raise GarmentError(f"재질이 {material!r}인 장화가 없습니다.", "stuff.material")
    return [Shaft(r) for r in found]


def around(p: np.ndarray, a: np.ndarray) -> float:
    """흩어진 점을 각의 차례로 이은 둘레."""
    k = np.digitize(a, np.linspace(-np.pi, np.pi, 49)) - 1
    q = np.array([p[k == j].mean(0) for j in range(48) if (k == j).any()])
    return float(np.linalg.norm(q - np.roll(q, 1, 0), axis=1).sum())


def stuff(w: Worn, step: dict, fig, folder: Path) -> dict:
    legs = shafts(folder / step["into"], step.get("material", "boot"))
    x, n, top, extra, seed = w.x, len(w.x), step.get("top", 0.88), step.get("extra", 0.007), step.get("seed", 1)
    deep, fade = step.get("pleat", [0.0035, 0.04])
    whose = np.argmin([np.linalg.norm(x[:, :2] - g.centre(x[:, 2]), axis=1) for g in legs], 0)
    y, pin, share, info = x.copy(), np.ones(n), np.zeros(n), []
    for k, g in enumerate(legs):                                                             # 첫 자리: 목 안에 든 자락은 extra만큼 끌어올려 붙들고 그 위는 놓는다
        m = np.flatnonzero((x[:, 2] < top + 0.02) & (whose == k))
        a, r, d = g.polar(x[m])
        z, turn = x[m, 2], 0.8 if k == 0 else -0.8
        up = extra * (1 + 0.35 * np.sin(a + turn) + 0.25 * np.sin(2 * a + 1.3))
        held = g.rim(a) - 0.012
        low = held - up
        if (z > low).all():
            raise GarmentError("바짓단이 장화 목에 닿지 않습니다.", "stuff.into")
        h = np.where(z < low, z + up, held + (z - low) * (top - held) / (top - low))
        h = np.where(z > top, z, h)
        inner = g.radius(a, h) - INSIDE
        out = ease(0, step.get("flare", 0.18), h - held - 0.012)
        fold = np.sin(7 * a + 1.3 * np.sin(2 * a + 2 * turn) + 2 * turn) * 0.6 + np.sin(12 * a + 1.7 * np.sin(a - 2 * turn) + 4 * turn) * 0.4
        fold = np.minimum(fold * (0.45 + 0.55 * np.sin(1.5 * a + 2 * turn)**2), 0.25) * np.exp(-np.maximum(h - held, 0) / fade)
        to = np.where(h <= held, np.minimum(r, inner), inner * (1 - out) + np.maximum(r, inner) * out) + deep * fold
        y[m, :2], y[m, 2] = g.centre(h) + d / np.maximum(r, 1e-8)[:, None] * to[:, None], h
        pin[m] = np.where((z >= low) & (z < top), 0.12 * np.clip((z - top + 0.22) / 0.22, 0, 1)**3, 1)
        q = (np.abs(z - g.top + 0.012 + extra) < 0.012)
        now, room = around(x[m][q], a[q]), 2 * np.pi * float((g.radius(TURN, np.full(96, g.top - 0.01)) - INSIDE).mean())
        share[m] = np.clip(step.get("girth", 0.9) * room / now, 0.5, 1.1)
        info.append({"hem": round(now * 100, 1), "shaft": round(room * 100, 1)})
    free = pin < 1
    rough = noise(np.c_[x[:, 0] * 2 + 0.6 * x[:, 2], x[:, 2]], (9, 14), seed) * 0.0022 + noise(np.c_[x[:, 0] * 2, x[:, 1] * 2 + x[:, 2]], (16, 20), seed + 1) * 0.0012
    y += w.normals * (rough * free)[:, None]

    e, at, _ = edges(w.t, n)
    far, o = np.roll(w.t, -2, 1).reshape(-1), np.argsort(at, kind="stable")
    two = np.flatnonzero(at[o][1:] == at[o][:-1])
    fold = np.c_[far[o][two], far[o][two + 1]]
    fold = fold[fold[:, 0] != fold[:, 1]]
    size = float(np.median(np.linalg.norm(x[e[:, 0]] - x[e[:, 1]], axis=1)))

    def rest(k):                                                                            # 자락의 둘레만 줄인다. 위로 가며 제 통으로 돌아온다
        d = x[k[:, 1]] - x[k[:, 0]]
        long = np.linalg.norm(d, axis=1)
        c, both = (d[:, 2] / np.maximum(long, 1e-9))**2, np.maximum(share[k[:, 0]], share[k[:, 1]])
        g = 1 - (1 - both) * ease(top + 0.02, top - 0.22, (x[k[:, 0], 2] + x[k[:, 1], 2]) / 2) * (share[k[:, 0]] > 0)
        return long * np.sqrt(c + g**2 * (1 - c))

    cross, down, _ = ties(w, 0.75 * size)
    bend, rows = step.get("bend", 0.6), []
    for k, long, pull, back in ((e, rest(e), 1, 0.6), (fold, rest(fold), bend * 0.8, bend), (cross, rest(cross), 0, 0.05), (down, np.linalg.norm(x[down[:, 1]] - x[down[:, 0]], axis=1), 0.8, 0.06)):
        on = free[k].any(1)
        row = np.zeros(on.sum(), LINK)
        row["a"], row["b"], row["rest"], row["pull"], row["push"] = *k[on].T, long[on], pull, back
        rows.append(row)
    link = np.concatenate(rows)
    link = link[np.random.default_rng(1).permutation(len(link))]

    fig.parts = fig.lifted()
    low = min(g.top for g in legs) - 0.1
    lo, size_, S = fig.field(np.r_[y[free, :2].min(0) - 0.04, low], np.r_[y[free, :2].max(0) + 0.04, top + 0.03], {})
    lo, size_, S = np.float32(lo), np.int32(size_), np.array(S, float)
    q = np.stack(np.meshgrid(*[lo[i] + lo[3] * np.arange(size_[i]) for i in range(3)], indexing="ij"), -1)
    for g in legs:                                                                          # 목은 얇은 벽이다. 천이 그 끝을 넘어 걸친다
        a, r, _ = g.polar(q)
        d, h = np.abs(r - g.radius(a, q[..., 2]) + 0.0005) - WALL, q[..., 2] - g.rim(a) - 0.002
        wall = np.where((d > 0) & (h > 0), np.hypot(np.maximum(d, 0), np.maximum(h, 0)), np.maximum(d, h))
        S = np.minimum(S, np.where(q[..., 2] < g.top - 0.16, 1, wall))
    z, p, speed = np.array(y, "f4", order="C"), engine.ptr, np.zeros(1, "f4")
    library().hang(p(np.array([step.get("seconds", 1.3), 0.0065, 0.3, 2.5], "f4")), n, len(link), p(z), p(pin.astype("f4")), p(np.full(n, 0.0025, "f4")), p(link), p(lo), p(size_), p(np.ascontiguousarray(np.float32(S))), p(speed))
    z = z.astype(float)
    if not np.isfinite(z).all():
        raise GarmentError("자락의 셈이 흩어졌습니다. extra나 bend를 낮추십시오.", "stuff")
    mean, loose = w.neighbours(), free[:, None]
    for _ in range(4):
        z = z + 0.5 * loose * (mean(z) - z)
        z = z - 0.53 * loose * (mean(z) - z)
    off, band = z - x, (x[:, 2] > top - 0.07) & (x[:, 2] < top + 0.15)                       # 붙든 자리와 놓은 자리의 층을 위로 잦아들게 한다
    for _ in range(int(np.clip(900 * (0.008 / size)**2, 20, 900))):
        off[band] += (0.98 * mean(off) - off)[band]
    moved(w, x + off)
    return {"hems": info, "speed": round(float(speed[0]), 3)}
