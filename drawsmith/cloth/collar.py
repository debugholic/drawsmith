"""한 장으로 접히는 깃 (ARCHITECTURE.md D-45).

깃은 목둘레에 붙인 두 조각이 아니라, 곧게 섰다가 접혀 내려오는 한 장이다. 평평하게 재단한 본을 목둘레에 꿰매고,
접어 내린 뒤 무게로 내려앉힌다. 앞 끝에서 선 깃과 접힌 깃이 벌어지거나 아랫단이 옷 위에서 끊기면 이어 붙인 듯 보이므로,
앞 끝은 바싹 겹치고 아랫단은 옷 속까지 이어 내린다."""
from __future__ import annotations

import numpy as np

from drawsmith.light.engine import Points

from .fabric import THREADS
from .figure import normals
from .garment import GarmentError
from .line import blur, ease, even, length
from .uneven import noise
from .worn import Worn

ROWS, COLS = 29, 101
TURN = np.pi * .62                                                           # 접힌 자리에서 처음에 돌려 두는 각
UP = np.array([0, 0, 1.0])
RIM = np.array([0, .00025, .0007, .0013, .002, .0028, .0040, .0054, .0068, .0082])      # 끝선 곁을 촘촘히 나누는 자리(m)


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def neckline(w: Worn, names: list[str]) -> np.ndarray:
    """앞이 열린 목둘레의 꼭짓점 번호. 몸의 왼쪽 앞 끝에서 뒤를 돌아 오른쪽 앞 끝까지."""
    plain = lambda k: ".".join(p.rstrip("~") for p in k.split("."))
    left = [list(v) for k, v in w.edges.items() if plain(k) in names]
    if lost := sorted(set(names) - {plain(k) for k in w.edges}):
        raise GarmentError(f"없는 가장자리입니다: {', '.join(lost)}", "along")
    ends = [i for s in left for i in (s[0], s[-1])]
    free = [i for i in ends if ends.count(i) == 1]
    if len(free) != 2:
        raise GarmentError("앞이 열린 한 줄로 이어지는 목둘레여야 합니다.", "along")
    at = max(free, key=lambda i: w.x[i, 0])
    out = [at]
    while left:
        k = next((n for n, s in enumerate(left) if at in (s[0], s[-1])), None)
        if k is None:
            raise GarmentError("앞이 열린 한 줄로 이어지는 목둘레여야 합니다.", "along")
        s = left.pop(k)
        s = s if s[0] == at else s[::-1]
        out, at = out + s[1:], s[-1]
    return np.array(out)


class Skin:
    """부딪힐 겉면. 자리마다 (바깥 방향, 그 방향으로 잰 겉면의 자리, 가장 가까운 거리)."""

    def __init__(self, p: np.ndarray, n: np.ndarray, count: int = 4):
        self.p, self.n, self.near, self.count = p, n, Points(p), count

    def at(self, q: np.ndarray):
        d, i = self.near.near(q, self.count)
        w = 1 / (d + .003) ** 2
        w /= w.sum(1, keepdims=True)
        out = unit(np.einsum("nk,nki->ni", w, self.n[i]))
        return out, (np.einsum("nki,ni->nk", self.p[i], out) * w).sum(1), d[:, 0]

    def above(self, q: np.ndarray):
        out, at, _ = self.at(q)
        return out, (q * out).sum(1) - at


def pairs(i: int, j: int, skip=None) -> list[np.ndarray]:
    """격자에서 (i행, j열)만큼 떨어진 짝. 한 묶음 안에서는 같은 점이 두 번 나오지 않는다."""
    r, c = np.mgrid[0:ROWS - i, max(0, -j):COLS - max(j, 0)]
    r, c = r.ravel(), c.ravel()
    if skip is not None:
        ok = ~skip(r, c)
        r, c = r[ok], c[ok]
    turn = (r // i if i else c // abs(j)) % 2
    return [np.c_[r * COLS + c, (r + i) * COLS + c + j][turn == t] for t in (0, 1)]


def fold(p: np.ndarray, out: np.ndarray, cloth: Skin, body: Skin, d: dict) -> np.ndarray:
    """평평한 본을 목둘레 p에 꿰매고 접어 내린 격자(행 = 꿰맨 선에서 바깥 끝, 열 = 둘레)."""
    stand, r = d["stand"], d.get("round", .0075)
    long_ = length(p)[-1]
    s = np.linspace(0, long_, COLS)
    foot = even(p, COLS)
    o = np.stack([np.interp(s, length(p), out[:, i]) for i in range(3)], -1) * [1, 1, 0]
    o = unit(o)
    c, side, h = np.abs(s / long_ - .5) * 2, np.sign(s - long_ / 2), np.linspace(0, 1, ROWS)[:, None]
    high = stand * (1 - (1 - d.get("front", .92)) * ease(.45, 1, c))         # 앞으로 갈수록 낮게 선다
    tall = stand + d["leaf"] + d.get("tip", 0) * np.clip((c - .45) / .55, 0, 1) ** 1.4
    grow = .07 + d.get("wide", .10) * np.exp(-((c - .5) / .30) ** 2)         # 접혀 내려온 바깥 끝은 목둘레보다 길어야 당기지 않는다
    grow = np.cumsum(grow) * (s[1] - s[0])
    grow -= np.interp(long_ / 2, s, grow)
    flat = np.stack([s + (grow + side * c ** 6 * d.get("spread", 0)) * np.clip((h - .40) / .60, 0, 1), h * tall], -1)
    y, lean = flat[..., 1], d.get("lean", .20)
    rise, past = np.minimum(y, high), np.maximum(y - high, 0)
    a, rest = np.minimum(past / r, TURN), np.maximum(past - r * TURN, 0)
    x = foot + UP * (rise + r * np.sin(a) + rest * np.cos(TURN))[..., None] + o * (r * (1 - np.cos(a)) + rest * np.sin(TURN) - lean * rise)[..., None]

    q = flat.reshape(-1, 2)
    across = lambda i: lambda a, b: (y[a, b] < high[b] + .0085) & (y[a + i, b] > high[b] - .0045)      # 접힌 자리는 굽힘을 버티지 않는다
    links = [(k, np.linalg.norm(q[k[:, 0]] - q[k[:, 1]], axis=1), w) for i, j, w, skip in ((1, 0, 1, None), (0, 1, 1, None), (1, 1, .6, None), (1, -1, .6, None), (3, 0, .5, across(3)), (0, 4, .35, None))
             for k in pairs(i, j, skip) if len(k)]
    n = max(2, round(np.pi * r / np.median(np.diff(y, axis=0))))             # 접힌 자리의 둥긂을 지키는 짝
    i, j = np.nonzero((y[:-n] < high + .003) & (y[n:] > high - .001))
    open_a, open_b, wide = i * COLS + j, (i + n) * COLS + j, 2 * r * .92

    x, start = x.reshape(-1, 3), x.reshape(-1, 3).copy()
    v, free = np.zeros_like(x), np.ones(len(x))
    free[:COLS] = 0
    past = (y - high).ravel()
    up, down, column = past < -.001, past > .010, np.arange(len(x)) % COLS
    stiff = np.tile(.34 - .22 * ease(.45, 1, c), ROWS)[up][:, None]
    dt = .004
    for _ in range(round(d.get("seconds", 2.8) / dt)):
        z = x + v * dt - UP * 9.8 * dt * dt * free[:, None]
        walls = []
        for wall, gap, on in ((cloth, .0078, past > .004), (body, .0075, True)):
            m, at, far = wall.at(z)
            walls.append((m, at + gap, on & (free > 0) & (far < .045)))
        for turn in range(4):
            for k, l0, w in links:
                a, b = k.T
                e = z[b] - z[a]
                l = np.maximum(np.linalg.norm(e, axis=1), 1e-9)
                e *= (w * (l - l0) / l / np.maximum(free[a] + free[b], 1))[:, None]
                z[a] += e * free[a][:, None]
                z[b] -= e * free[b][:, None]
            e = z[open_b] - z[open_a]
            l = np.maximum(np.linalg.norm(e, axis=1), 1e-9)
            e *= (.30 * np.minimum(l - wide, 0) / l)[:, None]
            np.add.at(z, open_a, e * free[open_a][:, None])
            np.add.at(z, open_b, -e * free[open_b][:, None])
            z[up] += (start[up] - z[up]) * stiff
            for m, at, on in walls:
                deep = (z * m).sum(1) - at
                hit = on & (deep < 0) & (deep > -.05)
                z[hit] -= m[hit] * deep[hit][:, None]
                if turn == 3:
                    z[hit] -= (z - x)[hit] * .35
        d_, i = Points(z[up]).near(z[down])                                  # 접혀 내려온 깃은 선 깃의 바깥에 머문다
        off = z[down] - z[up][i]
        k = 2 * r * .8 - (off * o[column[up][i]]).sum(1)
        hit = (k > 0) & (np.abs(off[:, 2]) < .006)
        z[np.flatnonzero(down)[hit]] += o[column[up][i][hit]] * k[hit][:, None] * .6
        v = (z - x) / dt * .985
        v *= np.minimum(1, 1.2 / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9))
        x = z
    if not np.isfinite(x).all():
        raise GarmentError("깃을 접는 셈이 흩어졌습니다. leaf를 줄이거나 wide를 키우십시오.", "collar")
    return x.reshape(ROWS, COLS, 3)


def fasten(g: np.ndarray, cloth: Skin, snap: dict) -> np.ndarray:
    """깃 끝 안쪽에 숨은 단추를 채운다. 그 둘레는 앞판에 바싹 붙는다."""
    for s in (g, g[:, ::-1]):
        at = s[-1, 0] + unit(s[-6, 0] - s[-1, 0]) * .013 + unit(s[-1, 8] - s[-1, 0]) * .011
        far = np.linalg.norm(s - at, axis=-1)
        on = far < .062
        for _ in range(3):
            m, high = cloth.above(s[on])
            s[on] -= m * np.maximum(high - snap.get("gap", .0040) - .020 * ease(.022, .062, far[on]), 0)[:, None]
    return g


def close(g: np.ndarray, thick: float) -> np.ndarray:
    """앞 끝에서 접힌 깃을 선 깃에 겹치고, 앞 끝선을 접힌 자리에서 깃 끝까지 곧게 한다."""
    top, gap = g[..., 2].argmax(0), thick * 1.48
    edge = length(g[-1])
    for j in range(COLS):
        far, t = min(edge[j], edge[-1] - edge[j]), top[j]
        if far > .045 or t + 2 > ROWS - 1:
            continue
        stand, leaf = g[:t + 1, j].copy(), g[t + 1:, j].copy()
        way = unit((leaf - g[t, j]).sum(0) * [1, 1, 0])
        back = np.stack([np.interp(leaf[:, 2], stand[:, 2], stand[:, i]) for i in range(3)], -1)
        k = ((leaf - back) * way).sum(1)
        want = gap + (np.maximum(k, gap) - gap) * ease(0, .045, far)
        g[t + 1:, j] = leaf - way * (np.maximum(k - want, 0) * ease(0, 5, np.arange(1, len(leaf) + 1)) * (leaf[:, 2] > stand[0, 2] - .002))[:, None]
    g[1:] = np.moveaxis(blur(np.moveaxis(g[1:], 1, 0).reshape(COLS, -1), 2.2).reshape(COLS, ROWS - 1, 3), 0, 1)
    for s in (g, g[:, ::-1]):
        t = int(s[:, 0, 2].argmax())
        e = s[t:, 0]
        u = length(e) / length(e)[-1]
        along = unit((s[t:, 4] - s[t:, 0]).mean(0))
        by = (e[0] + (e[-1] - e[0]) * u[:, None] - e) @ along
        s[t:] += (by[:, None] * (1 - ease(.004, .040, length(s[-1]))))[..., None] * along
    return g


def finer(g: np.ndarray, times: int, axis: int) -> np.ndarray:
    """줄 사이를 매끈한 곡선으로 times배 촘촘히 채운다."""
    g = np.moveaxis(g, axis, 0)
    n = len(g)
    z = np.linspace(0, n - 1, (n - 1) * times + 1)
    i = np.minimum(z.astype(int), n - 2)
    f = (z - i).reshape(-1, 1, 1)
    slope = np.gradient(g, axis=0)
    out = (1 + 2 * f) * (1 - f) ** 2 * g[i] + f * (1 - f) ** 2 * slope[i] + f * f * (3 - 2 * f) * g[i + 1] + f * f * (f - 1) * slope[i + 1]
    return np.moveaxis(out, 0, axis)


def calm(g: np.ndarray) -> np.ndarray:
    """잔 떨림을 지우고 촘촘히 한다. 네 모서리는 그대로 둔다."""
    down = lambda v: blur(v.reshape(len(v), -1), 1.1).reshape(v.shape)
    along = lambda v: np.moveaxis(blur(np.moveaxis(v, 1, 0).reshape(v.shape[1], -1), 3).reshape(v.shape[1], v.shape[0], 3), 0, 1)
    out = along(down(g))
    out[[0, -1]], out[:, [0, -1]] = along(g[[0, -1]]), down(g[:, [0, -1]])
    out[[0, 0, -1, -1], [0, -1, 0, -1]] = g[[0, 0, -1, -1], [0, -1, 0, -1]]
    return finer(finer(out, 3, 0), 4, 1)


def corner(g: np.ndarray, r: float) -> np.ndarray:
    """깃 끝의 모서리를 반지름 r로 둥글린다."""
    g, n = g.copy(), len(g)
    for s in (g, g[:, ::-1]):
        far = length(s[-1])
        for j in np.flatnonzero(far < r):
            c = s[:, j].copy()
            l = length(c)
            short = r - np.sqrt(max(r * r - (r - far[j]) ** 2, 0))
            w = np.clip((l - l[-1] + .03) / .03, 0, 1)
            s[:, j] = np.stack([np.interp(l - short * w * np.linspace(0, 1, n), l, c[:, k]) for k in range(3)], -1)
    return g


def rooted(g: np.ndarray, cloth: Skin) -> np.ndarray:
    """꿰맨 선 아래로 옷의 겉면 속까지 이어 내려, 몸판에서 솟아난 한 장으로 보이게 한다."""
    rows, p = [], cloth.p
    d, i = cloth.near.near(g[0], 24)
    down = unit(blur(unit((p[i] * (d < .03)[..., None]).sum(1) / np.maximum((d < .03).sum(1), 1)[:, None] - g[0]), 3))      # 몸판이 있는 쪽. 앞단이 젖혀진 자리에서는 아래가 아니다
    for k in range(1, 6):
        q = g[0] + down * .0022 * k
        m, high = cloth.above(q)
        rows.append(q - m * ((high + .0006 * k) * ease(0, 5, k))[:, None])
    return np.concatenate([np.array(rows[::-1]), g])


def cut(n: int, long_: float, start: bool, end: bool) -> np.ndarray:
    """0에서 1까지의 나눔. 말린 끝(start, end) 곁은 촘촘하다."""
    g, b = np.linspace(0, 1, max(n, int(long_ / .003))), RIM[RIM < .45 * long_] / long_
    if start:
        g = np.r_[b, g[g > b[-1] + .001 / long_]]
    if end:
        g = np.r_[g[g < 1 - b[-1] - .001 / long_], 1 - b[::-1]]
    return g


def pick(g: np.ndarray, at: np.ndarray, axis: int) -> np.ndarray:
    g = np.moveaxis(g, axis, 0)
    z = at * (len(g) - 1)
    i = np.clip(z.astype(int), 0, len(g) - 2)
    f = (z - i).reshape(-1, 1, 1)
    return np.moveaxis(g[i] * (1 - f) + g[i + 1] * f, 0, axis)


def run(g: np.ndarray, axis: int) -> np.ndarray:
    """격자를 따라 처음부터 잰 길이."""
    d = np.linalg.norm(np.diff(g, axis=axis), axis=-1)
    return np.cumsum(np.concatenate([np.zeros_like(np.take(d, [0], axis)), d], axis), axis)


def plate(g: np.ndarray, thick: float, stitch: float, facing, seed: int, rib: float = 0) -> tuple:
    """격자 한 장을 두께가 있는 두 겹으로 짓는다. 아랫단 말고 세 끝은 접어 박은 단이라 둥글게 말린다.
    rib = 골지의 골 사이(m). 0이면 민자. (삼각형, 방향, 평평하게 편 자리, 닳은 정도, 박음질)."""
    tall, wide = np.median(run(g, 0)[-1]), np.median(run(g, 1)[:, -1])
    g = pick(pick(g, cut(len(g), tall, False, True), 0), cut(max(g.shape[1], round(wide / rib * 6) if rib else 0), wide, True, True), 1)
    down, along = run(g, 0), run(g, 1)
    ends = np.minimum(along, along[:, -1:] - along)
    far = np.minimum(down[-1:] - down, ends)
    n = unit(np.cross(np.gradient(g, axis=1), np.gradient(g, axis=0)))
    n *= np.sign((n[-1] * facing(g[-1])).sum()) or 1
    for _ in range(3):
        n[1:-1] = unit(n[:-2] + 2 * n[1:-1] + n[2:])
        n[:, 1:-1] = unit(n[:, :-2] + 2 * n[:, 1:-1] + n[:, 2:])
    flat = np.stack([along, down], -1)
    half = thick / 2 * np.sqrt(1 - (1 - np.clip(far / (thick / 2), 0, 1)) ** 2)
    pull = noise(flat, (120, 120), seed) * np.exp(-((far - stitch - .005) / .006) ** 2)
    skin = .00012 * noise(flat, (90, 120), seed + 1) + .00025 * noise(flat, (28, 40), seed + 2)
    front = half + .0003 * (1 - np.exp(-far / .002)) * np.exp(-np.maximum(far - stitch, 0) / .012)
    front = front + .00015 * np.clip(1 - ((far - stitch / 2) / (stitch / 2)) ** 2, 0, 1) - .0004 * np.exp(-((far - stitch) / .0009) ** 2) + (skin + .0003 * pull) * np.clip(far / .004, 0, 1)
    if rib:
        front = front + rib * .16 * np.cos(2 * np.pi * along / rib) * np.clip((far - .0004) / .0012, 0, 1)
    outer, inner = g + n * front[..., None], g - n * half[..., None]
    over = np.zeros_like(g)
    over[1:-1], over[-1] = g[2:] - g[:-2], g[-1] - g[-2]
    curl = np.clip(1 - far / (thick * .12), 0, 1)[..., None]
    rub = np.clip(.5 * np.exp(-far / .003) + .25 * pull, 0, 1)
    tri, way, sheet, worn = [], [], [], []
    for p, s in ((outer, 1), (inner, -1)):
        m = unit(np.cross(np.gradient(p, axis=1), np.gradient(p, axis=0)))
        m *= np.where((m * n * s).sum(-1, keepdims=True) < 0, -1, 1)
        m = unit(m * (1 - curl) + unit(over) * curl)
        for c in (((0, 0), (1, 0), (1, 1)), ((0, 0), (1, 1), (0, 1))):
            take = lambda v: np.stack([v[i:v.shape[0] - 1 + i, j:v.shape[1] - 1 + j] for i, j in c], -2).reshape(-1, 3, v.shape[-1])
            f, k = take(p), take(m)
            back = (np.cross(f[:, 1] - f[:, 0], f[:, 2] - f[:, 0]) * k.mean(1)).sum(1) < 0
            q = np.concatenate([f, k, take(flat), take(rub[..., None])], -1)
            q[back] = q[back][:, ::-1]
            for out, v in zip((tri, way, sheet, worn), np.split(q, (3, 6, 8), -1)):
                out.append(v)
    # 박음질: 바깥 끝을 따라 한 줄, 앞 끝선마다 접힌 자리에서 깃 끝까지 한 줄
    rows, deep = [], down[-1] - stitch
    ok = np.flatnonzero((deep > .004) & (ends[len(g) // 2] >= stitch))
    at = lambda v: np.array([[np.interp(deep[j], down[:, j], v[:, j, k]) for k in range(3)] for j in ok])
    if len(ok) > 9:
        rows.append(dashes(at(outer), at(n)))
    for p, m, a in ((outer, n, along), (outer[:, ::-1], n[:, ::-1], along[:, -1:] - along[:, ::-1])):
        t = int(p[:, 0, 2].argmax())
        l = run(p[:, :1], 0)[:, 0]
        ok = [i for i in range(t, len(p)) if l[-1] - l[i] > stitch and l[i] - l[t] > .004]
        at = lambda v: np.array([[np.interp(stitch, a[i], v[i, :, k]) for k in range(3)] for i in ok])
        if len(ok) > 9:
            rows.append(dashes(at(p), at(m)))
    return *(np.concatenate(v) for v in (tri, way, sheet, worn)), np.concatenate(rows) if rows else np.zeros((0, 8), "f4")


def dashes(p: np.ndarray, n: np.ndarray, long_: float = .0042, gap: float = .0026, r: float = .00026) -> np.ndarray:
    """박음질 한 줄. 땀마다 가죽을 살짝 누르며 들어갔다 나온다."""
    d, u = length(p), np.linspace(0, 1, 7)
    s = np.arange(int(d[-1] / (long_ + gap)))[:, None] * (long_ + gap) + gap / 2 + u * long_
    at = lambda v: np.stack([np.interp(s, d, v[:, i]) for i in range(3)], -1)
    q = at(p) + unit(at(n)) * (.0005 * np.sin(np.pi * u) - .0003)[None, :, None]
    return np.concatenate([q[:, :-1], q[:, 1:], np.full((len(s), 6, 2), r)], -1).reshape(-1, 8).astype("f4")


def put(w: Worn, name: str, tri, way, sheet=None, worn=None) -> None:
    """옷에 겉면을 더한다. sheet가 없으면 짜지 않은 것(단추)이다."""
    if sheet is None:
        tone = np.ones((len(tri), 3, 3))
    elif w.materials[name].get("kind") == "woven":
        tone = np.concatenate([sheet + [2, 1], worn], -1)
    else:
        q = sheet.reshape(-1, 2)
        tone = ((1 + .16 * np.clip(noise(q, (35, 35), 5), -1, 1.2) + .08 * noise(q, (300, 300), 8)) * (1 + 2.2 * worn.reshape(-1))).reshape(-1, 3, 1).repeat(3, -1)
    add = lambda k, a: np.concatenate([w.arrays[k], a]) if k in w.arrays else a
    w.arrays["tri:" + name] = add("tri:" + name, tri.astype("f4"))
    w.arrays["round:" + name] = add("round:" + name, np.concatenate([way.reshape(-1, 9), tone.reshape(-1, 9)], 1).astype("f4"))


def sew(w: Worn, thread: str, ends: np.ndarray) -> None:
    k = "ends:thread-" + thread
    w.arrays[k] = np.concatenate([w.arrays[k], ends]) if k in w.arrays else ends
    w.materials.setdefault("thread-" + thread, THREADS.get(thread))


def collar(w: Worn, step: dict, body) -> dict:
    """w의 목둘레에 깃을 단다. body = 옷을 입은 몸(Figure)."""
    name, thread = step.get("material", "fabric"), step.get("thread", "gold")
    if step.get("like") in w.materials:                                   # 몸판과 같은 천이되 이름이 다른 깃. 장면에서 따로 다룰 수 있다
        w.materials = {name: w.materials[step["like"]], **w.materials}
    if name not in w.materials:
        raise GarmentError(f"없는 재질입니다: {name!r}", "collar.material")
    if f"thread-{thread}" not in w.materials and thread not in THREADS:
        raise GarmentError(f"없는 실입니다: {thread!r}", "collar.thread")
    p = w.x[neckline(w, step["along"])].copy()
    for _ in range(4):
        p[1:-1] = (p[:-2] + 2 * p[1:-1] + p[2:]) / 4
    v = np.concatenate([a for a, _ in body.parts.values()])
    n = np.concatenate([normals(a, t) for a, t in body.parts.values()])
    on = ((v > p.min(0) - .10) & (v < p.max(0) + .12)).all(1)
    if on.sum() < 50:
        raise GarmentError("목둘레 곁에 몸이 없습니다. 옷을 입힌 그 몸을 적으십시오.", "--on")
    cloth, thick, stitch = Skin(w.x, w.normals), step.get("thick", .0046), step.get("stitch", .0062)
    out = p - [(p[0, 0] + p[-1, 0]) / 2, (p[:, 1].min() + p[:, 1].max()) / 2, 0]
    g = fold(p, unit(out * [1, 1, 0]), cloth, Skin(v[on], n[on]), step)
    cloth.count = 8
    snap = step.get("snap", {})
    if snap is not None:
        g = fasten(g, cloth, snap)
    g = rooted(corner(calm(close(g, thick)), .0085), cloth)
    if snap is not None:                                                     # 채운 단추 자리에 옅게 눌린 자국
        for s in (g, g[:, ::-1]):
            at = s[-1, 0] + unit(s[-18, 0] - s[-1, 0]) * .015 + unit(s[-1, 32] - s[-1, 0]) * .012
            d, m = np.linalg.norm(s - at, axis=-1), cloth.at(at[None])[0][0]
            s -= m * (.0011 * np.exp(-(d / .0050) ** 2) - .0004 * np.exp(-((d - .0095) / .0035) ** 2))[..., None]
    tri, way, sheet, worn, ends = plate(g, thick, stitch, lambda q: cloth.at(q)[0], step.get("seed", 3))
    put(w, name, tri, way, sheet, worn)
    sew(w, thread, ends)
    top = g[..., 2].max(0)
    return {"high": round(float((top - g[5, :, 2])[len(top) // 2]) * 1000, 1), "triangles": len(tri)}
