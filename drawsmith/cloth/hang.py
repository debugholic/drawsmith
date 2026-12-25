"""입힌 옷을 제 무게로 다시 늘어뜨린다 (ARCHITECTURE.md D-45).

옷본을 두른 천은 몸과 떨어져 혼자 선 듯 보인다. 통을 정하고, 길이를 조금 남기고, 옆으로 버티는 힘을 빼면
천이 몸에 걸치고 신발에 얹혀 접힌다. 끝자락은 붙들지 않는다."""
from __future__ import annotations

import ctypes as C
from pathlib import Path

import numpy as np

from drawsmith.light import engine
from drawsmith.light.engine import Points

from .figure import push
from .garment import GarmentError
from .line import blur, ease
from .mesh import edges
from .uneven import noise
from .worn import Worn, table

LINK = np.dtype([("a", "i4"), ("b", "i4"), ("rest", "f4"), ("pull", "f4"), ("push", "f4")])
"""두 점을 잇는 끈. hang.cpp의 Link와 차례가 같아야 한다."""
CROSS, DOWN = (.024, .045, .07), ((.04, 1), (.12, 2), (.30, 3))      # 가로로 버티는 끈의 길이(m), 세로로 당기는 끈의 (길이, 몇 점에 하나)
THICK, SLIP, DAMP = .0065, .25, 2.5
SOURCE = Path(__file__).with_name("hang.cpp")
_LIB: C.CDLL | None = None


def library() -> C.CDLL:
    global _LIB
    if _LIB is None:
        _LIB = C.CDLL(str(engine.build(SOURCE)))
    return _LIB


def around(p: np.ndarray) -> float:
    """평면에 흩어진 점을 감싼 줄자의 길이."""
    q = sorted(map(tuple, p))

    def side(points):
        out = []
        for c in points:
            while len(out) > 1 and (out[-1][0] - out[-2][0]) * (c[1] - out[-2][1]) <= (out[-1][1] - out[-2][1]) * (c[0] - out[-2][0]):
                out.pop()
            out.append(c)
        return out

    ring = np.array(side(q)[:-1] + side(q[::-1])[:-1])
    return float(np.linalg.norm(ring - np.roll(ring, 1, 0), axis=1).sum())


def taper(x: np.ndarray, girth: list) -> tuple[np.ndarray, np.ndarray]:
    """(높이, 그 높이의 가로 배율). 두 갈래의 둘레를 재어 적어 둔 둘레보다 넓은 곳만 줄인다."""
    top = max(z for z, _ in girth)
    zs = np.linspace(min(z for z, _ in girth), top, 24)
    now = []
    for z in zs:
        rings = [x[(np.abs(x[:, 2] - z) < .012) & (x[:, 0] * s > 0)][:, :2] for s in (1, -1)]
        if min(map(len, rings)) < 8:
            raise GarmentError(f"높이 {z:.2f} m에서 두 갈래의 둘레를 잴 수 없습니다.", "girth")
        now.append(np.mean([around(r) for r in rings]))
    return zs, np.minimum(table(girth, zs) / np.array(now), 1)


def ties(w: Worn, reach: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """옷본에서 같은 조각의 (가로 짝, 세로 짝, 세로 짝의 길이)."""
    cross, down, long_ = [], [], []
    for j in range(len(w.panels)):
        m = w.part == j
        ids, first = np.unique(w.t[m], return_index=True)
        q = np.c_[w.sheet[m].reshape(-1, 2)[first], np.zeros(len(ids))]
        find = Points(q)

        def pair(dx, dy, step):
            a = np.arange(0, len(ids), step)
            d, b = find.near(q[a] + [dx, dy, 0], far=reach)
            ok = np.isfinite(d)
            return np.c_[ids[a[ok]], ids[b[ok]]]

        cross += [pair(k, 0, 1) for k in CROSS]
        for k, step in DOWN:
            down.append(pair(0, -k, step))
            long_.append(np.full(len(down[-1]), k))
    return np.concatenate(cross), np.concatenate(down), np.concatenate(long_)


def hang(w: Worn, step: dict, body, over: list[dict]) -> dict:
    """w의 천을 다시 늘어뜨린다. body = 몸(Figure), over = 천이 얹힐 신발 같은 것의 파일 배열. 잰 값을 돌려준다."""
    x, t, n = w.x, w.t, len(w.x)
    z, normal = x[:, 2], w.normals
    hold = lambda h: ease(step["free"], step["held"], h)                      # 0 놓아 준 자리, 1 붙든 자리
    size = float(np.median(np.linalg.norm(x[t[:, 0]] - x[t[:, 1]], axis=1)))
    seed, rough = step.get("seed", 1), step.get("uneven", .0010)
    q = np.c_[x[:, 0] * 2 + (x[:, 1] > np.median(x[:, 1])) * .7, z]
    bent = np.c_[q[:, 0] + .6 * z, z]                                         # 비스듬한 흔들림이 있어야 접힘이 층층이 가로로 서지 않는다
    start = x + normal * (rough * (noise(bent, (9, 14), seed) + .5 * noise(q, (16, 22), seed + 1)) * (1 - hold(z)))[:, None]

    zs, narrow = taper(x, step["girth"]) if step.get("girth") else (np.array([0, 1.0]), np.ones(2))
    wide = lambda h: 1 - (1 - np.interp(h, zs, narrow)) * ease(zs[-1] + .06, zs[-1] - .01, h)
    extra = lambda h: table(step["extra"], h) if step.get("extra") else 0 * h
    uneven = 1 + .35 * noise(q, (5, 6), seed + 2)

    def rest(a, b):                                                           # 세로로는 남는 길이를, 가로로는 줄인 통을 준다
        d = start[b] - start[a]
        l = np.linalg.norm(d, axis=1)
        c, h = (d[:, 2] / np.maximum(l, 1e-9)) ** 2, (z[a] + z[b]) / 2
        return l * np.sqrt((1 + extra(h) * (uneven[a] + uneven[b]) / 2) ** 2 * c + wide(h) ** 2 * (1 - c))

    e, at, count = edges(t, n)
    far = np.roll(t, -2, 1).reshape(-1)                                       # 모서리를 사이에 두고 마주 보는 두 점
    o = np.argsort(at, kind="stable")
    two = np.flatnonzero((at[o][1:] == at[o][:-1]))
    fold = np.c_[far[o][two], far[o][two + 1]]
    fold = fold[fold[:, 0] != fold[:, 1]]
    cross, down, long_ = ties(w, .75 * size)
    straight = lambda k: np.linalg.norm(x[k[:, 1]] - x[k[:, 0]], axis=1)
    mid = lambda k: (z[k[:, 0]] + z[k[:, 1]]) / 2
    bend = step.get("bend", .25)
    rows = [(e, rest(*e.T), 1, 1), (fold, rest(*fold.T), bend * .6, bend), (cross, straight(cross) * wide(z[cross[:, 0]]), 0, step.get("cross", .08)),
            (down, straight(down) * (1 + extra(mid(down))), .8, np.where(long_ < .06, step.get("down", .25), 0))]
    link = np.zeros(sum(len(k) for k, *_ in rows), LINK)
    link["a"], link["b"] = np.concatenate([k for k, *_ in rows]).T
    for name, i in (("rest", 1), ("pull", 2), ("push", 3)):
        link[name] = np.concatenate([np.broadcast_to(r[i], len(r[0])) for r in rows])
    link = link[np.random.default_rng(1).permutation(len(link))]              # 한쪽부터 풀면 천이 그쪽으로 쏠린다

    field = body.field(x.min(0) - .05, x.max(0) + .05, {})
    field = (np.float32(field[0]), np.int32(field[1]), rested(field, over))
    pin = np.where(z > step["held"], 1, .25 * hold(z)).astype("f4")
    room = table(step["gap"], z) if step.get("gap") else np.full(n, .0025)
    gap = np.minimum(depth(field, x) - .0005, room).astype("f4")              # 처음부터 살에 닿아 있던 천은 밀어내지 않는다
    y, speed = np.array(start, "f4", order="C"), np.zeros(1, "f4")
    work = np.array([step.get("seconds", 1.5), THICK, SLIP, DAMP], "f4")
    p = engine.ptr
    library().hang(p(work), n, len(link), p(y), p(pin), p(gap), p(link), *(p(np.ascontiguousarray(a)) for a in field), p(speed))
    y = y.astype(float)
    if not np.isfinite(y).all():
        raise GarmentError("늘어뜨리는 셈이 흩어졌습니다. extra나 bend를 낮추십시오.", "hang")
    mean, loose = w.neighbours(), (1 - hold(z))[:, None]
    for _ in range(4):                                                        # 그물눈만 한 떨림을 줄지 않게 고른다. 붙든 자리는 그대로 둔다
        y = y + .5 * loose * (mean(y) - y)
        y = y - .53 * loose * (mean(y) - y)
    if step.get("sharpen"):                                                   # 성긴 그물이 뭉갠 접힘의 높이를 되살린다
        was, w.x = w.swell(), y
        lift = np.clip(w.swell() - was, -.004, .004) * table(step["sharpen"], z)
        y = y + w.normals * lift[:, None] * loose
        w.x = x
    if step.get("firm") or step.get("folded"):
        y = y + (firm(w, step["firm"], y) if step.get("firm") else 0) * loose
        y = folded(w, step["folded"], y) if step.get("folded") else y
        free = z < step["held"]
        y[free] = push(y[free], (np.r_[field[0]], field[1], field[2]), .004)    # 솔기를 곧게 당긴 천이 살이나 신발에 파묻힌 데를 다시 뺀다
        for _ in range(6 if step.get("folded") else 0):                       # 접단 앞이 신발 혀에 걸리면 그 자리만 꺾이지 않고 앞이 통째로 밀려 나가 얹힌다
            y = folded(w, {**step["folded"], "round": .022}, cover(w, y, over, np.zeros(0, int), free, .004))
    y = cover(w, y, over, np.unique(e[count == 1]), z < step["held"])
    moved = np.linalg.norm(y - x, axis=1)
    w.reshape(y)
    return {"moved": [round(float(v) * 1000, 1) for v in np.percentile(moved, (50, 99))], "speed": round(float(speed[0]), 3)}


def edge(w: Worn, names: list[str], where: str) -> dict:
    """이름이 맞는 가장자리와 그 거울 짝의 꼭짓점."""
    got = {k: v for k, v in w.edges.items() if ".".join(p.rstrip("~") for p in k.split(".")) in names}
    if not got:
        raise GarmentError(f"없는 가장자리입니다: {', '.join(names)}", where)
    return got


def folded(w: Worn, d: dict, y: np.ndarray) -> np.ndarray:
    """접어 올린 밑단은 서너 겹이라 날카롭게 꺾이지 않는다. 가장자리 along에서 wide까지는 옮겨 간 거리를 이웃과 고르게 하여 둥글게만 휘게 한다."""
    i, wide = np.concatenate(list(edge(w, d["along"], "hang.folded.along").values())), d.get("wide", .06)
    far = Points(w.x[i]).near(w.x)[0].reshape(-1)
    share, mean, off = ease(wide * 1.5, wide * .9, far)[:, None], w.neighbours(), y - w.x
    size = float(np.median(np.linalg.norm(w.x[w.t[:, 0]] - w.x[w.t[:, 1]], axis=1)))
    for _ in range(int(np.clip(round((d.get("round", .03) / size) ** 2 * 4), 1, 400))):
        off = off + share * (mean(off) - off)
    return w.x + off


def firm(w: Worn, d: dict, y: np.ndarray) -> np.ndarray:
    """솔기 along이 곧게 떨어지도록 천을 옮길 거리. 솔기는 여러 겹이라 접히지 않고, 접힘은 솔기에 닿기 전에 잦아든다.

    솔기는 늘어뜨리기 전에 옷본대로 곧게 선 자리(w.x)로 돌아가되, 높이는 내려앉은 대로 둔다. hold = 돌아가는 몫, wide = 솔기 곁에서 접힘이 잦아드는 폭(m)."""
    x, hold, wide = w.x, d.get("hold", .85), d.get("wide", .035)
    out = np.zeros_like(y)
    for v in edge(w, d["along"], "hang.firm.along").values():
        i = v[np.argsort(x[v, 2])]
        h = np.arange(x[i[0], 2], x[i[-1], 2], .01)                            # 1 cm마다
        read = lambda a: np.stack([np.interp(h, a[i, 2][np.argsort(a[i, 2])], a[i, c][np.argsort(a[i, 2])]) for c in (0, 1)], -1)
        off = hold * (blur(read(x), 3) - read(y))
        slow = blur(off, 7)                                                    # 통이 통째로 옆으로 밀린 만큼은 넓게, 접힘만큼은 솔기 곁만 옮긴다
        far, near = Points(x[i]).near(x, 1)
        far, z = far.reshape(-1), y[:, 2]
        same = np.sign(x[:, 0]) == np.sign(np.median(x[i, 0]))
        for part, reach in ((slow, max(.09, wide * 2.5)), (off - slow, wide)):
            m = np.exp(-(far / reach) ** 2) * same
            out[:, :2] += np.stack([np.interp(z, h, part[:, c]) for c in (0, 1)], -1) * m[:, None]
    return out


def cover(w: Worn, y: np.ndarray, over: list[dict], rim: np.ndarray, free: np.ndarray, room: float = .002, most: float = .02) -> np.ndarray:
    """거리장보다 가는 것(신발 끈과 혀)이 천을 뚫고 나온 자리를 덮는다. 끝단(rim) 밖으로 나온 것은 그대로 둔다."""
    if not over:
        return y
    was, w.x = w.x, y
    way, mean = w.normals, w.neighbours()
    w.x = was
    v = np.concatenate([z[k].reshape(-1, 3) for z in over for k in z if k.startswith("tri:")]).astype(float)
    v = v[((v > y.min(0) - most) & (v < y.max(0) + most)).all(1)]
    if not len(v):
        return y
    d, i = Points(y).near(v, 1, far=most)
    d, i = d.reshape(-1), i.reshape(-1)
    ok = np.isfinite(d)
    d, i, v = d[ok], i[ok], v[ok]
    out = ((v - y[i]) * way[i]).sum(1)
    ok = (out > -room) & (d * d - out * out < .006 ** 2) & free[i] & ~np.isin(i, rim)
    need = np.zeros(len(y))
    np.maximum.at(need, i[ok], out[ok] + room)
    lift = need = need[:, None]
    size = float(np.median(np.linalg.norm(y[w.t[:, 0]] - y[w.t[:, 1]], axis=1)))
    for _ in range(int(np.clip(round((.03 / size) ** 2 * 4), 6, 60))):          # 뚫린 자리만 솟지 않게 둘레 3 cm까지 완만하게 든다
        lift = np.maximum(need, mean(lift))
    return y + way * lift


def depth(field: tuple, x: np.ndarray) -> np.ndarray:
    lo, size, S = field
    i = np.clip(((x - lo[:3]) / lo[3]).astype(int), 0, size - 1)
    return S[tuple(i.T)]


def rested(field: tuple, over: list[dict]) -> np.ndarray:
    """거리장에 얹힐 것들을 더한다. over의 겉면은 바깥을 보는 방향을 갖고 있다."""
    lo, size, S = field
    S = np.ascontiguousarray(S, "f4")
    for z in over:
        keys = [k[4:] for k in z if k.startswith("tri:")]
        v = np.concatenate([z["tri:" + k].reshape(-1, 3) for k in keys]).astype(float)
        way = np.concatenate([z["round:" + k][:, :9].reshape(-1, 3) for k in keys]).astype(float)
        _, i = np.unique(np.round(v / .0015).astype(np.int64) @ np.array([1, 1 << 21, 1 << 42]), return_index=True)
        v, way = v[i], way[i]
        a, b = (np.clip((v.min(0) - .03 - lo[:3]) / lo[3], 0, size).astype(int), np.clip((v.max(0) + .03 - lo[:3]) / lo[3] + 1, 0, size).astype(int))
        if (b <= a).any():
            continue
        box = tuple(slice(*s) for s in zip(a, b))
        q = np.stack(np.meshgrid(*[lo[k] + lo[3] * np.arange(a[k], b[k]) for k in range(3)], indexing="ij"), -1).reshape(-1, 3)
        d, i = Points(v).near(q, 6)
        k = 1 / (d + .003) ** 2
        s = (np.einsum("nki,nki->nk", q[:, None] - v[i], way[i]) * k).sum(1) / k.sum(1)
        S[box] = np.minimum(S[box], np.where(np.abs(s) < d[:, 0], np.where(s > 0, d[:, 0], s), s).reshape(S[box].shape))
    return S
