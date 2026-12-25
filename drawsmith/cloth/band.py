"""목둘레의 골지 띠와 앞트임 (ARCHITECTURE.md D-45).

띠를 몸판에 도드라진 무늬로 새기면 스웨터처럼 두껍고 끝이 없다. 골지를 반으로 접어 목둘레에 꿰맨 한 장으로 따로 짓고,
앞트임은 두 겹 띠 둘을 겹쳐 단추를 단다. 끝은 모두 접어 넣어 막는다."""
from __future__ import annotations

import numpy as np

from .collar import Skin, dashes, neckline, plate, put, rooted, sew, unit
from .fabric import THREADS, TRIMS
from .figure import normals
from .garment import GarmentError
from .line import blur, ease, even, length
from .worn import Worn

BUTTON = [(0, .60), (.42, .60), (.60, .68), (.72, .92), (.82, 1.), (.92, .95), (.98, .75), (1, .45), (.97, .12), (.88, 0)]
"""단추의 옆모습 (반지름의 몫, 두께의 몫). 가운데가 오목하고 테두리가 올라 있다."""


def around(w: Worn, body, p: np.ndarray, far: float) -> Skin:
    """선 p의 둘레에 있는 살."""
    v = np.concatenate([a for a, _ in body.parts.values()])
    n = np.concatenate([normals(a, t) for a, t in body.parts.values()])
    on = ((v > p.min(0) - far) & (v < p.max(0) + far)).all(1)
    if on.sum() < 50:
        raise GarmentError("그 자리에 몸이 없습니다. 옷을 입힌 그 몸을 적으십시오.", "--on")
    return Skin(v[on], n[on], 8)


def lapped(p: np.ndarray, tops: list[np.ndarray]) -> np.ndarray:
    """목둘레 선 p의 두 끝을 앞트임 띠의 앞 끝까지 잇는다. 앞트임이 없으면 그대로다."""
    for end in (0, -1):
        near = [t for t in tops if np.linalg.norm(t - p[end], axis=1).min() < .02 and np.linalg.norm(t - p[end - 1 if end else 0], axis=1).min() <= np.linalg.norm(t - p[0 if end else -1], axis=1).min()]
        if not near:
            continue
        t = min(near, key=lambda t: np.linalg.norm(t - p[end], axis=1).min())
        inner = p[min(8, len(p) - 1)] if end == 0 else p[max(-9, -len(p))]
        t = t if np.linalg.norm(t[0] - inner) < np.linalg.norm(t[-1] - inner) else t[::-1]     # 몸판 쪽에서 앞 끝으로
        rest = t[np.linalg.norm(t - p[end], axis=1).argmin() + 1:]
        p = np.concatenate([rest[::-1], p]) if end == 0 else np.concatenate([p, rest])
    return p


def band(w: Worn, step: dict, body) -> dict:
    """along의 목둘레에 high만큼 서는 골지 띠를 두른다. close = 살 쪽으로 붙는 정도(0 몸판을 이어 뻗음, 1 곧게 섬)."""
    name, thread, high = step.get("material", "fabric"), step.get("thread", "white"), step.get("high", .016)
    i = neckline(w, step["along"])
    p = w.x[i].copy()
    for _ in range(6):
        p[1:-1] = (p[:-2] + 2 * p[1:-1] + p[2:]) / 4
    own = p[[0, -1]].copy()
    p = lapped(p, w.tops)
    p = even(p, 201)
    first, last = (int(np.linalg.norm(p - q, axis=1).argmin()) for q in own)             # 앞트임 위로 이어진 데에는 몸판의 박음이 없다
    cloth, skin = Skin(w.x, w.normals, 8), around(w, body, p, .10)
    d, k = cloth.near.near(p, 30)
    m = (d < .035)[..., None]
    inner = (w.x[k] * m).sum(1) / np.maximum(m.sum(1), 1)                          # 몸판이 있는 쪽
    out = blur(cloth.at(p)[0], 4)
    along = unit(np.gradient(p, axis=0))
    on = p - inner
    on = unit(blur(unit(on - along * (on * along).sum(1, keepdims=True)), 5))       # 몸판을 그대로 이어 뻗은 쪽
    lean = step.get("close", .35)
    way = unit(on * (1 - lean) + np.array([0, 0, 1.0]) * lean)
    rows = np.linspace(0, 1, 9)
    g = p + way * (rows * high)[:, None, None]
    for r in range(1, len(rows)):                                                   # 살에 닿으면 얹히고, 뜬 데는 골지가 조여 붙는다
        n, far = skin.above(g[r])
        want = np.maximum(step.get("gap", .0022), far - step.get("pull", .006) * rows[r])
        g[r] += unit(blur(n, 4)) * blur((want - far)[:, None], 5)
    for _ in range(3):
        g[1:-1] = (g[:-2] + 2 * g[1:-1] + g[2:]) / 4
    g[1:] = np.stack([blur(r, 2) for r in g[1:]])
    g += out * .0006
    g = rooted(g, cloth)
    thick = step.get("thick", .0022)
    tri, turn, sheet, worn, _ = plate(g, thick, .002, lambda q: cloth.at(q)[0], step.get("seed", 3), step.get("rib", .0021))
    if name not in w.materials:
        raise GarmentError(f"없는 재질입니다: {name!r}", "band.material")
    if thread not in THREADS:
        raise GarmentError(f"없는 실입니다: {thread!r}", "band.thread")
    put(w, name, tri, turn, sheet, worn)
    for by in step.get("stitch", [.0022, .0056]):                                   # 띠 밑 몸판의 두 줄 박음
        q = p - on * by
        n, far = cloth.above(q)
        sew(w, thread, dashes(blur(q - n * (far - .0002)[:, None], 2)[first + 4:last - 3], n[first + 4:last - 3], .0030, .0009, .0002))
    return {"long": round(float(length(g[-1])[-1]) * 100, 1), "triangles": len(tri)}


def button(c: np.ndarray, n: np.ndarray, up: np.ndarray, size: float, thick: float) -> tuple:
    """네 구멍 단추. (몸, 구멍, 꿴 실)."""
    n = unit(n)
    u = unit(np.cross(up, n))
    v = np.cross(n, u)

    def lathe(at, rows, wide, step):
        a = np.linspace(0, 2 * np.pi, step + 1)
        g = np.array([[at + n * h + (u * np.cos(b) + v * np.sin(b)) * wide * k for b in a] for k, h in rows])
        t = np.concatenate([np.stack([g[:-1, :-1], g[1:, 1:], g[1:, :-1]], 2).reshape(-1, 3, 3), np.stack([g[:-1, :-1], g[:-1, 1:], g[1:, 1:]], 2).reshape(-1, 3, 3)])
        m = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        k = np.linalg.norm(m, axis=1)
        t, m = t[k > 1e-14], m[k > 1e-14] / k[k > 1e-14, None]
        m *= np.where((m * (t.mean(1) - at + n * thick * .2)).sum(1) < 0, -1, 1)[:, None]
        return t, np.repeat(m[:, None], 3, 1)

    face = lathe(c, [(k, h * thick) for k, h in BUTTON], size, 48)
    at = [c + n * .60 * thick + (u * i + v * j) * size * .17 for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    holes = [lathe(q, [(0, .00008), (1, .00008)], size * .085, 12) for q in at]
    s, ends = np.linspace(0, 1, 7)[:, None], []
    for i, j in ((0, 2), (1, 3)):
        w = unit(np.cross(n, at[j] - at[i]))
        for k in (-1, 0, 1):
            q = at[i] * (1 - s) + at[j] * s + n * (.00025 + .0005 * np.sin(np.pi * s)) + w * k * .00028
            ends.append(np.c_[q[:-1], q[1:], np.full((6, 2), .0002)])
    return face, tuple(np.concatenate(v) for v in zip(*holes)), np.concatenate(ends).astype("f4")


def placket(w: Worn, step: dict) -> dict:
    """panel의 한가운데에 앞트임을 단다. slit = 벌어진 자리의 가장자리, low = 아래 끝의 높이, wide = 띠의 폭, buttons = 단추의 높이, open = 위에서부터 푼 단추의 수."""
    name, thread, metal = step.get("material", "fabric"), step.get("thread", "white"), "trim-" + step.get("button", "shell")
    if name not in w.materials or metal[5:] not in TRIMS:
        raise GarmentError("없는 재질입니다.", "placket")
    j = w.panel(step["panel"])[0]
    flat = np.zeros((len(w.x), 2))
    flat[w.t[w.part == j]] = w.sheet[w.part == j]
    key = [k for k in w.edges if k.split(".")[0] == step["panel"] and k.split(".")[1].rstrip("~") == step["slit"]]
    if not key:
        raise GarmentError(f"없는 가장자리입니다: {step['slit']!r}", "placket.slit")
    e = np.abs(flat[w.edges[key[0]]])
    e = e[e[:, 1].argsort()]
    wide, low, top, thick = step.get("wide", .028), step["low"], e[-1, 1] - .0005, step.get("thick", .0016)
    y = np.linspace(top, low, max(20, round((top - low) / .004)))
    u = np.linspace(-wide / 2, wide / 2, 13)
    gap = np.interp(y, e[:, 1], e[:, 0], left=0)
    lap = 1 if step.get("lap", "left") == "left" else -1
    normal = w.normals
    cloth = Skin(w.x, normal, 6)
    lay = {}
    for s, lift in ((-lap, .0004), (lap, .0004 + thick * 1.25)):                                # 밑에 놓이는 띠부터
        g = np.zeros((len(y), len(u), 3))
        for r, (h, x0) in enumerate(zip(y, gap)):
            far = np.maximum(u, x0 + .0004) if x0 > 1e-4 else u                                                    # 벌어진 앞 끝 너머는 천이 뻗은 쪽으로 이어 그린다
            g[r] = w.at(j, np.c_[s * far, np.full(len(u), h)])
            if x0 > 1e-4:
                a, b = w.at(j, np.array([[s * (x0 + .0004), h], [s * (x0 + .010), h]]))
                g[r] += unit(a - b) * np.maximum(far - u, 0)[:, None]
        g = np.moveaxis(blur(np.moveaxis(g, 1, 0).reshape(len(u), -1), 1).reshape(len(u), len(y), 3), 0, 1)
        g = blur(g.reshape(len(y), -1), 2).reshape(g.shape)
        n = unit(np.cross(np.gradient(g, axis=1), np.gradient(g, axis=0)))
        n *= np.sign((n[-1] * cloth.at(g[-1])[0]).sum()) or 1
        g = g + n * (lift + thick / 2)
        lay[s] = g, n
        w.tops.append(g[0])
        tri, way, sheet, worn, ends = plate(g, thick, step.get("stitch", .0022), lambda q: cloth.at(q)[0], 5 + s)
        put(w, name, tri, way, sheet, worn)
        sew(w, thread, ends)
    g, n = lay[lap]
    row = lambda at, v: np.stack([np.interp(-np.atleast_1d(at), -y, v[:, len(u) // 2, k]) for k in range(3)], -1)
    box = step.get("box", .012)                                                                # 아래 끝의 네모 박음
    r = int(np.abs(y - low - box).argmin())
    keep = np.abs(u) < wide / 2 - .0022
    sew(w, thread, dashes(even((g[r] + n[r] * (thick / 2 + .0002))[keep], 40), np.repeat(n[r][len(u) // 2][None], 40, 0), .0022, .0008, .0002))
    size, deep = step.get("size", .0052), step.get("deep", .0024)
    for k in ("trim-hole", metal):
        w.materials.setdefault(k, TRIMS[k[5:]])
    for k, h in enumerate(sorted(step["buttons"], reverse=True)):
        loose = k < step.get("open", 0)
        a, m = (lay[-lap] if loose else (g, n))
        c, up = row(h, a)[0] + row(h, m)[0] * (thick / 2 + .0002), row(h + .004, a)[0] - row(h - .004, a)[0]
        (t, way), (ht, hw), ends = button(c, row(h, m)[0], unit(up), size, deep)
        put(w, metal, t, way)
        put(w, "trim-hole", ht, hw)
        sew(w, thread, ends)
        v = h + np.linspace(size * 1.25, -size * 1.25, 40)                                      # 단춧구멍: 가는 금과 그 둘레를 감친 실
        q, m = row(v, g) + row(v, n) * (thick / 2 + .0003), row(v, n)
        side = unit(np.cross(np.gradient(q, axis=0), m))
        a, b = q - side * .00025, q + side * .00025
        t = np.concatenate([np.stack([a[:-1], b[:-1], b[1:]], 1), np.stack([a[:-1], b[1:], a[1:]], 1)])
        put(w, "trim-hole", t, np.concatenate([np.repeat(m[:-1][:, None], 3, 1)] * 2))
        for s in (-1, 1):
            sew(w, thread, np.c_[q + side * s * .0003, q + side * s * .0012, np.full((40, 2), .0002)].astype("f4"))
    return {"long": round((top - low) * 100, 1), "buttons": len(step["buttons"])}
