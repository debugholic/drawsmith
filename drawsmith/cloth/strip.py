"""겉에 눕혀 박는 띠 (ARCHITECTURE.md D-45): 앞섶과 목둘레를 덮는 깃, 어깨에 걸친 끈.

색만 다르게 칠한 띠는 몸판에 그린 무늬처럼 보인다. 두께가 있는 한 장을 따로 지어 천 위에 눕히고, 두 긴 끝을 접어 박는다.
천의 잔주름은 건너뛰고 큰 굴곡만 따라간다."""
from __future__ import annotations

import numpy as np

from drawsmith.light.engine import Points

from .collar import Skin, dashes, plate, put, sew, unit
from .fabric import THREADS
from .garment import GarmentError
from .line import blur, even, length
from .worn import Worn

CELL = .005                                     # 띠를 짓는 격자의 칸(m)
UNDER = 2                                       # 덮인 자락 밑으로 더 밀어 넣는 칸


def chain(w: Worn, names: list[str]) -> np.ndarray:
    """적은 차례대로 이어진 가장자리의 꼭짓점 번호. 앞의 끝과 맞닿는 쪽으로 저마다 돌려 잇는다."""
    if lost := [k for k in names if k not in w.edges]:
        raise GarmentError(f"없는 가장자리입니다: {', '.join(lost)}", "strip.along")
    runs = [list(w.edges[k]) for k in names]
    if len(runs) > 1 and runs[0][-1] not in (runs[1][0], runs[1][-1]):
        runs[0] = runs[0][::-1]
    out = runs[0]
    for r in runs[1:]:
        if out[-1] not in (r[0], r[-1]):
            raise GarmentError("적은 차례대로 끝과 끝이 맞닿은 가장자리여야 합니다.", "strip.along")
        out = out + (r if r[0] == out[-1] else r[::-1])[1:]
    return np.array(out)


def covered(p: np.ndarray, up: np.ndarray, layers: list[np.ndarray]) -> np.ndarray:
    """바깥쪽(up) 가까이에 다른 겹이 덮고 있는 점."""
    out = np.zeros(len(p), bool)
    for v in layers:
        _, i = Points(v).near(p, min(24, len(v)))
        r = v[i] - p[:, None]
        high = (r * up[:, None]).sum(-1)
        off = np.linalg.norm(r - high[..., None] * up[:, None], axis=-1)
        out |= ((off < .012) & (high > .0012 + .6 * off) & (high < .04)).any(1)
    return out


def settle(g: np.ndarray, cloth: Skin, lift: float, soft: float) -> np.ndarray:
    """격자를 천 위 lift에 눕힌다. soft(칸)보다 좁은 골은 건너가고, 천이 솟은 데에서는 반드시 그 위에 있다."""
    for _ in range(3):
        n, far = (v.reshape(*g.shape[:2], -1) for v in cloth.above(g.reshape(-1, 3)))
        want = lift - far[..., 0]
        broad = np.stack([blur(r[:, None], soft)[:, 0] for r in want])
        g = g + n * np.maximum(broad, want - lift / 2)[..., None]
        g = np.stack([blur(r, 1.5) for r in g])
        g[1:-1] = (g[:-2] + 2 * g[1:-1] + g[2:]) / 4
    return g


def strip(w: Worn, step: dict) -> dict:
    """along의 가장자리나 path의 길을 따라 폭 wide의 띠를 얹는다. out = 가장자리 밖으로 넘어가는 폭."""
    name, like, thread = step["material"], step.get("like", "fabric"), step.get("thread", "white")
    if ("along" in step) == ("path" in step):
        raise GarmentError("along과 path 가운데 하나만 적습니다.", "strip")
    if like not in w.materials:
        raise GarmentError(f"없는 재질입니다: {like!r}", "strip.like")
    if thread not in THREADS:
        raise GarmentError(f"없는 실입니다: {thread!r}", "strip.thread")
    wide, lift, thick = step["wide"], step.get("lift", .0015), step.get("thick", .003)
    v, n = w.x, w.normals
    if "along" in step:
        i = chain(w, step["along"])
        p, up = w.x[i], n[i]
        t = w.x[w.t]
        near = Skin(w.x, n, 8)
        # 천이 있는 쪽: 가장자리 꼭짓점을 낀 삼각형들의 한가운데
        mid, count = np.zeros((len(w.x), 3)), np.zeros(len(w.x))
        for c in range(3):
            np.add.at(mid, w.t[:, c], t.mean(1))
            np.add.at(count, w.t[:, c], 1)
        inner = unit(mid[i] / count[i][:, None] - p)
        s, m = length(p), max(int(length(p)[-1] / CELL), 12)
        take = lambda a, k: blur(np.stack([np.interp(np.linspace(0, s[-1], m), s, a[:, j]) for j in range(3)], 1), k)
        p, up, inner = take(p, 2), unit(take(up, 5)), take(inner, 5)
        own = np.unique(w.t[np.isin(w.t, i).any(1)])                          # 그 가장자리를 낀 조각만 밑으로 삼는다. 겹친 앞자락의 다른 겹에 끌려가지 않는다
        own = np.isin(w.part, np.unique(w.part[np.isin(w.t, own).all(1)]))
        k = np.unique(w.t[own])
        cloth, first = Skin(v[k], n[k], 8), -step.get("out", .004)
        other = np.setdiff1d(np.unique(w.t), k)
        if len(other):                                                        # 다른 자락 밑으로 들어간 데에서 끝낸다. 얇은 천이 두꺼운 띠를 다 가리지 못해 뚫고 나온다
            open_ = np.flatnonzero(~covered(p, up, [v[other]]))
            runs = np.split(open_, np.flatnonzero(np.diff(open_) > 3) + 1)
            run = max(runs, key=len)
            if len(run) < 6:
                raise GarmentError("다른 자락에 모두 덮인 가장자리입니다.", "strip.along")
            keep = slice(max(run[0] - UNDER, 0), run[-1] + 1 + UNDER)
            p, up, inner = p[keep], up[keep], inner[keep]
    else:
        layers = [(v, n), *w.laid]                                            # 여러 겹이면 맨 바깥의 것만 밑으로 삼는다
        top = [~covered(a, b, [c for c, _ in layers]) for a, b in layers]
        cloth = near = Skin(np.concatenate([a[m] for (a, _), m in zip(layers, top)]), np.concatenate([b[m] for (_, b), m in zip(layers, top)]), 8)
        p = even(np.asarray(step["path"], float), max(int(length(np.asarray(step["path"], float))[-1] / CELL), 12))
        p = blur(p, 4)
        for _ in range(3):
            q, far = cloth.above(p)
            p = blur(p - q * (far - lift)[:, None], 4)
        up = unit(blur(cloth.at(p)[0], 6))
        inner, first = np.cross(up, np.gradient(p, axis=0)), -wide / 2
    go = unit(np.gradient(p, axis=0))
    side = np.cross(up, go)
    side = unit(side * np.sign((side * inner).sum())) if "along" in step else unit(side)
    rows = np.linspace(first, first + wide, max(int(wide / CELL), 4))
    g = settle(np.stack([p + side * r + up * lift for r in rows]), cloth, lift + thick / 2, step.get("span", .02) / CELL)
    tri, turn, sheet, worn, _ = plate(g, thick, .002, lambda q: near.at(q)[0], step.get("seed", 3), 0)
    w.materials[name] = {**w.materials[like], **({"color": step["color"], "dark": [c * .8 for c in step["color"]]} if "color" in step else {})}
    put(w, name, tri, turn, sheet, worn)
    at, way = tri.reshape(-1, 3)[::5].astype(float), turn.reshape(-1, 3)[::5].astype(float)
    top = (way * near.at(at)[0]).sum(1) > .7                                  # 접힌 끝과 밑면까지 넘기면, 위에 얹힐 띠가 그 옆 방향을 따라 천 속으로 꺼진다
    w.laid.append((at[top], way[top]))
    for by in (step.get("stitch", .004), wide - step.get("stitch", .004)) if step.get("stitch", .004) else ():
        q = np.stack([[np.interp(first + by, rows, g[:, j, c]) for c in range(3)] for j in range(g.shape[1])])
        m = unit(blur(cloth.at(q)[0], 3))
        sew(w, thread, dashes(blur(q + m * (thick / 2 + .0003), 2), m, .0040, .0022, .0003))
    return {"long": round(float(length(p)[-1]) * 100, 1), "triangles": len(tri)}
