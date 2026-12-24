"""입체 몸의 손끝을 스스로 찾아 손톱을 얹는다 (ARCHITECTURE.md D-39).

손의 자세를 묻지 않는다. 겉을 따라 잰 거리로 손가락을 가르고, 손등 쪽은 왼손인지 오른손인지로 정하므로 편 손에서도 주먹에서도 같은 자리가 나온다.
어느 꼬리표가 손인지, 손톱이 손가락 너비의 몇 배인지, 무슨 색인지는 파일이 정한다.

손톱 파일:
    {"format": "drawsmith.nails/1", "unit": 25.7,                      몸의 길이에 곱하면 cm
     "hands": [{"labels": [9], "side": 1}, {"labels": [14], "side": -1}],   손의 꼬리표와 왼손(1)·오른손(-1)
     "plates": [{"wide": 0.7, "long": 0.75}, ...],                     첫째는 따로 갈라진 손가락(엄지), 나머지는 그 옆부터 차례로. 손가락 너비의 배수
     "inset": 0.12, "lift": 0.05, "arch": 0.06,                        손끝에서 물리는 몫, 살 위로 뜨는 몫, 가로로 둥근 몫. 모두 손가락 너비의 배수
     "materials": {"nail": {"color": [...], "rough": 0.3}},
     "tint": [{"along": "length", "stops": [[0, [...]], [1, [...]]]}]}  손끝(0)에서 뿌리(1)로 가는 빛깔

--points로는 손가락마디의 자리를 이음점 파일({"joints": {...}}, 몸의 길이 단위)로 남긴다. 이름은 「손의 name(없으면 차례).손가락 차례.tip」과 「….root」다.
비례 파일(D-40)이 이것을 읽어 손가락을 제 방향대로 줄인다.
나오는 것은 사물 파일(`drawsmith.object/1`)이라 장면에 `{"use": "object", "file": ...}`로 놓는다.
"""
from __future__ import annotations

import heapq
import json
from pathlib import Path

import numpy as np

from .figure import FigureError
from .resize import Net, load, need, read

FORMAT = "drawsmith.nails/1"
SIZE = 33                                     # 손톱 하나의 한 방향 점 수
BRANCH = 0.5                                  # 손가락 하나를 찾은 뒤 지울 둘레. 가장 먼 손끝까지 거리의 비
ROOT = 4.2                                    # 손끝에서 이만큼(손끝마디 너비의 배수) 떨어진 고리를 손가락의 뿌리로 본다
PROUD = 0.12                                  # 이만큼(가장 먼 손끝까지 거리의 비) 뻗어 나와야 손가락이다


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


class Walk:
    """그물의 모서리를 따라 잰 가장 짧은 거리."""

    def __init__(self, v: np.ndarray, net: Net):
        a, b = np.r_[net.a, net.b], np.r_[net.b, net.a]
        o = np.argsort(a, kind="stable")
        self.to, self.at = b[o].tolist(), np.searchsorted(a[o], np.arange(len(v) + 1)).tolist()
        self.far = np.linalg.norm(v[a[o]] - v[b[o]], axis=1).tolist()

    def __call__(self, start) -> np.ndarray:
        d = [np.inf] * (len(self.at) - 1)
        heap = [(0.0, int(i)) for i in np.atleast_1d(start)]
        for _, i in heap:
            d[i] = 0.0
        while heap:
            x, i = heapq.heappop(heap)
            if x > d[i]:
                continue
            for k in range(self.at[i], self.at[i + 1]):
                y, j = x + self.far[k], self.to[k]
                if y < d[j]:
                    d[j] = y
                    heapq.heappush(heap, (y, j))
        return np.array(d)


def meeting(d: np.ndarray, net: Net, tips) -> np.ndarray:
    """끝 둘이 이어지려면 뿌리 쪽으로 어디까지 내려가야 하는지. 늦게 만날수록 작다."""
    up = list(range(len(d)))

    def top(i):
        while up[i] != i:
            up[i] = up[up[i]]
            i = up[i]
        return i

    out = np.full((len(tips), len(tips)), np.inf)
    low = np.minimum(d[net.a], d[net.b])
    for k in np.argsort(-low, kind="stable"):
        i, j = top(int(net.a[k])), top(int(net.b[k]))
        if i == j:
            continue
        one, two = [[n for n, t in enumerate(tips) if top(t) == g] for g in (i, j)]
        for p in one:
            for q in two:
                out[p, q] = out[q, p] = low[k]
        up[i] = j
    return out


class Hand:
    def __init__(self, v, tris, root, count: int, where: str):
        self.v, self.t, self.net = v, tris, Net(tris, len(v))
        c = v[tris]
        n = np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0])
        self.n = unit(np.stack([np.bincount(tris.ravel(), np.repeat(n[:, k], 3), len(v)) for k in range(3)], 1))
        walk = Walk(v, self.net)
        self.d = walk(root)
        self.d[~np.isfinite(self.d)] = 0
        left, tips, far = self.d.copy(), [], []
        for _ in range(count):
            i = int(left.argmax())
            tips.append(i)
            far.append(walk(i))
            left[far[-1] < self.d.max() * BRANCH] = 0
        meet = meeting(self.d, self.net, tips)
        proud = self.d[tips] - np.where(np.isfinite(meet), meet, 0).max(1) > PROUD * self.d.max()          # 모서리가 아니라 뻗어 나온 것인지
        if not proud.all():
            raise FigureError(f"손끝을 {int(proud.sum())}개만 찾았습니다. {count}개가 있어야 합니다.", where)
        order = self.sort(meet, np.array(far))
        self.tips, self.far = [tips[k] for k in order], np.array(far)[order]
        self.near = self.far.argmin(0)

    def sort(self, m, far) -> list:
        """가장 뿌리 가까이에서 갈라진 것이 첫째, 나머지는 그 옆부터."""
        first = int(np.where(np.isfinite(m), m, -np.inf).max(1).argmin())
        reach = self.d.max() * BRANCH * 0.9
        base = np.array([self.v[np.abs(f - reach) < reach * 0.08].mean(0) for f in far])
        rest = [k for k in range(len(far)) if k != first]
        return [first] + sorted(rest, key=lambda k: np.linalg.norm(base[k] - base[first]))

    def ring(self, k: int, at: float, width: float) -> np.ndarray:
        """손가락 k에서 손끝부터 at만큼 떨어진 고리의 점들."""
        for w in (width, 2 * width, 4 * width):
            on = (np.abs(self.far[k] - at) < w) & (self.near == k)
            if on.sum() > 5:
                return self.v[on]
        raise FigureError("손가락이 너무 성깁니다.", f"손가락 {k + 1}")

    def girth(self, k: int) -> float:
        """손끝마디의 너비."""
        w = self.d.max() * 0.08
        for _ in range(4):
            p = self.ring(k, w * 1.3, w * 0.08)
            q = p - p.mean(0)
            along = unit(self.v[self.tips[k]] - p.mean(0))
            q = q - np.outer(q @ along, along)
            w = 2 * np.percentile(np.linalg.norm(q, axis=1), 90)
        return float(w)


def plate(h: Hand, k: int, way: np.ndarray, look: dict, spec: dict) -> np.ndarray:
    """손가락 k의 손톱을 이루는 점들. way = 첫째는 손톱이 보는 쪽의 어림(그 가까이에서 가장 넓고 평평한 쪽을 찾는다), 나머지는 손가락을 가로지르는 쪽."""
    w = h.girth(k)
    wide, long = look["wide"] * w, look["long"] * w
    along = unit(h.ring(k, 0.45 * w, 0.1 * w).mean(0) - h.ring(k, 1.5 * w, 0.1 * w).mean(0))
    on = (h.near == k) & (h.far[k] < 2.0 * w)
    p, n = h.v[on], h.n[on]
    if k == 0:
        g = np.random.default_rng(0).normal(size=(4000, 3))
        g = unit(g)
        g = g[(g @ way > 0.2) & (np.abs(g @ along) < 0.6)]
        y = n[h.far[k][on] < 1.6 * w]
        up = g[((y @ g.T) > np.cos(np.radians(14))).sum(0).argmax()]
        along = unit(along - up * (along @ up))
    else:
        up = unit(np.cross(way, along))
    side, mid = np.cross(along, up), p.mean(0)
    x, y, z = (p - mid) @ side, (p - mid) @ along, (p - mid) @ up
    ok = n @ up > 0.05
    end = y.max() - spec.get("inset", 0.12) * w
    band = ok & (y > end - long) & (y < end)
    mx = (x[band].max() + x[band].min()) / 2
    X, Y = (x - mx) / (wide / 2), (end - y) / long
    fit = ok & (np.abs(X) < 1.15) & (Y > 0.12) & (Y < 1.25)
    if fit.sum() < 12:
        raise FigureError("손톱을 놓을 겉이 성깁니다.", f"손가락 {k + 1}")
    form = lambda a, b: np.stack([np.ones_like(a), a, b, a * a, a * b, b * b], -1)
    c = np.linalg.lstsq(form(X[fit], Y[fit]), z[fit], rcond=None)[0]
    c[3] = min(c[3], -spec.get("arch", 0.06) * w)
    b, a = np.meshgrid(np.linspace(0, 1, SIZE), np.linspace(-1, 1, SIZE), indexing="ij")
    root = np.where(b > 0.55, np.sqrt(np.clip(1 - (np.clip(b - 0.55, 0, 1) / 0.45) ** 2.6, 0, 1)), 1)
    tip = np.where(b < 0.34, np.sqrt(np.clip(1 - ((0.34 - b) / 0.40) ** 2, 0, 1)), 1)
    a = a * root * tip
    top = form(a, b) @ c
    q, s = np.stack([a.ravel() * wide / 2 + mx, end - b.ravel() * long], 1), np.stack([x[ok], y[ok]], 1)
    skin = z[ok][((q[:, None] - s[None]) ** 2).sum(-1).argmin(1)].reshape(a.shape)
    lift = spec.get("lift", 0.05) * w
    top = top + lift + max(np.percentile(skin - top - lift, 70) + 0.02 * w, 0)                    # 살에 묻히지 않게
    rows = mid + (a * wide / 2 + mx)[..., None] * side + (end - b * long)[..., None] * along + top[..., None] * up
    return np.pad(rows, [(1, 1), (1, 1), (0, 0)], mode="edge") - np.pad(np.zeros(a.shape), 1, constant_values=0.12 * w)[..., None] * up     # 테두리는 살 속으로


def nails(body, spec: dict):
    """(손톱마다의 점들 [m], 손마다 찾은 것)."""
    meta, z = body
    need(spec, ("hands", "plates"), "손톱파일")
    v, t, label = z["body_V"].astype(float), z["body_T"].astype(int), z["body_J"]
    out, found = [], []
    for i, one in enumerate(spec["hands"]):
        where = f"hands[{i}]"
        need(one, ("labels", "side"), where)
        mine = np.isin(label, one["labels"])
        some = mine[t]
        inside, border = t[some.all(1)], t[some.any(1) & ~some.all(1)]
        if not len(inside) or not len(border):
            raise FigureError(f"꼬리표 {one['labels']}의 겉이 없거나 몸과 이어지지 않습니다.", where)
        used = np.unique(inside)
        to = np.full(len(v), -1)
        to[used] = np.arange(len(used))
        root = to[np.unique(border)]
        h = Hand(v[used], to[inside], root[root >= 0], len(spec["plates"]), where)
        w = [h.girth(k) for k in range(len(h.tips))]
        base = [h.ring(k, 3.2 * w[k], 0.2 * w[k]).mean(0) for k in range(len(w))]
        across = unit(base[1] - base[-1]) * np.sign(one["side"])                                   # 뼘을 가로지르는 쪽. 두 손에서 뒤집힌다
        back = np.cross(across, unit(np.mean(base[1:], 0) - h.v[root[root >= 0]].mean(0)))         # 손등이 보는 쪽
        for k, look in enumerate(spec["plates"]):
            rows = plate(h, k, unit(across * np.sign(one["side"]) + back) if k == 0 else across, look, spec)
            out.append(rows * spec.get("unit", 1) / 100)
        name = one.get("name", str(i + 1))
        joints = {f"{name}.{k + 1}.{end}": h.ring(k, at * w[k], 0.2 * w[k]).mean(0).round(5).tolist() for k in range(len(w)) for end, at in (("tip", 0.3), ("root", ROOT))}
        found.append({"joints": joints, "widths": [round(x * spec.get("unit", 1), 2) for x in w], "tips": h.v[h.tips].round(3).tolist()})
    return out, found


def run(body, spec, out, points=None) -> dict:
    spec, out = read(spec, FORMAT), Path(out)
    rows, found = nails(load(body), spec)
    mats = spec.get("materials", {"nail": {"color": [0.6, 0.3, 0.22], "rough": 0.3}})
    name = next(iter(mats))
    parts = [{"make": "net", "material": name, "rows": (np.stack([p[..., 0], -p[..., 2], p[..., 1]], -1) * 100).round(4).tolist(),
              **({"tint": spec["tint"]} if "tint" in spec else {})} for p in rows]
    out.write_text(json.dumps({"format": "drawsmith.object/1", "unit": 0.01, "materials": mats, "parts": parts}), encoding="utf-8")
    if points:
        Path(points).write_text(json.dumps({"joints": {k: v for h in found for k, v in h["joints"].items()}}, ensure_ascii=False, indent=1), encoding="utf-8")
    return {"out": str(out), "count": len(rows), "hands": found}
