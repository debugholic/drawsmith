"""몸의 흠을 스스로 찾는다: 살결, 좌우, 뼈대, 움직임 (ARCHITECTURE.md D-59).

눈으로 훑는 검사는 볼 때마다 다른 곳을 놓친다. 그래서 온몸을 같은 자로 재고, 벗어난 자리를 이름, 높이, 크기와 함께 적고,
그 자리를 색칠한 큰 그림으로 남긴다. 재지 못한 것은 빼지 않고 재지 못했다고 적는다.

몸은 몸 파일(`drawsmith.figure/1`)이거나 몸 꾸러미 폴더다. 움직인 몸도 몸 파일이거나, 꾸러미일 때는 자세 파일이다.
움직인 몸은 선 몸과 꼭짓점의 수와 차례가 같아야 한다.

검사 파일 (모두 고를 수 있다):
    {"format": "drawsmith.flaws/1", "unit": 24.8,
     "limits": {"bump": 0.6, ...},                  LIMITS의 값을 바꾼다. null이면 그 검사를 끈다
     "skip": ["head", "hand_tip.left"],             이 관절에 가까운 살과 뼈는 보지 않는다(귀, 손가락처럼 본디 잔굴곡이 많은 곳)
     "meant": [["waist", "앞"]],                    일부러 둔 굴곡(배꼽, 등골). 살결에서 찾은 것 가운데 이 관절과 쪽이면 흠으로 세지 않고 따로 적는다
     "bones": [["hip.left", "knee.left"]],          뼈. 꾸러미이면 없어도 된다
     "limbs": [["hip.left", "knee.left"]],          굵기를 잴 관. 없으면 이름이 좌우로 나뉜 뼈 가운데 긴 것
     "muscle": 2.2, "fat": 0.85}                    꾸러미의 몸을 고른다
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .figure import FORMAT as BODY
from .figure import FigureError, figure, load_pack
from .resize import Net, load, read
from .sketch import raster, vertex_normals

FORMAT = "drawsmith.flaws/1"
LIMITS = {                                    # 뜻과 단위. unit이 cm이면 cm
    "turned": 0.0,                            # 둘레와 반대쪽을 보는 면: 두 방향의 cos이 이보다 작으면 뒤집힌 면
    "bump": 0.25,                             # 둘레의 매끈한 면에서 솟거나 꺼진 높이
    "ripple": 0.8,                            # 살결이 자잘하게 일렁이는 각도(도). 근육의 굴곡처럼 너른 것은 세지 않는다
    "crease": 25,                             # 살갗이 꺾여 접힌 깊은 금의 각도(도). 이 둘레는 우글거림으로 겹쳐 세지 않는다
    "flat": 0.30,                             # 둘레에서 곧은 토막이 차지하는 몫
    "step": 0.05,                             # 굵기가 앞뒤의 흐름에서 튄 비
    "mirror": 0.30,                           # 좌우를 뒤집어 겹쳤을 때의 거리
    "bone": 0.30,                             # 뼈와 살갗 사이의 가장 얇은 두께
    "length": 0.02,                           # 좌우의 뼈, 또는 움직이기 전후 뼈 길이의 비
    "wrinkle": 1.0,                           # 움직이며 늘어난 우글거림(도)
    "stretch": 2.6,                           # 살갗의 넓이가 늘어나거나 줄어든 배수
    "girth": 0.22,                            # 같은 살을 두른 굵기(넓이)가 달라진 비
    "volume": 0.05,                           # 온몸의 부피가 달라진 비
    "dig": 0.80,                              # 다른 살 속으로 파고든 깊이
}
SAY = {"turned": "뒤집힌 면", "bump": "솟거나 꺼진 자리", "ripple": "우글거림", "crease": "깊은 금", "flat": "납작한 면", "step": "갑자기 달라지는 굵기", "mirror": "좌우가 다름", "bone": "살 밖으로 나온 뼈",
       "length": "뼈 길이가 다름", "wrinkle": "움직이며 생긴 우글거림", "stretch": "살갗이 늘어나거나 쪼그라듦", "girth": "움직이며 달라진 굵기", "volume": "부피가 달라짐",
       "dig": "살이 살 속으로 파고듦"}
PAINT = {"turned": (150, 0, 200), "bump": (30, 170, 200), "ripple": (235, 40, 30), "crease": (120, 70, 20), "mirror": (30, 110, 240), "wrinkle": (235, 40, 30), "stretch": (240, 150, 0), "dig": (0, 150, 90)}
SPAN = 1.4                                    # 솟거나 꺼진 자리를 보는 너비
FINE = 2.5                                    # 이보다 짧은 물결을 우글거림으로 본다
SMALL = 1.0                                   # 이보다 좁은 자리(넓이)는 점 하나의 잡티로 본다
AROUND = 72                                   # 한 점의 둘레로 보는 꼭짓점의 수
CLOSE = 8                                     # 가까이서 다시 그려 줄 흠의 수
RINGS = np.linspace(0.15, 0.85, 15)           # 관을 따라 굵기를 재는 자리


class Body:
    def __init__(self, v, t, joints: dict, unit: float, name: str = "", extra=()):
        used, t = np.unique(np.asarray(t, int), return_inverse=True)            # 어느 면에도 쓰이지 않는 꼭짓점은 버린다
        self.name, self.v, self.t = name, np.asarray(v, float)[used] * unit, t.reshape(-1, 3)
        self.joints = {k: np.asarray(p, float) * unit for k, p in joints.items()}
        self.n = vertex_normals(self.v, self.t)
        self.extra = [(np.asarray(a, float) * unit, np.asarray(b, int)) for a, b in extra]   # 따로 지은 머리처럼 몸을 막아 주는 덩어리

    def area(self) -> np.ndarray:
        a, b, c = (self.v[self.t[:, k]] for k in range(3))
        s = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 6
        return sum(np.bincount(self.t[:, k], s, len(self.v)) for k in range(3))

    def volume(self) -> float:
        e = np.sort(np.concatenate([self.t[:, [0, 1]], self.t[:, [1, 2]], self.t[:, [2, 0]]]), 1)
        e, many = np.unique(e, axis=0, return_counts=True)
        rim = np.unique(e[many == 1])                                          # 목이 열린 몸이면 그 자리를 평평하게 막은 셈으로 친다
        a, b, c = (self.v[self.t[:, k]] - (self.v[rim].mean(0) if len(rim) else 0) for k in range(3))
        return float((a * np.cross(b, c)).sum() / 6)

    def within(self, p: np.ndarray) -> np.ndarray:
        """점이 살 안에 있는가. 면마다 점을 둘러싼 각을 모두 더한다."""
        total = np.zeros(len(p))
        for v, t in [(self.v, self.t), *self.extra]:
            x, y, z = (v[t[:, k]] for k in range(3))
            n = np.cross(y - x, z - x) / 2
            m = (x + y + z) / 3
            wide = np.sqrt(np.maximum(((x - m) ** 2).sum(1).max(), 1e-12))
            for i, q in enumerate(p):
                d = m - q
                s = (d * d).sum(1)
                near = s < (6 * wide) ** 2                                      # 먼 면은 점으로 보아도 넉넉하다
                total[i] += ((d * n).sum(1)[~near] / s[~near] ** 1.5).sum() / (4 * np.pi)
                a, b, c = x[near] - q, y[near] - q, z[near] - q
                la, lb, lc = (np.sqrt((u * u).sum(1)) for u in (a, b, c))
                low = la * lb * lc + (a * b).sum(1) * lc + (b * c).sum(1) * la + (c * a).sum(1) * lb
                total[i] += np.arctan2((a * np.cross(b, c)).sum(1), low).sum() / (2 * np.pi)
        return total > 0.5


class Finder:
    def __init__(self, rest: Body, spec: dict, bones, limbs, unit: float):
        from drawsmith.light.engine import Points

        self.r, self.bones, self.limbs, self.unit = rest, bones, limbs, unit
        self.net, self.found, self.left = Net(rest.t, len(rest.v)), [], []
        given = spec.get("limits", {})
        if lost := set(given) - set(LIMITS):
            raise FigureError(f"모르는 검사입니다: {', '.join(sorted(lost))}. 가능한 값: {', '.join(LIMITS)}", "limits")
        self.limit = {**LIMITS, **given}
        self.names = list(rest.joints)
        if lost := set(spec.get("skip", [])) - set(self.names):
            raise FigureError(f"없는 관절입니다: {', '.join(sorted(lost))}", "skip")
        self.home = self.belong()
        self.look = ~np.isin(np.array(self.names)[self.home], spec.get("skip", []))
        self.size = rest.area()
        q = np.concatenate([rest.v, rest.n * SPAN * 2], 1)                    # 맞은편 살은 둘레로 치지 않는다
        gap, self.who = Points(q).near(q, min(AROUND, len(q)))
        self.w, self.wide = self.weigh(gap, SPAN), self.weigh(gap, FINE / 3)
        self.skip, self.meant, self.known = set(spec.get("skip", [])), {tuple(m) for m in spec.get("meant", [])}, []
        self.marks: dict[str, list] = {}                                      # 몸마다 색칠할 점

    def belong(self) -> np.ndarray:
        """꼭짓점마다 딸린 관절. 뼈는 살 안쪽에 있으므로, 허벅지에 닿을 듯한 손끝을 허벅지의 뼈로 잡지 않는다."""
        v, n, j = self.r.v, self.r.n, self.r.joints
        best, home = np.full(len(v), np.inf), np.zeros(len(v), int)
        for a, b in self.bones or [(k, k) for k in self.names]:
            p, q = j[a], j[b]
            s = np.clip((v - p) @ (q - p) / max(float((q - p) @ (q - p)), 1e-9), 0, 1)
            d = p + s[:, None] * (q - p) - v
            far = np.linalg.norm(d, axis=1)
            cost = far * (1.2 + (d * n).sum(1) / np.maximum(far, 1e-9))             # 곧장 안쪽이면 0.2배, 바깥이면 2.2배
            m = cost < best
            best[m], home[m] = cost[m], np.where(s[m] < 0.5, self.names.index(a), self.names.index(b))
        return home

    def weigh(self, gap: np.ndarray, wide: float) -> np.ndarray:
        w = np.exp(-0.5 * (gap / wide) ** 2) * (self.size[self.who] + 1e-9)
        return w / w.sum(1, keepdims=True)

    def on(self, kind: str) -> bool:
        return self.limit[kind] is not None

    def mean(self, x: np.ndarray, w=None) -> np.ndarray:
        w = self.w if w is None else w
        return np.einsum("ij,ijk->ik", w, x[self.who]) if x.ndim > 1 else np.einsum("ij,ij->i", w, x[self.who])

    def rough(self, b: Body) -> np.ndarray:
        """둘레의 매끈한 면에서 벗어난 높이. 몸의 큰 굽음은 한 번 더 고른 값을 빼서 던다."""
        n = self.mean(b.n)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        d = ((b.v - self.mean(b.v)) * n).sum(1)
        return d - self.mean(d)

    def ripple(self, b: Body) -> tuple[np.ndarray, np.ndarray]:
        """살갗이 보는 쪽이, 짧은 물결을 지운 면과 어긋난 각도와, 그 가운데 깊이 접힌 금의 각도. 근육처럼 너른 굴곡은 지운 면에도 남아 있어 세지 않는다."""
        from drawsmith.light.engine import Points

        from .iron import Cloth

        y = vertex_normals(Cloth(b.v, b.t).low(b.v, FINE), b.t)
        d = np.degrees(np.arccos(np.clip((b.n * y).sum(1), -1, 1)))
        deep = d > (self.limit["crease"] or LIMITS["crease"])
        x = np.sqrt(self.mean(d * d, self.wide))
        if deep.any():
            x[Points(b.v[deep]).near(b.v)[0] < FINE] = 0                       # 금의 둘레에서는 지운 면이 금에 끌려가 살결을 가리지 못한다
        return x, np.where(deep, d, 0)

    def add(self, kind: str, body: Body, value: float, at, n=None, size=None, more: str = "", who=None) -> None:
        near = self.names[self.home[who]] if who is not None else min(body.joints, key=lambda k: np.linalg.norm(body.joints[k] - at))
        way = ""
        if n is not None:
            k = int(np.abs(n).argmax())
            way = (("오른쪽", "왼쪽"), ("아래", "위"), ("뒤", "앞"))[k][int(n[k] > 0)]
        lot = self.known if kind in ("bump", "ripple", "crease") and (near, way) in self.meant else self.found
        lot.append({"kind": kind, "say": SAY[kind], "body": body.name, "joint": near, "side": way, "at": [round(float(x), 1) for x in at], "value": round(float(value), 3),
                           "limit": self.limit[kind], **({"size": round(float(size), 1)} if size is not None else {}), **({"more": more} if more else {})})

    def patches(self, kind: str, body: Body, bad: np.ndarray, value: np.ndarray) -> None:
        """이어진 점끼리 한 자리로 묶어 적는다."""
        a, b = self.net.a, self.net.b
        e = bad[a] & bad[b]
        a, b, name = a[e], b[e], np.arange(len(bad))
        while True:
            low = np.minimum(name[a], name[b])
            new = name.copy()
            np.minimum.at(new, a, low)
            np.minimum.at(new, b, low)
            new = new[new]
            if (new == name).all():
                break
            name = new
        area = np.bincount(name[bad], self.size[bad], len(bad))
        keep = np.zeros(len(bad), bool)
        for k in np.flatnonzero(area >= SMALL):
            m = bad & (name == k)
            keep |= m
            i = np.flatnonzero(m)[np.abs(value[m]).argmax()]
            self.add(kind, body, value[i], body.v[i], body.n[i], area[k], who=i)
        self.marks.setdefault(body.name, []).append((kind, keep))

    # ---- 선 몸
    def surface(self, than=None) -> None:
        r = self.r
        if self.on("turned"):
            f = np.cross(r.v[r.t[:, 1]] - r.v[r.t[:, 0]], r.v[r.t[:, 2]] - r.v[r.t[:, 0]])
            size = np.linalg.norm(f, axis=1)
            m = self.mean(r.n)[r.t].mean(1)
            c = (f * m).sum(1) / np.maximum(size * np.linalg.norm(m, axis=1), 1e-12)
            bad = np.zeros(len(r.v), bool)
            bad[r.t[(c < self.limit["turned"]) & (size > 1e-9)]] = True
            low = np.ones(len(r.v))
            for k in range(3):
                np.minimum.at(low, r.t[:, k], c)
            self.patches("turned", r, bad & self.look, low)
        self.calm = self.rough(r)
        self.still, self.deep = self.ripple(r)
        other = Finder(than, {}, [], [], self.unit) if than is not None else None
        for kind, x in (("bump", self.calm), ("ripple", self.still), ("crease", self.deep)):
            if not self.on(kind):
                continue
            top = np.full(len(r.v), float(self.limit[kind]))
            if other:                                                          # 기준 몸에 본디 있던 굴곡까지는 흠이 아니다
                from drawsmith.light.engine import Points

                near = Points(than.v).near(r.v, 16)[1]
                was = other.rough(than) if kind == "bump" else other.ripple(than)[kind == "crease"]
                top = np.maximum(top, np.abs(was)[near].max(1) * 1.25)
            self.patches(kind, r, (np.abs(x) > top) & self.look, x)

    def rings(self) -> None:
        """관마다 굵기의 흐름과 납작한 토막."""
        self.hoops = []
        for a, b in self.limbs:
            if self.skip & {a, b}:
                continue
            p, q = self.r.joints[a], self.r.joints[b]
            row = []
            for s in RINGS:
                e, w = self.net.ring(self.r.v, p + (q - p) * s, q - p)
                if len(e) > 12:
                    row.append((s, e, w))
            fat = np.array([hoop(self.r.v, e, w)[0] for _, e, w in row])
            row = [x for x, g in zip(row, fat) if g < 2.2 * np.median(fat)]       # 겨드랑이와 샅에서 몸통까지 두른 고리는 관이 아니다
            if len(row) < 7:
                self.left.append(f"굵기: {a} → {b} 둘레를 찾지 못함")
                continue
            self.hoops.append((a, b, row))
            girth = np.array([hoop(self.r.v, e, w) for _, e, w in row])
            if self.on("step"):
                g = np.log(girth[:, 0]) / 2
                k = np.arange(len(g))
                for i in range(2, len(g) - 2):
                    near = np.abs(k - i) <= 3
                    near[i] = False
                    odd = g[i] - np.polyval(np.polyfit(k[near] - i, g[near], 2), 0)
                    if abs(odd) > self.limit["step"]:
                        self.add("step", self.r, odd, p + (q - p) * row[i][0], more=f"{a} → {b}")
            if self.on("flat"):
                i = int(girth[:, 1].argmax())
                if girth[i, 1] > self.limit["flat"]:
                    self.add("flat", self.r, girth[i, 1], p + (q - p) * row[i][0], more=f"{a} → {b}")

    def mirror(self) -> None:
        from drawsmith.light.engine import Points

        if not self.on("mirror"):
            return
        r, flip = self.r, np.array([-1.0, 1, 1])
        q = np.concatenate([r.v, r.n * SPAN], 1)
        gap, who = Points(q).near(q * np.tile(flip, 2), 1)
        d = ((r.v * flip - r.v[who]) * r.n[who]).sum(1)
        self.patches("mirror", r, np.abs(d) > self.limit["mirror"], d)
        for k in self.names:
            o = k.replace(".left", ".right")
            if o != k and o in r.joints and (far := np.linalg.norm(r.joints[k] * flip - r.joints[o])) > self.limit["mirror"]:
                self.add("mirror", r, far, r.joints[k], more=f"관절 {k} ↔ {o}")
            if "." not in k and abs(r.joints[k][0]) > self.limit["mirror"]:
                self.add("mirror", r, r.joints[k][0], r.joints[k], more=f"가운데 관절 {k}")

    def skeleton(self, b: Body) -> None:
        """뼈가 살 안에 있는가, 뼈의 길이가 좌우와 움직임에 따라 달라지지 않는가."""
        from drawsmith.light.engine import Points

        flip = lambda k: k.replace(".left", ".right")
        size = {k: np.linalg.norm(b.joints[k[0]] - b.joints[k[1]]) for k in self.bones}
        if self.on("length"):
            for k, s in size.items():
                o = tuple(map(flip, k))
                at = (b.joints[k[0]] + b.joints[k[1]]) / 2
                if b is self.r and o != k and o in size and abs(size[o] / s - 1) > self.limit["length"]:
                    self.add("length", b, size[o] / s - 1, at, more=f"{k[0]} → {k[1]} 좌우")
                if b is not self.r and s > 1e-6:
                    old = np.linalg.norm(self.r.joints[k[0]] - self.r.joints[k[1]])
                    if abs(s / old - 1) > self.limit["length"]:
                        self.add("length", b, s / old - 1, at, more=f"{k[0]} → {k[1]}")
        bones = [k for k in self.bones if not self.skip & set(k)]
        if self.on("bone") and bones:
            s = np.linspace(0.1, 0.9, 5)
            p = np.concatenate([b.joints[i] + (b.joints[j] - b.joints[i]) * s[:, None] for i, j in bones])
            deep = Points(np.concatenate([b.v, *(v for v, _ in b.extra)])).near(p, 1)[0]
            deep = np.where(b.within(p), deep, -deep).reshape(len(bones), -1)
            for (i, j), d, q in zip(bones, deep, p.reshape(len(bones), -1, 3)):
                k = int(d.argmin())
                if d[k] < self.limit["bone"]:
                    self.add("bone", b, d[k], q[k], more=f"{i} → {j}")

    # ---- 움직인 몸
    def moved(self, b: Body) -> None:
        r = self.r
        posed = any(np.linalg.norm(b.joints[k] - p) > 1e-3 for k, p in r.joints.items() if k in b.joints)
        if not posed and self.bones and np.linalg.norm(b.v - r.v, axis=1).max() > 1:  # 살만 움직이고 관절은 선 몸의 것을 그대로 적은 파일
            self.left.append(f"{b.name}의 뼈대: 관절이 선 몸의 자리에 그대로 적혀 있음")
        touch, dig = self.contact(b)
        if self.on("dig"):
            self.patches("dig", b, dig > self.limit["dig"], dig)
        if self.on("wrinkle"):
            now, deep = self.ripple(b)
            d = np.where(self.still > 0, now - self.still, 0)                  # 선 몸에서 금이던 둘레는 견줄 값이 없다
            self.patches("wrinkle", b, (d > self.limit["wrinkle"]) & self.look & ~touch, d)   # 살이 맞닿아 접힌 금은 흠이 아니다
            if self.on("crease"):
                self.patches("crease", b, (deep > 0) & (self.deep == 0) & self.look & ~touch, deep)
        if self.on("stretch"):
            s = self.mean(b.area()) / np.maximum(self.mean(self.size), 1e-12)
            s = np.where(s < 1, 1 / np.maximum(s, 1e-9), s)
            self.patches("stretch", b, (s > self.limit["stretch"]) & self.look & ~touch, s)
        if self.on("volume") and abs(d := b.volume() / r.volume() - 1) > self.limit["volume"]:
            self.add("volume", b, d, b.v.mean(0))
        if self.on("girth"):
            for i, j, row in self.hoops:
                worst = (0.0, None)
                for s, e, w in row:
                    if not 0.2 <= s <= 0.8:
                        continue
                    was, now = hoop(r.v, e, w)[0], hoop(b.v, e, w)[0]
                    if abs(now / was - 1) > abs(worst[0]):
                        worst = (now / was - 1, b.v[e[:, 0]].mean(0))
                if abs(worst[0]) > self.limit["girth"]:
                    self.add("girth", b, worst[0], worst[1], more=f"{i} → {j}")
        if posed:
            self.skeleton(b)

    def contact(self, b: Body):
        """맞닿은 살과 파고든 깊이. 본디 멀리 있던 살이 가까이 와서 마주 보거나 그 뒤로 넘어간 곳을 본다."""
        from drawsmith.light.engine import Points

        reach = 4.0
        gap, who = Points(b.v).near(b.v, 48)
        far = np.linalg.norm(self.r.v[who] - self.r.v[:, None], axis=2) > 3 * np.maximum(gap, 1.0)
        face = (b.n[who] * b.n[:, None]).sum(2) < -0.2
        ok = far & face & (gap < reach)
        first = np.where(ok, gap, np.inf).argmin(1)
        i = np.arange(len(b.v))
        o, hit = who[i, first], ok[i, first]
        d = np.where(hit, -((b.v - b.v[o]) * b.n[o]).sum(1), 0)
        near = hit & (gap[i, first] < 1.0)
        x = self.net.even(near[:, None].astype(float), 12)[:, 0] > 0.02            # 금의 둘레까지
        return x, np.maximum(d, 0)


def hoop(v, e, w) -> tuple[float, float]:
    """고리의 볼록한 넓이와, 거의 곧은 토막이 둘레에서 차지하는 가장 큰 몫."""
    from drawsmith.geometry.measure2d import hull

    p = v[e[:, 0]] + (v[e[:, 1]] - v[e[:, 0]]) * w[:, None]
    q = p - p.mean(0)
    x, y = np.linalg.svd(q, full_matrices=False)[2][:2]                        # 움직인 고리는 뼈에 곧지 않으므로 제 평면에서 잰다
    h = np.array(hull(np.stack([q @ x, q @ y], 1).tolist()))
    step = np.roll(h, -1, 0) - h
    size = np.linalg.norm(step, axis=1)
    area = abs(float((h[:, 0] * np.roll(h[:, 1], -1) - h[:, 1] * np.roll(h[:, 0], -1)).sum() / 2))
    turn = np.unwrap(np.arctan2(step[:, 1], step[:, 0]))
    turn, run = np.concatenate([turn, turn + 2 * np.pi * np.sign(turn[-1] - turn[0])]), np.concatenate([[0], np.cumsum(np.tile(size, 2))])
    turn = np.abs(turn - turn[0])
    end = np.searchsorted(turn, turn[: len(size)] + np.radians(12), "right")    # 12도를 돌 때까지 간 거리
    return area, float(((run[np.minimum(end, len(run) - 1)] - run[: len(size)]) / size.sum()).max())


def picture(b: Body, marks, turns=(0, 90, 180, -90), high: int = 1200, near=None) -> np.ndarray:
    """흠을 색칠한 회색 그림. near = (자리, 반지름)이면 그 둘레만 크게."""
    v, t, n = b.v, b.t, b.n
    ink = np.full((len(v), 3), 0.0)
    amount = np.zeros(len(v))
    for kind, m in marks:
        ink[m], amount[m] = np.array(PAINT[kind]) / 255, 1
    out = []
    for deg in turns:
        a = np.radians(deg)
        right, toward = np.array([np.cos(a), 0, -np.sin(a)]), np.array([np.sin(a), 0, np.cos(a)])
        x, y, z = v @ right, v[:, 1], v @ toward
        if near is None:
            s, cx, cy = (high - 40) / np.ptp(y), (x.min() + x.max()) / 2, (y.min() + y.max()) / 2
            wide, use = int(np.ptp(x) * s + 40), t
        else:
            (at, r), wide = near, high
            s, cx, cy = high / 2 / r, at @ right, at[1]
            use = t[((np.abs(x[t] - cx) < r * 1.1) & (np.abs(y[t] - cy) < r * 1.1)).any(1)]
        a2 = (x[use[:, 1]] - x[use[:, 0]]) * (y[use[:, 2]] - y[use[:, 0]]) - (x[use[:, 2]] - x[use[:, 0]]) * (y[use[:, 1]] - y[use[:, 0]])
        use = use[(a2 > 0) | (np.abs(y[use].mean(1) - y.max()) < np.ptp(y) * 0.02)] if near is None else use   # 등진 면은 보이지 않는다
        if not len(use):                                                       # 그 둘레에 살이 없으면 빈 그림
            out.append(np.full((high, wide, 3), 0.93))
            continue
        k = np.stack([(x - cx) * s + wide / 2, high / 2 - (y - cy) * s], 1)
        ids, p, q, _ = raster(k, z, use, (wide, high))
        f = use[np.maximum(ids, 0)]
        w = np.stack([p, q, 1 - p - q], 2)[..., None]
        m = (n[f] * w).sum(2) @ np.stack([right, [0, 1, 0], toward], 1)
        m /= np.linalg.norm(m, axis=2, keepdims=True) + 1e-9
        g = np.clip(m @ [-0.45, 0.6, 0.66], 0, 1) * 0.72 + np.clip(m[..., 2], 0, 1) * 0.1 + 0.12
        mix = (amount[f][..., None] * w).sum(2) * 0.6
        g = g[..., None] * (1 - mix) + (ink[f] * w).sum(2) * 0.6 * (0.45 + 0.55 * g[..., None])
        out.append(np.where(ids[..., None] >= 0, g, 0.93))
    return np.uint8(np.clip(np.concatenate(out, 1), 0, 1) * 255)


def both(found: list[dict]) -> list[dict]:
    """좌우에 똑같이 있는 것은 하나로 묶고, 정한 값을 많이 벗어난 것부터 늘어놓는다."""
    def much(x):
        if x["kind"] in ("turned", "bone"):                                    # 작을수록 나쁜 것
            return 100 - x["value"]
        return abs(x["value"]) / max(abs(x["limit"]), 1e-6)

    out, rows = [], {}
    for x in sorted(found, key=much, reverse=True):                            # 같은 관절의 같은 쪽에 여럿이면 가장 큰 것 하나에 수를 적는다
        first = rows.setdefault((x["kind"], x["body"], x["joint"], x["side"], x.get("more")), x)
        if first is not x:
            first["places"] = first.get("places", 1) + 1
            first["size"] = round(first.get("size", 0) + x.get("size", 0), 1)
    for x in rows.values():
        twin = next((y for y in out if (y["kind"], y["body"]) == (x["kind"], x["body"]) and "both" not in y and y["joint"] != x["joint"] and y["joint"].split(".")[0] == x["joint"].split(".")[0]
                     and np.linalg.norm(np.array(y["at"]) * [-1, 1, 1] - x["at"]) < 1.5), None)
        if twin:
            twin["both"] = True
        else:
            out.append(x)
    return out


def bodies(path, spec: dict, poses, unit: float):
    """→ 선 몸, 움직인 몸들, 뼈 목록."""
    path = Path(path)
    if not path.is_dir():
        def one(p):
            meta, z = load(p)
            return Body(z["body_V"], z["body_T"], meta["joints"], unit, Path(p).stem)

        return one(path), [one(p) for p in poses], None
    from drawsmith.io.files import skeleton_from_data

    _, pack = load_pack(path)
    sk = skeleton_from_data(pack["skeleton"])

    def made(job):
        name, pose = job
        res = figure(path, pose, sk, spec.get("muscle"), spec.get("fat"), None, False)
        p = {q["name"]: q for q in res["parts"]}
        return Body(p["body"]["V"], p["body"]["T"], dict(zip(res["names"], res["joints"])), unit, name, [(q["V"], q["T"]) for k, q in p.items() if k != "body"])

    jobs = [("선 몸", {"format": "drawsmith.pose/1", "rotations": {}})]
    for p in poses:
        jobs.append((Path(p).stem, read(p, "drawsmith.pose/1")))
    with ThreadPoolExecutor(3) as pool:
        done = list(pool.map(made, jobs))
    names, up = pack["names"], pack["parents"]
    return done[0], done[1:], [(names[u], names[i]) for i, u in enumerate(up) if u >= 0]


def run(body, spec=None, poses=(), than=None, folder=None) -> dict:
    spec = read(spec, FORMAT) if spec else {}
    unit = float(spec.get("unit", 1))
    rest, moving, bones = bodies(body, spec, poses, unit)
    bones = [tuple(b) for b in spec["bones"]] if "bones" in spec else bones or []
    limbs = [tuple(b) for b in spec["limbs"]] if "limbs" in spec else [b for b in bones if all("." in k for k in b) and np.linalg.norm(rest.joints.get(b[0], np.zeros(3)) - rest.joints.get(b[1], np.zeros(3))) > 20]
    for b in [*bones, *limbs]:
        if lost := set(b) - set(rest.joints):
            raise FigureError(f"없는 관절입니다: {', '.join(sorted(lost))}", "bones")
    for b in moving:
        if len(b.v) != len(rest.v):
            raise FigureError(f"꼭짓점의 수가 선 몸과 다릅니다 ({len(b.v)}, {len(rest.v)}).", b.name)
    f = Finder(rest, spec, bones, limbs, unit)
    base = None
    if than:
        meta, z = load(than)
        base = Body(z["body_V"], z["body_T"], meta["joints"], unit)
    f.surface(base)
    f.rings()
    f.mirror()
    f.skeleton(rest)
    if not bones:
        f.left.append("뼈대와 굵기: 뼈 목록(bones)이 없음")
    if not moving:
        f.left.append("움직임: 움직인 몸을 주지 않음")
    for b in moving:
        f.moved(b)
    f.found, f.known = both(f.found), both(f.known)
    info = {"looked": [b.name for b in (rest, *moving)], "off": [SAY[k] for k, v in f.limit.items() if v is None], "missed": f.left, "meant": f.known, "flaws": f.found, "failed": len(f.found)}
    if folder:
        from PIL import Image

        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        jobs = [(folder / f"{b.name}.png", (b, f.marks.get(b.name, []))) for b in (rest, *moving)]
        by = {b.name: b for b in (rest, *moving)}
        for i, x in enumerate(f.found[:CLOSE], 1):                                 # 큰 흠부터 가까이
            b, at = by[x["body"]], np.array(x["at"])
            way = {"앞": 0, "뒤": 180, "왼쪽": 90, "오른쪽": -90}.get(x["side"], 0)
            jobs.append((folder / f"흠{i}_{x['kind']}.png", (b, f.marks.get(b.name, []), (way - 25, way + 25), 640, (at, np.ptp(b.v[:, 1]) / 12))))
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(lambda j: Image.fromarray(picture(*j[1])).save(j[0]), jobs))
        files = [j[0] for j in jobs]
        info["sheets"] = [str(p) for p in files]
    return info
