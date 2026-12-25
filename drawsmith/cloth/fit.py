"""입힌 옷이 옷답게 지어졌는지 재기 (`fit`, ARCHITECTURE.md D-46).

그림을 뽑아 눈으로 보기 전에 잰다. 무엇을 재고 어디까지 봐 주는지는 검사 파일(`drawsmith.fit/1`)이 적고, 도구는 재는 법만 안다."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from drawsmith.light.engine import Points

from . import garment, line
from .figure import Figure, normals, tube_path
from .garment import GarmentError, known, need, read_json
from .mesh import edges
from .tailor import solid
from .wear import open_
from .worn import Worn, table

FORMAT = "drawsmith.fit/1"
ITEMS = {"level": ({"max", "panel"}, ("max",)), "upright": ({"along", "from", "to", "max", "even", "apart"}, ("along", "max")), "around": ({"along", "up", "max", "behind"}, ("along", "max")),
         "ease": ({"panels", "open", "at", "min", "max"}, ("panels", "open", "at")), "clear": ({"max", "from", "to"}, ("max",)), "girth": ({"along", "min", "max"}, ("along",)), "within": ({"panel", "along", "max"}, ("panel", "along", "max")), "flat": ({"along", "max"}, ("along", "max")),
         "drop": ({"along", "end", "min", "max"}, ("along", "end", "min", "max"))}
"""level 덧댄 조각의 입구가 기운 각과 옆선이 선 각(도), upright 열린 앞 끝이 기운 각(도)과 두 끝 사이가 달라지는 정도(m). apart = 높이마다 바라는 너비 [[높이, 너비], …](m)이고 even은 거기서 벗어나도 되는 정도다, around 가장자리에서 up만큼 위의 몸까지 빈 거리(m),
ease 여몄을 때의 둘레에서 몸의 둘레를 뺀 것(m), girth 입은 끝 한 바퀴의 길이에서 그 높이의 몸 둘레를 뺀 것(m). 손질한 옷도 잰다, clear 살이나 --over의 신발이 천을 뚫은 깊이(m), within 뻗은 것의 끝 둘레의 가운데가 관절의 길에서 벗어난 거리(m), flat 끝의 가장 높은 곳과 낮은 곳의 차이(m),
drop 두른 선의 양 끝의 높이 차이(m). end = 낮아야 하는 끝을 함께 쓰는 열린 앞 끝"""


def check(path) -> dict:
    d = read_json(path)
    if not isinstance(d, dict) or d.get("format") != FORMAT:
        raise GarmentError(f"format은 {FORMAT!r}이어야 합니다.", "format")
    known(d, {"format", "title", "items"}, "검사")
    need(d, ("items",), "검사")
    for n, i in enumerate(d["items"]):
        if i.get("do") not in ITEMS:
            raise GarmentError(f"do는 {', '.join(ITEMS)} 가운데 하나여야 합니다: {i.get('do')!r}", f"items[{n}]")
        keys, must = ITEMS[i["do"]]
        known(i, keys | {"do", "why"}, f"items[{n}]")
        need(i, must, f"items[{n}]")
    return d


class Fit:
    def __init__(self, g: dict, w: Worn, fig: Figure, over: list = ()):
        self.g, self.w, self.fig = g, w, fig
        self.flesh = np.concatenate([v for v, _ in fig.parts.values()]), np.concatenate([normals(v, np.asarray(t).reshape(-1, 3)) for v, t in fig.parts.values()])
        self.over = [(Path(p).stem, *points(solid(p))) for p in over]
        self.skin = np.concatenate([v[np.asarray(t).reshape(-1, 3)] for v, t in fig.parts.values()])

    def ring(self, z: float) -> np.ndarray:
        """높이 z에서 몸을 가로로 벤 자리의 점들 (x, y)."""
        t = self.skin[(self.skin[..., 2].min(1) <= z) & (self.skin[..., 2].max(1) >= z)]
        a, b = t.reshape(-1, 3), t[:, [1, 2, 0]].reshape(-1, 3)
        on = (a[:, 2] - z) * (b[:, 2] - z) < 0
        a, b = a[on], b[on]
        return a[:, :2] + ((z - a[:, 2]) / (b[:, 2] - a[:, 2]))[:, None] * (b - a)[:, :2]

    def trunk(self, z: float, where: str) -> float:
        """높이 z에서 몸통의 둘레. 곁에 뻗어 내린 것은 뺀다. 가운데에서 처음 끊기는 자리까지만 몸통이다."""
        ring = self.ring(z)
        if not len(ring):
            raise GarmentError(f"높이 {z:.2f}에 몸이 없습니다.", where)
        for s in (-1, 1):
            q = np.sort(ring[ring[:, 0] * s > 0, 0] * s)
            cut = np.flatnonzero(np.diff(q) > .008)
            if len(cut):
                ring = ring[ring[:, 0] * s <= q[cut[0]]]
        return hull(ring)

    def at(self, j: int, q) -> np.ndarray:
        return self.w.at(j, q)

    def edge(self, name: str) -> list[tuple[str, np.ndarray]]:
        panel, _, edge = name.partition(".")
        got = [(k, line.even(self.w.x[v], 200)) for k, v in self.w.edges.items() if k.split(".")[0].rstrip("~") == panel and k.split(".")[1].rstrip("~") == edge]
        if not got:
            raise GarmentError(f"없는 끝입니다: {name!r}", "along")
        return got

    # ---------- 재기. 저마다 [(무엇, 잰 값, 단위, 맞는가)]를 돌려준다
    def level(self, i: dict):
        for n, p in enumerate(self.g["patches"]):
            if "material" in p or i.get("panel", p["panel"]) != p["panel"]:
                continue
            top, low = np.asarray(p["top"], float), np.asarray(p["bottom"], float)
            for j in self.w.panel(p["panel"]):
                side = "right" if self.w.panels[j].endswith("~") else "left"
                if p.get("side", side) != side:
                    continue
                a, b, c, d = self.at(j, [top[0], top[-1], low[0], low[-1]])
                tilt = np.degrees(np.arctan2(b[2] - a[2], np.hypot(*(b - a)[:2])))
                along = (b - a)[:2] / np.hypot(*(b - a)[:2])
                lean = [np.degrees(np.arctan2((u - v)[:2] @ along, u[2] - v[2])) for u, v in ((a, c), (b, d))]
                worst = max([tilt, *lean], key=abs)
                yield f"patches[{n}].{side} 입구 {tilt:.1f}도, 옆선 {lean[0]:.1f}도와 {lean[1]:.1f}도", abs(worst), "도", abs(worst) <= i["max"]

    def upright(self, i: dict):
        lo, hi, across = i.get("from", -np.inf), i.get("to", np.inf), []
        for k, x in self.edge(i["along"]):
            x = x[(x[:, 2] > lo) & (x[:, 2] < hi)]
            if len(x) < 5:
                raise GarmentError(f"from과 to 사이에 {k}이 없습니다.", "upright")
            slope = np.polyfit(x[:, 2], x[:, 0], 1)[0]
            tilt = float(np.degrees(np.arctan(slope)))
            across.append(x[np.argsort(x[:, 2])])
            yield f"{k} 기운 각", abs(tilt), "도", abs(tilt) <= i["max"]
        if len(across) == 2:
            z = np.linspace(max(a[0, 2] for a in across), min(a[-1, 2] for a in across), 30)
            left, right = (np.interp(z, a[:, 2], a[:, 0]) for a in across)
            gap = np.abs(left - right)
            if "apart" in i:
                off = gap - table(i["apart"], z)
                yield f"{i['along']} 사이 위 {gap[-1] * 100:.1f}, 아래 {gap[0] * 100:.1f} cm. 바라는 너비에서 벗어난 정도", float(np.abs(off).max()), "m", np.abs(off).max() <= i.get("even", np.inf)
            else:
                yield f"{i['along']} 사이 {gap.min() * 100:.1f}~{gap.max() * 100:.1f} cm, 달라지는 정도", float(np.ptp(gap)), "m", np.ptp(gap) <= i.get("even", np.inf)

    def flat(self, i: dict):
        z = np.concatenate([x[:, 2] for k in i["along"] for _, x in self.edge(k)])
        yield f"{'·'.join(i['along'])}의 높낮이", float(np.ptp(z)), "m", np.ptp(z) <= i["max"]

    def drop(self, i: dict):
        for k, x in self.edge(i["along"]):
            far = np.linalg.norm(x[[0, -1]][:, None] - [v for n, v in self.edge(i["end"]) if n.split(".")[0] == k.split(".")[0]][0], axis=2).min(1)
            v = float((x[0, 2] - x[-1, 2]) * (1 if far[1] < far[0] else -1))
            yield f"{k}이 앞으로 파인 깊이", v, "m", i["min"] <= v <= i["max"]

    def around(self, i: dict):
        x = np.concatenate([self.edge(k)[n][1] for k in i["along"] for n in range(len(self.edge(k)))]) + [0, 0, i.get("up", .02)]
        far, top = [], self.ring(x[:, 2].max())
        if not len(top):
            raise GarmentError("가장자리 높이에 몸이 없습니다.", "around")
        mid = (top.min(0) + top.max(0)) / 2                                 # 가장 높은 자리에서 벤 몸의 한가운데
        for p in x[:: max(1, len(x) // 80)]:
            ring = self.ring(p[2])
            ring = ring[np.linalg.norm(ring - mid, axis=1) < np.linalg.norm(p[:2] - mid) + .02]
            way = p[:2] - mid
            long_ = np.linalg.norm(way)
            if not len(ring) or (i.get("behind") and p[1] < mid[1]):
                continue
            way /= long_
            r = ring - mid
            on = (r @ way > 0) & (np.abs(r @ [-way[1], way[0]]) < .006)
            if on.any():
                far.append(long_ - (r[on] @ way).max())
        got = float(np.percentile(far, 90)) if far else float("nan")
        yield f"{'·'.join(i['along'])}에서 살까지 빈 거리", got, "m", got <= i["max"]

    def ease(self, i: dict):
        open_edge = i["open"]
        for y in i["at"]:
            cloth, z = 0.0, []
            for name in i["panels"]:
                e, p = self.g["panels"][name]["edges"], self.g["panels"][name]
                wide = lambda c: float(np.interp(y, *np.array(sorted((b, a) for a, b in line.even(np.asarray(c, float), 200))).T))
                out = max(wide(e[k]) for k in p["outer"] if k in e)
                inner = 0.0 if p.get("fold") else max(0.0, wide(e[open_edge.split(".")[1]])) if open_edge.split(".")[0] == name else 0.0
                cloth += 2 * (out - inner)
                j = self.w.panel(name)[0]
                z.append(self.at(j, [[(out + inner) / 2, y]])[0, 2])
            body = self.trunk(np.mean(z), "ease")
            v = cloth - body
            yield f"높이 {y:.2f}: 천 {cloth * 100:.0f} cm, 몸 {body * 100:.0f} cm, 여유", v, "m", i.get("min", -np.inf) <= v <= i.get("max", np.inf)

    def girth(self, i: dict):
        parts = [v for k in i["along"] for _, v in self.edge(k)]
        cloth, z = sum(line.length(v)[-1] for v in parts), float(np.concatenate(parts)[:, 2].mean())
        body = self.trunk(z, "girth")
        v = float(cloth - body)
        yield f"{'·'.join(i['along'])} 한 바퀴 {cloth * 100:.0f} cm, 몸 {body * 100:.0f} cm, 여유", v, "m", i.get("min", -np.inf) <= v <= i.get("max", np.inf)

    def clear(self, i: dict):
        """그려질 겉면이 살 속으로 들어간 깊이와, 신발이 천의 바깥으로 나온 깊이."""
        band = lambda v: (v[:, 2] > i.get("from", -np.inf)) & (v[:, 2] < i.get("to", np.inf))
        x = points(self.w.arrays)[0]
        x = x[band(x)]
        if not len(x):
            raise GarmentError("from과 to 사이에 천이 없습니다.", "clear")
        p, n = self.flesh
        d, k = Points(p).near(x, 4)
        s = np.einsum("nki,nki->nk", x[:, None] - p[k], n[k]).mean(1)
        rows = [("살이", x, np.where(-s > .8 * d[:, 0], np.minimum(-s, d[:, 0]), 0))]
        x, t = self.w.x, self.w.t
        size = float(np.median(np.linalg.norm(x[t[:, 0]] - x[t[:, 1]], axis=1)))
        e, _, count = edges(t, len(x))
        rim = np.zeros(len(x) + 1, bool)
        rim[e[count == 1]] = True
        way = np.r_[self.w.normals, [[0, 0, 0]]]
        for name, p, n in self.over:                                         # 신발은 목이 트인 껍데기라 안팎을 셀 수 없다. 천의 끝에서 떨어진 자리에서 신발의 겉이 천의 바깥에 있으면 뚫은 것이다
            p, n = p[band(p)], n[band(p)]
            d, k = Points(x).near(p, 1, far=.03)
            s = ((p - np.r_[x, [[0, 0, 0]]][k]) * way[k]).sum(1)
            rows.append((name + " 이(가)", p, np.where((d ** 2 - s ** 2 < (.6 * size) ** 2) & ((n * way[k]).sum(1) > 0) & ~rim[k], np.maximum(s, 0), 0)))
        for name, p, deep in rows:
            if len(p):
                j, v = int(deep.argmax()), float(deep.max())
                at = f", 가장 깊은 곳은 ({p[j, 0]:.2f}, {p[j, 1]:.2f}, {p[j, 2]:.2f})" if v > 0 else ""
                yield f"{name} 천을 뚫은 점 {int((deep > i['max']).sum())}개{at}, 깊이", v, "m", v <= i["max"]

    def within(self, i: dict):
        for j in self.w.panel(i["panel"]):
            name = self.w.panels[j]
            x = np.concatenate([v for k, v in self.edge(f"{i['panel']}.{i['along']}") if k.split(".")[0] == name])
            flip = np.array([-1 if name.endswith("~") else 1, 1, 1])
            c = (x.min(0) + x.max(0)) / 2
            path = tube_path(type("Side", (), {"mirror": name.endswith("~")}), self.fig, np.linspace(0, 1.0, 1000))[0] * flip
            off = float(np.linalg.norm(path - c, axis=1).min())
            yield f"{name}.{i['along']}의 가운데가 관절의 길에서", off, "m", off <= i["max"]


def hull(p: np.ndarray) -> float:
    """점들을 줄로 감은 길이."""
    p = np.unique(p.round(5), axis=0)
    cross = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    out = []
    for q in (p, p[::-1]):
        part = []
        for v in q:
            while len(part) > 1 and cross(part[-2], part[-1], v) <= 0:
                part.pop()
            part.append(v)
        out += part[:-1]
    out = np.array(out)
    return float(np.linalg.norm(out - np.roll(out, 1, 0), axis=1).sum())


def points(z: dict) -> tuple[np.ndarray, np.ndarray]:
    """겉면 파일의 점과 방향. 1.5 mm마다 하나만 남긴다."""
    keys = [k[4:] for k in z if k.startswith("tri:")]
    v = np.concatenate([z["tri:" + k].reshape(-1, 3) for k in keys]).astype(float)
    n = np.concatenate([z["round:" + k][:, :9].reshape(-1, 3) for k in keys]).astype(float)
    _, i = np.unique(np.round(v / .0015).astype(np.int64) @ np.array([1, 1 << 21, 1 << 42]), return_index=True)
    return v[i], n[i]


def fit(path, worn, body, checks, to=None, part: float = 1, over: list = ()) -> list[dict]:
    """over = 옷 밑에 신거나 입은 것의 파일. clear가 살과 함께 본다. to = 가봉한 옷 파일을 쓸 곳. 틀린 것이 있을 때 입은 자리에서 다시 표시한 옷본이다."""
    g, d = garment.read(path), check(checks)
    w = Worn(open_(worn))
    if not w.panels:
        raise GarmentError("옷본의 자리가 없는 파일입니다. wear로 다시 입히십시오.", str(worn))
    f, out = Fit(g, w, Figure(body, g["rig"]), over), []
    for i in d["items"]:
        for what, value, unit, ok in getattr(f, i["do"])(i):
            out.append({"do": i["do"], "what": what, "value": round(value, 4), "unit": unit, "ok": bool(ok), **({} if ok else {"why": i.get("why", "")})})
    if to:
        from .mark import mark

        new = mark(read_json(path), f, d, part)
        new["rig"] = str((Path(path).parent / Path(new["rig"]).expanduser()).resolve())
        Path(to).write_text(json.dumps(new, ensure_ascii=False, indent=1), encoding="utf-8")
    return out
