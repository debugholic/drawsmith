"""옷본: 조각을 평면에 그리고 삼각형으로 나눈 뒤 솔기에서 잇는다 (ARCHITECTURE.md D-32).

조각의 y는 바닥에서의 높이(tube는 첫 관절에서 따라 내려온 거리의 음수), x는 앞뒤 한가운데에서 바깥으로 잰 폭(m)이다.
"왼쪽"은 몸의 왼쪽이고, 이름 뒤의 ~는 거울에 비친 짝이다."""
from __future__ import annotations

import ctypes as C
from dataclasses import dataclass, field

import numpy as np

from . import line
from .garment import GarmentError


@dataclass
class Panel:
    name: str                                    # 옷 파일의 이름. 거울 짝이면 ~가 붙는다
    data: dict
    mirror: bool                                 # 몸의 오른쪽에 놓이는 거울 짝인가
    edges: dict[str, np.ndarray] = field(default_factory=dict)      # 이름 → 촘촘한 선
    ring: list[tuple[str, bool]] = field(default_factory=list)      # 둘레를 도는 차례 (이름, 거꾸로)
    points: np.ndarray | None = None
    faces: np.ndarray | None = None
    on: dict[str, np.ndarray] = field(default_factory=dict)         # 가장자리 이름 → 꼭짓점 번호

    @property
    def outline(self) -> np.ndarray:
        return np.concatenate([(self.edges[k][::-1] if back else self.edges[k])[:-1] for k, back in self.ring])

    def level(self, name: str, x) -> np.ndarray:
        """x에서 본 가장자리의 높이."""
        e = self.edges[name]
        o = np.argsort(e[:, 0])
        return np.interp(x, e[o, 0], e[o, 1])


@dataclass
class Sewn:
    """이어 붙인 옷. sheet = 삼각형 꼭짓점마다 옷본 자리."""
    panels: list[Panel]
    faces: np.ndarray
    sheet: np.ndarray
    part: np.ndarray
    ids: list[np.ndarray]                        # 조각마다 꼭짓점 → 이은 뒤의 번호
    count: int
    pairs: list[tuple[tuple[int, str], tuple[int, str]]]


def read(name: str, d: dict, mirror: bool) -> Panel:
    p = Panel(name + "~" * mirror, d, mirror)
    p.edges = {k: line.smooth(v) for k, v in d["edges"].items()}
    p.ring = [(k.lstrip("-"), k[0] == "-") for k in d["outline"]]
    if d.get("fold"):                            # 반쪽만 적은 조각을 x = 0에서 펼친다
        for k in list(p.edges):
            p.edges[k + "~"] = p.edges[k] * [-1, 1]
        p.ring += [(k + "~", not back) for k, back in reversed(p.ring)]
    a = [(p.edges[k][::-1] if back else p.edges[k]) for k, back in p.ring]
    for i, c in enumerate(a):
        gap = np.linalg.norm(c[-1] - a[(i + 1) % len(a)][0])
        if gap > 1e-3:
            raise GarmentError(f"둘레가 끊겨 있습니다: {p.ring[i][0]} 다음이 {gap * 1000:.0f} mm 떨어져 있습니다.", f"panels.{name}")
    return p


def twin(ref: str, panels: dict[str, Panel]) -> str:
    """거울 짝의 가장자리 이름. front.side → front~.side, 몸 한가운데에서 펼친 조각이면 front.side~."""
    sign, ref = ("-", ref[1:]) if ref[0] == "-" else ("", ref)
    a, b = ref.split(".")
    if panels[a].data["on"] == "coil":           # 감는 천은 하나뿐이라 짝이 없다
        return sign + ref
    flip = lambda s: s[:-1] if s.endswith("~") else s + "~"
    return sign + (f"{a}.{flip(b)}" if panels[a].data["on"] == "trunk" and panels[a].data.get("fold") else f"{flip(a)}.{b}")


def seams(garment: dict, panels: dict[str, Panel]) -> list[tuple[str, str]]:
    out = []
    for i, (a, b) in enumerate(garment["seams"]):
        for r in (a, b):
            p, _, e = r.lstrip("-").partition(".")
            if p not in panels or e not in panels[p].edges:
                raise GarmentError(f"없는 가장자리입니다: {r!r}", f"seams[{i}]")
        out.append((a, b))
        t = (twin(a, panels), twin(b, panels))
        if {r.lstrip("-") for r in t} != {r.lstrip("-") for r in (a, b)}:
            out.append(t)
    return out


def split(p: Panel, counts: dict[tuple[str, str], int], h: float) -> None:
    """조각을 한 변이 h쯤인 삼각형으로 나눈다."""
    ring, at = [], 0
    for k, back in p.ring:
        e = line.even(p.edges[k], counts[p.name, k] + 1)
        ids = np.arange(at, at + len(e))
        p.on[k] = ids[::-1] if back else ids
        ring.append((e[::-1] if back else e)[:-1])
        at += len(e) - 1
    ring = np.concatenate(ring)
    for k in p.on:
        p.on[k] = p.on[k] % len(ring)
    lo, hi = ring.min(0), ring.max(0)
    g = np.array([(x + (k % 2) * h / 2, y) for k, y in enumerate(np.arange(lo[1], hi[1], h * 0.866)) for x in np.arange(lo[0] - h, hi[0] + h, h)]) + [0.0013, 0.0007]
    g = g[line.inside(ring, g)]
    g = g[line.near(ring, g)[0] > 0.62 * h]
    p.points = np.concatenate([ring, g])
    shaken = np.ascontiguousarray(p.points + np.random.default_rng(3).uniform(-1e-7, 1e-7, p.points.shape))
    from .drape import library
    out = np.zeros((2 * len(shaken) + 8, 3), "i4")
    f = out[:library().triangles(len(shaken), shaken.ctypes.data_as(C.c_void_p), out.ctypes.data_as(C.c_void_p))]
    f = f[line.inside(ring, p.points[f].mean(1))]
    u, v = p.points[f[:, 1]] - p.points[f[:, 0]], p.points[f[:, 2]] - p.points[f[:, 0]]
    a = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    f[a < 0] = f[a < 0][:, ::-1]
    p.faces = f[np.abs(a) > 1e-9]


def sew(garment: dict, h: float) -> Sewn:
    """옷 파일 → 솔기에서 이은 삼각형."""
    panels = {}
    for name, d in garment["panels"].items():
        for mirror in ((False,) if d["on"] == "coil" or (d.get("fold") and d["on"] == "trunk") else (False, True)):
            p = read(name, d, mirror)
            panels[p.name] = p
    joined = seams(garment, panels)
    # 이은 가장자리끼리는 점의 수가 같아야 한다
    group = {(p.name, k): (p.name, k) for p in panels.values() for k in p.edges}

    def root(a):
        while group[a] != a:
            a = group[a]
        return a

    for a, b in joined:
        group[root(tuple(a.lstrip("-").split(".")))] = root(tuple(b.lstrip("-").split(".")))
    size = {}
    for (n, k) in group:
        size.setdefault(root((n, k)), []).append(line.length(panels[n].edges[k])[-1])
    counts = {e: max(2, round(np.mean(size[root(e)]) / h)) for e in group}
    for i, (a, b) in enumerate(garment["seams"]):
        x, y = (line.length(panels[r.lstrip("-").split(".")[0]].edges[r.lstrip("-").split(".")[1]])[-1] for r in (a, b))
        if not 0.85 < x / y < 1.18:
            raise GarmentError(f"이을 두 가장자리의 길이가 너무 다릅니다: {a} {x * 100:.1f} cm, {b} {y * 100:.1f} cm", f"seams[{i}]")
    for p in panels.values():
        split(p, counts, h)
    order = list(panels)
    off = np.cumsum([0] + [len(panels[k].points) for k in order])
    same = np.arange(off[-1])
    pairs = []

    def ids(r):
        n, k = r.lstrip("-").split(".")
        v = off[order.index(n)] + panels[n].on[k]
        return v[::-1] if r[0] == "-" else v

    for a, b in joined:
        va, vb = ids(a), ids(b)
        pairs.append(tuple((order.index(r.lstrip("-").split(".")[0]), r.lstrip("-").split(".")[1]) for r in (a, b)))
        for x, y in zip(va, vb):
            while same[x] != x:
                x = same[x]
            while same[y] != y:
                y = same[y]
            same[max(x, y)] = min(x, y)
    while (same[same] != same).any():
        same = same[same]
    keep, new = np.unique(same, return_inverse=True)
    ps = [panels[k] for k in order]
    return Sewn(ps, np.concatenate([new[p.faces + off[i]] for i, p in enumerate(ps)]), np.concatenate([p.points[p.faces] for p in ps]),
                np.concatenate([np.full(len(p.faces), i) for i, p in enumerate(ps)]), [new[off[i]:off[i + 1]] for i in range(len(ps))], len(keep), pairs)
