"""입힌 옷의 자동 검사. 눈으로 하나씩 짚던 것을 잰다 (ARCHITECTURE.md D-32)."""
from __future__ import annotations

import numpy as np

from . import mesh
from .pattern import Sewn

TIGHT, CREASE, STACK, TURN = 1.3, 0.0021, 0.97, 0.012
"""너무 당긴 정도, 갈래에 세로로 선 주름의 깊이(m), 밑단 위 천이 서 있는 정도(1이면 곧게 떨어짐), 한가운데 선이 비킨 거리(m).
눈으로 지적받은 청바지는 주름 2.5~2.9 mm, 선 정도 0.95였고 통과한 것은 1.2~1.8 mm, 0.99였다."""


def creases(s: Sewn, x: np.ndarray) -> float:
    """갈래에 두른 조각에서 세로로 흐르는 주름의 깊이(m). 가로로 17 cm보다 짧은 물결의 크기."""
    fork = [j for j, p in enumerate(s.panels) if p.data["on"] == "fork"]
    m = np.isin(s.part, fork)
    if not m.any():
        return 0.0
    y = mesh.iron(x, s.faces, s.sheet, np.zeros(len(x), bool), .17)
    from .figure import normals
    d = np.einsum("ij,ij->i", x - y, normals(x, s.faces))[np.unique(s.faces[m])]
    return float(d.std())


def standing(s: Sewn, x: np.ndarray) -> float:
    """바짓단 위 15 cm에서 천이 세로로 서 있는 정도."""
    c = s.sheet.mean(1)[:, 1]
    m = np.isin(s.part, [j for j, p in enumerate(s.panels) if p.data["on"] == "fork"])
    if not m.any():
        return 1.0
    m &= c < c[m].min() + .15
    q, p = s.sheet[m], x[s.faces[m]]
    u, v = q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]
    d = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    rise = ((p[:, 1] - p[:, 0]) * -v[:, :1] + (p[:, 2] - p[:, 0]) * u[:, :1]) / d[:, None]
    return float(np.average(rise[:, 2], weights=np.abs(d)))


def turned(s: Sewn, x: np.ndarray) -> float:
    """앞뒤 한가운데 선이 몸의 가운데에서 비킨 거리(m). 한가운데 솔기나, 펼친 조각의 접은 자리에서 잰다."""
    off = [0.0]
    for (i, a), (j, b) in s.pairs:
        if a == b and s.panels[i].name.rstrip("~") == s.panels[j].name.rstrip("~"):
            off.append(np.abs(x[s.ids[i][s.panels[i].on[a]], 0]).max())
    for p, ids in zip(s.panels, s.ids):
        if p.data["on"] == "trunk" and p.data.get("fold"):
            m = np.abs(p.points[:, 0]) < 0.006
            if m.any():
                off.append(np.abs(x[ids[m], 0] - p.points[m, 0]).max())
    return float(max(off))


def review(s: Sewn, x: np.ndarray, report: dict) -> list[str]:
    report["crease_mm"], report["standing"] = round(creases(s, x) * 1000, 2), round(standing(s, x), 3)
    report["turned_mm"] = round(turned(s, x) * 1000, 1)
    out = []
    if report["inside"]:
        out.append(f"몸을 뚫은 점이 {report['inside']}개 있습니다.")
    if report["stretch"][2] > TIGHT:
        out.append(f"천이 {report['stretch'][2]:.2f}배까지 당깁니다. 옷본의 폭을 늘리십시오.")
    if report["crease_mm"] > CREASE * 1000:
        out.append(f"바지통에 세로 주름이 섰습니다({report['crease_mm']} mm). 천의 iron을 키우십시오.")
    if report["standing"] < STACK:
        out.append(f"바짓단 위에 천이 쌓였습니다({report['standing']}). 기장을 줄이십시오.")
    if report["turned_mm"] > TURN * 1000:
        out.append(f"옷이 몸에서 돌아갔습니다(한가운데 선이 {report['turned_mm']} mm 비킴). 몸의 자세를 보고 stance의 even을 켜십시오.")
    if report["speed"] > .1:
        out.append(f"천이 아직 움직이고 있습니다({report['speed']:.3f} m/s). seconds를 늘리십시오.")
    return out
