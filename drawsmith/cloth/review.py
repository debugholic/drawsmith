"""입힌 옷의 자동 검사. 눈으로 하나씩 짚던 것을 잰다 (ARCHITECTURE.md D-32)."""
from __future__ import annotations

import numpy as np

from . import mesh
from .pattern import Sewn

TIGHT, CREASE, STACK = 1.3, 0.0021, 0.97
"""너무 당긴 정도, 갈래에 세로로 선 주름의 깊이(m), 밑단 위 천이 서 있는 정도(1이면 곧게 떨어짐).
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


def review(s: Sewn, x: np.ndarray, report: dict) -> list[str]:
    report["crease_mm"], report["standing"] = round(creases(s, x) * 1000, 2), round(standing(s, x), 3)
    out = []
    if report["inside"]:
        out.append(f"몸을 뚫은 점이 {report['inside']}개 있습니다.")
    if report["stretch"][2] > TIGHT:
        out.append(f"천이 {report['stretch'][2]:.2f}배까지 당깁니다. 옷본의 폭을 늘리십시오.")
    if report["crease_mm"] > CREASE * 1000:
        out.append(f"바지통에 세로 주름이 섰습니다({report['crease_mm']} mm). 천의 iron을 키우십시오.")
    if report["standing"] < STACK:
        out.append(f"바짓단 위에 천이 쌓였습니다({report['standing']}). 기장을 줄이십시오.")
    if report["speed"] > .1:
        out.append(f"천이 아직 움직이고 있습니다({report['speed']:.3f} m/s). seconds를 늘리십시오.")
    return out
