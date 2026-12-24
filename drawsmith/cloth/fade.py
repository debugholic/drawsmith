"""입어서 바랜 데님: 넓은 바램, 고양이수염, 접힌 등의 닳음 (ARCHITECTURE.md D-45).

색을 칠하는 것이 아니라 닳은 정도(`woven` 재질의 셋째 값)를 옷본의 자리에서 정한다. 자리는 조각의 (안쪽 0 ~ 바깥쪽 1, 높이 m)로 적는다."""
from __future__ import annotations

import numpy as np

from drawsmith.light.engine import Points

from .line import ease, near, smooth
from .uneven import noise
from .worn import Worn, table

ASLANT = np.array([[.86, .51], [-.51, .86]])                                 # 얼룩을 비스듬히 놓는다. 곧게 놓으면 네모난 모서리가 보인다
LOW, HIGH = -.75, 1.45                                                       # 물이 가장 짙게 남은 자리, 올이 드러난 자리


def shaken(q: np.ndarray, seed: int, by: float = .005) -> np.ndarray:
    """선이 자로 그은 듯하지 않게 자리를 조금 흔든다."""
    return q + by * np.stack([noise(q, (13, 10), seed), noise(q, (12, 14), seed + 1)], -1) + .35 * by * np.stack([noise(q, (45, 38), seed + 2), noise(q, (42, 48), seed + 3)], -1)


def beside(path: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """길에서 떨어진 거리(m, 위쪽이 +)와 길 위의 비율."""
    d, arc = near(path, q)
    i = np.minimum((arc / arc.max() * (len(path) - 1)).round().astype(int), len(path) - 1) if arc.max() > 0 else np.zeros(len(q), int)
    t = np.gradient(path, axis=0)[i]
    r = q - path[i]
    side = np.sign(t[:, 0] * r[:, 1] - t[:, 1] * r[:, 0]) * (1 if path[-1, 0] >= path[0, 0] else -1)
    return d * np.where(side == 0, 1, side), i / (len(path) - 1)


class Fader:
    """옷 한 벌의 닳은 정도를 고친다."""

    def __init__(self, w: Worn, step: dict):
        self.w, self.name = w, step.get("material", "fabric")
        c = w.corners(self.name)
        self.p, self.panel, self.y, self.u = c["point"], c["panel"], c["height"], c["across"]
        self.round = w.arrays["round:" + self.name].copy()
        self.worn = self.round[:, 9:].reshape(-1, 3, 3)[..., 2].astype(float)
        self.seed = step.get("seed", 5)
        self.wide = [np.ptp(w.sheet[w.part == j].reshape(-1, 2)[:, 0]) if (w.part == j).any() else 1 for j in range(len(w.panels))]

    def places(self, item: dict):
        """이 일을 할 조각마다 (삼각형, 자리(m), 비율)."""
        for j in self.w.panel(item["panel"]):
            if item.get("side") in (None, "right" if self.w.panels[j].endswith("~") else "left"):
                m = np.flatnonzero(self.panel == j)
                yield j, m, np.stack([self.u[m] * self.wide[j], self.y[m]], -1).reshape(-1, 2)

    def path(self, line, j: int) -> np.ndarray:
        return smooth(np.array(line, float) * [self.wide[j], 1])

    def areas(self, items: list) -> None:
        """넓은 바램. 높이와 가로의 표를 곱하고, 비스듬한 경계(edge)의 위쪽에만 둔다."""
        for k, i in enumerate(items):
            for j, m, q in self.places(i):
                s = self.seed + 40 * k + 7 * j
                v = table(i["high"], q[:, 1] + .008 * noise(q, (16, 5), s)) * (table(i["across"], q[:, 0] / self.wide[j]) if "across" in i else 1)
                on = v > 1e-4
                if "edge" in i and on.any():
                    d, _ = beside(self.path(i["edge"]["line"], j), shaken(q[on], s + 1, .009))
                    v[on] *= ease(*i["edge"].get("soft", (-.014, .028)), d)
                rough = i.get("uneven", .22)
                v[on] *= np.clip(1 + rough * (noise(q[on] @ ASLANT, (20, 17), s + 5) + .7 * noise(q[on] @ ASLANT, (58, 46), s + 6)), .5, 1.4)
                v = v.reshape(-1, 3)
                was = self.worn[m]                                            # 이미 닳은 자리에는 더하지 않고 둘 중 큰 쪽으로 매끈하게 잇는다
                self.worn[m] = np.where(v > 1e-4, np.cbrt(np.maximum(was, 0) ** 3 + v ** 3) + np.minimum(was, 0) * .6, was)

    def whiskers(self, items: list) -> None:
        """고양이수염: 실 두세 올 폭의 끊기는 줄. 바로 밑에는 물이 짙게 남는다."""
        for k, i in enumerate(items):
            for j, m, q in self.places(i):
                path, wide, s = self.path(i["line"], j), i.get("wide", .0022), self.seed + 300 + 11 * k + 5 * j
                on = ((q > path.min(0) - .03) & (q < path.max(0) + .03)).all(1)
                if not on.any():
                    continue
                q = q[on]
                d, u = beside(path, shaken(q, self.seed + 5 * j, .0045))
                e = i.get("amount", .5) * np.interp(u, (0, .10, .4, .75, 1), (0, .55, 1, .7, 0))
                broken = np.clip(.70 + .75 * noise(q, (30, 30), s) + .30 * noise(q, (190, 170), s + 1), 0, 1.5)
                v = np.zeros(on.size)
                v[on] = e * (broken * (.70 * np.exp(-(d / (wide * .55)) ** 2) + .30 * np.exp(-(d / (wide * 2.6)) ** 2)) - .26 * np.exp(-((d + wide * 2.8) / (wide * 1.5)) ** 2))
                self.worn[m] += v.reshape(-1, 3)

    def folds(self, d: dict) -> None:
        """실제로 접힌 등은 먼저 닳고 골은 물이 남는다. 이미 바랜 자리일수록 차이가 크다."""
        near_, i = Points(self.w.x).near(self.p.reshape(-1, 3), 4)
        k = 1 / (near_ + .0025) ** 2
        high = ((self.w.swell()[i] * k).sum(1) / k.sum(1)).reshape(-1, 3) / .0016
        up, down, v = np.clip(high, 0, 1.3), np.clip(-high, 0, 1.3), self.worn
        self.worn = v + table(d["high"], self.y) * (up * (.08 + .36 * np.clip(v, 0, .6)) - down * (.025 + .26 * np.clip(v, 0, .7)))

    def done(self) -> dict:
        self.worn = np.clip(self.worn, LOW, HIGH)
        self.round.reshape(-1, 18)[:, [11, 14, 17]] = self.worn
        self.w.arrays["round:" + self.name] = self.round.astype("f4")
        return {"worn": [round(float(v), 2) for v in np.percentile(self.worn, (5, 50, 95))]}


def fade(w: Worn, step: dict) -> dict:
    f = Fader(w, step)
    if "keep" in step:                                                        # 바느질이 준 닳음을 높이마다 이만큼만 남긴다
        f.worn = np.where(f.worn > 0, f.worn * table(step["keep"], f.y), f.worn)
    if "base" in step:                                                        # 바탕의 물을 더 짙게(-) 하거나 옅게(+) 한다
        f.worn = f.worn + table(step["base"], f.y)
    f.areas(step.get("areas", []))
    f.whiskers(step.get("whiskers", []))
    if "folds" in step:
        f.folds(step["folds"])
    return f.done()
