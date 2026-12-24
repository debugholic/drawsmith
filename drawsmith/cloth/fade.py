"""입어서 바랜 데님: 실마다 다른 결, 넓은 바램, 접힌 등의 닳음 (ARCHITECTURE.md D-45).

색을 칠하는 것이 아니라 닳은 정도(`woven` 재질의 셋째 값)를 옷본의 자리에서 정한다. 자리는 조각의 (안쪽 0 ~ 바깥쪽 1, 높이 m)로 적는다.
가는 줄(고양이수염)은 긋지 않는다. crease가 셈한 접힘의 등에서 저절로 난다."""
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
        self.beside = {k: c[k] for k in ("inner", "outer")}
        self.sheet, self.grain = c["sheet"], np.ones(self.y.shape)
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

    def yarn(self, by: float) -> None:
        """실마다 굵기와 꼬임이 달라 닳는 정도도 다르다. 날실을 따라 가는 결이 져야 물이 빠진 천으로 보이고, 없으면 뿌린 물감으로 보인다."""
        q = np.stack([self.sheet, self.y], -1) + self.panel[:, None, None] * [3.1, .7]
        n = lambda often, k: noise(q, often, self.seed + 60 + k)
        fine, long_ = n((1100, 60), 0), .55 * n((900, 14), 1) + .45 * n((420, 9), 2)
        self.worn += by * (.03 * fine + .016 * long_)
        self.grain = np.clip(1 + by * (.10 * (fine + long_ + n((300, 300), 3)) + .08 * (n((420, 40), 4) + n((150, 40), 5)) + .04 * n((60, 46), 6)), .3, 1.8)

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
                v = v.reshape(-1, 3) * self.grain[m]
                was = self.worn[m]                                            # 이미 닳은 자리에는 더하지 않고 둘 중 큰 쪽으로 매끈하게 잇는다
                self.worn[m] = np.where(v > 1e-4, np.cbrt(np.maximum(was, 0) ** 3 + v ** 3) + np.minimum(was, 0) * .6, was)

    def seams(self, items: list) -> None:
        """솔기를 따라 닳은 가는 줄. 속에서 접힌 시접의 끝이 겉을 밀어 올려 그 등만 닳는다. 시접이 울어 줄은 고르지 않고 자주 끊긴다."""
        for k, i in enumerate(items):
            for j, m, q in self.places(i):
                y, d = self.y[m], self.beside[i.get("edge", "outer")][m]
                p = np.stack([0 * y, y], -1).reshape(-1, 2) + [3.7 * j, 0]
                n = lambda often, s: noise(p, (1, often), self.seed + 90 + 9 * k + s).reshape(-1, 3)
                at = i.get("at", .006) + .0012 * n(22, 0)
                rope = np.clip(.62 + .55 * n(95, 1) + .35 * n(30, 2), .06, 1.3)
                v = table(i["high"], y) * rope * np.exp(-((d - at) / i.get("wide", .0025)) ** 2) * self.grain[m]
                self.worn[m] += v * np.clip(1 - 1.2 * self.worn[m], .2, 1.2)

    def folds(self, d: dict) -> None:
        """실제로 접힌 등은 먼저 닳고 골은 물이 남는다. 접힌 금은 물이 남은 자리에서 또렷하고, 이미 바랜 자리에서는 빠질 물이 없어 굴곡만 보인다."""
        near_, i = Points(self.w.x).near(self.p.reshape(-1, 3), 4)
        k = 1 / (near_ + .0025) ** 2
        high = ((self.w.swell()[i] * k).sum(1) / k.sum(1)).reshape(-1, 3) / .0016
        if "press:" + self.name in self.w.arrays:                             # crease가 셈한 접힘: 등의 꼭대기만 희어진다. 굴곡의 옆면까지 밝히면 면이 뭉개져 보인다
            press = self.w.arrays["press:" + self.name]
            q = np.stack([self.sheet, self.y], -1) + self.panel[:, None, None] * [3.1, .7]
            broken = np.clip(.72 + .55 * noise(q, (26, 34), self.seed + 77) + .25 * noise(q, (160, 150), self.seed + 78), .05, 1.35)
            line = press[:, :3] * broken * self.grain
            side, deep = (.03, .16), (.02, .14)
        else:
            line, side, deep = 0, (.08, .36), (.025, .26)
        up, down, v = np.clip(high, 0, 1.3), np.clip(-high, 0, 1.3), self.worn
        share = table(d["high"], self.y) * (table(d["across"], self.u) if "across" in d else 1)
        self.worn = v + share * (up * (side[0] + side[1] * np.clip(v, 0, .6)) - down * (deep[0] + deep[1] * np.clip(v, 0, .7)) + line * .62 * np.clip(1 - 1.55 * v, .12, 1))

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
    f.yarn(step.get("grain", 1))
    f.areas(step.get("areas", []))
    f.seams(step.get("seams", []))
    if "folds" in step:
        f.folds(step["folds"])
    return f.done()
