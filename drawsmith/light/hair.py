"""얼굴의 털: 눈썹, 속눈썹, 수염, 솜털 (ARCHITECTURE.md D-28). 얼굴 기준점 68개로 자리를 잡고, 단위는 cm다."""
from __future__ import annotations

import numpy as np

from .engine import Points
from .face import curve
from .shape import unit
from .skin import noise, ramp

DOWN = np.array([0, 0, -1.0])
BROWS = ((17, 18, 19, 20, 21), (26, 25, 24, 23, 22))
LIDS = (((36, 37, 38, 39), (36, 41, 40, 39)), ((45, 44, 43, 42), (45, 46, 47, 42)))      # 눈마다 (윗눈꺼풀, 아랫눈꺼풀)


def grow(r, root, nrm, flow, length, lift, k=7, curl=.15, thick=.0035, sink=.03):
    """뿌리마다 털 한 올. flow = 눕는 쪽, lift = 서 있는 정도. (점 (n, k, 3), 굵기 (n, k))"""
    m, u = len(root), np.linspace(0, 1, k)[None, :, None]
    flow = unit(flow - (flow * nrm).sum(1, keepdims=True) * nrm)
    length, lift = length.reshape(-1, 1, 1), lift.reshape(-1, 1, 1)
    side, a, b = np.cross(nrm, flow), r.normal(0, curl, (m, 1, 1)), r.normal(0, curl, (m, 1, 1))
    p = root[:, None] - nrm[:, None] * sink + length * (u * (flow[:, None] * (1 - lift) + nrm[:, None] * lift)
                                                        + u ** 2 * (a * side[:, None] - (.35 * lift + b * .4) * nrm[:, None] * .6 + .25 * lift * flow[:, None]))
    return p, (thick * (1 - .75 * u[..., 0] ** 1.6)) * r.uniform(.75, 1.2, (m, 1))


def segments(p, radius) -> np.ndarray:
    """올마다의 점들 → 엔진에 넣을 토막 (시작 3, 끝 3, 시작 굵기, 끝 굵기)."""
    radius = np.broadcast_to(radius, p.shape[:2])
    return np.concatenate([p[:, :-1], p[:, 1:], radius[:, :-1, None], radius[:, 1:, None]], -1).reshape(-1, 8)


def beard(p: np.ndarray, lm: np.ndarray, full: float = 0) -> np.ndarray:
    """수염이 나는 정도(0~1): 콧수염, 턱, 아랫입술 밑, 턱선. full(0~1)이 클수록 볼 쪽으로 올라오고 턱선까지 고르게 찬다."""
    chin, edge = lm[8], lm[[36, 45], 1].mean()                # edge = 눈꼬리의 깊이. 얼굴의 앞뒤를 여기서 잰다
    x, y, z = p.T
    ax, y = np.abs(x), y - edge
    lip = np.exp(-((z - (lm[51][2] + .55 - .13 * ax ** 1.5)) / .42) ** 2) * np.clip((3.1 - ax) / .8, 0, 1) * (y < 1.6)
    jaw = np.clip((lm[57][2] - .55 - z) / .6, 0, 1) * np.clip((3.0 - ax) / 1.6, 0, 1) * np.clip((z - (chin[2] - 2.5)) / 1.2, 0, 1) * ramp(y, 5.2, 4.0)
    soul = np.exp(-((z - (lm[57][2] - .3)) / .45) ** 2) * np.exp(-(x / .42) ** 2) * (y < 1.6) * .8
    line = chin[2] + 1.0 + np.interp(ax, [2, 4, 5.5, 6.8, 7.6], [0, .8, 2.4, 5.2, 9.5])
    foot = chin[2] - 3.5 + full * (line - chin[2] - 1)                             # 턱뼈의 뒤로 갈수록 올라간다. 기른 수염이 목덜미까지 번지지 않게
    line = line + 1.1 * full
    side = np.clip((line + 1.5 - z) / 1.8, 0, 1) * np.clip((z - foot) / 2, 0, 1) * ramp(y, 8.4 + 1.6 * full, 6.2 + 1.6 * full) * (ax > 1.5) * (.6 + .4 * full)
    return np.maximum.reduce([lip, jaw, soul, side])


class Hair:
    """want = {"brows": 1, "lashes": 1, "beard": 0, "down": 1, "grey": 0.15}. 앞의 넷은 숱의 배수, grey는 옅은 올의 비율."""

    def __init__(self, p, n, q, marks, lips, eyes, want, seed=0):
        self.r, self.p, self.n, self.q, self.lm, self.lines = np.random.default_rng(seed + 5), p, n, q, marks, {}
        a = p[q]
        self.area = .5 * np.linalg.norm(np.cross(a[:, 2] - a[:, 0], a[:, 3] - a[:, 1]), axis=1)
        self.edge, self.grey = marks[[36, 45], 1].mean(), want["grey"]
        ahead = np.where((n[:, 1] < .3) & (p[:, 1] < self.edge + 8))[0]
        self.front, self.tree = ahead, Points(p[ahead][:, [0, 2]])
        if want["brows"] > 0:
            self.brows(want["brows"])
        if want["lashes"] > 0:
            for (c, _), lids in zip(sorted(eyes, key=lambda e: e[0][0]), LIDS):
                self.lashes(c, lids, want["lashes"])
        if want["beard"] > 0:
            self.beard(want["beard"], lips)
        if want["down"] > 0:
            self.down(want["down"], lips, eyes)

    def shapes(self) -> dict:
        return {m: np.concatenate(s) for m, s in self.lines.items()}

    def add(self, name, p, radius):
        self.lines.setdefault(name, []).append(segments(p, radius))

    def scatter(self, weight, count):
        """weight에 비례해 살 위에 뿌리를 뿌린다. (자리, 방향)"""
        w = self.area * weight[self.q].mean(1)
        if w.sum() <= 0:
            return np.empty((0, 3)), np.empty((0, 3))
        i = self.r.choice(len(self.q), int(count), p=w / w.sum())
        u, v = self.r.random((2, int(count), 1))

        def lay(c):
            return (1 - u) * (1 - v) * c[:, 0] + u * (1 - v) * c[:, 1] + u * v * c[:, 2] + (1 - u) * v * c[:, 3]
        return lay(self.p[self.q[i]]), unit(lay(self.n[self.q[i]]))

    def tuft(self, root, nrm, flow, length, lift, **more):
        pale = self.r.random(len(root)) < self.grey
        for name, s in (("hair_pale", pale), ("hair", ~pale)):
            if s.any():
                self.add(name, *grow(self.r, root[s], nrm[s], flow[s], length[s], lift[s], **more))

    def onface(self, q):
        c = self.p[self.front[self.tree.near(q, 12)[1]]]
        return c[np.arange(len(q)), c[..., 1].argmin(1)]

    def brows(self, many):
        r, lm, p = self.r, self.lm, self.p
        ahead = np.zeros(len(p), bool)
        ahead[self.front] = True
        for idx in BROWS:
            line = self.onface(curve([(lm[i][0] * (1.04 if k == 0 else 1), lm[i][2] + (-.05, -.16, -.28, -.42, -.62)[k]) for k, i in enumerate(idx)], 60))
            d, i = Points(line).near(p)
            u = i / 59
            w = np.exp(-(d / (.44 - .14 * u)) ** 2) * (.55 + .45 * np.sin(p[:, 0] * 23 + p[:, 2] * 31) ** 2) * np.clip(u / .12 + .25, 0, 1) * (d < .8) * ahead
            root, nrm = self.scatter(w, 1700 * many)
            i = Points(line).near(root)[1]
            u, along = i / 59, unit(line[np.maximum(i - 3, 0)] - line[np.minimum(i + 3, 59)])
            up = np.clip(.15 + 1.1 * (u - .55) - .55 * (root[:, 2] - line[i][:, 2]) / .3, -.8, 1.6)
            self.tuft(root, nrm, along + up[:, None] * [0, 0, 1] + r.normal(0, .34, root.shape), r.uniform(.4, 1.0, len(root)) * (.75 + .35 * u), r.uniform(.10, .28, len(root)),
                      thick=.0040, curl=.3)

    def lashes(self, c, lids, many):
        r = self.r
        for up, idx in zip((True, False), lids):
            m = round((170 if up else 80) * many)
            line = curve(self.lm[list(idx)], 200)[8:-8]
            root = line[np.sort(r.integers(0, len(line), m))] + r.normal(0, .012, (m, 3))
            out = unit(root - c)
            flow = np.stack([(root[:, 0] - c[0]) * .45, np.zeros(m), np.full(m, .55 if up else -.9)], -1) + r.normal(0, .12, (m, 3))
            u, long = np.linspace(0, 1, 8)[None, :, None], (r.uniform(.42, .72, m) if up else r.uniform(.22, .4, m))[:, None, None]
            self.add("hair", root[:, None] + long * (u * (out[:, None] * .85 + [0, 0, -.28 if up else -.2]) + u ** 2 * flow[:, None] * .55), .0045 * (1 - .8 * u[..., 0]))

    def beard(self, many, lips):
        r, lm = self.r, self.lm
        root, nrm = self.scatter(beard(self.p, lm, min(max(many - 1, 0), 1)) ** .8 * (1 - lips) ** 4, 27000 * many)
        ax, long = np.abs(root[:, 0]), .35 + .65 * many                               # 숱이 적으면 짧고, 1을 넘으면 기른 수염이다
        lip = (root[:, 2] > lm[57][2] + .2) & (ax < 3.2)
        flow = DOWN + np.stack([np.sign(root[:, 0]) * np.where(lip, .55, .12) + noise(root * 2.2, 1, 1) * .5, noise(root * 2.2, 1, 2) * .35 - .15, 0 * ax], -1) + r.normal(0, .22, root.shape)
        length = r.uniform(.22, .5, len(root)) + .75 * np.clip(1 - ax / 3.4, 0, 1) * r.random(len(root)) * np.where(lip, .55, 1)
        self.tuft(root, nrm, flow, length * long, r.uniform(.22, .5, len(root)), thick=.0052, curl=.22)

    def down(self, many, lips, eyes):
        r, p = self.r, self.p
        w = ((p[:, 1] < self.edge + 13.6) & (p[:, 2] > self.lm[8][2] - 1.4)) * (1 - lips)
        for c, size in eyes:
            w = w * (np.linalg.norm(p - c, axis=1) > 1.12 * size)
        root, nrm = self.scatter(w, 55000 * many)
        flow = DOWN + np.stack([np.sign(root[:, 0]) * .5, np.full(len(root), .3), 0 * root[:, 0]], -1) + r.normal(0, .2, root.shape)
        self.add("down", *grow(r, root, nrm, flow, r.uniform(.10, .24, len(root)), r.uniform(.2, .5, len(root)), k=4, thick=.0010))
