"""얼굴의 잔 굴곡: 주름과 입술 (ARCHITECTURE.md D-27). 얼굴 기준점 68개로 자리를 잡고, 단위는 cm다.

기준점은 흔히 쓰는 68점 차례를 따른다: 턱선 0~16, 눈썹 17~26, 코 27~35, 눈 36~47, 입술 48~67 (0번 쪽이 -x).
"""
from __future__ import annotations

import numpy as np

from . import skin
from .engine import Points


def curve(points, m: int = 80) -> np.ndarray:
    """점들을 지나는 매끄러운 선. 점이 넷 이하면 다항식 하나, 더 많으면 3차 곡선을 이어 붙인다."""
    p = np.asarray(points, float)
    t, u = np.linspace(0, 1, len(p)), np.linspace(0, 1, m)
    knots = t[2:-2] if len(p) > 4 else []

    def basis(x):
        return np.stack([x ** k for k in range(min(4, len(p)))] + [np.maximum(x - k, 0) ** 3 for k in knots], -1)
    return basis(u) @ np.linalg.solve(basis(t), p)


class Relief:
    """꼭짓점마다 밀어낼 높이(push), 주름인 정도(crease), 입술인 정도(lips)."""

    def __init__(self, p: np.ndarray, n: np.ndarray, marks: np.ndarray, who: dict, seed: int = 0):
        self.p, self.push, self.crease = p, np.zeros(len(p)), np.zeros(len(p))
        ahead = np.where((n[:, 1] < 0.3) & (p[:, 1] < marks[[36, 45], 1].max() + 8))[0]
        self.front, self.tree = p[ahead], Points(p[ahead][:, [0, 2]])
        self.wrinkles(marks, who)
        lips = self.inside(marks[48:60], 0.10)
        self.lips = lips = lips * lips * (3 - 2 * lips)
        self.push = self.push * who["crease"] + lips * skin.lipfolds(p, marks, lips, seed)
        self.push *= 1 - 0.7 * lips * (self.crease > 0)

    def onface(self, q):
        """정면에서 본 (x, z) → 얼굴 겉면의 자리(가장 앞쪽)."""
        c = self.front[self.tree.near(q, min(12, len(self.front)))[1]]
        return c[np.arange(len(q)), c[..., 1].argmin(1)]

    def wrinkle(self, pts, depth, wide, puff=0.35, seed=0, dark=None):
        """선 하나를 따라 가는 골을 파고 양옆을 조금 부풀린다. dark = 골이 어두운 정도(적지 않으면 깊이만큼)."""
        q = curve(pts)
        u = np.linspace(0, 1, len(q))
        q[:, 1] += 0.05 * np.sin(u * 9 + seed) + 0.03 * np.sin(u * 23 + seed * 2)
        d, i = Points(self.onface(q)).near(self.p, far=6 * wide)
        on = np.where(np.isfinite(d))[0]
        d, t = d[on], u[i[on]]
        env = np.sin(np.pi * np.clip(t, 0, 1)) ** 0.6 * (0.75 + 0.25 * np.sin(t * 13 + seed))
        g = np.exp(-(d / wide) ** 2)
        self.push[on] += depth * env * (-g + puff * np.exp(-((d - 2.3 * wide) / (1.3 * wide)) ** 2))
        self.crease[on] = np.maximum(self.crease[on], g * env * (min(1, depth / 0.05) if dark is None else dark))

    def inside(self, outline, soft):
        """정면에서 보아 닫힌 선 안에 드는 정도(0~1)."""
        q, p, ins = self.p[:, [0, 2]], outline[:, [0, 2]], np.zeros(len(self.p), bool)
        near = np.where((self.p[:, 1] < outline[:, 1].max() + 1) & (np.abs(q - p.mean(0)) < np.ptp(p, 0) + 0.5).all(1))[0]
        w = np.zeros(len(q))
        if not len(near):
            return w
        for a, b in zip(p, np.roll(p, -1, 0)):
            y = q[near, 1]
            cross = (a[1] > y) != (b[1] > y)
            ins[near] ^= cross & (q[near, 0] < (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1] + 1e-12) + a[0])
        rim = np.concatenate([np.linspace(a, b, 20) for a, b in zip(p, np.roll(p, -1, 0))])
        d = Points(rim).near(q[near])[0]
        w[near] = np.clip(0.5 + np.where(ins[near], d, -d) / soft / 2, 0, 1)
        return w

    def wrinkles(self, lm, who):
        k = who["smile"]                       # 팔자와 입꼬리: 깊어지는 만큼 넓어져야 파낸 홈처럼 보이지 않는다
        for s in (1, -1):
            nose, mouth, out, inn = (lm[a if s > 0 else b] for a, b in ((35, 31), (54, 48), (45, 36), (42, 39)))
            j = 3 if s > 0 else 7

            def at(c, dx, dz):
                return c[0] + s * dx, c[2] + dz
            fold = [at(nose, .55, .75), at(nose, 1.25, -.35), at(mouth, .95, .75), at(mouth, .95, -.35)]
            self.wrinkle(fold, .0255 * k / who["crease"], .17 * k ** 1.5, .5, j, 1)
            self.wrinkle([at(mouth, .35, -.25), at(mouth, .6, -.9), at(mouth, .65, -1.6)], .015 * k / who["crease"], .14 * k ** 1.5, .3, j + 1, 1)
            for i, (a, b, depth) in enumerate(((.30, .75, .020), (.0, .10, .026), (-.35, -.65, .024))):                   # 눈꼬리
                self.wrinkle([at(out, .35, a), at(out, .95, (a + b) / 2 + .05), at(out, 1.7, b)], depth, .065, .5, j + i * 2)
            self.wrinkle([at(inn, .15, -.55), at(inn, 1.1, -1.05), at(inn, 2.3, -1.0), at(out, .1, -.55)], .055, .12, .6, j + 3)      # 눈 밑
            self.wrinkle([at(inn, .3, -.3), at(inn, 1.2, -.62), at(inn, 2.2, -.6)], .022, .06, .4, j + 4)
            self.wrinkle([(s * .55, lm[21][2] - .3), (s * .75, lm[21][2] + .45), (s * .6, lm[21][2] + 1.3)], .022, .12, .4, j + 5)      # 미간
        brow = (lm[19][2] + lm[24][2]) / 2
        for i, (dz, depth) in enumerate(((1.45, .020), (2.2, .022), (2.9, .02))):                                         # 이마
            z = brow + dz
            self.wrinkle([(-4.4, z - .5), (-2, z + .1), (0, z - .12), (2, z + .1), (4.4, z - .5)], depth, .12, .4, i)
