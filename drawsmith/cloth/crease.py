"""입고 움직인 자국 (ARCHITECTURE.md D-45). 관절을 굽혔다 폈을 때 천이 접히는 자리를 셈해, 그 굴곡을 조금 남기고 접힌 등을 닳게 한다.

줄을 긋지 않는다. 닳는 색은 `press:<재질>`(접힌 등의 꼭대기, 굴곡)을 보고 fade와 core가 정한다. 통의 너비, 천의 뻣뻣함, 관절의 자리와 굽힌 각이 접힘의 자리와 모양을 정한다. 통이 있는 옷이면 바짓가랑이든 소매든 같다."""
from __future__ import annotations

import ctypes as C
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from drawsmith.light import engine
from drawsmith.light.engine import Points, cache

from .garment import GarmentError
from .line import ease
from .worn import Worn, table

ROW, COLUMN, FRAMES = .0045, .0034, 70                                       # 줄 사이, 칸 사이(m), 장면 수
SLIP, SHEAR, WEIGHT, DAMP = .10, .35, 4., .03
SOURCE = Path(__file__).with_name("bend.cpp")
_LIB: C.CDLL | None = None


def library() -> C.CDLL:
    global _LIB
    if _LIB is None:
        _LIB = C.CDLL(str(engine.build(SOURCE)))
    return _LIB


def blur(a: np.ndarray, s: float) -> np.ndarray:
    """줄(끝에서 멎음)과 칸(한 바퀴 돎)을 s칸만큼 고른다."""
    m, n = a.shape[:2]
    i, j = np.arange(m), np.arange(n)
    far = lambda d: np.exp(-(d / s) ** 2 / 2)
    down = far(i[:, None] - i) + far(i[:, None] + i + 1) + far(2 * m - 1 - i[:, None] - i)
    d = np.abs(j[:, None] - j)
    turn = far(np.minimum(d, n - d))
    return np.einsum("im,mn...,nj->ij...", down / down.sum(1, keepdims=True), a, turn / turn.sum(0), optimize=True)


def slope(a: np.ndarray, dy: float, dx: float) -> tuple[np.ndarray, np.ndarray]:
    return np.gradient(a, dy, axis=0), (np.roll(a, -1, 1) - np.roll(a, 1, 1)) / (2 * dx)


def relief(x: np.ndarray, s: float) -> np.ndarray:
    """매끈하게 편 바탕에서 솟은 높이(m)."""
    base = blur(x, s)
    base = base + blur(x - base, s)
    q = blur(x, s * 1.6)
    n = np.cross(np.gradient(q, axis=0), np.roll(q, -1, 1) - np.roll(q, 1, 1))
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12
    n *= np.sign((n * (q - q.mean(1, keepdims=True))).sum(-1).mean())
    return ((x - base) * n).sum(-1)


class Tube:
    """한 바퀴 이어진 천(가랑이 하나, 소매 하나)을 줄 × 칸으로 편 것."""

    def __init__(self, w: Worn, item: dict, side: str, body, field: tuple):
        self.w, self.parts = w, [j for name in item["panels"] for j in w.panel(name) if w.panels[j].endswith("~") == (side == "right")]
        spans = [w.span(j) for j in self.parts]
        top, low = min(s[0].max() for s in spans) - .01, max(s[0].min() for s in spans) + .01
        self.y = np.arange(min(top, item.get("from", top)), max(low, item.get("to", low)), -ROW)
        if len(self.y) < 20:
            raise GarmentError("조각들이 함께 있는 높이가 너무 짧습니다.", "tubes")
        self.edge = [(np.interp(self.y, s[0], s[1]), np.interp(self.y, s[0], s[2])) for s in spans]
        width = np.stack([b - a for a, b in self.edge])
        self.round = width.sum(0)
        k = int(np.clip(round(self.round.mean() / COLUMN / len(spans)), 20, 110))
        self.k, self.n = k, k * len(spans)
        start = np.cumsum(width, 0) - width
        self.u = np.concatenate([start[i][:, None] + width[i][:, None] * np.arange(k) / k for i in range(len(spans))], 1)
        self.measure([f"{j}.{side}" for j in item["along"]], 1 if side == "left" else -1, body, field)

    def place(self, part: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """조각과 옷본 자리 → 한 바퀴 위의 비율(0~1). 조각은 하나 걸러 거꾸로 돈다."""
        out = np.zeros(x.shape)
        for i, j in enumerate(self.parts):
            m = part == j
            a, b = (np.interp(y[m], self.y[::-1], e[::-1]) for e in self.edge[i])
            t = np.clip((x[m] - a) / np.maximum(b - a, 1e-6), 0, .9999)
            out[m] = (i + (1 - t if i % 2 else t)) / len(self.parts)
        return np.mod(out, 1)

    def measure(self, names: list, out: int, body, field: tuple) -> None:
        """입은 모습에서 관절의 높이, 뼈의 굵기, 앞뒤가 어느 칸인지를 잰다."""
        from .hang import depth
        w, J = self.w, np.array([body.joint(n) for n in names])
        on = np.isin(w.part, self.parts)
        ids, at = np.unique(w.t[on], return_index=True)
        x, q, part = w.x[ids], w.sheet[on].reshape(-1, 2)[at], np.repeat(w.part[on], 3)[at]
        t = self.place(part, q[:, 0], q[:, 1])
        off, self.level, self.wide = np.minimum(depth(field, x), .05), [], []
        turn = np.zeros(2, complex)
        for i in range(len(J)):
            a = J[min(i + 1, len(J) - 1)] - J[min(i, len(J) - 2)]
            a /= np.linalg.norm(a)
            d = x - J[i]
            m = np.abs(d @ a) < .015
            if m.sum() < 8:                                                   # 통 밖의 관절. 옷본의 길이로 잇댄다
                self.level.append(np.nan), self.wide.append(np.nan)
                continue
            r = d[m] - np.outer(d[m] @ a, a)
            self.level.append(np.median(q[m, 1])), self.wide.append(np.median(np.linalg.norm(r, axis=1) - off[m]))
            spin = np.exp(1j * np.arctan2(-r[:, 1], -r[:, 0] * out))           # 안쪽 0도, 앞쪽 90도
            turn += [np.sum(spin * np.exp(s * 2j * np.pi * t[m])) for s in (-1, 1)]
        along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(J, axis=0), axis=1))]
        level, ok = np.array(self.level), np.isfinite(self.level)
        if not ok.any():
            raise GarmentError("이 통을 지나는 관절이 없습니다.", "tubes.along")
        seen = np.flatnonzero(ok)
        for i in np.flatnonzero(~ok):
            k = seen[np.argmin(np.abs(seen - i))]
            level[i] = level[k] - (along[i] - along[k])
        wide = np.interp(level, np.sort(level[ok]), np.array(self.wide)[ok][np.argsort(level[ok])])
        self.level, self.wide = level, np.clip(wide, .02, .97 * np.interp(level, self.y[::-1], self.round[::-1]) / 2 / np.pi)
        way = 1 if abs(turn[0]) >= abs(turn[1]) else -1
        self.angle = way * 2 * np.pi * np.arange(self.n) / self.n + np.angle(turn[0 if way > 0 else 1])
        self.open = np.zeros(len(self.y), bool)                               # 첫 칸과 끝 칸이 만나지 않는 줄. 옆 통에 꿰매어져 있어 뼈를 따른다
        if len(self.parts) > 1:
            def inner(i):                                                     # 조각의 안쪽 끝이 줄마다 있는 자리
                m = part == self.parts[i]
                rim = Points(np.stack([q[m, 0], q[m, 1], 0 * q[m, 0]], 1))
                return x[m][rim.near(np.stack([self.edge[i][0], self.y, 0 * self.y], 1))[1]]

            self.open = np.linalg.norm(inner(0) - inner(-1), axis=1) > .035

    # ---------- 굽히기
    def bend(self, act: dict, seed: int, stiff: float, thick: float) -> np.ndarray:
        """act대로 굽힌 뒤의 천. 뼈의 자리에서 본 모양이라 접힘만 읽는다."""
        r, m, n = np.random.default_rng(seed), len(self.y), self.n
        J, wide = list(self.level), list(self.wide)
        root = self.y[0] - J[0] > .05                                         # 첫 관절 위에도 천이 있으면 그 위는 움직이지 않는 뼈다
        if root:
            J, wide = [self.y[0] + .02, J[0] - wide[0] * .9 + r.normal(0, act.get("vary", 0) * .0012), *J[1:]], [wide[0] * .87, *wide]      # 배와 허벅지의 살이 맞닿아 접히는 선은 관절보다 허벅지 굵기만큼 아래다
        J[-1] = min(J[-1], self.y[-1] - .03)
        K, flex = len(J), [*act["flex"]]
        if len(flex) != K - 2:
            raise GarmentError(f"flex에는 굽는 관절 {K - 2}개의 각을 적습니다: {flex}", "acts.flex")
        loose = 5 + act.get("vary", 0)                                       # 같은 자세라도 앉을 때마다 각이 조금씩 다르다
        flex = [0, *(np.radians(f + r.normal(0, loose) * (abs(f) > 20 or .5)) for f in flex)]
        out = [0, *(np.radians(f + r.normal(0, 4)) for f in act.get("out", [0] * (K - 2)))]
        twist = np.radians(act.get("twist", 0) + r.normal(0, 5))
        rx = lambda a: np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
        ry = lambda a: np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        rz = lambda a: np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])

        def pose(a):                                                          # 0 폄, 1 굽힘 → 관절마다 자리와 그 아래 뼈의 축(바깥, 앞, 아래)
            p, axis, now = [np.zeros(3)], [], np.diag([1., -1, -1])
            for i in range(K - 1):
                if i:
                    now = now @ rz(twist * a if i == K - 2 else 0) @ rx(-flex[i] * a) @ ry(out[i] * a)
                axis.append(now)
                p.append(p[-1] + now[:, 2] * (J[i] - J[i + 1]))
            return np.array(p), np.array([*axis, now])

        go = [ease(6, 44, f) for f in range(FRAMES)]
        P, A = map(np.array, zip(*map(pose, go)))
        joint = np.concatenate([P, np.broadcast_to(np.array(wide)[None, :, None], (FRAMES, K, 1))], 2)

        d = J[0] - self.y                                                     # 처음 두른 자리. bunch만큼 끝자락을 밀어 올린다
        a = J[0] - J[K - 2] + .03
        d = d - act.get("bunch", 0) * np.clip((d - a) / max(d[-1] - a, 1e-6), 0, 1)
        R = self.round[:, None] / 2 / np.pi
        x = np.stack([-R * np.cos(self.angle), -R * np.sin(self.angle), np.broadcast_to(-d[:, None], (m, n))], -1)
        still = x
        x = x + r.normal(0, .0009, x.shape) + .05 * blur(r.normal(0, 1, x.shape), 7)

        bone = np.clip(np.searchsorted(-np.array(J), -self.y) - 1, 0, K - 2)
        tied = np.full((m, n), -1)
        tied[:2], tied[-1] = 0, K - 2
        tied[self.open, 0] = 0
        for item in act.get("held", []):
            tied[self.held(item)] = item.get("bone", 0) + root
        if pull := act.get("pull"):                                           # 솔기가 모이는 점은 힘을 가장 많이 받는다. 둘레의 천이 그 점으로 당겨지며 접힌다
            fork = self.fork(pull["wide"])
            tied[fork > .2] = 0
            still = still + fork[..., None] * pull["by"]
        local = np.zeros((m, n, 3))
        for i, j in np.argwhere(tied >= 0):
            local[i, j] = A[0, tied[i, j]].T @ (still[i, j] - P[0, tied[i, j]])

        f4 = lambda v: np.ascontiguousarray(v, "f4")
        given = [np.array([m, n, FRAMES, K], "i4"), f4([stiff, thick, SLIP, SHEAR, WEIGHT, DAMP]), f4(x).copy(), f4(np.stack([self.u, np.repeat((self.y[0] - self.y)[:, None], n, 1)], -1)),
                 f4(self.round), np.ascontiguousarray(tied, "i4"), f4(local), f4(joint), f4(A)]
        kept = cache() / f"bend-{hashlib.sha1(b''.join(g.tobytes() for g in given) + SOURCE.read_bytes()).hexdigest()[:16]}.npy"
        if kept.exists():
            return np.load(kept)
        library().bend(*(engine.ptr(g) for g in given))
        if not np.isfinite(given[2]).all():
            raise GarmentError("굽히는 셈이 흩어졌습니다. stiff를 낮추십시오.", "crease")
        np.save(kept, given[2])
        return given[2]

    def held(self, item: dict) -> np.ndarray:
        """몸이 굽는 동안 천이 붙들리는 칸(깔리거나 팽팽한 자리). along은 그 뼈(bone) 위의 비율, around는 (안쪽 0, 앞 90인 각, 반각)이다. 그래서 남는 길이가 다른 쪽으로 모인다."""
        b = item.get("bone", 0)
        top, low = self.level[b], self.level[b + 1]
        gone, turn = (top - self.y) / (top - low), np.degrees(self.angle)
        (a, z), (way, half) = item["along"], item["around"]
        return np.outer((gone > a) & (gone < z), np.abs(np.mod(turn - way + 180, 360) - 180) < half)

    def layered(self, items: list) -> np.ndarray:
        """여러 겹이라 접히지 않는 자리(앞단추 덮개, 덧단)는 0, 나머지는 1. 옷본 위의 다각형으로 받는다."""
        out = np.zeros((len(self.y), self.n))
        t = np.arange(self.k) / self.k
        for item in items:
            line = np.array(item["inside"], float)
            for i, j in enumerate(self.parts):
                side = "right" if self.w.panels[j].endswith("~") else "left"
                if j not in self.w.panel(item["panel"]) or item.get("side", side) != side:
                    continue
                a, b = self.edge[i]
                x, y, on = a[:, None] + (b - a)[:, None] * (1 - t if i % 2 else t), self.y[:, None], False
                for p, q in zip(line, np.roll(line, -1, 0)):
                    if p[1] != q[1]:
                        on = on ^ (((p[1] > y) != (q[1] > y)) & (x < p[0] + (q[0] - p[0]) * (y - p[1]) / (q[1] - p[1])))
                out[:, i * self.k:(i + 1) * self.k] += on
        return 1 - blur(np.minimum(out, 1), 1.2) if out.any() else 1 - out

    def fork(self, wide: float) -> np.ndarray:
        """옆 통과 갈라지는 솔기 점에서 1, wide(m) 밖에서 0. 갈라지지 않는 통이면 모두 0."""
        if not self.open.any() or self.open.all():
            return np.zeros((len(self.y), self.n))
        at = self.y[np.flatnonzero(self.open).max()]
        side = np.minimum(self.u, self.round[:, None] - self.u)
        return np.exp(-(side ** 2 + (self.y[:, None] - at) ** 2) / wide ** 2)

    def nip(self, act: dict) -> np.ndarray:
        """줄마다 접힌 등이 눌리고 쓸리는 세기. 살이 맞닿는 관절에서 1이고 멀어지면 옅은 자국만 남는다."""
        J, wide, out = list(self.level), self.wide, np.zeros(len(self.y))
        if self.y[0] - J[0] > .05:
            J[0] -= wide[0] * .9
        else:
            J, wide = J[1:], wide[1:]
        for j, r, f in zip(J, wide, act["flex"]):
            out = np.maximum(out, np.clip(abs(f) / 60, 0, 1) * np.exp(-((self.y - j) / (.04 + .3 * r)) ** 2))
        return .3 + .7 * out

    # ---------- 접힘 읽기
    def read(self, shapes: list, acts: list, seed: int, soft: float, wide: float, straight: float = 0, fold: float = .0145, layered: list = ()) -> None:
        """(높이 high, 접힌 등의 꼭대기 crest, 골 deep)를 줄 × 칸으로 적어 둔다."""
        m, n, c = len(self.y), self.n, np.arange(self.n)
        c = np.minimum(c % self.k, self.k - c % self.k)
        i = np.arange(m)
        edge = np.clip((i - 5) / 8, 0, 1)[:, None] * np.clip((m - 6 - i) / 8, 0, 1)[:, None] * np.clip((c - 1) / 6, 0, 1)      # 솔기는 접히지 않는다
        edge = edge * self.layered(layered)
        dy, dx = -ROW, float(self.round.mean() / n)
        high, crest = np.zeros((m, n)), np.zeros((m, n))
        more, total = [], np.sqrt(sum(a.get("weight", 1) ** 2 for a in acts))
        for k, (x, act) in enumerate(zip(shapes, acts)):
            x, by = x.reshape(m, n, 3).astype(float), act.get("weight", 1)
            press = blur(np.random.default_rng(seed + 31 * k).normal(0, 1, (m, n)), 11)
            press = np.clip(1 + .55 * press / press.std(), .15, 2)            # 자리마다 눌린 세기가 다르다
            if act.get("held"):                                               # 붙들린 칸의 테두리는 접힌 자국이 아니다
                on = np.any([self.held(item) for item in act["held"]], 0)
                press = press * np.clip(1 - 4 * blur(on.astype(float), 3), 0, 1)
            a, h = (np.clip(relief(x, k * fold / ROW), -.45 * fold, .45 * fold) for k in (1, .7))
            h = blur(h, .6)
            press = press * across(a, dy, dx)
            if straight:
                a, h = (pulled(v, dy, dx, straight) for v in (a, h))
            high += by / total * a * press * edge
            more.append((h, by / max(a.get("weight", 1) for a in acts) * act.get("share", 1), press * edge * self.nip(act)[:, None]))
        up = 4                                                                # 등의 꼭대기는 실 몇 올 폭이라 네 배 촘촘한 칸에서 찾는다
        fine = np.zeros((m * up, n * up))
        for h, by, press in more:
            a = finer(h, up)
            gy, gx = slope(a, dy / up, dx / up)
            gyy, gyx = slope(gy, dy / up, dx / up)
            _, gxx = slope(gx, dy / up, dx / up)
            l = (gxx + gyy) / 2 - np.sqrt(((gxx - gyy) / 2) ** 2 + gyx ** 2)
            th = .5 * np.arctan2(2 * gyx, gxx - gyy) + np.pi / 2
            off = np.abs(gx * np.cos(th) + gy * np.sin(th)) / np.maximum(-l, 1e-3)
            line = (.72 * np.exp(-(off / wide) ** 2) + .28 * np.exp(-(off / wide / 2.4) ** 2)) * np.clip((-l - 6) / 45, 0, 1) ** .7 * (l < 0) * np.clip(a / .0011 - .25, 0, 1)      # 얕은 떨림은 닳지 않는다
            fine = 1 - (1 - fine) * (1 - np.clip(by * line * np.clip(finer(press, up), 0, 1.3), 0, 1))      # 같은 자리가 거듭 접히면 짙어진다
        high = blur(high, soft)
        self.high, self.crest = fold * .3 * np.tanh(high / fold / .3), fine      # 여러 자세의 굴곡이 겹쳐도 접힘 하나보다 높아지지 않는다
        self.up = up

    def at(self, a: np.ndarray, y: np.ndarray, t: np.ndarray) -> np.ndarray:
        """줄 × 칸의 값을 옷본의 높이와 한 바퀴 비율에서 읽는다."""
        m, n = a.shape
        r = np.clip((self.y[0] - y) / ROW * (m / len(self.y)) + (m / len(self.y) - 1) / 2, 0, m - 1.001)
        c = np.mod(t * n + (n / self.n - 1) / 2, n)
        i, j = r.astype(int), c.astype(int) % n
        f, g = r - i, c - np.floor(c)
        v = (a[i, j] * (1 - g) + a[i, (j + 1) % n] * g) * (1 - f) + (a[i + 1, j] * (1 - g) + a[i + 1, (j + 1) % n] * g) * f
        return v * ((y <= self.y[0]) & (y >= self.y[-1]))


def across(a: np.ndarray, dy: float, dx: float) -> np.ndarray:
    """몸에 밴 접힘만 1로 남긴다. 굽힘에 눌려 통을 가로지른 접힘은 자국이 되고, 당겨져 길이로 선 주름은 펴면 사라진다."""
    gy, gx = slope(a, dy, dx)
    yy, xx = blur(gy * gy, 3.5), blur(gx * gx, 3.5)
    return ease(.30, .72, yy / (xx + yy + 1e-9))


def pulled(a: np.ndarray, dy: float, dx: float, long_: float, ways: int = 36) -> np.ndarray:
    """굽은 접힘을 곧게 편다. 뻣뻣한 천은 휘며 접히지 못하고 곧은 금으로 꺾인다. 자리마다 long_ m쯤을 곧게 훑어 가장 잘 맞는 쪽의 값을 쓴다."""
    m, n = a.shape
    pad = int(2.5 * long_ / abs(dy)) + 1
    b = np.pad(a, ((pad, pad), (0, 0)))
    y, x = np.fft.fftfreq(m + 2 * pad, abs(dy))[:, None] * 2 * np.pi, np.fft.fftfreq(n, dx)[None] * 2 * np.pi
    f, best, out = np.fft.fft2(b), np.zeros(b.shape), np.zeros(b.shape)
    for th in np.arange(ways) * np.pi / ways:
        go, by = np.cos(th) * x + np.sin(th) * y, np.cos(th) * y - np.sin(th) * x
        v = np.fft.ifft2(f * np.exp(-(go * long_) ** 2 / 2 - (by * .0016) ** 2 / 2)).real
        on = np.abs(v) > best
        best[on], out[on] = np.abs(v[on]), v[on]
    out = blur(out[pad:-pad], .5)
    return out * np.sqrt((a * a).mean() / max((out * out).mean(), 1e-18))    # 곧게 펴며 낮아진 만큼 되돌린다


def finer(a: np.ndarray, up: int) -> np.ndarray:
    """줄 × 칸을 up배 촘촘히. 꺾인 데가 없도록 종 모양으로 잇는다."""
    m, n = a.shape
    i, j = (np.arange(m * up) + .5) / up - .5, (np.arange(n * up) + .5) / up - .5
    w = np.exp(-((i[:, None] - np.arange(m)) / .62) ** 2 / 2)
    d = np.abs(j[:, None] - np.arange(n))
    v = np.exp(-(np.minimum(d, n - d) / .62) ** 2 / 2)
    return (w / w.sum(1, keepdims=True)) @ a @ (v / v.sum(1, keepdims=True)).T


def crease(w: Worn, step: dict, body) -> dict:
    """몸이 굽는 대로 접힌 자국을 겉면에 남긴다."""
    name, seed = step.get("material", "fabric"), step.get("seed", 3)
    lo, hi = w.x.min(0) - .05, w.x.max(0) + .05
    field = body.field(lo, hi, {})
    field = np.float32(field[0]), np.int32(field[1]), field[2]
    tubes, jobs = [], []
    for k, item in enumerate(step["tubes"]):
        item = item | {"acts": [a | {"weight": a.get("weight", 1) / a.get("times", 1) ** .5, "share": a.get("times", 1) ** -.1} for a in item["acts"] for _ in range(a.get("times", 1))]}
        for s in ("left", "right") if item.get("side") is None else (item["side"],):
            tube = Tube(w, item, s, body, field)
            own = seed + 100 * k + (50 if s == "right" else 0)
            tubes.append((tube, item, own))
            jobs += [(tube, a, own + i) for i, a in enumerate(item["acts"])]
    library()
    with ThreadPoolExecutor(engine.os.cpu_count()) as pool:
        shapes = list(pool.map(lambda j: j[0].bend(j[1], j[2], step.get("stiff", .3), step.get("thick", .006)), jobs))

    c = w.corners(name)
    q = np.stack([c["sheet"], c["height"]], -1)
    part = np.repeat(c["panel"][:, None], 3, 1)
    high, lean, crest = np.zeros(part.shape), np.zeros((*part.shape, 2)), np.zeros(part.shape)      # 굴곡(m), 옷본 위의 기울기, 접힌 등의 꼭대기
    drape = np.zeros(len(w.x))
    keep = lambda y: table(step["keep"], y) if step.get("keep") else np.ones(np.shape(y))
    for tube, item, own in tubes:
        n = len(item["acts"])
        tube.read(shapes[:n], item["acts"], own, step.get("soft", 1.2), step.get("wide", .0011), step.get("straight", .02), step.get("fold", .0145), item.get("layered", ()))
        shapes = shapes[n:]
        m = np.isin(c["panel"], tube.parts)
        x, y, p, e = q[m][..., 0], q[m][..., 1], part[m], .001
        see = lambda dx, dy: tube.at(tube.high, y + dy, tube.place(p, x + dx, y + dy)) * keep(y)
        high[m] = see(0, 0)
        lean[m] = np.stack([see(e, 0) - see(-e, 0), see(0, e) - see(0, -e)], -1) / (2 * e)
        crest[m] = tube.at(tube.crest, y, tube.place(p, x, y))
        on = np.isin(w.part, tube.parts)
        ids, first = np.unique(w.t[on], return_index=True)
        s, p = w.sheet[on].reshape(-1, 2)[first], np.repeat(w.part[on], 3)[first]
        drape[ids] = tube.at(tube.high, s[:, 1], tube.place(p, s[:, 0], s[:, 1])) * keep(s[:, 1])
    high, lean, crest, drape = (v * step.get("share", 1) for v in (high, lean, crest, drape))      # 접힘의 자리는 두고 깊이만 던다
    raise_(w, name, high, lean, q)
    w.arrays["press:" + name] = np.concatenate([crest, high], 1).astype("f4")
    w.x = w.x + w.normals * drape[:, None]
    w.arrays["drape_x"] = w.x.astype("f4")
    some = np.abs(high[np.abs(high) > 1e-5])
    return {"tubes": len(tubes), "high": [round(float(v) * 1000, 2) for v in np.percentile(some, (50, 99))] if len(some) else [0, 0]}


def raise_(w: Worn, name: str, high: np.ndarray, lean: np.ndarray, q: np.ndarray) -> None:
    """겉면을 굴곡만큼 밀어 올리고 방향을 고친다. 실과 단추도 제 밑의 천을 따라간다."""
    round_ = w.arrays["round:" + name].copy()
    T, N = w.arrays["tri:" + name].astype(float), round_[:, :9].reshape(-1, 3, 3).astype(float)
    a, b = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]
    s, r = q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]
    area = s[:, 0] * r[:, 1] - s[:, 1] * r[:, 0]
    ok = np.abs(area) > 1e-12
    k = np.where(ok, 1 / np.where(ok, area, 1), 0)[:, None]
    across, down = (a * r[:, 1:] - b * s[:, 1:]) * k, (b * s[:, :1] - a * r[:, :1]) * k      # 옷본의 가로와 세로가 겉면에서 가는 쪽
    n = N - lean[..., :1] * across[:, None] - lean[..., 1:] * down[:, None]
    round_[:, :9] = (n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)).reshape(-1, 9)
    rise = N.mean(1) * high.mean(1)[:, None]
    near = Points(T.mean(1))
    for key in list(w.arrays):
        if key.startswith("ends:"):
            v = w.arrays[key].copy()
            for at in (0, 3):
                d, i = near.near(v[:, at:at + 3])
                v[:, at:at + 3] += rise[i] * (d < .006)[:, None]
            w.arrays[key] = v.astype("f4")
        elif key.startswith("tri:") and key != "tri:" + name:
            v = w.arrays[key].reshape(-1, 3).copy()
            d, i = near.near(v)
            w.arrays[key] = (v + rise[i] * (d < .006)[:, None]).reshape(-1, 3, 3).astype("f4")
    w.arrays["tri:" + name], w.arrays["round:" + name] = (T + N * high[..., None]).astype("f4"), round_.astype("f4")
