"""바느질: 입힌 천에 솔기, 박음질, 덧댄 천, 쇠붙이, 물 빠짐을 얹는다. 자리는 모두 옷본 평면에서 정한다 (ARCHITECTURE.md D-32).

늘 지키는 것(옷마다 되풀이해 고치지 않으려고 도구가 갖는다): 실은 두 올을 꼰 것이고 땀의 끝은 천 속으로 들어간다,
박음 줄 밑의 천은 눌린다, 줄은 솔기나 허리단에서 모자라거나 넘지 않는다, 물 빠짐에 세로 줄무늬가 없다,
갈라 다린 옆선은 겉에서 가는 골 하나로만 보인다."""
from __future__ import annotations

import itertools

import numpy as np

from . import line, mesh
from .figure import normals
from .garment import GarmentError
from .line import STEP, blur, dense, near, shift, step
from .pattern import Panel

PITCH = 0.0029               # 한 땀의 길이(m)
COPPER = [(0, .0016), (.45, .0016), (.5, .0010), (.8, .0010), (1, .0005), (1, -.001)]
BUTTON = [(0, .0042), (.55, .0042), (.62, .0036), (.8, .0036), (.88, .0045), (1, .0036), (1, .0005)]


def wave(arc, seed: int):
    """솔기가 오글거린 정도(-1~1쯤)."""
    r = np.random.default_rng(seed)
    return sum(np.sin(arc * 2 * np.pi / l + r.uniform(0, 7)) for l in r.uniform(.009, .026, 5)) / 2.6


class Work:
    """조각마다의 선과 할 일."""

    def __init__(self, g: dict, panels: list[Panel]):
        self.g, self.panels = g, panels
        self.rows = [self._rows(p) for p in panels]

    def items(self, kind: str, p: Panel) -> list[dict]:
        """이 조각에 할 일. side가 있으면 몸의 그쪽에만."""
        return [i for i in self.g[kind] if i["panel"] == p.name.rstrip("~") and i.get("side") in (None, "right" if p.mirror else "left")]

    def lines(self, p: Panel, name: str) -> list[tuple[np.ndarray, float]]:
        """[(선, 안쪽이 왼쪽이면 1 아니면 -1)]. @이름은 옷 파일의 lines에 적은 선. 펼친 조각의 가장자리는 양쪽을 잇거나 둘로 준다."""
        if name[0] == "@":
            d = self.g["lines"].get(p.name.rstrip("~"), {})
            if name[1:] not in d:
                raise GarmentError(f"lines에 없는 선입니다: {name!r}", f"lines.{p.name.rstrip('~')}")
            return [(line.smooth(d[name[1:]]), 1.0)]
        if name not in p.edges:
            raise GarmentError(f"조각 {p.name}에 없는 가장자리입니다: {name!r}", "along")
        c = p.edges[name]
        all_ = [c]
        if (other := p.edges.get(name + "~")) is not None:
            all_ = [np.concatenate([other[::-1], c[1:]])] if abs(c[0, 0]) < 1e-9 else [np.concatenate([c, other[::-1][1:]])] if abs(c[-1, 0]) < 1e-9 else [c, other]
        out = []
        for c in all_:
            k = len(c) // 3
            t = c[k + 1] - c[k - 1]
            q = c[k] + np.array([-t[1], t[0]]) / np.linalg.norm(t) * .002
            out.append((c, 1.0 if line.inside(p.outline, q[None])[0] else -1.0))
        return out

    def cut(self, p: Panel, c: np.ndarray, i: dict) -> np.ndarray:
        """높이(above, below)와 허리단(under) 안쪽만 남긴다."""
        ok = (c[:, 1] > i.get("above", -9)) & (c[:, 1] < i.get("below", 9))
        if "under" in i:
            ok &= p.level(i["under"][0], c[:, 0]) - c[:, 1] > i["under"][1]
        return c[ok]

    def _rows(self, p: Panel) -> list[tuple[np.ndarray, str, str]]:
        out, poly = [], p.outline
        for i in self.items("stitches", p):
            for (c, side), by in itertools.product(self.lines(p, i["along"]), i.get("at", [0])):
                r = self.cut(p, shift(c, by * side) if by else c, i)
                r = r[line.inside(poly, r)] if len(r) else r
                if len(r) > 8:
                    out.append((r, i.get("thread", "gold"), i.get("kind", "lock")))
        return out

    def around(self, j: int) -> np.ndarray:
        """잘게 나눌 둘레: 박음 줄, 솔기, 도드라진 선."""
        p = self.panels[j]
        c = [r[0] for r in self.rows[j]]
        for i in self.items("ridges", p):
            for e, side in self.lines(p, i["along"]):
                c += [shift(e, by * side) if by else e for by in (np.arange(0, abs(i["wide"]) + .004, .004) if "rib" in i else (0,))]
        for b in self.items("bumps", p):
            a = np.linspace(0, 2 * np.pi, 40)
            c += [np.array(q) + np.c_[np.cos(a), np.sin(a)] * b["size"] * k for q in b["at"] for k in (.4, 1)]
        return np.concatenate(c)[::3] if c else np.zeros((0, 2))

    def relief(self, j: int, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """옷본 위 자리마다 (높이 m, 물 빠짐)."""
        p, wear = self.panels[j], self.g["wear"]
        h, w = np.zeros(len(q)), np.zeros(len(q))
        seed = sum(map(ord, p.name.rstrip("~")))
        for n, (i, (c, inner)) in enumerate((i, e) for i in self.items("ridges", p) for e in self.lines(p, i["along"])):
            d, arc = near(c, q)
            t = np.gradient(c, axis=0)
            at = np.minimum((arc / STEP).round().astype(int), len(c) - 1)
            r = q - c[at]
            side = np.sign(t[at, 0] * r[:, 1] - t[at, 1] * r[:, 0]) * inner
            high, wide, worn = i.get("high", .0009), i.get("wide", .010), i.get("worn", .3)
            on = step(q[:, 1] - i.get("above", -9), .004) * step(i.get("below", 9) - q[:, 1], .004)
            if "under" in i:
                on = on * (p.level(i["under"][0], q[:, 0]) - q[:, 1] > i["under"][1])
            o = wave(arc, seed + 11 * n)
            if i.get("open"):                    # 가름솔: 겉은 거의 평평하고 가는 골 하나만 보인다
                h += on * (.00035 * np.exp(-(d / wide) ** 4) - .0006 * np.exp(-(d / .0008) ** 2) + .00008 * o * np.exp(-(d / .010) ** 2))
                w += on * (.05 * np.exp(-(d / .006) ** 2) - .5 * np.exp(-(d / .0009) ** 2))
                continue
            ins = side > 0 if wide > 0 else side < 0
            wide = abs(wide)
            if "rib" in i:                       # 골지 단
                h += on * ins * step(wide - d, .0007) * (high + .00035 * np.sin(arc * 2 * np.pi / i["rib"]))
                w -= .15 * on * np.exp(-((d - wide) / .0010) ** 2)
                continue
            if i.get("lap"):                     # 겹쳐 덮은 끝단
                h += on * ins * high * np.exp(-(d / wide) ** 4)
                w += on * np.where(ins, .7, 0) * np.exp(-(d / .0022) ** 2)
                continue
            soft = .0007 if wide < 1 else .0014
            h += on * ins * (high * step(wide - d, soft) + .00018 * o * np.exp(-((d - .005) / .006) ** 2) * (high > 0))
            if high > 0:
                w += on * ins * worn * ((np.maximum(o, -.3) * .7 + .35) * np.exp(-((d - .005) / .0035) ** 2) + np.exp(-((d - wide) / .0010) ** 2))
                h -= on * .0005 * np.exp(-(d / .0007) ** 2)
                w -= on * .55 * np.exp(-(d / .0010) ** 2)
            elif high == 0:                      # 덮인 쪽: 골만 보인다
                h -= .0005 * np.exp(-(d / .0007) ** 2)
                w -= .55 * np.exp(-(d / .0010) ** 2)
            else:                                # 꺼진 쪽(주머니 속)은 그늘지고 입구의 끝은 닳는다
                w += on * np.where(ins, -.75 * np.exp(-(d / .004) ** 2) - .1, .75 * np.exp(-(d / .0022) ** 2))
        for c, _, _ in self.rows[j]:             # 실이 천을 누른 골
            d, _ = near(c, q)
            h -= .00042 * np.exp(-(d / .00085) ** 2)
            w -= .12 * np.exp(-(d / .0009) ** 2)
        for b in self.items("bumps", p):         # 밑에 숨은 단추가 배어 나온 자리
            r = np.min([np.hypot(*(q - at).T) for at in np.array(b["at"], float)], 0) / b["size"]
            k = np.clip((1.6 - r) / .9, 0, 1)
            h += b.get("high", .0016) * k * k * (3 - 2 * k)
            w += b.get("worn", 1) * ((.75 + .25 * np.sin(q[:, 0] * 900 + q[:, 1] * 500)) * (.55 * np.exp(-((r - .92) / .26) ** 2) + .16 * np.exp(-(r / .9) ** 4)) - .12 * np.exp(-((r - 1.6) / .35) ** 2))
        if wear.get("fade"):
            for s in wear.get("spots", []):
                if s["panel"] == p.name.rstrip("~"):
                    a = (q - s["at"]) / s["size"]
                    w += s["amount"] * np.exp(-(a ** 2).sum(1))
            for n, s in enumerate(wear.get("creases", [])):
                if s["panel"] == p.name.rstrip("~") and s.get("side") in (None, "right" if p.mirror else "left"):
                    c = line.smooth(s["line"])
                    d, arc = near(c, q)
                    u, wide = arc / (len(c) * STEP), s.get("wide", .007)
                    r = np.random.default_rng(200 + n)
                    o = sum(np.sin(arc * 2 * np.pi / l + r.uniform(0, 7)) for l in r.uniform(.02, .06, 3)) / 3
                    w += s["amount"] * np.sin(np.pi * np.clip(u, 0, 1)) ** .8 * (1 + .35 * o) * (np.exp(-(d / (wide * (1 + .2 * o))) ** 2) - .3 * np.exp(-((d - wide * 2.1) / wide) ** 2))
            w += .08 + .05 * np.sin(q[:, 0] * 21 + seed + 2 * np.sin(q[:, 1] * 13)) * np.sin(q[:, 1] * 17 + 2 * seed)
        return h, w


class Sewing:
    """옷 한 벌의 겉면과 부속. solids[재질] = [(삼각형, 방향과 색 18칸)], threads[실] = [토막 8칸]."""

    def __init__(self, g: dict, panels: list[Panel], x, t, sheet, part, flipped: list[bool]):
        self.g, self.fade = g, g["wear"].get("fade", 0)
        self.flip = np.where(flipped, -1.0, 1.0)
        self.solids: dict[str, list] = {}
        self.threads: dict[str, list] = {}
        self.rng = np.random.default_rng(7)
        self.work = Work(g, panels)
        around = [self.work.around(j) for j in range(len(panels))]
        for _ in range(2):
            x, t, sheet, part = mesh.subdivide(x, t, sheet, part)
        for reach in (.014, .0045):
            x, t, sheet, part = mesh.refine(x, t, sheet, part, around, reach)
        n, high, worn = normals(x, t), np.zeros(t.shape), np.zeros(t.shape)
        for j in range(len(panels)):
            m = part == j
            _, k, v = np.unique(t[m].ravel(), return_index=True, return_inverse=True)
            a, b = self.work.relief(j, sheet[m].reshape(-1, 2)[k])
            high[m], worn[m] = a[v].reshape(-1, 3), b[v].reshape(-1, 3)
        count = np.maximum(np.bincount(t.ravel(), minlength=len(x)), 1)
        vh, vw = np.bincount(t.ravel(), high.ravel(), len(x)) / count, np.bincount(t.ravel(), worn.ravel(), len(x)) / count
        if self.fade:                            # 도드라진 주름의 등이 먼저 닳는다
            e, _, _ = mesh.edges(t, len(x))
            both, deg, s = np.r_[e[:, 0], e[:, 1]], np.maximum(np.bincount(e.ravel(), minlength=len(x)), 1)[:, None], x
            for _ in range(30):
                s = (s + mesh.add(both, np.r_[s[e[:, 1]], s[e[:, 0]]], len(x)) / deg) / 2
            vw += np.clip(np.einsum("ij,ij->i", x - s, n) / .0007, -.5, 1.3) * .42
        vw = np.where(vw > 0, vw * self.fade, vw * .8 if self.fade else vw * .3)
        x = x + n * vh[:, None]
        n = normals(x, t)
        self.x, self.t = x, t
        self.surface = [mesh.Surface(x, n, t[part == j], sheet[part == j]) for j in range(len(panels))]
        tone = np.concatenate([sheet[..., :1] * self.flip[part][:, None, None] + 2, sheet[..., 1:] + 1, vw[t][..., None]], -1)
        self.put("fabric", x[t], np.concatenate([n[t].reshape(-1, 9), tone.reshape(-1, 9)], 1))
        self._rim(x, n, t, tone)

    def put(self, material: str, tri, round_) -> None:
        self.solids.setdefault(material, []).append((np.float32(tri), np.float32(round_)))

    def _rim(self, x, n, t, tone) -> None:
        """가장자리의 두께."""
        e, at, count = mesh.edges(t, len(x))
        r = np.flatnonzero(count[at] == 1)
        a, b = np.stack([t, np.roll(t, -1, 1)], -1).reshape(-1, 2)[r].T
        thick = .0028 if self.g["fabric"]["weight"] > .3 else .0014
        a2, b2 = x[a] - n[a] * thick, x[b] - n[b] * thick
        ca, cb = tone.reshape(-1, 3)[r], np.roll(tone, -1, 1).reshape(-1, 3)[r]
        tri = np.concatenate([np.stack([x[a], x[b], b2], 1), np.stack([x[a], b2, a2], 1)])
        nn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        nn /= np.linalg.norm(nn, axis=1, keepdims=True) + 1e-12
        down = np.array([0, thick, 0])
        c = np.concatenate([np.stack([ca, cb, cb + down], 1), np.stack([ca, cb + down, ca + down], 1)])
        c[..., 2] = .25 if self.fade else 0
        self.put("fabric", tri, np.concatenate([np.repeat(nn[:, None], 3, 1).reshape(-1, 9), c.reshape(-1, 9)], 1))

    # ---------- 덧댄 천
    def sheet(self, j: int, q: np.ndarray, high, worn, material: str = "fabric") -> None:
        """옷본 격자 q(행, 열, 2)를 high만큼 띄운 겹."""
        p, n = self.surface[j].at(q)
        p = (p + n * high[..., None]).reshape(-1, 3)
        r, c = q.shape[:2]
        i = np.arange(r * c).reshape(r, c)
        t = np.concatenate([np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:]], -1).reshape(-1, 3), np.stack([i[:-1, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 3)])
        t = t[np.isfinite(p[t]).all((1, 2))]
        nn = normals(np.nan_to_num(p), t)
        if (nn * n.reshape(-1, 3))[np.unique(t)].sum() < 0:
            t, nn = t[:, ::-1], -nn
        tone = np.c_[q.reshape(-1, 2) * [self.flip[j], 1] + [2, 1], np.broadcast_to(worn, high.shape).reshape(-1)]
        if material in ("trim-leather",):
            tone = np.ones_like(tone)
        self.put(material, p[t], np.concatenate([nn[t].reshape(-1, 9), tone[t].reshape(-1, 9)], 1))

    def disc(self, j: int, at, size: float, profile, material: str, lift: float = 0) -> None:
        p, n = self.surface[j].at(np.array([at], float))
        p, n = p[0] + n[0] * lift, n[0]
        if not np.isfinite(p).all():
            raise GarmentError(f"조각 밖의 자리입니다: {list(at)}", "studs")
        u = np.cross(n, [0, 0, 1.0])
        u /= np.linalg.norm(u)
        v, a = np.cross(n, u), np.linspace(0, 2 * np.pi, 33)
        g = np.array([[p + n * h + (u * np.cos(b) + v * np.sin(b)) * size * k for b in a] for k, h in profile]).reshape(-1, 3)
        i = np.arange(len(profile) * 33).reshape(-1, 33)
        t = np.concatenate([np.stack([i[:-1, :-1], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 3), np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:]], -1).reshape(-1, 3)])
        tri = g[t]
        nn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        k = np.linalg.norm(nn, axis=1)
        ok = k > 1e-13
        self.put(material, tri[ok], np.concatenate([np.repeat(nn[ok] / k[ok, None], 3, 0).reshape(-1, 9), np.ones((ok.sum(), 9))], 1))

    # ---------- 실
    def trail(self, j: int, c: np.ndarray, soft: float):
        """옷본 위의 줄 → 천 위의 매끈한 길 (자리, 방향, 잰 길이). 끊긴 곳에서 나눈다."""
        if len(c) < 9:
            return
        p, n = self.surface[j].at(c)
        ok = np.isfinite(p).all(1)
        gap = np.r_[False, ~(np.linalg.norm(np.diff(p, axis=0), axis=1) < .0025)] | ~ok
        for i in np.split(np.arange(len(c)), np.flatnonzero(gap)):
            i = i[ok[i]]
            if len(i) < 9:
                continue
            a, b = blur(p[i], soft / STEP), blur(n[i], soft / STEP)
            a[0], a[-1] = p[i[0]], p[i[-1]]
            yield a, b / np.linalg.norm(b, axis=1, keepdims=True), line.length(a)

    def add_thread(self, thread: str, ends) -> None:
        self.threads.setdefault(thread, []).append(np.float32(ends).reshape(-1, 8))

    @staticmethod
    def tangent(q):
        t = np.gradient(q, axis=1)
        return t / (np.linalg.norm(t, axis=-1, keepdims=True) + 1e-12)

    def stitch(self, j: int, c: np.ndarray, lift: float, thread: str, soft: float = .0012, kind: str = "lock") -> None:
        """박음 줄. lock 겉박음, chain 사슬 박음."""
        rng = self.rng
        for p, n, s in self.trail(j, c, soft):
            look = lambda g: tuple(np.stack([np.interp(g, s, a[:, i]) for i in range(3)], -1) for a in (p, n))
            if kind == "chain":
                k = max(1, round(s[-1] / .0034))
                w, u = s[-1] / k, np.linspace(0, 1, 8)
                q, m = look(np.clip((np.arange(k)[:, None] + u[None] * 1.22) * w, 0, s[-1]))
                over = np.cross(self.tangent(q), m)
                for z in (-1, 1):
                    r = q + over * (z * .00062 * np.sin(np.pi * u) ** .7)[None, :, None] + m * (lift + .00035 * u)[None, :, None]
                    self.add_thread(thread, np.concatenate([r[:, :-1], r[:, 1:], np.full(r[:, 1:].shape[:2] + (2,), .00026)], -1))
                continue
            k = max(1, round(s[-1] / PITCH))
            w, u, fill = s[-1] / k, np.linspace(0, 1, 11), .86
            g = (np.arange(k)[:, None] + (1 - fill) / 2 + u[None] * fill) * w
            q, m = look(g)
            t = self.tangent(q)
            up = lift + .00026 - .00075 * np.abs(2 * u - 1) ** 5 + rng.normal(0, .00002, (k, 1))      # 땀의 끝은 천 속으로 들어간다
            q = q + m * up[..., None] + np.cross(t, m) * ((.0001 * (2 * u - 1))[None] + rng.normal(0, .00004, (k, 1)))[..., None]
            b, turn, r = np.cross(t, m), g * 2 * np.pi / .0016 + rng.uniform(0, 6, (k, 1)), .00031
            for z in (0, np.pi):                 # 두 올을 꼰 실
                o = q + .45 * r * (np.cos(turn + z)[..., None] * b + np.sin(turn + z)[..., None] * m)
                self.add_thread(thread, np.concatenate([o[:, :-1], o[:, 1:], np.full(o[:, 1:].shape[:2] + (2,), r * .68)], -1))

    def zigzag(self, j: int, a, b, wide: float, lift: float, thread: str, pitch: float = .00042, r: float = .00027) -> None:
        """끝매듭이나 휘갑치기: a에서 b까지 촘촘한 지그재그."""
        a, b = np.array(a, float), np.array(b, float)
        l = np.linalg.norm(b - a)
        k, d = max(2, round(l / pitch)), (b - a) / l
        i = np.arange(k + 1)
        p, n = self.surface[j].at(a + d * (i / k * l)[:, None] + np.array([-d[1], d[0]]) * np.where(i % 2, wide, -wide)[:, None])
        p = p + n * lift
        o = np.c_[p[:-1], p[1:], np.full((k, 2), r)]
        self.add_thread(thread, o[np.isfinite(o).all(1)])

    # ---------- 옷 파일에 적은 것
    def everything(self) -> None:
        w = self.work
        for j, p in enumerate(w.panels):
            for c, thread, kind in w.rows[j]:
                self.stitch(j, c, .0001, thread, .0045, kind)
            for i in w.items("tacks", p):
                self.zigzag(j, i["from"], i["to"], i.get("wide", .0016), i.get("lift", .0006), i.get("thread", "gold"))
            for i in w.items("patches", p):
                self.patch(j, p, i)
            for i in w.items("studs", p):
                button = i.get("kind", "rivet") == "button"
                for at in i["at"]:
                    self.disc(j, at, i.get("size", .0088 if button else .0046), BUTTON if button else COPPER, "trim-" + i.get("material", "zinc" if button else "copper"), i.get("lift", 0))
            for i in w.items("cuffs", p):
                self.cuff(j, p, i)

    def patch(self, j: int, p: Panel, i: dict) -> None:
        """덧댄 천 한 장(주머니, 고리, 탭, 패치). 위 끝선(top)과 아래 끝선(bottom) 사이를 채운다."""
        top, bottom = (np.asarray(i[k], float) for k in ("top", "bottom"))
        wide, tall = line.length(top)[-1], np.linalg.norm(bottom.mean(0) - top.mean(0))
        cols, rows = max(8, min(90, round(wide / .002))), max(8, min(90, round(tall / .002)))
        # 모서리가 격자 줄에 놓이게, 위아래의 꺾인 점을 열로 넣는다
        cut = lambda c: line.length(c) / line.length(c)[-1]
        u = np.unique(np.r_[np.linspace(0, 1, cols), cut(top), cut(bottom)].round(6))
        on = lambda c, u: np.stack([np.interp(u, cut(c), c[:, k]) for k in (0, 1)], -1)
        at = lambda u, v: on(top, u) * (1 - np.asarray(v))[..., None] + on(bottom, u) * np.asarray(v)[..., None]
        v = np.linspace(0, 1, rows)
        U, S = np.meshgrid(u, v)
        q = at(U, S)
        high, material = i.get("high", .0017), "trim-" + i["material"] if "material" in i else "fabric"
        edge = np.minimum(np.minimum(U, 1 - U) * wide, np.minimum(S, 1 - S) * tall)
        h = np.where(edge <= 0, -.0004 if "material" not in i else .0002, high)
        if i.get("puff"):                        # 솔기를 따라 오글거리고 입구가 살짝 벌어진다
            h = h + .0004 * np.sin(q[..., 1] * 260 + q[..., 0] * 90 + j) * np.exp(-(edge / .012) ** 2) * (edge > 0) + i["puff"] * np.sin(np.pi * U) * np.exp(-S * 7)
        if i.get("open"):                        # 고리: 가운데가 뜬다
            h = np.where((U > 0) & (U < 1), high + i["open"] * np.sqrt(np.sin(np.pi * S).clip(0)), 0)
        k = i.get("worn", 1) * self.fade
        worn = k * (.08 + .55 * np.exp(-(edge / .0022) ** 2) + .35 * np.exp(-((S - .5) / .35) ** 2 - ((U - .5) / .35) ** 2) + .35 * np.maximum(0, np.sin(q[..., 1] * 420 + q[..., 0] * 300)) * np.exp(-(edge / .006) ** 2)) if k else 0 * U
        self.sheet(j, q, h, worn, material)
        thread, lift = i.get("thread", "gold"), high + .0003
        if i.get("open"):
            lift = high + i["open"] * .95
        for r in i.get("rows", []):              # 왼쪽·아래·오른쪽을 도는 줄. {"in": 끝에서 들어온 거리, "sides": "lbr" 가운데}
            d, sides = r["in"], r.get("sides", "lbr")
            a, b, e = d / wide, 1 - d / tall, d / tall
            n = np.linspace(0, 1, 40)
            run = {"l": at(np.full(40, a), n * b), "b": at(a + (1 - 2 * a) * n, np.full(40, b)), "r": at(np.full(40, 1 - a), b - n * b), "t": at(a + (1 - 2 * a) * n, np.full(40, e))}
            if sides == "lbr":
                corner = [x for x in cut(bottom) if a < x < 1 - a]
                m = np.unique(np.r_[a + (1 - 2 * a) * n, corner])
                self.stitch(j, dense(np.concatenate([run["l"], at(m, np.full(len(m), b))[1:], run["r"][1:]])), lift, thread)
            else:
                for s in sides:
                    self.stitch(j, dense(run[s]), lift, thread)
        for c in i.get("lines", []):             # 덧댄 천 위의 무늬 박음. 점은 (가로 0~1, 세로 0~1)
            c = np.array(c, float)
            self.stitch(j, dense(at(c[:, 0], c[:, 1])), lift, i.get("lines_thread", "lemon"))
        for a, b, wide_ in i.get("tacks", []):
            a, b = np.array(a, float), np.array(b, float)
            self.zigzag(j, at(a[:1], a[1:])[0], at(b[:1], b[1:])[0], wide_, high + (.0013 if not i.get("open") else .0014), thread)

    def cuff(self, j: int, p: Panel, i: dict) -> None:
        """접어 올린 밑단. 천의 안쪽이 밖으로 나오고, 옆 솔기에는 양쪽 셀비지가 펼쳐져 보인다. 위 끝에는 두 번 접어 박은 단이 있다."""
        high, thread, edge = i.get("high", .049), i.get("thread", "gold"), i.get("selvedge", .013)
        base = p.edges[i["hem"]][:, 1].mean()
        a, b = p.edges[i["inner"]], p.edges[i["seam"]]
        level = lambda c, y: np.interp(y, c[np.argsort(c[:, 1]), 1], c[np.argsort(c[:, 1]), 0])
        x0, x1 = (lambda y: level(a, y)), (lambda y: level(b, y))
        v = np.r_[-.0012, -.0004, np.linspace(0, high - .004, 31)]
        prof = np.r_[0, .0022, .0030 + .0009 * np.linspace(0, .92, 31) ** 2]
        y = base + np.clip(v, .0006, high)[:, None]
        w = float(x1(base + .02) - x0(base + .02))
        t = np.linspace(.0006, 1 - .0004 / w, 110)[None]
        lo, hi = x0(y), x1(y)
        q = np.stack([lo + (hi - lo) * t, y * np.ones_like(t)], -1)
        loose = np.clip((v[:, None] - high + .012) / .012, 0, 1)
        self.sheet(j, q, prof[:, None] + .0007 * np.sin(t * w * 95 + j * 2) * loose + .0009 * np.exp(-(t * w / .006) ** 2), 0, "fabric-back")

        def strip(d0, d1, n, lift, material):
            """옆 솔기에서 잰 거리 d0~d1의 띠."""
            d = np.linspace(d0, d1, n)[None]
            q = np.stack([hi - d * np.ones_like(y), y * np.ones_like(d)], -1)
            self.sheet(j, q, prof[:, None] + lift * np.ones_like(d) + .0006 * np.sin(q[..., 0] * 95 + j * 2) * loose, 0, material)

        if edge:
            strip(.0004, edge * .4, 9, .0011, "fabric-back")
            strip(edge * .4, edge * .677, 6, .0011, "trim-selvedge")
            strip(edge * .677, edge * .77, 4, .00115, "trim-selvedge-line")
            strip(edge * .77, edge, 5, .0011, "trim-selvedge")
        band = .0105
        vb = np.r_[-.0003, np.linspace(0, band, 14), band + .0003]
        yb = base + high + .0002 - band + np.clip(vb, 0, band)[:, None]
        t = np.linspace(0, 1, 150)[None]
        q = np.stack([x0(yb) + .0004 + (x1(yb) - x0(yb) - .0008) * t, np.minimum(yb, base + high) * np.ones_like(t)], -1)
        arc = t * w
        twist = np.sin(arc * 2 * np.pi / .017 + yb * 330 + j) * .6 + .4 * np.sin(arc * 2 * np.pi / .0107 + yb * 250 + 2 * j)
        h = .0058 + .0004 * twist + .0013 * (np.exp(-((w - arc) / .0113) ** 6) + np.exp(-(arc / .008) ** 4))
        h[0], h[-1] = .0036, .0002
        self.sheet(j, q, h, self.fade * (.45 + .75 * np.maximum(twist, -.3) + .5 * np.exp(-((vb[:, None] - band) / .002) ** 2)))
        self.stitch(j, dense(np.c_[np.linspace(lo[20, 0] + .001, hi[20, 0] - .001, 300), np.full(300, base + high - .0088)]), .0062, thread, kind="chain")
        s = base + high - .011
        self.zigzag(j, (x0(base + .002) + .0035, base + .002), (x0(s) + .0035, s), .0023, .0052, "cream", .0011, .00026)
        if edge:
            self.zigzag(j, (x1(base + .001) - edge - .0002, base + .001), (x1(s) - edge - .0002, s), .0006, .0041, "cream", .0008, .00022)
