"""살결의 잔물결을 편다: 짧은 물결만 지우고 너른 굴곡은 둔다 (ARCHITECTURE.md D-59).

고르게 문지르면 잔물결과 함께 근육의 굴곡과 굵기도 준다. 그래서 물결의 길이로 가른다. 정한 길이보다 짧은 물결은 지우고 긴 굴곡은 그대로 남기는
체를 살갗에 건다. 살은 안팎으로만 움직이고, 살갗이 겹쳐 접힌 긁힌 자국에서만 옆으로도 움직여 풀린다.

다림질 파일 (모두 고를 수 있다. 길이는 모두 `unit`을 곱한 값):
    {"format": "drawsmith.iron/1", "unit": 24.8,
     "wave": 2.5,                                         이보다 짧은 물결을 지운다
     "areas": [{"at": "knee.left", "r": 12},              펼 곳. 없으면 온몸
               {"at": ["hip.left", "knee.left"], "r": 11, "wave": 4, "much": 0.8},   두 관절을 잇는 관
               {"at": [10, 89, 8], "r": [8, 8, 7]}],      자리와 반지름
     "link": [{"at": [12, 90, 9], "r": 6}],               이음을 다시 맬 곳. 길쭉한 세모가 드문드문 꿰맨 자리는 펴도 모서리가 보인다
     "split": [{"at": [8, 133, 4], "r": 9}],              그물을 나눌 곳. 촘촘한 그물과 성긴 그물이 바로 맞닿은 줄은 펴도 그늘이 톱니로 끊긴다. 몸 파일에만 쓴다
     "keep": [{"at": [0, 103, 10], "r": 4}],              그대로 둘 곳(배꼽처럼 본디 잔굴곡이 있는 곳)
     "skip": ["head", "hand_tip.left"],                   이 관절에 딸린 살은 그대로 둔다. 적혀 있지 않은 몸이면 가장 가까운 관절로 본다
     "mirror": true,                                      areas, link, split, keep을 좌우에 함께 쓴다
     "muscle": 2.2, "fat": 0.85,                          꾸러미의 몸을 고른다
     "gone": 2.5,                                         꾸러미: 체지방이 이만큼이면 편 몫이 사라진다. 살이 덮은 자리에는 펼 잔물결이 없다
     "thin": 1.4}                                         꾸러미: 근육량이 이만큼이면 편 몫이 사라진다. 근육의 골이 옅은 몸에 얹으면 거꾸로 물결이 선다
"gone" 대신 "from": 3이면 거꾸로, 체지방 3에서 0으로 시작해 fat에서 온전해진다. 살찐 몸에만 생기는 잔물결을 편다.

몸 파일이면 새 몸을 쓴다. 움직인 몸을 함께 주면 선 몸에서 편 만큼을 그 살이 돈 대로 옮기고, 움직이며 새로 생긴
잔물결도 편다. 접힌 자리의 금은 그대로 남는다.
꾸러미이면 새 꾸러미를 쓴다. 편 몫은 겉모양 한 겹(bases의 last)으로 적어, 엔진이 모든 고르기를 마친 뒤 뼈를 따라 얹는다.
"""
from __future__ import annotations

import base64
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from drawsmith.light.engine import Points

from .blend import ease
from .figure import FigureError, figure, load_pack
from .resize import load, read
from .sketch import vertex_normals

FORMAT = "drawsmith.iron/1"
WAVE = 2.5                                    # 지울 물결의 길이 (cm)
SOFT = 0.6                                    # 자리의 반지름에서 이 몫까지는 온전히, 그 밖은 차츰 덜 편다
PASSES = 3                                    # 이미 편 면을 자로 삼아 다시 거르는 횟수. 접힌 세모는 자를 비튼다
FOLD = (12, 30)                               # 편 면과 이만큼(도) 어긋나면 접힌 자리로 본다
MOST = 0.4                                    # 살이 움직일 수 있는 거리. 물결의 길이에 견준 비
LEAST = 0.001                                 # 꾸러미: 이만큼(cm)도 안 움직인 점은 적지 않는다
THIN = 0.05                                   # 이보다 얇은 세모는 이만큼 두꺼운 것으로 친다
GRADE = 0.12                                  # 나눌 때: 변의 길이가 살을 따라 1만큼 가는 동안 이만큼까지만 길어진다
OVER = 1.25                                   # 알맞은 길이의 이 배를 넘는 변을 나눈다
ROUND = 0.75                                  # 새 점을 두 끝의 살결이 휜 쪽으로 옮기는 몫
CLOSE = 3e-5                                  # 풀이를 그치는 걸음. 물결의 길이에 견준 비


class Cloth:
    """살갗의 이웃과 넓이. 물결의 길이를 재는 자."""

    def __init__(self, v: np.ndarray, t: np.ndarray, folded: bool = False):
        n, i, j, c, a = len(v), [], [], [], np.zeros(len(v))
        for x, y, z in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
            p, q = v[t[:, x]] - v[t[:, z]], v[t[:, y]] - v[t[:, z]]
            s = np.linalg.norm(np.cross(p, q), axis=1)
            w = (p * q).sum(1) / np.maximum(s, THIN * np.linalg.norm(p, axis=1) * np.linalg.norm(q, axis=1) + 1e-12)
            if folded:                                                         # 겹쳐 접힌 세모에서는 음수가 풀이를 흔든다. 펴진 면에서는 음수도 써야 비스듬히 긴 세모에서 자가 바르다
                w = np.clip(w, 0.02, 5)
            i, j, c = i + [t[:, x]], j + [t[:, y]], c + [w / 2]
            a += np.bincount(t[:, z], s / 6, n)
        i, j, c = np.concatenate(i), np.concatenate(j), np.concatenate(c)
        key, back = np.unique(np.minimum(i, j) * n + np.maximum(i, j), return_inverse=True)
        self.n, self.i, self.j, self.c = n, key // n, key % n, np.bincount(back.ravel(), c)
        self.a = np.maximum(a, np.median(a) * 0.1)
        self.d = np.bincount(self.i, self.c, n) + np.bincount(self.j, self.c, n)

    def bend(self, x: np.ndarray) -> np.ndarray:
        e = self.c * (x[self.i] - x[self.j])
        return np.bincount(self.i, e, self.n) - np.bincount(self.j, e, self.n)

    def low(self, x: np.ndarray, wave: float) -> np.ndarray:
        """x에서 wave보다 짧은 물결을 지운 값. 길이가 두 배만 되어도 94%가 남는다.

        길이 l의 물결을 1 / (1 + (wave / l)^4)만큼 남기는 체다. 네제곱을 그대로 풀면 더디므로, 그것이 1 / (1 + i(wave / l)^2)의 실수부인 것을 써서
        복소수로 한 번 푼다."""
        k = 1j * (wave / 2 / np.pi) ** 2
        lead = 1 / (self.a + k * self.d)

        def one(b):
            y, r = b.astype(complex), -k * self.bend(b)                         # 거르지 않은 값에서 비롯한다
            z = lead * r
            p, s, enough = z, r @ z, CLOSE * wave
            for _ in range(2000):
                q = self.a * p + k * (self.bend(p.real) + 1j * self.bend(p.imag))
                g = s / (p @ q)
                step = g * p
                y, r = y + step, r - g * q
                if np.abs(step).max() < enough:
                    break
                z = lead * r
                s, old = r @ z, s
                p = z + s / old * p
            return y.real

        with ThreadPoolExecutor(3) as pool:
            return np.stack(list(pool.map(one, x.T)), 1)

    def spread(self, x: np.ndarray, turns: int) -> np.ndarray:
        many = np.bincount(self.i, minlength=self.n) + np.bincount(self.j, minlength=self.n)
        for _ in range(turns):
            x = (x + (np.bincount(self.i, x[self.j], self.n) + np.bincount(self.j, x[self.i], self.n)) / np.maximum(many, 1)) / 2
        return x


def place(v: np.ndarray, joints: dict, d: dict, mirror: bool, where: str) -> np.ndarray:
    """자리 하나가 꼭짓점마다 미치는 몫 0~1."""
    def spot(a):
        if isinstance(a, str):
            if a not in joints:
                raise FigureError(f"없는 관절입니다: {a}", where)
            return joints[a]
        return np.array(a, float)

    at, r = d.get("at"), d.get("r")
    if at is None or r is None or np.min(r) <= 0:
        raise FigureError("at과 0보다 큰 r이 있어야 합니다.", where)
    ends = [spot(a) for a in at] if isinstance(at, list) and at and isinstance(at[0], (str, list)) else [spot(at)]
    if len(ends) > 2:
        raise FigureError("at은 자리 하나이거나 두 끝입니다.", where)
    out = np.zeros(len(v))
    for flip in ((1, -1) if mirror else (1,)):
        a, b = ends[0] * [flip, 1, 1], ends[-1] * [flip, 1, 1]
        k = np.clip((v - a) @ (b - a) / max((b - a) @ (b - a), 1e-12), 0, 1)
        out = np.maximum(out, 1 - ease(np.linalg.norm((v - a - k[:, None] * (b - a)) / np.array(r, float), axis=1), SOFT, 1))
    return out


def link(v: np.ndarray, t: np.ndarray, on: np.ndarray) -> np.ndarray:
    """마주 보는 두 각의 합이 반 바퀴를 넘는 변을 다른 대각선으로 바꾼다. 꼭짓점과 세모의 수, 세모의 차례는 그대로다."""
    t, n = t.copy(), len(v)

    def cot(o, a, b):
        p, q = v[a] - v[o], v[b] - v[o]
        return (p * q).sum(1) / np.maximum(np.linalg.norm(np.cross(p, q), axis=1), 1e-12)

    for _ in range(60):
        e, f = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), np.tile(np.arange(len(t)), 3)
        o = np.concatenate([t[:, 2], t[:, 0], t[:, 1]])
        key = e.min(1).astype(np.int64) * n + e.max(1)
        order = np.argsort(key, kind="stable")
        same = np.flatnonzero(key[order][1:] == key[order][:-1])
        a, b = order[same], order[same + 1]
        near = on[e[a]].all(1) & on[o[a]] & on[o[b]]
        a, b = a[near], b[near]
        bad = cot(o[a], e[a, 0], e[a, 1]) + cot(o[b], e[b, 0], e[b, 1])
        ok = np.flatnonzero((bad < -0.05) & (np.linalg.norm(v[o[a]] - v[o[b]], axis=1) < np.linalg.norm(v[e[a, 0]] - v[e[a, 1]], axis=1)))
        have, done = set(key.tolist()), set()
        for i in ok[np.argsort(bad[ok])]:
            (p, q), c, d, x, y = e[a[i]], o[a[i]], o[b[i]], f[a[i]], f[b[i]]
            new = int(min(c, d)) * n + int(max(c, d))
            if x in done or y in done or new in have:
                continue
            way = np.cross(v[q] - v[p], v[c] - v[p]) + np.cross(v[p] - v[q], v[d] - v[q])
            if min(np.cross(v[d] - v[c], v[q] - v[c]) @ way, np.cross(v[p] - v[c], v[d] - v[c]) @ way) <= 0:   # 오목한 네모는 바꾸면 겹친다
                continue
            t[x], t[y] = (c, d, q), (c, p, d)
            done |= {x, y}
            have.add(new)
        if not done:
            break
    return t


def sides(t: np.ndarray) -> np.ndarray:
    return np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])


def middle(v: np.ndarray, t: np.ndarray, e: np.ndarray) -> np.ndarray:
    """변의 가운데. 두 끝의 살결을 따라 휜 자리에 놓는다. 곧은 가운데에 놓으면 나눈 자리가 납작하다."""
    n, a, b = vertex_normals(v, t), v[e[:, 0]], v[e[:, 1]]
    m = (a + b) / 2
    drop = lambda p, k: ((m - p) * k).sum(1, keepdims=True) * k
    return m - ROUND * (drop(a, n[e[:, 0]]) + drop(b, n[e[:, 1]])) / 2


def split(v: np.ndarray, t: np.ndarray, on: np.ndarray) -> tuple:
    """on인 곳에서 이웃보다 갑자기 긴 변을 나눈다. → 세모, 걸음마다 (나누기 전의 세모, 나눈 변). 있던 꼭짓점은 그대로다."""
    steps, n = [], len(v)
    a, b = np.unique(np.sort(sides(t), 1), axis=0).T
    far = np.linalg.norm(v[a] - v[b], axis=1)
    want = (np.bincount(a, far, n) + np.bincount(b, far, n)) / np.maximum(np.bincount(a, minlength=n) + np.bincount(b, minlength=n), 1)
    for _ in range(1000):                                                      # 알맞은 길이: 둘레의 가장 촘촘한 곳에서 차츰 길어진다. 처음 그물에서 한 번만 정한다
        new = want.copy()
        np.minimum.at(new, a, want[b] + GRADE * far)
        np.minimum.at(new, b, want[a] + GRADE * far)
        if np.abs(new - want).max() < 1e-9:
            break
        want = new
    for _ in range(6):
        n, (a, b) = len(v), np.unique(np.sort(sides(t), 1), axis=0).T
        far = np.linalg.norm(v[a] - v[b], axis=1)
        cut = (far > OVER * (want[a] + want[b]) / 2) & on[a] & on[b]
        if not cut.any():
            break
        e = np.stack([a[cut], b[cut]], 1)
        steps.append((t, e))
        v, want = np.concatenate([v, middle(v, t, e)]), np.concatenate([want, want[e].mean(1)])
        on = np.concatenate([on, np.ones(len(e), bool)])
        key, side = e[:, 0].astype(np.int64) * n + e[:, 1], np.sort(sides(t), 1)
        mine = side[:, 0].astype(np.int64) * n + side[:, 1]
        at = np.minimum(np.searchsorted(key, mine), len(key) - 1)
        mid = np.where(key[at] == mine, n + at, -1).reshape(3, -1).T
        out = [t[(mid < 0).all(1)]]
        for k in range(3):                                                     # 첫 변이 k인 꼴로 돌려 세 가지로 나눈다
            r = [k, (k + 1) % 3, (k + 2) % 3]
            p, m = t[:, r], mid[:, r]
            one = (m[:, 0] >= 0) & (m[:, 1] < 0) & (m[:, 2] < 0)
            two = (m[:, 0] >= 0) & (m[:, 1] >= 0) & (m[:, 2] < 0)
            (x, y, z), (g, h, _) = p[one].T, m[one].T
            out += [np.stack([x, g, z], 1), np.stack([g, y, z], 1)]
            (x, y, z), (g, h, _) = p[two].T, m[two].T
            near = np.linalg.norm(v[x] - v[h], axis=1) < np.linalg.norm(v[g] - v[z], axis=1)
            out += [np.stack([g, y, h], 1), np.where(near[:, None], np.stack([x, g, h], 1), np.stack([x, g, z], 1)), np.where(near[:, None], np.stack([x, h, z], 1), np.stack([g, h, z], 1))]
        (x, y, z), (g, h, i) = t[(mid >= 0).all(1)].T, mid[(mid >= 0).all(1)].T
        out += [np.stack(q, 1) for q in ((x, g, i), (g, y, h), (i, h, z), (g, h, i))]
        t = np.concatenate(out)
        t = link(v, t, on)                                                     # 나눈 자리의 길쭉한 세모를 풀어야 다음 걸음이 고르다
    return t, steps


def grow(z: dict, t: np.ndarray, steps: list) -> dict:
    """나눈 걸음을 몸의 자료에 그대로 밟는다. 움직인 몸도 같은 자리가 나뉜다."""
    z = {**z, "body_V": z["body_V"].astype(float)}
    for old, e in steps:
        n = len(z["body_V"])
        for k in [k for k in z if k.startswith("body_") and k != "body_T" and len(z[k]) == n]:
            a, b = z[k][e[:, 0]], z[k][e[:, 1]]
            new = middle(z[k], old, e) if k == "body_V" else (a + b) / 2 if a.dtype.kind == "f" else a
            z[k] = np.concatenate([z[k], new.astype(z[k].dtype)])
    return {**z, "body_T": t.astype(z["body_T"].dtype)}


class Iron:
    def __init__(self, v, t, joints: dict, spec: dict, own=None, still=None, where: str = ""):
        self.used, t = np.unique(np.asarray(t, int), return_inverse=True)       # 어느 면에도 쓰이지 않는 꼭짓점은 그대로 둔다
        self.t, self.size = t.reshape(-1, 3), len(v)
        self.v = np.asarray(v, float)[self.used]
        mirror = bool(spec.get("mirror"))
        for d in spec.get("link", []):
            self.t = link(self.v, self.t, place(self.v, joints, d, mirror, where) > 0)
        cloth = Cloth(self.v, self.t)
        wave = float(spec.get("wave", WAVE))
        areas = spec.get("areas") or [None]
        free = np.ones(len(self.v))
        if skip := spec.get("skip"):
            if lost := [k for k in skip if k not in joints]:
                raise FigureError(f"없는 관절입니다: {', '.join(lost)}", where)
            names = list(joints)
            if own is None or np.ptp(own) == 0:                                                    # 살마다 딸린 관절이 적혀 있지 않으면 가장 가까운 관절
                own = np.stack([np.linalg.norm(self.v - joints[k], axis=1) for k in names], 1).argmin(1)
            else:
                own = np.asarray(own)[self.used]
            free[np.isin(own, [names.index(k) for k in skip])] = 0
        if still is not None:
            free[still[self.used]] = 0
        if free.min() < 1:
            free = np.clip(2 * cloth.spread(free, 40) - 1, 0, 1)               # 그대로 두는 곳과 만나는 자리는 차츰
        for d in spec.get("keep", []):
            free *= 1 - place(self.v, joints, d, mirror, where)
        by: dict = {}                                                         # 물결의 길이마다 펼 몫
        for d in areas:
            d = d or {}
            w = float(d.get("wave", wave))
            if w <= 0:
                raise FigureError("wave는 0보다 커야 합니다.", where)
            much = float(d.get("much", 1)) * (place(self.v, joints, d, mirror, where) if "at" in d else 1.0)
            by[w] = np.maximum(by.get(w, 0), much * free)
        left = np.ones(len(self.v))                                            # 여러 곳이 겹치면 긴 물결을 지우는 쪽이 먼저
        self.by = {}
        for w in sorted(by, reverse=True):
            self.by[w] = np.minimum(by[w], left)
            left = left - self.by[w]
        self.on = sum(self.by.values())

    def press(self, moved=None) -> np.ndarray:
        """→ 편 꼭짓점 자리 (쓰인 꼭짓점만). moved를 주면 움직인 몸을 편다: 접힌 금은 흠이 아니므로 그 둘레는 두고, 옆으로는 움직이지 않는다."""
        start = self.v if moved is None else moved
        base = start.copy()
        for k, w in self.by.items():                                           # 펼 곳과 그 둘레만 푼다
            if not (w > 0).any():
                continue
            near = Points(self.v[w > 0]).near(self.v)[0] < 2 * k
            t = (np.cumsum(near) - 1)[self.t[near[self.t].all(1)]]
            v, much = start[near], w[near, None]
            now = v
            for turn in range(PASSES if moved is None else 1):
                cloth = Cloth(now, t, moved is None and turn == 0)
                go = cloth.low(v, k) - v
                n = vertex_normals(v + go, t)
                off = np.degrees(np.arccos(np.clip((n * vertex_normals(v, t)).sum(1), -1, 1)))
                fold = np.clip(3 * cloth.spread(ease(off, *FOLD), 6 if moved is None else 20), 0, 1)[:, None]
                up = (go * n).sum(1, keepdims=True) * n
                go = up + fold * (go - up) if moved is None else up * (1 - fold)   # 옆으로는 살갗이 접힌 자리와 그 둘레에서만 움직인다
                now = v + much * go * np.minimum(1, k * MOST / np.maximum(np.linalg.norm(go, axis=1, keepdims=True), 1e-12))
            base[near] += now - v
        return base

    def full(self, x: np.ndarray) -> np.ndarray:
        out = np.zeros((self.size, 3))
        out[self.used] = x
        return out

    def rough(self, v: np.ndarray, wave: float) -> dict:
        """펴는 곳에 남은 잔물결: 높이와 꺾임."""
        y, m = Cloth(v, self.t).low(v, wave), self.on > 0.5
        a, b = vertex_normals(v, self.t), vertex_normals(y, self.t)
        if not m.any():
            raise FigureError("펼 살이 없습니다. areas의 자리와 unit을 보세요.")
        high, turn = np.abs(((v - y) * b).sum(1))[m], np.degrees(np.arccos(np.clip((a * b).sum(1), -1, 1)))[m]
        return {"high": round(float(np.percentile(high, 99)), 3), "turn": round(float(np.percentile(turn, 99)), 2), "typical_turn": round(float(np.percentile(turn, 90)), 2)}


def turns(a: np.ndarray, b: np.ndarray, t: np.ndarray) -> np.ndarray:
    """꼭짓점마다 a의 둘레가 b에서 돈 만큼."""
    cov = np.zeros((len(a), 9))
    for x, y in ((0, 1), (1, 2), (2, 0)):
        p, q = a[t[:, y]] - a[t[:, x]], b[t[:, y]] - b[t[:, x]]
        m = (q[:, :, None] * p[:, None, :]).reshape(-1, 9)
        for k in (x, y):
            cov += np.stack([np.bincount(t[:, k], m[:, c], len(a)) for c in range(9)], 1)
    na, nb = vertex_normals(a, t), vertex_normals(b, t)
    cov = cov.reshape(-1, 3, 3)
    cov += np.linalg.norm(cov, axis=(1, 2))[:, None, None] * nb[:, :, None] * na[:, None, :]   # 납작한 둘레라 법선이 도는 것도 함께 본다
    u, _, w = np.linalg.svd(cov)
    u[:, :, 2] *= np.sign(np.linalg.det(u @ w))[:, None]
    return u @ w


def put(path: Path, meta: dict, z: dict, v: np.ndarray, t: np.ndarray) -> None:
    np.savez(path.with_suffix(".npz"), **{**z, "body_V": v.astype("f4"), "body_T": t.astype(z["body_T"].dtype)})
    path.write_text(json.dumps({**meta, "arrays": path.with_suffix(".npz").name}, ensure_ascii=False), encoding="utf-8")


def layer(folder: Path, out: Path, spec: dict, unit: float, where: str):
    """꾸러미: 편 몫을 마지막 겉모양 한 겹으로 적은 새 꾸러미를 쓴다."""
    from drawsmith.io.files import skeleton_from_data

    _, pack = load_pack(folder)
    sk = skeleton_from_data(pack["skeleton"])
    mesh = json.loads((folder / pack["files"]["mesh"]).read_text(encoding="utf-8"))
    muscle = mesh["muscle"]
    fine = np.frombuffer(base64.b64decode(muscle["fine"]["P"]), "<u4").reshape(-1, 2)

    def stand(at):
        r = figure(at, {"format": "drawsmith.pose/1", "rotations": {}}, sk, spec.get("muscle"), spec.get("fat"), None, False, True, True)
        body = next(p for p in r["parts"] if p["name"] == "body")
        k = len(r["turns"]) + len(fine)                                        # 그 뒤는 발처럼 따로 붙인 살
        return r, body, k, Iron(body["V"].astype(float) * unit, body["T"], {a: np.array(p) * unit for a, p in zip(r["names"], r["joints"])}, spec, body["J"], np.arange(len(body["V"])) >= k, where)

    def write():
        (out / pack["files"]["mesh"]).write_text(json.dumps(mesh, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    res, body, k, iron = stand(folder)
    out.mkdir(parents=True, exist_ok=True)
    for f in {"pack.json", *(f for f in pack["files"].values() if isinstance(f, str))} - {pack["files"]["mesh"]}:
        if (folder / f).exists():
            shutil.copyfile(folder / f, out / f)
    old, new = np.asarray(body["T"]).reshape(-1, 3), iron.used[iron.t]
    if (change := np.flatnonzero((old != new).any(1))).size:                   # 이음을 바꾸면 엔진의 고르기도 조금 달라지므로 다시 세운 몸에서 편다
        tris = np.frombuffer(base64.b64decode(muscle["fine"]["T"]), "<u4").reshape(-1, 3).copy()
        row = {tuple(x): i for i, x in enumerate(tris.tolist())}
        if not all(tuple(x) in row for x in old[change].tolist()):
            raise FigureError("따로 붙인 살(발)의 이음은 바꿀 수 없습니다. link의 자리를 줄이세요.", where)
        tris[[row[tuple(x)] for x in old[change].tolist()]] = new[change]
        muscle["fine"]["T"] = base64.b64encode(tris.tobytes()).decode()
        write()
        res, body, k, iron = stand(out)
    turn = np.array(res["turns"], float).reshape(-1, 3, 3)
    n, own = len(turn), list(range(len(turn)))
    for a in fine[:, 0].tolist():                                              # 잘게 나눈 점은 첫 부모의 뼈를 따른다 (엔진과 같음)
        own.append(own[a])
    done = iron.press()
    d = np.einsum("nij,nj->ni", np.linalg.inv(turn)[own], iron.full(done - iron.v)[:k] / unit)
    q = max(np.abs(d).max() / 32000, 1e-12)
    pack16 = lambda a: base64.b64encode(np.round(a / q).astype("<i2").tobytes()).decode()
    fat, mass = float(res["fat"]), float(res["muscle"])                        # 무게는 c + m (근육량 - 1) + f (1 - 체지방)를 0과 1로 자른 것
    c, m, f = 1.0, 0.0, 0.0
    if (gone := spec.get("gone")) is not None:
        if not gone > max(fat, 1):
            raise FigureError("gone은 1과 지금의 체지방보다 커야 합니다.", where)
        f = 1 / (gone - max(fat, 1))
        c += f * (max(fat, 1) - 1)
    if (start := spec.get("from")) is not None:
        if gone is not None or not start < fat:
            raise FigureError("from은 지금의 체지방(fat)보다 작아야 하고, gone과 함께 쓰지 않습니다.", where)
        c, f = (1 - start) / (fat - start), -1 / (fat - start)
    if (thin := spec.get("thin")) is not None:
        if not thin < mass:
            raise FigureError("thin은 지금의 근육량보다 작아야 합니다.", where)
        m, top = 1 / (mass - thin), c                                          # 근육이 더 커도 편 몫은 지금만큼이다
        c -= m * (mass - 1)
    some = np.flatnonzero(np.abs(d).max(1) > LEAST / unit)                       # 움직인 점만 적는다. 온몸을 다 적으면 겹마다 파일이 1MB씩 는다
    muscle["bases"] = [*muscle.get("bases", []), {"c": c, "m": m, "f": f, **({"top": top} if m else {}), "last": True, "q": q, "I": base64.b64encode(some.astype("<u4").tobytes()).decode(), "V": pack16(d[some])}]
    write()
    body = next(p for p in figure(out, {"format": "drawsmith.pose/1", "rotations": {}}, sk, spec.get("muscle"), spec.get("fat"))["parts"] if p["name"] == "body")
    return iron, done, body["V"].astype(float)[iron.used] * unit


def run(body, spec=None, out=None, also=(), picture=None) -> dict:
    where = str(spec or "")
    spec = read(spec, FORMAT) if spec else {}
    unit, body = float(spec.get("unit", 1)), Path(body)
    if out is None:
        raise FigureError("새 몸을 쓸 자리(-o)가 있어야 합니다.")
    out, wrote = Path(out), []
    if out.resolve() == body.resolve():
        raise FigureError("원래 몸 위에는 쓰지 않습니다. 다른 자리를 고르세요.", str(out))
    if body.is_dir():
        if spec.get("split"):
            raise FigureError("꾸러미의 그물은 나누지 못합니다. 몸 파일에 쓰세요.", where)
        if also:
            raise FigureError("꾸러미는 편 몫이 뼈를 따라 움직이므로 움직인 몸을 따로 받지 않습니다.")
        iron, _, got = layer(body, out, spec, unit, where)
    else:
        meta, z = load(body)
        size, steps, joints = len(z["body_V"]), [], {k: np.array(p, float) * unit for k, p in meta["joints"].items()}
        if spec.get("split"):
            v, t = z["body_V"].astype(float) * unit, z["body_T"].astype(int)
            t, steps = split(v, t, np.max([place(v, joints, d, bool(spec.get("mirror")), where) for d in spec["split"]], 0) > 0)
            z = grow(z, t, steps)
        iron = Iron(z["body_V"].astype(float) * unit, z["body_T"], joints, spec, z.get("body_J"), None, where)
        got = iron.press()
        whole = z["body_V"].astype(float)
        whole[iron.used] = got / unit
        tris = iron.used[iron.t]
        put(out, meta, z, whole, tris)
        for p in also:
            m2, z2 = load(p)
            if len(z2["body_V"]) != size:
                raise FigureError("선 몸과 꼭짓점의 수가 다릅니다.", str(p))
            z2 = grow(z2, z["body_T"], steps) if steps else z2
            v2 = z2["body_V"].astype(float)
            skin = v2[iron.used] * unit
            skin = skin + np.einsum("nij,nj->ni", turns(iron.v, skin, iron.t), got - iron.v)
            v2[iron.used] = iron.press(skin) / unit
            to = out.with_name(f"{out.stem}_{Path(p).stem}.json")
            put(to, m2, z2, v2, tris)
            wrote.append(str(to))
    wave = min(iron.by)
    far = np.linalg.norm(got - iron.v, axis=1)
    info = {"out": str(out), "also": wrote, "wave": sorted(iron.by), "area": round(float((iron.on > 0.5).mean()), 3),
            "before": iron.rough(iron.v, wave), "after": iron.rough(got, wave), "moved": {"typical": round(float(np.sqrt((far[iron.on > 0.5] ** 2).mean())), 3), "most": round(float(far.max()), 3)}}
    if picture:
        from PIL import Image

        from .flaws import Body as Flesh
        from .flaws import picture as draw
        Image.fromarray(np.concatenate([draw(Flesh(a, iron.t, {}, 1), []) for a in (iron.v, got)])).save(picture)
        info["sheet"] = str(picture)
    return info
