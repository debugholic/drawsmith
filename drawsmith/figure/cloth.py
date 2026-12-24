"""입체 몸에 옷 입히기 (ARCHITECTURE.md D-27).

옷은 쉬는 자세의 몸 겉면을 잘라 부풀린 천이다. 몸을 쉬는 자세에서 그릴 자세까지 조금씩 옮기는 동안
천을 위치 기반으로 셈한다: 모서리 길이(늘어남), 한 칸 건너 거리(접힘), 처짐, 몸에 파고들지 않기.
어디를 덮고 얼마나 헐렁한지는 모두 옷 파일(`drawsmith.garment/1`)이 정한다. 도구는 관절 번호와 숫자만 본다.

옷 하나: {"name", "cover": [{"joint": 관절, "from": t0, "to": t1, "toward": 관절} ...], "above"/"below": [{"joint", "dy", "slope"}],
"loose": 띄움, "flare": 아래 끝에서 더 띄움, "color": [r, g, b], "thick": 천 두께, "sim": 참/거짓}
"""
from __future__ import annotations

import numpy as np


class ClothError(Exception):
    def __init__(self, message: str, where: str = ""):
        super().__init__(f"{where}: {message}" if where else message)
        self.message, self.where = message, where


def normals(V, T):
    f = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    n = np.stack([sum(np.bincount(T[:, k], f[:, c], len(V)) for k in range(3)) for c in range(3)], 1)
    return n / np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]


def edges(T):
    e = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1)
    return np.unique(e, axis=0, return_counts=True)


def split(V, T):
    """삼각형을 넷으로. → (정점, 삼각형, 부모 두 개)."""
    e, _ = edges(T); n = len(V); key = e[:, 0] * n + e[:, 1]
    at = lambda a, b: n + np.searchsorted(key, np.minimum(a, b) * n + np.maximum(a, b))
    a, b, c = T.T; ab, bc, ca = at(a, b), at(b, c), at(c, a)
    return np.concatenate([V, (V[e[:, 0]] + V[e[:, 1]]) / 2]), np.concatenate([np.stack(x, 1) for x in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))]), e


def average(E, n):
    deg = np.maximum(np.bincount(E.ravel(), minlength=n), 1)[:, None]
    def f(X):
        return np.stack([np.bincount(E[:, 0], X[E[:, 1], c], n) + np.bincount(E[:, 1], X[E[:, 0], c], n) for c in range(X.shape[1])], 1) / deg
    return f


def region(g: dict, V, J, names, joints) -> np.ndarray:
    """옷이 덮는 정점. cover: 관절에 딸린 살 (from~to: 그 관절에서 toward 관절까지의 몫), above·below: 높이로 자름."""
    ix = {n: i for i, n in enumerate(names)}; on = np.zeros(len(V), bool)
    P = {n: np.asarray(p, float) for n, p in zip(names, joints)}
    for i, c in enumerate(g["cover"]):
        if c["joint"] not in ix:
            raise ClothError(f"없는 관절입니다: {c['joint']!r}", f"cover[{i}].joint")
        k = J == ix[c["joint"]]
        if "toward" in c:
            a, b = P[c["joint"]], P[c["toward"]]; t = (V - a) @ (b - a) / ((b - a) @ (b - a)); k &= (t >= c.get("from", -9)) & (t <= c.get("to", 9))
        on |= k
    for key, sg in (("above", 1), ("below", -1)):
        for c in g.get(key, []):
            a = P[c["joint"]]; y = a[1] + c.get("dy", 0.0) + c.get("slope", 0.0) * (V[:, 2] - a[2]) + c.get("side", 0.0) * np.abs(V[:, 0] - a[0])
            if "toward" in c:
                y = y + c.get("t", 0.5) * (P[c["toward"]][1] - a[1])
            on &= sg * (V[:, 1] - y) >= 0
    return on


def iso(V, T, f):
    """삼각형 위에서 f = 0인 선을 이어 폴리선들로."""
    nb: dict = {}; at: dict = {}
    for t in T[(f[T].min(1) < 0) & (f[T].max(1) >= 0)].tolist():
        hit = []
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            if (f[a] < 0) != (f[b] < 0):
                k = (min(a, b), max(a, b)); w = f[k[0]] / (f[k[0]] - f[k[1]]); at[k] = V[k[0]] * (1 - w) + V[k[1]] * w; hit.append(k)
        if len(hit) == 2:
            nb.setdefault(hit[0], []).append(hit[1]); nb.setdefault(hit[1], []).append(hit[0])
    out, seen = [], set()
    for st in sorted(nb, key=lambda k: (len(nb[k]), k)):
        if st in seen:
            continue
        ch = [st]; seen.add(st)
        while True:
            nx = [q for q in nb[ch[-1]] if q not in seen]
            if not nx:
                break
            ch.append(nx[0]); seen.add(nx[0])
        if len(ch) > 2 and st in nb[ch[-1]]:
            ch.append(st)
        if len(ch) > 3:
            out.append(np.array([at[k] for k in ch]))
    return out


class Garment:
    """쉬는 자세의 몸 위에서 천을 만든다."""

    def __init__(self, g: dict, V, T, J, names, joints):
        self.g = g; on = region(g, V, J, names, joints); t = T[on[T].all(1)]
        if not len(t):
            raise ClothError("덮는 자리가 없습니다.", g.get("name", ""))
        # 가장 큰 한 덩어리들만 (떨어진 부스러기 버림): 이어진 조각의 크기로
        n = len(V); lab = np.arange(n)
        for _ in range(400):
            m = lab[t].min(1); new = lab.copy(); np.minimum.at(new, t.ravel(), np.repeat(m, 3))
            if (new == lab).all():
                break
            lab = new
        cnt = np.bincount(lab[t[:, 0]], minlength=n); t = t[cnt[lab[t[:, 0]]] >= max(40, 0.15 * cnt.max())]
        used = np.unique(t); rm = -np.ones(n, int); rm[used] = np.arange(len(used)); self.src = used; X = V[used].copy(); t = rm[t]; self.base = used
        N = normals(V, T)[used]; e, c = edges(t); avg = average(e, len(X)); rim = np.zeros(len(X), bool); rim[np.unique(e[c == 1])] = True
        for _ in range(int(g.get("even", 30))):   # 근육 굴곡을 펴서 천의 평평한 재단으로
            Y = avg(X); X = np.where(rim[:, None], X, X + 0.5 * (Y - X)); N = avg(N) * 0.5 + N * 0.5
        N /= np.maximum(np.linalg.norm(N, axis=1), 1e-9)[:, None]
        be = e[c == 1]; ba = average(be, len(X)) if len(be) else None   # 가장자리를 가위로 자른 듯 고르게: 가장자리를 따라서만 폄
        for _ in range(int(g.get("trim", 40))):
            Y = ba(X); X = np.where(rim[:, None], X + 0.5 * (Y - X), X)
        # 몸 겉에서 띄움: 편 면이 몸 안으로 들어간 만큼 먼저 되돌리고 헐렁함을 더함
        out = np.maximum(((V[used] - X) * N).sum(1), 0)
        P = {k: np.asarray(p, float) for k, p in zip(names, joints)}; tied = np.zeros(len(X), bool)
        for p in g.get("pins", []):
            tied |= rim & (np.linalg.norm(X - P[p["joint"]], axis=1) < p["radius"])
        far = lambda on: self.along(X, e, on)
        d, q = far(rim & ~tied), far(tied); fl = float(g.get("flare_len", 0.5)); sl = float(g.get("snug_len", 0.35))
        loose = float(g.get("loose", 0.04)) * (1 - (1 - float(g.get("snug", 0.25))) * np.exp(-(q / sl) ** 2)) + float(g.get("flare", 0.0)) * np.exp(-(d / fl) ** 2)
        X = X + N * (out + loose)[:, None]
        for _ in range(int(g.get("fine", 1))):
            X, t, _ = split(X, t)
        self.X, self.T = X, t; self.E, self.count = edges(t); self.rest = np.linalg.norm(X[self.E[:, 0]] - X[self.E[:, 1]], axis=1) * float(g.get("cut", 1.0))
        # 접힘: 모서리 하나를 함께 쓰는 두 삼각형의 마주 보는 꼭짓점
        ek = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1); op = np.concatenate([t[:, 2], t[:, 0], t[:, 1]]); key = ek[:, 0] * len(X) + ek[:, 1]; o = np.argsort(key, kind="stable"); key, op = key[o], op[o]
        s = np.nonzero(key[1:] == key[:-1])[0]; self.B = np.stack([op[s], op[s + 1]], 1); self.brest = np.linalg.norm(X[self.B[:, 0]] - X[self.B[:, 1]], axis=1)
        self.rim = np.zeros(len(X), bool); self.rim[np.unique(self.E[self.count == 1])] = True
        # 붙은 띠 (허리 고무줄, 깃, 소매 끝): 몸 자리에 매어 둠
        self.pin = []
        for p in g.get("pins", []):
            a = P[p["joint"]]; k = self.rim & (np.linalg.norm(X - a, axis=1) < p["radius"]) if not p.get("all") else self.rim.copy()
            self.pin.append((np.nonzero(k)[0], float(p.get("hold", 1.0))))
        self.V = X.copy(); self.tied = np.zeros(len(X), bool)
        for ix, _ in self.pin:
            self.tied[ix] = True
        self.fields = {"tied": self.along(X, self.E, self.tied), "free": self.along(X, self.E, self.rim & ~self.tied)}
        self.rest3 = X.copy()

    @staticmethod
    def along(X, e, on):
        """on 점들에서 천을 따라 잰 거리."""
        d = np.where(on, 0.0, 1e9); L = np.linalg.norm(X[e[:, 0]] - X[e[:, 1]], axis=1)
        for _ in range(120):
            o = d.copy(); np.minimum.at(d, e[:, 1], o[e[:, 0]] + L); np.minimum.at(d, e[:, 0], o[e[:, 1]] + L)
        return d

    def seams(self):
        """박음선: 가장자리에서 정한 거리만큼 떨어진 선. → 3차원 폴리선들."""
        out = []
        for m in self.g.get("seams", []):
            f = self.fields[m["from"]] - float(m["at"]); out += iso(self.V, self.T, f)
        return out


def nearest(X, V, chunk=1500):
    lo, hi = X.min(0) - 0.35, X.max(0) + 0.35; k = np.nonzero(((V >= lo) & (V <= hi)).all(1))[0]   # 둘레의 점만
    if not len(k):
        k = np.arange(len(V))
    X = X.astype(np.float32); W = V[k].astype(np.float32); out = np.empty(len(X), int); v2 = (W * W).sum(1)
    for i in range(0, len(X), chunk):
        out[i:i + chunk] = np.argmin(v2[None] - 2 * X[i:i + chunk] @ W.T, 1)
    return k[out]


def relax(G: Garment, V, N, near, pins, it, thick, k_stretch=1.0, k_bend=0.1, start=None, grip=0.6):
    X = G.V; n = len(X); start = X if start is None else start
    def solve(E, L, k, only_long=False):
        nonlocal X
        d = X[E[:, 1]] - X[E[:, 0]]; l = np.maximum(np.linalg.norm(d, axis=1), 1e-9); c = l - L
        if only_long:
            c = np.where(c < 0, c * 0.35, c)      # 천은 잘 안 늘어나지만 쉽게 접힘
        q = (0.5 * k * c / l)[:, None] * d; w = np.maximum(np.bincount(E.ravel(), minlength=n), 1)[:, None] * 0.35
        X = X + np.stack([np.bincount(E[:, 0], q[:, a], n) - np.bincount(E[:, 1], q[:, a], n) for a in range(3)], 1) / w * 1.0
    for _ in range(it):
        solve(G.E, G.rest, k_stretch, True); solve(G.B, G.brest, k_bend)
        h = ((X - V[near]) * N[near]).sum(1) - thick; X = X - np.minimum(h, 0)[:, None] * N[near]
        m = X - start; t = m - (m * N[near]).sum(1)[:, None] * N[near]; X = X - (grip / it) * np.where(h < thick * 0.6, 1.0, 0.0)[:, None] * t   # 몸에 닿은 천은 덜 미끄러짐
        for (ix, hold), at in zip(G.pin, pins):
            X[ix] += hold * (at - X[ix])
    G.V = X


def dress(garments, frames, T, J, names, joints0, settle=120, gravity=0.0005, iters=14, log=None):
    """frames: 쉬는 자세부터 그릴 자세까지의 몸 정점들 (원래 메시 점만). → 천들."""
    out = []; under = []          # under: 먼저 입힌 옷들의 프레임마다 자리 (다음 옷은 그 위에 걸침)
    be, _ = edges(T); smooth = average(be, len(frames[0]))

    def collider(f):
        V = frames[f].copy()
        for _ in range(4):        # 작은 돌기가 천에 찍히지 않게 조금 고른 몸
            V = V + 0.5 * (smooth(V) - V)
        A, B = [V], [normals(V, T)]
        for hist, t in under:
            A.append(hist[f]); B.append(normals(hist[f], t))
        return np.concatenate(A), np.concatenate(B)

    for g in garments:
        G = Garment(g, frames[0], T, J, names, joints0); thick = float(g.get("thick", 0.012)); g0 = gravity * float(g.get("weight", 1.0)); grip = float(g.get("grip", 0.8))
        near0 = nearest(G.V, frames[0]); pk = [nearest(G.V[ix], frames[0]) for ix, _ in G.pin]; po = [G.V[ix] - frames[0][k] for (ix, _), k in zip(G.pin, pk)]
        prev = frames[0]; hist = [G.V.copy()]; e = average(G.E, len(G.V))
        for f, body in enumerate(frames[1:], 1):
            mv = (body - prev)[near0]     # 가장 가까운 몸 점의 옮김을 먼저 따라감
            for _ in range(12):
                mv = 0.5 * mv + 0.5 * e(mv)
            G.V = G.V + mv; V, N = collider(f); near = nearest(G.V, V); pins = [body[k] + o for k, o in zip(pk, po)]
            for s in range(6):
                st = G.V.copy(); G.V = G.V + [0, -g0, 0]; relax(G, V, N, near, pins, iters, thick, start=st, grip=grip)
            prev = body; hist.append(G.V.copy())
        vel = np.zeros_like(G.V)
        for s in range(settle):
            if s % 15 == 0:
                near = nearest(G.V, V)
            last = G.V.copy(); G.V = G.V + 0.9 * vel + [0, -g0, 0]; relax(G, V, N, near, pins, iters, thick, start=last, grip=grip); vel = np.clip(G.V - last, -0.02, 0.02)
        # 끝으로 고르지 않은 몸과 먼저 입힌 옷 밖으로 (살이 비치지 않게), 둘레와 함께 부드럽게
        A = np.concatenate([frames[-1]] + [h[-1] for h, _ in under]); B = np.concatenate([normals(frames[-1], T)] + [normals(h[-1], t) for h, t in under])
        for _ in range(6):
            near = nearest(G.V, A); d = np.maximum(thick * 0.8 - ((G.V - A[near]) * B[near]).sum(1), 0)[:, None] * B[near]; q = d.copy()
            for _ in range(3):
                q = np.where(np.abs(d).sum(1)[:, None] > 0, d, 0.9 * e(q))
            G.V = G.V + q
        hist[-1] = G.V.copy(); under.append((hist, G.T))
        if log:
            log(f"{g['name']}: 정점 {len(G.V)}, 삼각형 {len(G.T)}")
        out.append(G)
    return out
