"""입체 몸(`drawsmith figure`) → 그림 선 (ARCHITECTURE.md D-26).

몸을 카메라로 투영해 깊이·법선·색 버퍼를 만들고, 네 가지 선을 뽑아 그림 파일의 선(stroke)으로 바꾼다.
- contour: 앞면과 뒷면이 갈리는 자리. 정점 법선을 면 안에서 이어 0이 되는 곳을 따라가므로 메시 모서리의 톱니가 없다.
- crease: 오목한 골 (근육 사이, 입술, 콧방울, 눈꺼풀). 화면 법선이 모이는 정도의 능선을 따라간다.
- hair: 머리카락 가닥 가운데 선. 보이는 것만.
- tone: 색이 어두운 자리(눈동자, 입 안)와 그늘을 짧은 선으로 메운다. 채움(D-18)이 없는 동안의 방법.
굵기, 진하기, 문턱 같은 값은 모두 설정 파일(`drawsmith.sketch/1`)이 정하고, 도구에는 기본값만 둔다.
"""
from __future__ import annotations

import math

import numpy as np

from drawsmith.geometry.camera import Camera

SKETCH_FORMAT = "drawsmith.sketch/1"
DEFAULTS = {
    "contour": {"layer": "line", "width": [1.6, 4.2], "alpha": 0.95, "min_px": 14.0, "tol": 0.03, "smooth": 2.0, "outer": 1.35},
    "crease": {"layer": "line", "width": [0.8, 2.4], "alpha": 0.8, "min_px": 16.0, "sigma": 2.2, "low": 0.010, "high": 0.022, "parts": {}},   # parts: {덩어리 이름: 그 덩어리에서만 달리 쓸 값}
    "border": {"layer": "line", "width": 2.4, "alpha": 0.95, "min_px": 14.0, "tol": 0.03, "smooth": 3.0, "seam": 0.5},   # 옷의 밑단·깃처럼 열린 가장자리 (덩어리에 rim이 있을 때)
    "hair": {"layer": "hair", "width": 1.5, "alpha": 0.8, "keep": {"top": 0.5, "side": 0.35, "brow": 1.0}},
    "tone": {"layer": "tone", "dark": 0.45, "step": 1.6, "width": 1.9, "alpha": 0.9},
    "hatch": None,   # {"layer", "light": [x, y, z], "follow": 살을 따라 휘는 몫 0~1, "levels": [{"below", "angle", "turn", "step", "width", "alpha"}]}
    "brush": {"taper": [0.12, 0.18], "jitter": 0.18},
}


class SketchError(Exception):
    def __init__(self, message: str, where: str = ""):
        super().__init__(f"{where}: {message}" if where else message)
        self.message, self.where = message, where


def settings(spec: dict | None) -> dict:
    """설정 파일을 기본값 위에 얹는다. 묶음을 null로 두면 그 선은 안 뽑는다."""
    out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in DEFAULTS.items()}
    if spec is None:
        return out
    if spec.get("format") != SKETCH_FORMAT:
        raise SketchError(f"format은 {SKETCH_FORMAT!r}이어야 합니다.", "format")
    for k, v in spec.items():
        if k in ("format", "note"):
            continue
        if k not in out:
            raise SketchError(f"모르는 키입니다 (가능: {', '.join(out)})", k)
        out[k] = {**out[k], **v} if isinstance(v, dict) and isinstance(out[k], dict) else v
    return out


# ---------- 버퍼 ----------

def vertex_normals(V, T):
    """꼭짓점마다의 법선. 세모마다 외적을 그 꼭짓점의 두 변 길이의 제곱으로 나누어 더한다 (Max 1999. 구 위에서는 꼭 맞는다).
    넓이로 더하면 성긴 큰 세모와 촘촘한 세모가 맞닿은 줄에서 법선이 큰 세모로 쏠려, 매끈한 살에도 초승달 같은 그늘이 선다."""
    e = [V[T[:, (k + 1) % 3]] - V[T[:, k]] for k in range(3)]
    f, q = np.cross(e[0], -e[2]), [np.maximum((x * x).sum(1), 1e-18) for x in e]
    n = np.stack([sum(np.bincount(T[:, k], f[:, c] / (q[k] * q[k - 1]), len(V)) for k in range(3)) for c in range(3)], 1)
    return n / np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]


def join_normals(n, v, t, Vs, Ns, reach=0.10, close=0.05):
    """덩어리가 다른 덩어리 위에 얹혀 끝나는 자리: 열린 가장자리 둘레의 법선을 밑의 면과 이어지게 함 (이음선이 명암과 선에 드러나지 않게)."""
    if not Vs or not len(t):
        return n
    e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1); key = e[:, 0] * len(v) + e[:, 1]
    _, i, c = np.unique(key, return_index=True, return_counts=True); rim = np.unique(e[i[c == 1]])
    if not len(rim):
        return n
    B, BN = np.concatenate(Vs), np.concatenate(Ns); o0 = v[rim].mean(0); v, B = v - o0, B - o0; lo, hi = v[rim].min(0) - 2 * reach, v[rim].max(0) + 2 * reach
    k = np.nonzero(((B >= lo) & (B <= hi)).all(1))[0]
    if not len(k):
        return n
    def nearest(q, P):
        o, d = np.empty(len(q), int), np.empty(len(q))
        for a in range(0, len(q), 800):
            x = q[a:a + 800]; m = (x * x).sum(1)[:, None] - 2 * x @ P.T + (P * P).sum(1); o[a:a + 800] = m.argmin(1); d[a:a + 800] = np.sqrt(np.maximum(m.min(1), 0))
        return o, d
    _, d = nearest(v[rim], B[k]); rim = rim[d < close]          # 정말 다른 덩어리에 붙은 가장자리만 (눈·입의 가장자리는 그대로)
    if not len(rim):
        return n
    j = np.nonzero(((v >= lo) & (v <= hi)).all(1))[0]; _, d = nearest(v[j], v[rim]); near = d < 2 * reach; j, d = j[near], d[near]
    step = max(1, len(k) // 2500); o, _ = nearest(v[j], B[k][::step]); o = o * step; w = np.exp(-(d / reach) ** 2)[:, None]; out = n.copy(); out[j] = n[j] * (1 - w) + BN[k][o] * w
    return out / np.maximum(np.linalg.norm(out, axis=1), 1e-9)[:, None]


def raster(px, near, T, size):
    """삼각형을 칠해 (면 번호, 무게 두 개, 가까움) 버퍼를 만든다. 크기가 비슷한 삼각형끼리 한꺼번에 센다."""
    W, H = size
    Z = np.full(W * H, -np.inf, np.float32); ID = np.full(W * H, -1, np.int64)
    B1 = np.zeros(W * H, np.float32); B2 = np.zeros(W * H, np.float32)
    A, B, C = px[T[:, 0]], px[T[:, 1]], px[T[:, 2]]
    lo = np.floor(np.minimum(np.minimum(A, B), C)).astype(np.int64); hi = np.ceil(np.maximum(np.maximum(A, B), C)).astype(np.int64)
    den = (B[:, 1] - C[:, 1]) * (A[:, 0] - C[:, 0]) + (C[:, 0] - B[:, 0]) * (A[:, 1] - C[:, 1])
    ok = (np.abs(den) > 1e-9) & (hi[:, 0] >= 0) & (hi[:, 1] >= 0) & (lo[:, 0] < W) & (lo[:, 1] < H)
    span = (hi - lo).max(1) + 1
    edges = [0, 2, 4, 8, 16, 32, 64, 128, 256, 1 << 30]
    for e0, e1 in zip(edges, edges[1:]):
        sel = np.nonzero(ok & (span > e0) & (span <= e1))[0]
        if not len(sel):
            continue
        k = int(span[sel].max()); gy, gx = np.mgrid[0:k, 0:k]; gx, gy = gx.ravel(), gy.ravel()
        step = max(1, 4_000_000 // (k * k))
        for s in range(0, len(sel), step):
            i = sel[s:s + step]
            X = lo[i, 0][:, None] + gx; Y = lo[i, 1][:, None] + gy
            x, y = X + 0.5 - C[i, 0][:, None], Y + 0.5 - C[i, 1][:, None]
            d = den[i][:, None]
            a = ((B[i, 1] - C[i, 1])[:, None] * x + (C[i, 0] - B[i, 0])[:, None] * y) / d
            b = ((C[i, 1] - A[i, 1])[:, None] * x + (A[i, 0] - C[i, 0])[:, None] * y) / d
            m = (a >= 0) & (b >= 0) & (a + b <= 1) & (X >= 0) & (X < W) & (Y >= 0) & (Y < H)
            r, c = np.nonzero(m)
            if not len(r):
                continue
            t = T[i[r]]; wa, wb = a[r, c], b[r, c]
            z = (wa * near[t[:, 0]] + wb * near[t[:, 1]] + (1 - wa - wb) * near[t[:, 2]]).astype(np.float32)
            p = Y[r, c] * W + X[r, c]
            o = np.lexsort((i[r], z))   # 가까운 것이 나중에 덮음
            p, z, wa, wb, tid = p[o], z[o], wa[o], wb[o], i[r][o]
            uq, idx = np.unique(p[::-1], return_index=True); idx = len(p) - 1 - idx
            g = z[idx] > Z[uq]; uq, idx = uq[g], idx[g]
            Z[uq] = z[idx]; ID[uq] = tid[idx]; B1[uq] = wa[idx]; B2[uq] = wb[idx]
    return ID.reshape(H, W), B1.reshape(H, W), B2.reshape(H, W), Z.reshape(H, W)


def gauss(A, s):
    if s <= 0:
        return A
    r = int(math.ceil(3 * s)); k = np.exp(-0.5 * (np.arange(-r, r + 1) / s) ** 2); k /= k.sum()
    P = np.pad(A, ((r, r), (0, 0)), mode="edge"); A = sum(k[i] * P[i:i + A.shape[0]] for i in range(2 * r + 1))
    P = np.pad(A, ((0, 0), (r, r)), mode="edge"); return sum(k[i] * P[:, i:i + A.shape[1]] for i in range(2 * r + 1))


class Scene:
    """투영한 몸과 버퍼. parts: figure()가 낸 덩어리들."""

    def __init__(self, parts, camera: dict, size):
        cam = Camera(yaw=float(camera["yaw"]), pitch=float(camera["pitch"]), target=tuple(camera.get("target", (0, 0, 0))))
        self.size = W, H = int(size[0]), int(size[1]); self.cam = cam; self.tocam = -cam.forward
        self.solid = [p for p in parts if p["name"] != "hair"]; self.hair = next((p for p in parts if p["name"] == "hair"), None)
        V, T, N, C, part = [], [], [], [], []
        off = 0
        for k, p in enumerate(self.solid):
            v = np.asarray(p["V"], float); t = np.asarray(p["T"], np.int64)
            V.append(v); T.append(t + off); N.append(join_normals(vertex_normals(v, t), v, t, V[:-1], N)); C.append(np.asarray(p["C"], float)); part.append(np.full(len(v), k)); off += len(v)
        self.V, self.T, self.N, self.C, self.part = (np.concatenate(x) for x in (V, T, N, C, part))
        self.px, d = cam.to_pixels(self.V, float(camera["scale"]), camera["origin"]); self.near = -d
        self.g = self.N @ self.tocam
        front = np.cross(self.V[self.T[:, 1]] - self.V[self.T[:, 0]], self.V[self.T[:, 2]] - self.V[self.T[:, 0]]) @ self.tocam > 0
        F = self.T[front]
        self.id, b1, b2, self.z = raster(self.px, self.near, F, self.size)
        self.mask = self.id >= 0; t = F[np.where(self.mask, self.id, 0)]; w = np.stack([b1, b2, 1 - b1 - b2], -1)
        pick = lambda A: (A[t] * w[..., None]).sum(2) * self.mask[..., None]
        n = pick(self.N); n /= np.maximum(np.linalg.norm(n, axis=-1), 1e-9)[..., None]
        self.n = n; self.color = pick(self.C); self.pid = np.where(self.mask, self.part[t[..., 0]], -1)   # 칸마다 덩어리 번호
        self.zall = self.z
        self.scale, self.origin = float(camera["scale"]), camera["origin"]
        if self.hair is not None:
            hv = np.asarray(self.hair["V"], float); self.hpx, hd = cam.to_pixels(hv, self.scale, self.origin); self.hnear = -hd
            hid, _, _, hz = raster(self.hpx, self.hnear, np.asarray(self.hair["T"], np.int64), self.size)
            self.zall = np.maximum(self.z, hz); self.hairmask = (hid >= 0) & (hz > self.z)
        else:
            self.hairmask = np.zeros_like(self.mask)

    def visible(self, p, near, tol, buf=None, r=1):
        """점이 보이는지: 둘레 (2r+1)² 칸 가운데 하나라도 이 점보다 가까운 것이 없으면 보임."""
        buf = self.zall if buf is None else buf; W, H = self.size
        x, y = np.floor(p[:, 0]).astype(int), np.floor(p[:, 1]).astype(int); out = np.zeros(len(p), bool)
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                X, Y = x + dx, y + dy; k = (X >= 0) & (X < W) & (Y >= 0) & (Y < H)
                z = np.full(len(p), np.inf); z[k] = buf[Y[k], X[k]]; out |= z <= near + tol
        return out & (x >= 0) & (x < W) & (y >= 0) & (y < H)


# ---------- 폴리선 다듬기 ----------

def smooth_line(P, s, closed=False):
    """호 길이 1.5px로 나눈 뒤 s px만큼 고른다. 열린 선은 양 끝을 지킨다."""
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    if d[-1] < 1e-6:
        return P
    n = max(3, int(d[-1] / 1.5)); t = np.linspace(0, d[-1], n); Q = np.stack([np.interp(t, d, P[:, 0]), np.interp(t, d, P[:, 1])], 1)
    if s > 0 and n > 5:
        k = max(1, int(round(s))); a, b = Q[0].copy(), Q[-1].copy(); R = np.concatenate([2 * a - Q[k:0:-1], Q, 2 * b - Q[-2:-k - 2:-1]]) if n > k + 1 else Q
        if len(R) > n:
            for _ in range(2):
                c = np.cumsum(np.concatenate([np.zeros((1, 2)), R]), 0); m = (c[2 * k + 1:] - c[:-(2 * k + 1)]) / (2 * k + 1) if len(R) > 2 * k + 1 else None
                if m is None:
                    break
                R = np.concatenate([np.repeat(R[:1], k, 0), m, np.repeat(R[-1:], k, 0)])
            Q = R[k:k + n]; Q[0], Q[-1] = a, b
    return Q


def length(P):
    return float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())


def runs(flag, gap):
    """참인 구간들 [(시작, 끝)]. gap 이하로 끊긴 자리는 잇는다."""
    i = np.nonzero(flag)[0]
    if not len(i):
        return []
    cut = np.nonzero(np.diff(i) > gap + 1)[0]
    return list(zip(np.r_[i[0], i[cut + 1]].tolist(), (np.r_[i[cut], i[-1]] + 1).tolist()))


# ---------- 선 뽑기 ----------

def contours(sc: Scene, opt: dict) -> list[dict]:
    T, g = sc.T, np.where(np.abs(sc.g) < 1e-9, 1e-9, sc.g); s = g[T] > 0
    mix = s.any(1) & ~s.all(1); Tm = T[mix]; n = len(sc.V)
    ends = []
    for a, b in ((0, 1), (1, 2), (2, 0)):
        u, v = Tm[:, a], Tm[:, b]; lo, hi = np.minimum(u, v), np.maximum(u, v); c = (g[u] > 0) != (g[v] > 0)
        ends.append(np.where(c, lo * n + hi, -1))
    E = np.stack(ends, 1); E = np.sort(E, 1)[:, 1:]                      # 면마다 넘는 모서리 둘
    keys, inv = np.unique(E, return_inverse=True); inv = inv.reshape(-1, 2)
    lo, hi = keys // n, keys % n; t = (g[lo] / (g[lo] - g[hi]))[:, None]
    P = sc.px[lo] * (1 - t) + sc.px[hi] * t; Z = sc.near[lo] * (1 - t[:, 0]) + sc.near[hi] * t[:, 0]
    vis = sc.visible(P, Z, opt["tol"], sc.z, 1) & sc.visible(P, Z, opt["tol"], sc.zall, 1)
    adj: list[list[int]] = [[] for _ in keys]
    for a, b in inv.tolist():
        adj[a].append(b); adj[b].append(a)
    seen = np.zeros(len(keys), bool); out = []
    order = [i for i in range(len(keys)) if len(adj[i]) == 1] + list(range(len(keys)))
    for st in order:
        if seen[st]:
            continue
        ch = [st]; seen[st] = True; cur = st
        while True:
            nx = [q for q in adj[cur] if not seen[q]]
            if not nx:
                break
            cur = nx[0]; seen[cur] = True; ch.append(cur)
        ch = np.array(ch)
        if len(ch) < 3:
            continue
        for a, b in runs(vis[ch], 3):
            Q = P[ch[a:b]]
            if len(Q) >= 3 and length(Q) >= opt["min_px"]:
                out.append({"kind": "contour", "points": smooth_line(Q, opt["smooth"]), "near": float(Z[ch[a:b]].mean())})
    # 바깥 윤곽인지: 둘레에 빈칸이 있는가
    W, H = sc.size; empty = ~(sc.mask | sc.hairmask)
    for o in out:
        p = o["points"]; x = np.clip(p[:, 0].astype(int), 3, W - 4); y = np.clip(p[:, 1].astype(int), 3, H - 4)
        o["outer"] = np.mean([empty[y + dy, x + dx] for dy, dx in ((-3, 0), (3, 0), (0, -3), (0, 3))], 0) > 0
    return out


def borders(sc: Scene, opt: dict) -> list[dict]:
    """열린 가장자리: 덩어리의 rim(정점 번호 짝)을 이어 보이는 데만."""
    out, off = [], 0
    for p in sc.solid:
        n = len(p["V"])
        if p.get("rim") is not None and len(p["rim"]):
            nb: dict = {}
            for a, b in np.asarray(p["rim"], int).tolist():
                nb.setdefault(a, []).append(b); nb.setdefault(b, []).append(a)
            seen = set()
            for st in sorted(nb):
                if st in seen:
                    continue
                ch = [st]; seen.add(st)
                while True:
                    nx = [q for q in nb[ch[-1]] if q not in seen]
                    if not nx:
                        break
                    ch.append(nx[0]); seen.add(nx[0])
                if len(ch) < 4:
                    continue
                if st in nb[ch[-1]]:
                    ch.append(st)
                i = np.array(ch) + off; P, Z = sc.px[i], sc.near[i]; vis = sc.visible(P, Z, opt["tol"], sc.zall, 1)
                for a, b in runs(vis, 2):
                    if b - a >= 3 and length(P[a:b]) >= opt["min_px"]:
                        out.append({"kind": "border", "points": smooth_line(P[a:b], opt["smooth"])})
        for L in p.get("lines", []):       # 박음선 같은 3차원 폴리선
            P, d = sc.cam.to_pixels(np.asarray(L, float), sc.scale, sc.origin); vis = sc.visible(P, -d, opt["tol"], sc.zall, 1)
            for a, b in runs(vis, 2):
                if b - a >= 3 and length(P[a:b]) >= opt["min_px"]:
                    out.append({"kind": "seam", "points": smooth_line(P[a:b], opt["smooth"])})
        off += n
    return out


def concavity(sc: Scene, sigma: float):
    """화면에서 법선이 모이는 정도 (오목할수록 큼). 겉 가장자리와 깊이가 끊긴 자리는 뺌."""
    nx = gauss(sc.n @ sc.cam.right * sc.mask, sigma); ny = gauss(sc.n @ sc.cam.up * sc.mask, sigma); m = np.maximum(gauss(sc.mask.astype(float), sigma), 1e-6)
    nx, ny = nx / m, ny / m
    k = -(np.gradient(nx, axis=1) - np.gradient(ny, axis=0))
    z = np.where(sc.mask, sc.z, -1e3); jump = np.zeros_like(sc.mask)
    for ax in (0, 1):
        d = np.abs(np.diff(z, axis=ax)) > 3.2 / sc.scale * 2; s = [slice(None)] * 2; s[ax] = slice(0, -1); jump[tuple(s)] |= d; s[ax] = slice(1, None); jump[tuple(s)] |= d
    bad = gauss(jump.astype(float), max(1.0, sigma * 0.8)) > 0.08
    return np.where(sc.mask & ~bad & ~sc.hairmask, k, 0.0)


def ridges(K, low, high, min_px, sigma=1.0):
    """값의 능선을 따라간 폴리선들 [(점, 세기)]. 가로질러 가장 큰 칸만 남기고(NMS) 이웃 칸을 잇는다."""
    G = gauss(K, sigma * 0.5); gy, gx = np.gradient(G); gyy, gyx = np.gradient(gy); gxy, gxx = np.gradient(gx)
    tr, df = (gxx + gyy) / 2, (gxx - gyy) / 2; r = np.hypot(df, gxy); lam = tr - r            # 가장 크게 꺾이는 방향 (가로지르는 쪽)
    th = 0.5 * np.arctan2(gxy, df) + np.pi / 2; cx, cy = np.cos(th), np.sin(th)
    den = np.where(np.abs(lam) < 1e-12, -1e-12, lam); off = -(gx * cx + gy * cy) / den
    H, W = K.shape; on = (lam < 0) & (np.abs(off) <= 0.6) & (G > low); on[:2] = on[-2:] = False; on[:, :2] = on[:, -2:] = False
    ys, xs = np.nonzero(on); idx = -np.ones((H, W), np.int64); idx[ys, xs] = np.arange(len(ys))
    P = np.stack([xs + 0.5 + off[ys, xs] * cx[ys, xs], ys + 0.5 + off[ys, xs] * cy[ys, xs]], 1); S = G[ys, xs]; D = np.stack([-cy[ys, xs], cx[ys, xs]], 1)
    used = np.zeros(len(ys), bool); out = []
    nb = [(dy, dx) for dy in (-2, -1, 0, 1, 2) for dx in (-2, -1, 0, 1, 2) if dy or dx]

    def grow(i, d):
        ch = []
        while True:
            best, bj = 0.35, -1
            for dy, dx in nb:
                j = idx[ys[i] + dy, xs[i] + dx]
                if j < 0 or used[j]:
                    continue
                v = P[j] - P[i]; L = math.hypot(v[0], v[1])
                if L < 1e-6:
                    used[j] = True; continue
                c = (v[0] * d[0] + v[1] * d[1]) / L; q = c * abs(D[j] @ d) / (0.5 + 0.5 * L)
                if q > best:
                    best, bj = q, j
            if bj < 0:
                return ch
            v = P[bj] - P[i]; d2 = D[bj] if D[bj] @ v > 0 else -D[bj]; d = 0.6 * d + 0.4 * d2; d = d / np.linalg.norm(d); i = bj; used[i] = True; ch.append(i)
            for dy in (-1, 0, 1):   # 옆에 나란한 칸은 쓴 것으로
                for dx in (-1, 0, 1):
                    j = idx[ys[i] + dy, xs[i] + dx]
                    if j >= 0 and abs((P[j] - P[i]) @ d) < 0.5:
                        used[j] = True

    for i in np.argsort(-S, kind="stable"):
        if S[i] < high:
            break
        if used[i]:
            continue
        used[i] = True; f = grow(i, D[i]); b = grow(i, -D[i]); ch = b[::-1] + [int(i)] + f
        if len(ch) >= 4 and length(P[ch]) >= min_px:
            out.append((P[ch], S[ch]))
    return out


def creases(sc: Scene, opt: dict) -> list[dict]:
    out = []
    zones = []
    for k, p in enumerate(sc.solid):
        zone = sc.pid == k
        if zone.any():
            zones.append((zone, {**opt, **opt.get("parts", {}).get(p["name"], {})}))
    for zone, o in zones:
        f = sc.scale / 300.0; sg = o["sigma"] * f   # sigma·low·high는 1H = 300px 기준: 크게 그려도 같은 골이 잡힘
        K = concavity(sc, sg) * f * (gauss(zone.astype(float), 1.5) > 0.5)
        for P, S in ridges(K, o["low"], o["high"], o["min_px"], sg):
            Q = smooth_line(P, 2.0); q = np.interp(np.linspace(0, 1, len(Q)), np.linspace(0, 1, len(S)), S)
            out.append({"kind": "crease", "points": Q, "strength": np.clip((q - o["low"]) / (2.5 * o["high"] - o["low"]), 0, 1)})
    return out


def hair_lines(sc: Scene, opt: dict) -> list[dict]:
    if sc.hair is None:
        return []
    out, at = [], 0
    for g in sc.hair.get("groups", []):
        k = 3 * g["seg"] + 1; n = g["n"]; p = sc.hpx[at:at + n * k].reshape(n, k, 2); z = sc.hnear[at:at + n * k].reshape(n, k); at += n * k
        path = np.concatenate([p[:, :-1].reshape(n, g["seg"], 3, 2).mean(2), p[:, -1:]], 1); pz = np.concatenate([z[:, :-1].reshape(n, g["seg"], 3).mean(2), z[:, -1:]], 1)
        keep = float(opt["keep"].get(g["name"], 0.3)); step = (np.arange(n) * 0.6180339887498949) % 1 < keep
        mid = path[:, len(path[0]) // 2]; vis = sc.visible(path[:, -1], pz[:, -1], 0.012, r=0) | sc.visible(mid, pz[:, len(path[0]) // 2], 0.012, r=0)
        for i in np.nonzero(step & vis)[0]:
            P = path[i]
            if length(P) >= 2.0:
                out.append({"kind": "hair", "group": g["name"], "points": P})
    return out


def scan_lines(flag, step, angle, min_px, rng_gap=1):
    """참인 자리를 나란한 선으로 메운다. angle은 화면에서 선의 기울기 (도)."""
    H, W = flag.shape; a = math.radians(angle); d = np.array([math.cos(a), -math.sin(a)]); n = np.array([d[1], -d[0]]); c = np.array([W / 2, H / 2]); R = math.hypot(W, H) / 2; out = []
    t = np.arange(-R, R, 1.0)
    for k in range(int(-R / step), int(R / step) + 1):
        P = c + n * k * step + t[:, None] * d; x, y = np.floor(P[:, 0]).astype(int), np.floor(P[:, 1]).astype(int); m = (x >= 0) & (x < W) & (y >= 0) & (y < H); f = np.zeros(len(t), bool); f[m] = flag[y[m], x[m]]
        for i, j in runs(f, rng_gap):
            if j - i >= max(2, min_px):
                out.append(P[[i, (i + j) // 2, j - 1]])
    return out


def form_field(sc: Scene, sigma: float, angle: float, follow: float):
    """칸마다 빗금의 방향 (화면 단위 벡터 x, y). 살이 가장 크게 휘는 쪽, 곧 팔다리를 감는 쪽을 따른다.

    화면에서 한 걸음 옮길 때 법선이 바뀌는 크기를 그때의 입체 걸음 길이로 나눈 값이 가장 큰 방향이다 (일반 고윳값).
    평평해서 방향이 뚜렷하지 않은 자리는 angle(도) 쪽으로 기운다.
    """
    m = np.maximum(gauss(sc.mask.astype(float), sigma), 1e-6)
    N = [gauss(sc.n @ a * sc.mask, sigma) / m for a in (sc.cam.right, sc.cam.up, sc.tocam)]
    L = np.maximum(np.sqrt(sum(x * x for x in N)), 1e-6); nx, ny, nz = (x / L for x in N); nz = np.maximum(nz, 0.15)
    dx = [np.gradient(x, axis=1) for x in (nx, ny, nz)]; dy = [np.gradient(x, axis=0) for x in (nx, ny, nz)]
    s2 = sigma * 1.5; a11 = gauss(sum(x * x for x in dx), s2); a22 = gauss(sum(x * x for x in dy), s2); a12 = gauss(sum(x * y for x, y in zip(dx, dy)), s2)
    gx, gy = nx / nz, -ny / nz; b11, b22, b12 = 1 + gx * gx, 1 + gy * gy, gx * gy          # 화면 y는 아래
    # B = R^T R로 풀어 보통 고윳값 문제로 (R은 위 삼각)
    r11 = np.sqrt(b11); r12 = b12 / r11; r22 = np.sqrt(np.maximum(b22 - r12 * r12, 1e-9))
    c11 = a11 / b11; c12 = (a12 - r12 * a11 / r11) / (r11 * r22); c22 = (a22 - 2 * r12 / r11 * a12 + (r12 / r11) ** 2 * a11) / (r22 * r22)
    th = 0.5 * np.arctan2(2 * c12, c11 - c22); u, v = np.cos(th), np.sin(th); y = v / r22; x = (u - r12 * y) / r11
    h = np.maximum(np.hypot(x, y), 1e-9); x, y = x / h, y / h; dif = np.hypot(c11 - c22, 2 * c12); conf = dif / np.maximum(c11 + c22, 1e-12) * np.clip((c11 + c22) * (sc.scale / 2.5) ** 2, 0, 1)
    a = math.radians(angle); fx, fy = math.cos(a), -math.sin(a); w = follow * conf * sc.mask; e = (1 - follow) + 0.12
    t11, t12, t22 = (gauss(w * p, s2) + e * q for p, q in ((x * x, fx * fx), (x * y, fx * fy), (y * y, fy * fy)))
    th = 0.5 * np.arctan2(2 * t12, t11 - t22)
    return np.cos(th), np.sin(th)


def flow_lines(flag, field, turn, step, min_px, max_px):
    """방향을 따라 흐르는 선들로 참인 자리를 고르게 메운다. 선끼리는 step px쯤 떨어진다."""
    H, W = flag.shape; c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn)); fx, fy = field[0] * c + field[1] * s, field[1] * c - field[0] * s
    busy = np.zeros((H, W), bool); R = max(1, int(round(step * 0.8))); q = np.arange(-R, R + 1); oy, ox = np.nonzero(q[:, None] ** 2 + q[None] ** 2 <= (step * 0.8) ** 2); oy, ox = oy - R, ox - R; out = []

    def walk(x, y, sg):
        pts = []; pd = None
        for _ in range(int(max_px / 2)):
            i, j = int(y), int(x); dx, dy = fx[i, j], fy[i, j]
            if pd is None:
                dx, dy = dx * sg, dy * sg
            elif dx * pd[0] + dy * pd[1] < 0:
                dx, dy = -dx, -dy
            x, y = x + 2 * dx, y + 2 * dy; pd = (dx, dy); i, j = int(y), int(x)
            if not (0 <= i < H and 0 <= j < W and x >= 0 and y >= 0) or not flag[i, j] or busy[i, j]:
                break
            pts.append((x, y))
        return pts

    g = max(2, int(step)); ys, xs = np.mgrid[g // 2:H:g, g // 2:W:g]; ys, xs = ys.ravel(), xs.ravel()
    k = flag[ys, xs]; ys, xs = ys[k], xs[k]; order = np.argsort((np.arange(len(ys)) * 0.6180339887498949) % 1, kind="stable")   # 흩어진 차례로 심어 줄이 생기지 않게
    for t in order:
        x, y = float(xs[t]) + 0.5, float(ys[t]) + 0.5
        if busy[int(y), int(x)]:
            continue
        P = np.array(walk(x, y, -1)[::-1] + [(x, y)] + walk(x, y, 1))
        if len(P) < 3 or 2 * len(P) < min_px:
            continue
        out.append(P); I = (P[:, 1].astype(int)[:, None] + oy).ravel(); J = (P[:, 0].astype(int)[:, None] + ox).ravel(); m = (I >= 0) & (I < H) & (J >= 0) & (J < W); busy[I[m], J[m]] = True
    return out


# ---------- 선으로 ----------

def strokes(sc: Scene, opt: dict) -> list[dict]:
    """→ 그림 파일 선 목록 (order 없음). 가까운 윤곽이 굵고, 골은 깊을수록 굵다."""
    out = []; br = dict(opt["brush"]); r2 = lambda P: np.round(P, 2).tolist()

    def add(layer, kind, P, w, a, brush=br, note=None):
        out.append({"id": f"{layer}/{kind}/{len(out)}", "layer": layer, "points": r2(P), "width": np.round(w, 2).tolist() if np.ndim(w) else round(float(w), 2),
                    "alpha": np.round(a, 3).tolist() if np.ndim(a) else round(float(a), 3), **({"brush": brush} if brush else {}), "source": {"note": note or kind, "sketch": True}})

    if opt["tone"]:   # 색은 덩어리가 준 것: 눈동자·입 안처럼 제 색이 어두운 자리
        o = opt["tone"]; lum = sc.color.mean(-1); own = sc.mask
        dark = sc.mask & (lum < o["dark"]) & ~sc.hairmask & ~hair_shade(sc)
        for P in scan_lines(dark, o["step"], o.get("angle", 20.0), 2):
            x, y = int(P[1, 0]), int(P[1, 1]); q = float(np.clip(o.get("gain", 1.0) * (o["dark"] - lum[y, x]) / o["dark"], 0, 1)) if 0 <= x < sc.size[0] and 0 <= y < sc.size[1] else 0.5
            add(o["layer"], "tone", P, o["width"], o["alpha"] * (0.35 + 0.65 * q), None)
    if opt["hatch"]:
        o = opt["hatch"]; L = np.asarray(o["light"], float); L = L / np.linalg.norm(L); w3 = L[0] * sc.cam.right + L[1] * sc.cam.up + L[2] * sc.tocam
        lit = gauss(np.where(sc.mask, np.clip(sc.n @ w3, -1, 1), 1.0), o.get("smooth", 3.0)); body = sc.mask & ~sc.hairmask
        follow = float(o.get("follow", 1.0)); field = form_field(sc, o.get("sigma", 5.0) * sc.scale / 300.0, o["levels"][0]["angle"], follow) if follow > 0 and o["levels"] else None
        for lv in o["levels"]:
            flag = body & (lit < lv["below"]); f = {"taper": [0.25, 0.35], "jitter": 0.25, "wobble": 0.4}
            for P in (scan_lines(flag, lv["step"], lv["angle"], lv.get("min_px", 8), 2) if field is None else flow_lines(flag, field, lv.get("turn", 0.0), lv["step"], lv.get("min_px", 12), lv.get("max_px", 220))):
                add(o["layer"], "hatch", smooth_line(P, 2.0)[::3] if len(P) > 8 else P, lv["width"], lv["alpha"], f)
    if opt["crease"]:
        o = opt["crease"]
        for c in creases(sc, o):
            s = c["strength"]; add(o["layer"], "crease", c["points"], o["width"][0] + (o["width"][1] - o["width"][0]) * s, o["alpha"] * (0.45 + 0.55 * s), {"taper": [0.25, 0.3], "jitter": br.get("jitter", 0)})
    if opt["border"]:
        o = opt["border"]
        for c in borders(sc, o):
            k = o["seam"] if c["kind"] == "seam" else 1.0; add(o["layer"], c["kind"], c["points"], o["width"] * k, o["alpha"])
    if opt["hair"]:
        o = opt["hair"]
        for c in hair_lines(sc, o):
            add(o["layer"], c["group"], c["points"], o["width"], o["alpha"], {"taper": [0.0, 0.6]})
    if opt["contour"]:
        o = opt["contour"]; C = contours(sc, o); zs = np.array([c["near"] for c in C]) if C else np.zeros(1); lo, hi = np.percentile(zs, 5), np.percentile(zs, 95)
        for c in C:
            q = np.clip((c["near"] - lo) / max(hi - lo, 1e-6), 0, 1); w = (o["width"][0] + (o["width"][1] - o["width"][0]) * q) * np.where(c["outer"], o["outer"], 1.0)
            add(o["layer"], "contour", c["points"], gauss(w[None], 6)[0] if len(w) > 20 else w, o["alpha"])
    return out


def hair_shade(sc: Scene):
    """머리카락 밑 두피의 그늘: 색은 어두워도 눈·입이 아님."""
    return gauss(sc.hairmask.astype(float), 6.0) > 0.02


def layers(opt: dict) -> list[str]:
    """쓸 레이어들 (아래부터)."""
    out = []
    for k in ("tone", "hatch", "crease", "contour", "border", "hair"):
        if opt[k] and opt[k]["layer"] not in out:
            out.append(opt[k]["layer"])
    return out
