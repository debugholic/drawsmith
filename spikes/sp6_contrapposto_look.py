"""SP-6 생김새 스파이크: 콘트라포스토 1장.

목적: SDF 덩어리 + 가림 외곽선 + 강약 있는 선으로 그렸을 때
시제품(sheet09 1번)보다 그림처럼 보이는지 눈으로 확인한다. 엔진 코드가 아니다.

좌표: 인물 기준. +x = 인물의 왼쪽, y=0 = 지면, 단위 = 머리 길이.
오른발(-x)이 지지발, 왼발(+x)이 자유발.
"""
import sys, os, time, json
import numpy as np
from PIL import Image

T0 = time.time()
D = np.radians
def V(*a): return np.array(a, float)
def unit(v): return v / np.linalg.norm(v)
def rz(a): c, s = np.cos(a), np.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])
def ry(a): c, s = np.cos(a), np.sin(a); return np.array([[c, 0, s], [0, 1., 0], [-s, 0, c]])
def rx(a): c, s = np.cos(a), np.sin(a); return np.array([[1., 0, 0], [0, c, -s], [0, s, c]])

class Frame:
    def __init__(s, pos, R): s.p = np.asarray(pos, float); s.R = R
    def __call__(s, *local): return s.p + s.R @ V(*local)

# ---------------------------------------------------------------- SDF
def ellipsoid(c, r, R=np.eye(3)):
    c = np.asarray(c, float); r = np.asarray(r, float)
    def f(p):
        q = (p - c) @ R
        k0 = np.linalg.norm(q / r, axis=1); k1 = np.linalg.norm(q / (r * r), axis=1)
        return k0 * (k0 - 1) / np.maximum(k1, 1e-9)
    f.bounds = [(c, r.max())]; return f

def cone(a, b, ra, rb):
    a = np.asarray(a, float); b = np.asarray(b, float); ba = b - a; bb = ba @ ba
    def f(p):
        pa = p - a; h = np.clip((pa @ ba) / bb, 0, 1)
        return np.linalg.norm(pa - h[:, None] * ba, axis=1) - (ra + (rb - ra) * h)
    f.bounds = [(a, ra), (b, rb)]; return f

def smin(d1, d2, k):
    if k <= 0: return np.minimum(d1, d2)
    h = np.clip(0.5 + 0.5 * (d2 - d1) / k, 0, 1)
    return d2 * (1 - h) + d1 * h - k * h * (1 - h)

class Group:
    def __init__(s, name, items): s.name = name; s.items = items
    def sdf(s, p):
        d = None
        for f, k in s.items:
            di = f(p); d = di if d is None else smin(d, di, k)
        return d
    def spheres(s): return [b for f, _ in s.items for b in f.bounds]

# ---------------------------------------------------------------- pose
def catmull(pts, n=400):
    P = np.asarray(pts, float); P = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]]); out = []
    per = n // (len(P) - 3)
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1:i + 3]
        for t in np.linspace(0, 1, per, endpoint=False):
            out.append(0.5 * (2 * p1 + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    out.append(P[-2]); return np.array(out)

def ik2(root, target, l1, l2, pole):
    v = target - root; d = min(np.linalg.norm(v), (l1 + l2) * 0.9995); u = unit(v)
    a = (l1 * l1 + d * d - l2 * l2) / (2 * d); h = np.sqrt(max(l1 * l1 - a * a, 0))
    w = unit(pole - (pole @ u) * u)
    return root + u * a + w * h, root + u * d

def foot(ank, yaw, pitch):
    R = ry(yaw) @ rx(pitch)
    return dict(R=R, heel=ank + R @ V(0, -0.20, -0.13), ball=ank + R @ V(0, -0.24, 0.72), toe=ank + R @ V(0, -0.26, 0.92))

def build_pose():
    info = {}
    # 1) 동세선을 먼저 긋는다. 지지다리(-x) 쪽 골반이 튀어나오고, 몸통은 반대로 휘는 S자.
    gesture = np.array([(0.10, 7.45), (-0.02, 6.22), (0.10, 5.35), (0.15, 4.62),
                        (-0.16, 3.92), (-0.52, 3.05), (-0.40, 1.95), (-0.14, 0.33)])
    curve = catmull(gesture)
    def tilt_at(y):
        i = np.argmin(np.abs(curve[:, 1] - y))
        t = curve[max(i - 3, 0)] - curve[min(i + 3, len(curve) - 1)]
        return np.arctan2(t[0], t[1])
    # 2) 동세선에 흉곽과 골반을 매단다. 둘은 서로 반대로 기운다.
    chest_tilt = tilt_at(5.35)
    pelvis_tilt = D(7.5)                       # 지지 쪽(-x) 골반이 올라감
    chest = Frame(V(0.10, 5.35, 0.0), ry(D(-6)) @ rz(D(7.5)))   # 지지 쪽(-x) 어깨가 내려감: 골반과 반대
    pelvis = Frame(V(-0.16, 3.92, 0.0), ry(D(7)) @ rz(-pelvis_tilt))
    neck_base = V(-0.02, 6.10, -0.04)
    head = Frame(V(0.03, 6.98, 0.02), ry(D(12)) @ rz(D(-5)) @ rx(D(4)))

    # 3) 지면부터: 지지발을 놓고 지지다리가 거의 펴지도록 골반 높이를 맞춘다.
    L_TH, L_SH = 1.82, 1.66
    hipR_l, hipL_l = V(-0.40, -0.14, 0.03), V(0.40, -0.14, 0.03)
    ankR = V(-0.14, 0.33, 0.0)
    for _ in range(30):
        pelvis.p[1] += (L_TH + L_SH) * 0.992 - np.linalg.norm(pelvis(*hipR_l) - ankR)
    hipR, hipL = pelvis(*hipR_l), pelvis(*hipL_l)
    kneeR, ankR = ik2(hipR, ankR, L_TH, L_SH, V(0, 0, 1))
    # 자유다리: 발을 바깥 앞쪽에 가볍게 놓고 뒤꿈치만 살짝 든다 -> 무릎이 조금 안쪽으로 풀림
    yawL, pitchL = D(20), D(4)
    ballL = V(0.85, 0.10, 1.00)
    ankL = ballL - (ry(yawL) @ rx(pitchL)) @ V(0, -0.24, 0.72)
    kneeL, ankL = ik2(hipL, ankL, L_TH, L_SH, V(-0.35, 0, 1))
    footR, footL = foot(ankR, D(-14), 0.0), foot(ankL, yawL, pitchL)

    # 팔
    L_UA, L_FA = 1.42, 1.18
    shR, shL = chest(-0.86, 0.62, -0.06), chest(0.86, 0.62, -0.06)
    elR, wrR = ik2(shR, shR + V(-0.30, -2.52, 0.18), L_UA, L_FA, V(-0.2, 0, -1))   # 힘 뺀 오른팔
    elL, wrL = ik2(shL, pelvis(0.74, 0.40, 0.10), L_UA, L_FA, V(1, 0, -0.45))     # 골반에 얹은 왼손

    J = dict(chest=chest, pelvis=pelvis, head=head, neck_base=neck_base, hipR=hipR, hipL=hipL,
             kneeR=kneeR, kneeL=kneeL, ankR=ankR, ankL=ankL, footR=footR, footL=footL,
             shR=shR, shL=shL, elR=elR, elL=elL, wrR=wrR, wrL=wrL)
    bend = lambda a, b, c: float(np.degrees(np.arccos(np.clip(unit(b - a) @ unit(c - b), -1, 1))))
    info.update(
        shoulder_line_deg=round(float(np.degrees(np.arctan2(shL[1] - shR[1], shL[0] - shR[0]))), 1),
        hip_line_deg=round(float(np.degrees(np.arctan2(hipL[1] - hipR[1], hipL[0] - hipR[0]))), 1),
        support_knee_bend_deg=round(bend(hipR, kneeR, ankR), 1),
        free_knee_bend_deg=round(bend(hipL, kneeL, ankL), 1),
        neck_pit_x=round(float(neck_base[0]), 2), support_ankle_x=round(float(ankR[0]), 2))
    return J, curve, info

def build_groups(J):
    C, P, Hd = J["chest"], J["pelvis"], J["head"]
    g = [Group("head", [
        (ellipsoid(Hd(0, 0.10, -0.03), (0.36, 0.43, 0.44), Hd.R), 0),
        (ellipsoid(Hd(0, -0.20, 0.09), (0.26, 0.30, 0.30), Hd.R), 0.12),
        (ellipsoid(Hd(0, -0.36, 0.14), (0.15, 0.13, 0.15), Hd.R), 0.08),
        (cone(J["neck_base"], Hd(0, -0.30, -0.06), 0.21, 0.17), 0.10)])]
    g.append(Group("torso", [
        (ellipsoid(C(0, 0.00, 0.0), (0.66, 0.80, 0.50), C.R), 0),
        (ellipsoid(C(0, 0.52, -0.02), (0.92, 0.26, 0.40), C.R), 0.22),
        (ellipsoid(C(-0.26, 0.30, 0.20), (0.36, 0.26, 0.20), C.R), 0.14),
        (ellipsoid(C(0.26, 0.30, 0.20), (0.36, 0.26, 0.20), C.R), 0.14),
        (cone(J["neck_base"], C(-0.80, 0.66, -0.08), 0.14, 0.12), 0.16),
        (cone(J["neck_base"], C(0.80, 0.66, -0.08), 0.14, 0.12), 0.16),
        (ellipsoid((C.p + P.p) / 2 + V(0.03, 0.05, 0.02), (0.52, 0.55, 0.38), (C.R + P.R) / 2), 0.30),
        (ellipsoid(P(0, 0.05, 0.0), (0.70, 0.42, 0.46), P.R), 0.26),
        (ellipsoid(P(-0.42, -0.12, -0.18), (0.36, 0.40, 0.36), P.R), 0.14),
        (ellipsoid(P(0.42, -0.12, -0.18), (0.36, 0.40, 0.36), P.R), 0.14),
        (ellipsoid(J["shR"] + V(-0.06, 0, 0), (0.24, 0.26, 0.24)), 0.12),
        (ellipsoid(J["shL"] + V(0.06, 0, 0), (0.24, 0.26, 0.24)), 0.12)]))
    for s, side in ((-1, "R"), (1, "L")):
        sh, el, wr = J["sh" + side], J["el" + side], J["wr" + side]
        ua, fa = el - sh, wr - el
        g.append(Group("arm" + side, [
            (cone(sh + 0.08 * ua, el, 0.165, 0.12), 0),
            (ellipsoid(sh + 0.45 * ua + V(0, 0, 0.06), (0.15, 0.36, 0.15)), 0.10),
            (cone(el, wr, 0.13, 0.075), 0.06),
            (cone(el + 0.05 * fa + V(s * 0.04, 0, 0.02), el + 0.45 * fa, 0.14, 0.09), 0.08)]))
        if side == "R":
            hd = unit(fa); ref = V(0, 0, 1)
        else:
            hd = unit(J["pelvis"](0.55, -0.05, 0.55) - wr); ref = V(0, 1, 0)
        a0 = unit(np.cross(hd, ref)); Rh = np.column_stack([a0, hd, unit(np.cross(a0, hd))])
        tip = wr + hd * 0.60
        g.append(Group("hand" + side, [
            (ellipsoid((wr + tip) / 2, (0.15, 0.30, 0.07), Rh), 0),
            (cone(wr + hd * 0.05, wr + hd * 0.20 + Rh[:, 0] * (-s) * 0.22, 0.055, 0.045), 0.04)]))
    for s, side in ((-1, "R"), (1, "L")):
        hip, kn, an, ft = J["hip" + side], J["knee" + side], J["ank" + side], J["foot" + side]
        th, sh = kn - hip, an - kn
        g.append(Group("leg" + side, [
            (cone(hip, kn, 0.30, 0.17), 0),
            (ellipsoid(hip + 0.35 * th + V(s * 0.13, 0, 0.02), (0.17, 0.52, 0.22)), 0.14),
            (ellipsoid(hip + 0.78 * th + V(-s * 0.10, 0, 0.06), (0.14, 0.25, 0.15)), 0.10),
            (ellipsoid(kn + V(0, 0, 0.06), (0.15, 0.17, 0.14)), 0.08),
            (cone(kn, an, 0.155, 0.085), 0.06),
            (ellipsoid(kn + 0.28 * sh + V(s * 0.06, 0, -0.08), (0.13, 0.40, 0.15)), 0.10),
            (ellipsoid(kn + 0.36 * sh + V(-s * 0.07, 0, -0.07), (0.13, 0.40, 0.15)), 0.10)]))
        g.append(Group("foot" + side, [
            (ellipsoid(ft["heel"], (0.10, 0.12, 0.13), ft["R"]), 0),
            (cone(ft["heel"], ft["ball"], 0.11, 0.085), 0.08),
            (cone(an + ft["R"] @ V(0, -0.05, 0.05), ft["ball"] + ft["R"] @ V(0, 0.03, 0), 0.10, 0.06), 0.08),
            (cone(ft["ball"], ft["toe"], 0.075, 0.05), 0.04),
            (ellipsoid(an, (0.085, 0.10, 0.08)), 0.05)]))
    return g

# ---------------------------------------------------------------- camera / march
PX = 0.0068
X0, X1, Y0, Y1 = -2.55, 2.55, -0.35, 7.85
W, H = int((X1 - X0) / PX), int((Y1 - Y0) / PX)
YAW = D(18)   # 살짝 3/4
F = V(-np.sin(YAW), 0, -np.cos(YAW)); RT = V(np.cos(YAW), 0, -np.sin(YAW)); UP = V(0, 1, 0)

def to_screen(p): return ((p @ RT) - X0) / PX, (Y1 - (p @ UP)) / PX

def march(group):
    sph = group.spheres()
    u = [c @ RT for c, _ in sph]; v = [c @ UP for c, _ in sph]; t = [c @ F + 10 for c, _ in sph]; r = [rr for _, rr in sph]
    c0 = max(int((min(a - b for a, b in zip(u, r)) - X0) / PX) - 3, 0); c1 = min(int((max(a + b for a, b in zip(u, r)) - X0) / PX) + 4, W)
    r0 = max(int((Y1 - max(a + b for a, b in zip(v, r))) / PX) - 3, 0); r1 = min(int((Y1 - min(a - b for a, b in zip(v, r))) / PX) + 4, H)
    tmin = min(a - b for a, b in zip(t, r)) - 0.05; tmax = max(a + b for a, b in zip(t, r)) + 0.05
    rr_, cc_ = np.mgrid[r0:r1, c0:c1]; uu = X0 + cc_.ravel() * PX; vv = Y1 - rr_.ravel() * PX
    O = RT[None] * uu[:, None] + UP[None] * vv[:, None] - F[None] * 10
    tt = np.full(len(uu), tmin); act = np.arange(len(uu)); hit = np.zeros(len(uu), bool)
    for _ in range(160):
        if len(act) == 0: break
        d = group.sdf(O[act] + F[None] * tt[act, None])
        hn = d < 0.0015; hit[act[hn]] = True
        tt[act] += np.where(hn, 0, d * 0.8)
        act = act[(~hn) & (tt[act] < tmax)]
    depth = np.full((H, W), np.inf)
    depth[r0:r1, c0:c1] = np.where(hit, tt, np.inf).reshape(r1 - r0, c1 - c0)
    return depth

# ---------------------------------------------------------------- contours
def blur(a, s=1.0):
    k = np.exp(-0.5 * (np.arange(-3, 4) / s) ** 2); k /= k.sum(); out = a.astype(float)
    for ax in (0, 1):
        acc = np.zeros_like(out)
        for i, w in zip(range(-3, 4), k): acc += w * np.roll(out, i, axis=ax)
        out = acc
    return out

def march_squares(Fm, level=0.5):
    b = Fm > level
    def pt(e):
        kind, i, j = e
        if kind == 'h': a, c = Fm[i, j], Fm[i, j + 1]; return (j + (level - a) / (c - a), i)
        a, c = Fm[i, j], Fm[i + 1, j]; return (j, i + (level - a) / (c - a))
    adj = {}
    def link(e1, e2): adj.setdefault(e1, []).append(e2); adj.setdefault(e2, []).append(e1)
    cells = np.argwhere(b[:-1, :-1] ^ b[:-1, 1:] | b[:-1, :-1] ^ b[1:, :-1] | b[1:, 1:] ^ b[:-1, 1:])
    for i, j in cells:
        tl, tr, br, bl = b[i, j], b[i, j + 1], b[i + 1, j + 1], b[i + 1, j]
        top, bot, lef, rig = ('h', i, j), ('h', i + 1, j), ('v', i, j), ('v', i, j + 1)
        cut = [e for e, f in ((top, tl != tr), (rig, tr != br), (bot, br != bl), (lef, bl != tl)) if f]
        if len(cut) == 2: link(*cut)
        elif len(cut) == 4:
            if (Fm[i:i + 2, j:j + 2].mean() > level) == bool(tl): link(top, rig); link(lef, bot)
            else: link(top, lef); link(rig, bot)
    loops, seen = [], set()
    for e0 in adj:
        if e0 in seen: continue
        loop = [e0]; seen.add(e0); prev, cur = None, e0
        while True:
            nxt = [q for q in adj[cur] if q != prev and q not in seen]
            if not nxt: break
            prev, cur = cur, nxt[0]; seen.add(cur); loop.append(cur)
        if len(loop) > 12: loops.append(np.array([pt(e) for e in loop], float))
    return loops

def smooth_closed(P, w=3):
    return sum(np.roll(P, i, axis=0) for i in range(-w, w + 1)) / (2 * w + 1)

def clean_runs(kind, min_len=5):
    """닫힌 고리의 짧은 깜빡임 구간을 이웃 값으로 덮는다."""
    k = kind.copy(); n = len(k)
    for _ in range(3):
        if (k == k[0]).all(): break
        start = int(np.argmax(k != np.roll(k, 1))); order = np.roll(np.arange(n), -start); kk = k[order]
        cuts = list(np.flatnonzero(kk != np.roll(kk, 1))) + [n]
        for a, b in zip(cuts[:-1], cuts[1:]):
            if b - a < min_len: kk[a:b] = kk[a - 1]
        k[order] = kk
    return k

# ---------------------------------------------------------------- ink
S = 3
class Ink:
    def __init__(s): s.a = np.zeros((H * S, W * S), np.float32)
    def stroke(s, P, wid, alpha, opacity=1.0):
        if len(P) < 2: return
        seg = np.linalg.norm(np.diff(P, axis=0), axis=1); L = np.concatenate([[0], np.cumsum(seg)])
        if L[-1] < 1e-6: return
        ss = np.linspace(0, L[-1], max(int(L[-1] / 0.3), 2))
        x = np.interp(ss, L, P[:, 0]) * S; y = np.interp(ss, L, P[:, 1]) * S
        w = np.interp(ss, L, wid) * S / 2; al = np.interp(ss, L, alpha)
        pad = int(w.max()) + 3
        x0, y0 = max(int(x.min()) - pad, 0), max(int(y.min()) - pad, 0)
        x1, y1 = min(int(x.max()) + pad, W * S), min(int(y.max()) + pad, H * S)
        if x1 <= x0 or y1 <= y0: return
        loc = np.zeros((y1 - y0, x1 - x0), np.float32)
        for xi, yi, wi, ai in zip(x, y, w, al):
            r = int(wi) + 2; cx, cy = int(xi), int(yi)
            a0, a1 = max(cy - r, y0), min(cy + r + 1, y1); b0, b1 = max(cx - r, x0), min(cx + r + 1, x1)
            if a1 <= a0 or b1 <= b0: continue
            yy, xx = np.mgrid[a0:a1, b0:b1]
            cov = np.clip(wi - np.hypot(xx - xi, yy - yi) + 0.5, 0, 1) * ai
            sl = loc[a0 - y0:a1 - y0, b0 - x0:b1 - x0]; np.maximum(sl, cov, out=sl)
        g = s.a[y0:y1, x0:x1]; g[:] = 1 - (1 - g) * (1 - loc * opacity)
    def final(s): return s.a.reshape(H, S, W, S).mean(axis=(1, 3))

def smooth_noise(rng, n, scale, amp):
    k = max(int(n / max(scale, 1)) + 3, 3)
    return np.interp(np.linspace(0, k - 1, n), np.arange(k), rng.normal(0, 1, k)) * amp

def samp(a, x, y):
    return a[np.clip(np.round(y).astype(int), 0, H - 1), np.clip(np.round(x).astype(int), 0, W - 1)]

def main(out_path):
    J, curve, info = build_pose()
    groups = build_groups(J)
    t = time.time(); depths = np.stack([march(g) for g in groups]); t_march = time.time() - t
    zfront = depths.min(0); front = np.where(np.isfinite(zfront), depths.argmin(0), -1)
    zf = zfront[np.isfinite(zfront)]; znear, zfar = np.percentile(zf, 2), np.percentile(zf, 98)
    ink = Ink(); L2 = unit(V(-1.0, -1.3, 0))[:2]   # 빛: 화면 왼쪽 위

    # 0) 동세선 먼저, 아주 연하게
    gx, gy = to_screen(np.column_stack([curve, np.zeros(len(curve))])); n = len(gx)
    s_ = np.linspace(0, 1, n); tw = np.minimum(s_ / 0.1, 1) * np.minimum((1 - s_) / 0.1, 1)
    ink.stroke(np.column_stack([gx, gy]), 1.3 * (0.3 + 0.7 * tw), np.ones(n), 0.20)
    for a, b in ((J["shR"], J["shL"]), (J["hipR"], J["hipL"])):
        d = b - a; a2, b2 = a - 0.25 * d + V(0, 0, 0.4), b + 0.25 * d + V(0, 0, 0.4)
        xa, ya = to_screen(np.array([a2, b2])); ink.stroke(np.column_stack([xa, ya]), np.array([0.6, 1.0]), np.ones(2), 0.16)

    nstrokes = 0
    for gi, g in enumerate(groups):
        dg = depths[gi]; Fm = blur(np.isfinite(dg).astype(float), 1.0); gyy, gxx = np.gradient(Fm)
        for loop in march_squares(Fm):
            P = smooth_closed(loop, 3); n = len(P)
            nx, ny = -samp(gxx, P[:, 0], P[:, 1]), -samp(gyy, P[:, 0], P[:, 1])
            nl = np.hypot(nx, ny) + 1e-9; nx, ny = nx / nl, ny / nl; N = np.column_stack([nx, ny])
            qi, qo = P - 2.5 * N, P + 2.5 * N
            fi, fo = samp(front, qi[:, 0], qi[:, 1]), samp(front, qo[:, 0], qo[:, 1])
            zi, zo = samp(dg, qi[:, 0], qi[:, 1]), samp(zfront, qo[:, 0], qo[:, 1])
            vis = (fi == gi) & ((fo == -1) | (zo - zi > 0.10))           # 외곽선 + 겹침선(앞 덩어리)
            crease = (fi == gi) & (fo != -1) & (fo != gi) & (np.abs(zo - zi) <= 0.10)
            kind = clean_runs(np.where(vis, 1, np.where(crease, 2, 0)))
            if (kind == kind[0]).all(): runs = [(kind[0], np.arange(n))]
            else:
                start = int(np.argmax(kind != np.roll(kind, 1))); order = np.roll(np.arange(n), -start); kk = kind[order]
                cuts = list(np.flatnonzero(kk != np.roll(kk, 1))) + [n]
                runs = [(kk[a], order[a:b]) for a, b in zip(cuts[:-1], cuts[1:])]
            for k, ids in runs:
                if k == 0 or len(ids) < 6 or (k == 2 and len(ids) < 30): continue
                Lmax = 260 if k == 1 else 120
                for s0 in range(0, len(ids), Lmax):
                    pc = ids[max(s0 - 6, 0):min(s0 + Lmax + 6, len(ids))]; m_ = len(pc)
                    if m_ < 6: continue
                    nstrokes += 1
                    rng = np.random.default_rng([20261210, gi, int(pc[0]), m_])   # 선 ID에서 난수
                    shade = np.clip(-(nx[pc] * L2[0] + ny[pc] * L2[1]), 0, 1)
                    zn = np.clip((zi[pc] - znear) / (zfar - znear + 1e-9), 0, 1)
                    over = (fo[pc] != -1).astype(float)
                    s_ = np.linspace(0, 1, m_)
                    ta = 0.04 if kind[(pc[0] - 1) % n] == 0 else 0.16   # 가려져 끊기는 끝은 뭉툭하게(T자)
                    tb = 0.04 if kind[(pc[-1] + 1) % n] == 0 else 0.16
                    taper = np.clip(s_ / ta, 0, 1) ** 0.7 * np.clip((1 - s_) / tb, 0, 1) ** 0.7
                    press = 1 + smooth_noise(rng, m_, 60, 0.13)
                    if k == 1:
                        wid = 1.55 * (0.55 + 0.95 * shade) * (1.2 - 0.45 * zn) * (1 + 0.25 * over) * press * (0.25 + 0.75 * taper)
                        alpha = (0.95 - 0.30 * zn) * (0.55 + 0.45 * taper); op = 1.0
                    else:
                        wid = 0.9 * press * (0.2 + 0.8 * np.sin(np.pi * s_) ** 0.8); alpha = np.full(m_, 0.8); op = 0.45
                    Q = P[pc] + N[pc] * smooth_noise(rng, m_, 40, 0.45)[:, None]
                    ink.stroke(Q, wid, alpha, op)
                    if k == 1 and m_ > 40 and rng.random() < 0.45:   # 탐색선
                        a0, a1 = int(rng.uniform(0, 0.3) * m_), int(rng.uniform(0.6, 1.0) * m_)
                        off = rng.uniform(1.6, 3.2) * rng.choice([-1, 1])
                        G = P[pc][a0:a1] + N[pc][a0:a1] * (off + smooth_noise(rng, a1 - a0, 30, 0.8))[:, None]
                        sg = np.linspace(0, 1, a1 - a0)
                        ink.stroke(G, 0.75 * np.sin(np.pi * sg) ** 0.6 + 0.1, np.ones(a1 - a0), 0.22)
    # 바닥 그림자 한 획 (지지발 아래)
    for ft, wgt in ((J["footR"], 1.0), (J["footL"], 0.45)):
        c = (ft["heel"] + ft["ball"]) / 2; xs, ys = to_screen(np.array([c - V(0.55, 0, 0), c + V(0.55, 0, 0)]))
        ys = ys + 0.10 / PX * 0.3
        xx = np.linspace(xs[0], xs[1], 60); yy = np.full(60, ys.mean() + 0.06 / PX) + np.sin(np.linspace(0, np.pi, 60)) * 2
        ink.stroke(np.column_stack([xx, yy]), 1.1 * np.sin(np.linspace(0, np.pi, 60)) ** 0.7 * wgt + 0.05, np.ones(60), 0.35 * wgt)

    A = ink.final()
    rngp = np.random.default_rng(7)
    paper = np.array([247, 244, 236], float)[None, None] + rngp.normal(0, 1.6, (H, W, 1))
    img = paper * (1 - A[..., None]) + np.array([38, 34, 33], float)[None, None] * A[..., None]
    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(out_path)
    np.save(out_path.replace('.png', '_ink.npy'), A.astype(np.float32))
    info.update(render_s=round(time.time() - T0, 2), march_s=round(t_march, 2), strokes=nstrokes, size=[W, H])
    return info

if __name__ == "__main__":
    o = sys.argv[1] if len(sys.argv) > 1 else "out/spikes/sp6_contrapposto.png"
    os.makedirs(os.path.dirname(o), exist_ok=True)
    print(json.dumps(main(o), ensure_ascii=False))
