"""SP-7 생김새 스파이크: 투영 관절 + 2D 덩어리 + 폴리곤 가림 (ARCHITECTURE D-01·D-08 B안).

질문: 3D는 관절과 시점만 쓰고, 덩어리는 부위별 2D 윤곽 도형으로 그려도
단축, 몸통 연결, T자 교차가 읽히는가. SP-6(3D SDF + 광선 행진)과 같은 자세로 비교한다.
엔진 코드가 아니다.

- 자세, 카메라, 선 그리기는 SP-6을 그대로 쓴다. 비교 조건을 맞추려는 것이다.
- 어깨만 새 기준으로 바꾼다: 관절 간격 1.8H, 바깥 실루엣 약 2.1H (ANSUR II 남성
  견봉 사이 1.78H, 삼각근 바깥 2.18H를 키/7.5로 환산).
- 광선 행진, 마칭 스퀘어, 래스터 깊이 버퍼를 쓰지 않는다. 윤곽은 도형에서 바로 나오고,
  가림은 윤곽 점을 앞 덩어리 폴리곤에 넣어 보는 검사(numpy)로 정한다.

좌표: 인물 기준. +x = 인물의 왼쪽, y=0 = 지면, 단위 = 머리 길이(H).
"""
import sys, os, time, json
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sp6_contrapposto_look as s6

T0 = time.time()
V, D, unit, PX, W, H = s6.V, s6.D, s6.unit, s6.PX, s6.W, s6.H
RT, UP, F = s6.RT, s6.UP, s6.F            # 화면 오른쪽, 위, 시선(멀어지는 쪽). 깊이 = p @ F, 작을수록 앞

SHOULDER_HALF = 0.90                      # 어깨 관절 x 반폭 (흉곽 좌표). 관절 간격 1.8H


# ---------------------------------------------------------------- 투영
def proj(p):
    """3D 점(…,3) → 화면 픽셀 (…,2), 깊이 (…)"""
    p = np.asarray(p, float)
    x, y = s6.to_screen(p)
    return np.stack([x, y], -1), p @ F

def off2(c):
    """3D 변위 → 화면 픽셀 변위 (y는 아래로)."""
    return np.stack([c @ RT, -(c @ UP)], -1) / PX


# ---------------------------------------------------------------- 2D 덩어리
NT = 72
TH = np.linspace(0, 2 * np.pi, NT, endpoint=False)

class Tube:
    """곡선 축 위의 덩어리. 단면은 앞·뒤·바깥·안 굵기를 가진 비대칭 타원.

    시점마다 단면을 화면 법선 방향으로 투영해 가장 튀어나온 점을 윤곽 좌우로 쓴다.
    그래서 보이는 두 굵기가 시점에 따라 자동으로 골라진다 (D-01 굵기 단면 표).
    """
    def __init__(s, name, group, axis, fwd, out, table, n=56):
        s.name, s.group = name, group
        A = np.asarray(axis, float)
        if len(A) == 2:
            A = A[0] + np.linspace(0, 1, n)[:, None] * (A[1] - A[0])
        else:                                    # 2차 베지어 제어점 3개
            t = np.linspace(0, 1, n)[:, None]
            A = (1 - t) ** 2 * A[0] + 2 * (1 - t) * t * A[1] + t ** 2 * A[2]
        s.A = A; m = len(A); s.s = np.linspace(0, 1, m)
        T = np.gradient(A, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True)
        fwd = np.broadcast_to(np.asarray(fwd, float), (m, 3)); out = np.broadcast_to(np.asarray(out, float), (m, 3))
        f = fwd - (fwd * T).sum(1, keepdims=True) * T; f /= np.linalg.norm(f, axis=1, keepdims=True)
        l = np.cross(T, f); l *= np.sign((l * out).sum(1, keepdims=True) + 1e-12)
        tb = np.asarray(table, float)
        R = np.stack([np.interp(s.s, tb[:, 0], tb[:, k]) for k in range(1, 5)], 1)   # front back out in
        c, sn = np.cos(TH), np.sin(TH)
        rl = np.where(c[None] > 0, R[:, 2:3], R[:, 3:4]); rf = np.where(sn[None] > 0, R[:, 0:1], R[:, 1:2])
        s.ring = (rl * c)[..., None] * l[:, None] + (rf * sn)[..., None] * f[:, None]   # (m, NT, 3)
        s.a2, s.az = proj(A)
        s.rcam = (s.ring @ (-F)).max(1)          # 카메라 쪽 굵기
        s._outline()

    def _outline(s):
        a2 = s.a2; t2 = np.gradient(a2, axis=0); tl = np.linalg.norm(t2, axis=1, keepdims=True)
        t2 = np.where(tl > 1e-6, t2 / np.maximum(tl, 1e-9), np.array([0.0, 1.0]))
        n2 = np.stack([-t2[:, 1], t2[:, 0]], 1)
        o2 = off2(s.ring)                                       # (m, NT, 2)
        dz = s.ring @ F                                         # (m, NT)
        kr = (o2 * n2[:, None]).sum(-1).argmax(1); kl = (-(o2 * n2[:, None])).sum(-1).argmax(1)
        idx = np.arange(len(a2))
        right, left = a2 + o2[idx, kr], a2 + o2[idx, kl]
        zr, zl = s.az + dz[idx, kr], s.az + dz[idx, kl]

        def cap(i, a, b, sign):
            """단면 i의 투영 고리에서 a → b 호 중 축 바깥(sign) 쪽을 고른다."""
            fw = [(a + k) % NT for k in range((b - a) % NT + 1)]
            bw = [(a - k) % NT for k in range((a - b) % NT + 1)]
            pick = max((fw, bw), key=lambda r: sign * (o2[i, r] @ t2[i]).mean())
            return s.a2[i] + o2[i, pick], s.az[i] + dz[i, pick]
        ce, cze = cap(-1, kr[-1], kl[-1], +1)
        cs, czs = cap(0, kl[0], kr[0], -1)
        s.poly = np.vstack([right, ce, left[::-1], cs])
        s.pz = np.concatenate([zr, cze, zl[::-1], czs])

    def front_depth(s, q):
        """화면 점 q에서 이 덩어리 앞면 깊이 (가장 가까운 축 단면 기준 근사)."""
        d = ((q[:, None] - s.a2[None]) ** 2).sum(-1); i = d.argmin(1)
        return s.az[i] - s.rcam[i]


class Ellipsoid:
    """머리뼈처럼 거의 공 모양인 덩어리. 투영 윤곽과 앞면 깊이를 정확히 계산한다."""
    def __init__(s, name, group, c, r, R):
        s.name, s.group = name, group
        c = np.asarray(c, float); M = R @ np.diag(r)
        P = np.stack([RT, -UP]) / PX                             # 3D → 화면 픽셀
        L = np.linalg.cholesky(P @ M @ M.T @ P.T)
        c2, cz = proj(c)
        s.poly = c2 + (L @ np.stack([np.cos(TH), np.sin(TH)])).T
        s.pz = np.full(NT, cz); s.c, s.Mi = c, np.linalg.inv(M)

    def front_depth(s, q):
        o = RT[None] * (q[:, 0:1] * PX + s6.X0) + UP[None] * (s6.Y1 - q[:, 1:2] * PX)
        a, b = (F @ s.Mi.T) , (o - s.c) @ s.Mi.T                # 단위구 좌표에서 o + tF
        A = a @ a; B = 2 * b @ a; C = (b * b).sum(1) - 1
        disc = B * B - 4 * A * C
        return np.where(disc >= 0, (-B - np.sqrt(np.maximum(disc, 0))) / (2 * A), np.inf)


def inside(pts, poly):
    """홀짝 규칙 점-다각형 포함 검사. pts (N,2), poly (M,2)."""
    x, y = pts[:, 0:1], pts[:, 1:2]
    x0, y0 = poly[:, 0][None], poly[:, 1][None]
    x1, y1 = np.roll(poly[:, 0], -1)[None], np.roll(poly[:, 1], -1)[None]
    cross = ((y0 > y) != (y1 > y)) & (x < (x1 - x0) * (y - y0) / (y1 - y0 + 1e-12) + x0)
    return cross.sum(1) % 2 == 1


# ---------------------------------------------------------------- 자세와 덩어리
def build():
    J, curve, info = s6.build_pose()
    C, P, Hd = J["chest"], J["pelvis"], J["head"]
    # 어깨를 새 기준으로 옮기고 팔을 SP-6과 같은 목표로 다시 푼다.
    L_UA, L_FA = 1.42, 1.18
    J["shR"], J["shL"] = C(-SHOULDER_HALF, 0.62, -0.06), C(SHOULDER_HALF, 0.62, -0.06)
    J["elR"], J["wrR"] = s6.ik2(J["shR"], J["shR"] + V(-0.30, -2.52, 0.18), L_UA, L_FA, V(-0.2, 0, -1))
    J["elL"], J["wrL"] = s6.ik2(J["shL"], P(0.74, 0.40, 0.10), L_UA, L_FA, V(1, 0, -0.45))
    info["shoulder_line_deg"] = round(float(np.degrees(np.arctan2(J["shL"][1] - J["shR"][1], J["shL"][0] - J["shR"][0]))), 1)

    X, Y, Z = (lambda Fr: Fr.R[:, 0]), (lambda Fr: Fr.R[:, 1]), (lambda Fr: Fr.R[:, 2])
    m = []
    # 몸통: 골반 · 허리 · 흉곽. 허리는 골반 위쪽 축에서 흉곽 아래쪽 축으로 휘는 베지어라
    # 두 덩어리가 서로 반대로 기울면 허리가 그 차이만큼 휜다 (D-01 몸통 연결).
    m.append(Tube("pelvis", "torso", [P(0, -0.52, 0.02), P(0, 0.42, 0.0)], Z(P), X(P),
                  [(0, .28, .36, .50, .50), (.38, .40, .50, .70, .70), (.72, .38, .42, .66, .66), (1, .30, .32, .58, .58)]))
    w0, w1 = P(0, 0.22, 0.0), C(0, -0.48, 0.02)
    wc = 0.5 * ((w0 + Y(P) * 0.35) + (w1 - Y(C) * 0.35))
    m.append(Tube("waist", "torso", [w0, wc, w1], (Z(P) + Z(C)) / 2, (X(P) + X(C)) / 2,
                  [(0, .36, .36, .58, .58), (.5, .33, .33, .52, .52), (1, .38, .38, .58, .58)]))
    m.append(Tube("chest", "torso", [C(0, -0.62, 0.02), C(0, 0.60, -0.02)], Z(C), X(C),
                  [(0, .38, .40, .56, .56), (.3, .47, .47, .64, .64), (.6, .50, .48, .68, .68),
                   (.82, .46, .45, .66, .66), (1, .30, .34, .44, .44)]))
    m.append(Tube("neck", "torso", [J["neck_base"], Hd(0, -0.30, -0.06)], Z(C), X(C),
                  [(0, .17, .20, .20, .20), (1, .16, .17, .17, .17)]))
    for sgn, sd in ((-1, "R"), (1, "L")):
        sh = J["sh" + sd]
        g0 = C(sgn * 0.12, 0.70, -0.08); g2 = C(sgn * (SHOULDER_HALF - 0.08), 0.64, -0.06)
        m.append(Tube("girdle" + sd, "torso", [g0, (g0 + g2) / 2 + Y(C) * 0.05, g2], Z(C), Y(C),
                      [(0, .12, .18, .13, .08), (.6, .11, .14, .09, .08), (1, .10, .12, .08, .08)]))
    # 머리
    m.append(Ellipsoid("cranium", "head", Hd(0, 0.10, -0.03), (0.36, 0.43, 0.44), Hd.R))
    m.append(Tube("jaw", "head", [Hd(0, 0.02, 0.04), Hd(0, -0.40, 0.16)], Z(Hd), X(Hd),
                  [(0, .28, .22, .30, .30), (.6, .22, .14, .24, .24), (1, .08, .08, .11, .11)]))
    # 팔 (삼각근은 위팔 단면의 바깥 굵기로 넣는다. 관절 밖에 따로 붙이지 않는다)
    for sgn, sd in ((-1, "R"), (1, "L")):
        sh, el, wr = J["sh" + sd], J["el" + sd], J["wr" + sd]
        out = V(sgn, 0, 0); g = "arm" + sd
        m.append(Tube("upperarm" + sd, g, [sh, el], Z(C), out,
                      [(0, .17, .17, .17, .12), (.3, .16, .17, .15, .13), (.62, .15, .15, .12, .12), (1, .11, .12, .11, .10)]))
        m.append(Tube("forearm" + sd, g, [el, wr], Z(C), out,
                      [(0, .13, .12, .14, .12), (.3, .14, .13, .14, .13), (1, .075, .07, .085, .075)]))
        if sd == "R":
            hd, palm = unit(wr - el), V(sgn, 0, 0)
        else:
            hd, palm = unit(P(0.55, -0.05, 0.55) - wr), V(0, 1, 0)
        m.append(Tube("hand" + sd, g, [wr, wr + hd * 0.30, wr + hd * 0.62], palm, Z(C),
                      [(0, .05, .05, .11, .10), (.4, .06, .06, .15, .13), (1, .03, .03, .07, .06)]))
    # 다리 (발은 같은 묶음: 발목에서 이어 붙인다)
    for sgn, sd in ((-1, "R"), (1, "L")):
        hip, kn, an, ft = J["hip" + sd], J["knee" + sd], J["ank" + sd], J["foot" + sd]
        out = V(sgn, 0, 0); g = "leg" + sd
        m.append(Tube("thigh" + sd, g, [hip, kn], V(0, 0, 1), out,
                      [(0, .30, .32, .32, .26), (.3, .30, .30, .28, .26), (.7, .22, .22, .21, .20), (1, .16, .15, .15, .16)]))
        m.append(Tube("shin" + sd, g, [kn, an], V(0, 0, 1), out,
                      [(0, .16, .16, .15, .15), (.25, .14, .20, .15, .16), (.55, .12, .17, .13, .13), (1, .085, .08, .085, .085)]))
        up = ft["R"] @ V(0, 1, 0); heel = ft["heel"] + up * 0.10
        m.append(Tube("foot" + sd, g, [heel, an + ft["R"] @ V(0, -0.12, 0.40), ft["toe"] + up * 0.04], up, out,
                      [(0, .10, .10, .09, .09), (.35, .12, .06, .12, .12), (.75, .07, .05, .14, .14), (1, .04, .04, .10, .10)]))
    return J, curve, info, m


# ---------------------------------------------------------------- 가림
def resample(poly, z, step=0.8):
    P = np.vstack([poly, poly[:1]]); Z = np.concatenate([z, z[:1]])
    L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    ss = np.arange(0, L[-1], step)
    return np.stack([np.interp(ss, L, P[:, 0]), np.interp(ss, L, P[:, 1])], 1), np.interp(ss, L, Z)

def smooth_closed(P, w=3):
    return sum(np.roll(P, i, axis=0) for i in range(-w, w + 1)) / (2 * w + 1)

def classify(masses):
    """윤곽 점마다 0 = 가려짐, 1 = 보이는 선, 2 = 같은 묶음 안쪽 구조선."""
    out = []
    bbox = [(mm.poly.min(0), mm.poly.max(0)) for mm in masses]
    for i, mm in enumerate(masses):
        P, Z = resample(mm.poly, mm.pz); P = smooth_closed(P, 2)
        kind = np.ones(len(P), int)
        for j, ko in enumerate(masses):
            if j == i: continue
            lo, hi = bbox[j]
            near = np.flatnonzero((P[:, 0] > lo[0]) & (P[:, 0] < hi[0]) & (P[:, 1] > lo[1]) & (P[:, 1] < hi[1]))
            if len(near) == 0: continue
            inn = near[inside(P[near], ko.poly)]
            if len(inn) == 0: continue
            if ko.group == mm.group:
                kind[inn] = np.where(kind[inn] == 1, 2, kind[inn])
            else:
                hid = inn[ko.front_depth(P[inn]) < Z[inn] - 0.02]
                kind[hid] = 0
        out.append((mm, P, Z, s6.clean_runs(kind, 4)))
    return out


# ---------------------------------------------------------------- 그리기
def draw(J, curve, classified, out_path):
    ink = s6.Ink(); L2 = unit(V(-1.0, -1.3, 0))[:2]
    zall = np.concatenate([Z for _, _, Z, _ in classified]); znear, zfar = np.percentile(zall, 2), np.percentile(zall, 98)
    # 동세선과 어깨·골반 기울기선 (SP-6과 같게)
    g2, _ = proj(np.column_stack([curve, np.zeros(len(curve))])); n = len(g2)
    s_ = np.linspace(0, 1, n); tw = np.minimum(s_ / 0.1, 1) * np.minimum((1 - s_) / 0.1, 1)
    ink.stroke(g2, 1.3 * (0.3 + 0.7 * tw), np.ones(n), 0.20)
    for a, b in ((J["shR"], J["shL"]), (J["hipR"], J["hipL"])):
        d = b - a; ab, _ = proj(np.array([a - 0.25 * d + V(0, 0, 0.4), b + 0.25 * d + V(0, 0, 0.4)]))
        ink.stroke(ab, np.array([0.6, 1.0]), np.ones(2), 0.16)

    nstrokes = 0
    for mi, (mm, P, Z, kind) in enumerate(classified):
        n = len(P)
        T = np.roll(P, -2, 0) - np.roll(P, 2, 0); T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-9
        Nn = np.stack([T[:, 1], -T[:, 0]], 1)
        area = 0.5 * np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1])
        if area > 0: Nn = -Nn                                   # 바깥쪽 법선
        if (kind == kind[0]).all(): runs = [(kind[0], np.arange(n))]
        else:
            st = int(np.argmax(kind != np.roll(kind, 1))); order = np.roll(np.arange(n), -st); kk = kind[order]
            cuts = list(np.flatnonzero(kk != np.roll(kk, 1))) + [n]
            runs = [(kk[a], order[a:b]) for a, b in zip(cuts[:-1], cuts[1:])]
        for k, ids in runs:
            if k == 0 or len(ids) < 6 or (k == 2 and len(ids) < 24): continue
            Lmax = 300 if k == 1 else 140
            for s0 in range(0, len(ids), Lmax):
                pc = ids[max(s0 - 6, 0):min(s0 + Lmax + 6, len(ids))]; m_ = len(pc)
                if m_ < 6: continue
                nstrokes += 1
                rng = np.random.default_rng([20261211, mi, int(pc[0]), m_])
                shade = np.clip(-(Nn[pc] @ L2), 0, 1)
                zn = np.clip((Z[pc] - znear) / (zfar - znear + 1e-9), 0, 1)
                s_ = np.linspace(0, 1, m_)
                # 가려져 끊기는 끝(T자)은 살짝 가늘게, 자연스러운 끝은 길게 뺀다 (D-08)
                ta = 0.05 if kind[(pc[0] - 1) % n] == 0 else 0.14
                tb = 0.05 if kind[(pc[-1] + 1) % n] == 0 else 0.14
                taper = np.clip(s_ / ta, 0, 1) ** 0.7 * np.clip((1 - s_) / tb, 0, 1) ** 0.7
                press = 1 + s6.smooth_noise(rng, m_, 60, 0.13)
                if k == 1:
                    wid = 1.55 * (0.55 + 0.95 * shade) * (1.2 - 0.45 * zn) * press * (0.25 + 0.75 * taper)
                    alpha = (0.95 - 0.30 * zn) * (0.55 + 0.45 * taper); op = 1.0
                else:
                    wid = 0.8 * press * (0.2 + 0.8 * np.sin(np.pi * s_) ** 0.8); alpha = np.full(m_, 0.8); op = 0.30
                Q = P[pc] + Nn[pc] * s6.smooth_noise(rng, m_, 40, 0.45)[:, None]
                ink.stroke(Q, wid, alpha, op)
                if k == 1 and m_ > 40 and rng.random() < 0.45:      # 탐색선
                    a0, a1 = int(rng.uniform(0, 0.3) * m_), int(rng.uniform(0.6, 1.0) * m_)
                    off = rng.uniform(1.6, 3.2) * rng.choice([-1, 1])
                    G = P[pc][a0:a1] + Nn[pc][a0:a1] * (off + s6.smooth_noise(rng, a1 - a0, 30, 0.8))[:, None]
                    sg = np.linspace(0, 1, a1 - a0)
                    ink.stroke(G, 0.75 * np.sin(np.pi * sg) ** 0.6 + 0.1, np.ones(a1 - a0), 0.22)
    for ft, wgt in ((J["footR"], 1.0), (J["footL"], 0.45)):     # 바닥 그림자 (SP-6과 같게)
        c = (ft["heel"] + ft["ball"]) / 2; xs, _ = proj(np.array([c - V(0.55, 0, 0), c + V(0.55, 0, 0)]))
        xx = np.linspace(xs[0, 0], xs[1, 0], 60)
        yy = np.full(60, xs[:, 1].mean() + 0.10 / PX * 0.3 + 0.06 / PX) + np.sin(np.linspace(0, np.pi, 60)) * 2
        ink.stroke(np.column_stack([xx, yy]), 1.1 * np.sin(np.linspace(0, np.pi, 60)) ** 0.7 * wgt + 0.05, np.ones(60), 0.35 * wgt)

    A = ink.final(); rngp = np.random.default_rng(7)
    paper = np.array([247, 244, 236], float)[None, None] + rngp.normal(0, 1.6, (H, W, 1))
    img = paper * (1 - A[..., None]) + np.array([38, 34, 33], float)[None, None] * A[..., None]
    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(out_path)
    return nstrokes


def draw_masses(masses, out_path):
    """덩어리 도형을 깊이 순서(먼 것부터)로 채운 확인용 그림."""
    im = Image.new("RGB", (W, H), (250, 249, 246)); d = ImageDraw.Draw(im)
    col = dict(torso=(196, 180, 160), head=(200, 190, 170), armR=(160, 180, 200), armL=(150, 190, 170),
               legR=(170, 170, 205), legL=(190, 170, 190))
    for mm in sorted(masses, key=lambda q: -np.median(q.pz)):
        d.polygon([tuple(p) for p in mm.poly], fill=col[mm.group], outline=(80, 70, 60))
    im.save(out_path)


def main(out_path):
    J, curve, info, masses = build()
    t = time.time(); cl = classify(masses); t_clip = time.time() - t
    nstrokes = draw(J, curve, cl, out_path)
    draw_masses(masses, out_path.replace(".png", "_masses.png"))
    sh_out = []                                  # 삼각근 높이(위팔 축 20% 지점)의 바깥 윤곽
    for sd in "RL":
        mm = next(q for q in masses if q.name == "upperarm" + sd)
        yd = mm.a2[int(0.2 * (len(mm.a2) - 1)), 1]
        band = mm.poly[np.abs(mm.poly[:, 1] - yd) < 3, 0]
        sh_out.append(band.min() if sd == "R" else band.max())
    hidden = sum(int((k == 0).sum()) for *_, k in cl); total = sum(len(k) for *_, k in cl)
    info.update(
        shoulder_joint_span_H=round(2 * SHOULDER_HALF, 2),
        shoulder_outer_span_screen_H=round(float((sh_out[1] - sh_out[0]) * PX), 2),
        masses=len(masses), strokes=nstrokes, hidden_outline_ratio=round(hidden / total, 3),
        clip_s=round(t_clip, 2), render_s=round(time.time() - T0, 2), size=[W, H])
    return info


if __name__ == "__main__":
    o = sys.argv[1] if len(sys.argv) > 1 else "out/spikes/sp7_2d_masses.png"
    os.makedirs(os.path.dirname(o), exist_ok=True)
    print(json.dumps(main(o), ensure_ascii=False))
