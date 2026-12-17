"""채색 시험 (spike): MH 메시 자세 → 납작한 밑색 + 경계 딱 떨어지는 그림자 한 단계 + 가는 선.

drawsmith 명령이 아니다. 나중에 paint 명령으로 옮길 때의 기준 구현이다.
usage: python paint_spike.py '<설정 JSON>' out.png
설정: sk (drawsmith skeleton 출력, 필수), posed (drawsmith body 출력, 있으면 이 정점을 씀), palette, shadow,
muscle·weight·extra (쉬는 몸 변형 목표, 옷 경계 계산용), hat, shoes, face, normal_smooth, shadow_merge 등.
nude: 옷·머리카락 없이 몸만 (회색 입체 단계). focus: "L"/"R" 그 손만 화면에 맞춤 (손 확대 확인).
cast: 드리운 그림자 (true 또는 {"res", "bias"}). hand_smooth: 손 정점은 법선을 이 횟수만 다듬음.
finger_lines: 손가락 사이 선과 마디 주름 (finger_depth, crease_lit).
island: 화면 px 반지름. 그림자 속 작은 밝은 섬(귀 등)과 밝은 곳 속 작은 그림자 섬을 둘레에 합침.
예시는 paint_example.json."""
import json, sys, time
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

import os
A = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "data")
t0 = time.time()
CFG = json.loads(sys.argv[1]); OUT = sys.argv[2]
SK = CFG["sk"]

V, F, grp = [], [], None
for line in open(f"{A}/3dobjs/base.obj"):
    if line.startswith("v "): V.append([float(x) for x in line.split()[1:4]])
    elif line.startswith("g "): grp = line.split()[1]
    elif line.startswith("f ") and grp == "body": F.append([int(p.split("/")[0]) - 1 for p in line.split()[1:]])
V = np.array(V)
def target(name):
    d = np.zeros_like(V)
    for line in open(f"{A}/targets/{name}.target"):
        if line[0] in "#\n": continue
        i, x, y, z = line.split(); d[int(i)] = (float(x), float(y), float(z))
    return d
def w3(v): return {"min": max(0, 1 - 2 * v), "average": 1 - abs(2 * v - 1), "max": max(0, 2 * v - 1)}
mix = {f"macrodetails/{e}-male-young": 1 / 3 for e in ("african", "asian", "caucasian")}
for m, wm in w3(CFG["muscle"]).items():
    for w, ww in w3(CFG["weight"]).items():
        if wm * ww > 0: mix[f"macrodetails/universal-male-young-{m}muscle-{w}weight"] = wm * ww
mix.update(CFG.get("extra", {}))
for k, v in mix.items(): V = V + v * target(k)
REST = V.copy()

sk = json.load(open(f"{A}/rigs/default.mhskel"))
J = {n: V[idx].mean(0) for n, idx in sk["joints"].items()}
bones = sk["bones"]; order = []
def visit(n):
    if n in order: return
    if bones[n]["parent"]: visit(bones[n]["parent"])
    order.append(n)
for n in sorted(bones): visit(n)
head = {n: J[b["head"]] for n, b in bones.items()}; tail = {n: J[b["tail"]] for n, b in bones.items()}
dj = {j["name"]: np.array(j["position"]) for j in json.load(open(SK))["joints"]}
def dirn(a, b): v = dj[b] - dj[a]; return v / np.linalg.norm(v)
tgt = {"neck01": dirn("neck", "head"), "head": dirn("head", "head_top"), "spine03": dirn("waist", "chest"), "spine01": dirn("chest", "neck")}
for s, side in {"L": "left", "R": "right"}.items():
    tgt[f"clavicle.{s}"] = dirn(f"clavicle.{side}", f"shoulder.{side}")
    tgt[f"upperarm01.{s}"] = dirn(f"shoulder.{side}", f"elbow.{side}")
    tgt[f"lowerarm01.{s}"] = dirn(f"elbow.{side}", f"wrist.{side}")
    tgt[f"wrist.{s}"] = dirn(f"wrist.{side}", f"hand_tip.{side}")
    tgt[f"upperleg01.{s}"] = dirn(f"hip.{side}", f"knee.{side}")
    tgt[f"lowerleg01.{s}"] = dirn(f"knee.{side}", f"ankle.{side}")
    tgt[f"foot.{s}"] = dirn(f"ankle.{side}", f"ball_big.{side}")
def rb(a, b):
    a = a / np.linalg.norm(a); b = b / np.linalg.norm(b); v = np.cross(a, b); c = a @ b
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]); return np.eye(3) + K + K @ K / (1 + c)
def ry(d):
    r = np.radians(d); c, s = np.cos(r), np.sin(r); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
def Mx(R, p): T = np.eye(4); T[:3, :3] = R; T[:3, 3] = p - R @ p; return T
# 주먹: 손가락 뼈를 굽힘 (손바닥 쪽으로)
W = {}
for n in order:
    P = W[bones[n]["parent"]] if bones[n]["parent"] else np.eye(4)
    ph = P[:3, :3] @ head[n] + P[:3, 3]; T = P
    if n in tgt: T = Mx(rb(P[:3, :3] @ (tail[n] - head[n]), tgt[n]), ph) @ T
    if n == "head": T = Mx(ry(25), ph) @ T
    if n.startswith("finger") and CFG.get("fist"):
        ax = P[:3, :3] @ np.array([1.0, 0, 0]); ax /= np.linalg.norm(ax)
        k = 1 if n.endswith(".L") else -1
        ang = np.radians(80 if n[7] != "1" else 30) * k * (-1)
        K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
        T = Mx(np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K, ph) @ T
    W[n] = T
wts = json.load(open(f"{A}/rigs/default_weights.mhw"))["weights"]
n = len(V); acc = np.zeros((n, 3)); ws = np.zeros(n); best = np.full(n, -1.0); vb = np.array([""] * n, dtype=object)
Vh = np.c_[V, np.ones(n)]
for b, lst in wts.items():
    if b not in W: continue
    arr = np.array(lst); idx = arr[:, 0].astype(int); w = arr[:, 1]
    acc[idx] += w[:, None] * (Vh[idx] @ W[b].T)[:, :3]; ws[idx] += w
    u = w > best[idx]; best[idx[u]] = w[u]; vb[idx[u]] = b
P3 = np.where(ws[:, None] > 0, acc / np.maximum(ws, 1e-9)[:, None], V)
# 머리 배율
hs = CFG.get("head_scale", 1.0)
desc = {"head"}
for nn in order:
    if bones[nn]["parent"] in desc: desc.add(nn)
hw = np.zeros(n)
for b, lst in wts.items():
    if b in desc: arr = np.array(lst); hw[arr[:, 0].astype(int)] += arr[:, 1]
hw = np.clip(hw / np.maximum(ws, 1e-9), 0, 1)
piv = W["head"][:3, :3] @ head["head"] + W["head"][:3, 3]
P3 = piv + (P3 - piv) * (1 + (hs - 1) * hw)[:, None]
if CFG.get("posed"):
    M = json.load(open(CFG["posed"]))
    used = sorted({i for f in F for i in f})
    P3 = P3.copy(); P3[used] = np.array(M["vertices"]) * CFG.get("unit", 2.56)
    hs = 1.0; piv = P3[used].mean(0)
def posed(jn):
    b = ([k for k, d in bones.items() if d["head"] == jn] + [k for k, d in bones.items() if d["tail"] == jn])[0]
    return W[b][:3, :3] @ J[jn] + W[b][:3, 3]

# 부위 색 나누기: 정점마다 부위(뼈 사슬)와 사슬 위 위치 t(0 위~1 아래), 쉬는 높이 → 칸마다 보간해 경계를 곧게
def chain_t(b0, b1):
    h, t_ = J[bones[b0]["head"]], J[bones[b1]["tail"]]
    ax = t_ - h
    return lambda p: np.clip(((p - h) @ ax) / (ax @ ax), 0, 1)
REG = np.zeros(n, int)  # 0 기타(몸통) 1 팔 2 허벅지 3 정강이 4 발 5 손 6 머리
TT = np.zeros(n)
for s_ in ("L", "R"):
    arm = np.array([str(b).startswith(("upperarm", "lowerarm")) and str(b).endswith(s_) for b in vb])
    REG[arm] = 1; TT[arm] = chain_t(f"upperarm01.{s_}", f"lowerarm02.{s_}")(REST[arm])
    th = np.array([str(b).startswith("upperleg") and str(b).endswith(s_) for b in vb])
    REG[th] = 2; TT[th] = chain_t(f"upperleg01.{s_}", f"upperleg02.{s_}")(REST[th])
    sh_ = np.array([str(b).startswith("lowerleg") and str(b).endswith(s_) for b in vb])
    REG[sh_] = 3; TT[sh_] = chain_t(f"lowerleg01.{s_}", f"lowerleg02.{s_}")(REST[sh_])
REG[np.array([str(b).startswith(("foot", "toe")) for b in vb])] = 4
REG[np.array([str(b).startswith(("foot", "toe")) and str(b).endswith(".R") for b in vb])] = 8
REG[np.array([str(b).startswith(("wrist", "finger", "metacarpal")) for b in vb])] = 5
hv = hw > 0.9
REG[hv] = 6
navel = J["spine04____head"][1]; hip = J["upperleg01.L____head"][1]
HEM = hip + (navel - hip) * 0.35
ey = J["eye.L____head"][1]; ez = J["eye.L____head"][2]; top = REST[hv, 1].max()
def classify(reg, t, y, z):
    c_ = np.full(reg.shape, "skin", dtype=object)
    if CFG.get("nude"): return c_   # 옷·머리카락 없이 몸만 (회색 입체 단계)
    m = reg == 0; c_[m & (y >= HEM)] = "shirt"; c_[m & (y < HEM)] = "shorts"
    if CFG.get("hem_by_height"): m2 = reg == 2; c_[m2 & (y >= HEM)] = "shirt"
    c_[(reg == 1) & (t < CFG.get("sleeve", 0.28))] = "shirt"
    c_[(reg == 2) & (t < CFG.get("shorts_len", 0.42)) & ~((y >= HEM) & bool(CFG.get("hem_by_height")))] = "shorts"
    c_[(reg == 3) & (t < CFG.get("pants_to", -1))] = "shorts"
    c_[(reg == 3) & (t > CFG.get("sock_from", 0.12))] = "sock"; c_[(reg == 3) & (t > 0.97)] = "boot"
    c_[(reg == 4) | (reg == 8)] = "boot"
    hr = (reg == 6) & ((y > ey + (top - ey) * CFG.get("hair_line", 0.22)) | ((z < ez - 1.1) & (y > ey - (top - ey) * 0.5)))
    c_[hr] = "hair"
    c_[reg == 7] = "hat"
    return c_
if CFG.get("hat"):
    # 중절모: 쉬는 머리에 맞춰 만들고, 머리 정점의 강체 맞춤(Kabsch)으로 자세 머리에 붙인다
    H_ = CFG["hat"] if isinstance(CFG["hat"], dict) else {}
    ub_ = np.zeros(len(hv), bool); ub_[sorted({i for f in F for i in f})] = True; hvb = hv & ub_
    hp = REST[hvb]; top_ = hp[:, 1].max(); cxz = hp[hp[:, 1] > top_ - 1.0][:, [0, 2]].mean(0)
    rx = (hp[:, 0].max() - hp[:, 0].min()) / 2; rz = (hp[:, 2].max() - hp[:, 2].min()) / 2
    y0 = ey + (top_ - ey) * H_.get("seat", 0.35)
    hv_ = []; hf = []
    def ring(r1, r2, y):
        st = len(hv_)
        for q in range(32):
            a_ = 2 * np.pi * q / 32
            hv_.append([cxz[0] + r1 * np.sin(a_), y, cxz[1] + r2 * np.cos(a_)])
        return st
    def band(i0, i1, flip=False):
        for q in range(32):
            a0, b0 = i0 + q, i0 + (q + 1) % 32; a1, b1 = i1 + q, i1 + (q + 1) % 32
            hf.append([a0, b0, b1, a1] if not flip else [a1, b1, b0, a0])
    sc_ = H_.get("crown", 1.08); br = H_.get("brim", 1.75); hh = (top_ - y0) * H_.get("height", 1.45)
    b_out = ring(rx * br, rz * br * 1.05, y0 - 0.02); b_in = ring(rx * sc_, rz * sc_, y0)
    b_out2 = ring(rx * br, rz * br * 1.05, y0 - 0.14); b_in2 = ring(rx * sc_, rz * sc_, y0 - 0.12)
    band(b_in, b_out, True); band(b_out2, b_in2, True); band(b_out2, b_out, True)
    c1 = ring(rx * sc_ * 0.97, rz * sc_ * 0.97, y0 + hh * 0.75); c2 = ring(rx * sc_ * 0.88, rz * sc_ * 0.9, y0 + hh)
    band(b_in, c1, False); band(c1, c2, False)
    tc = len(hv_); hv_.append([cxz[0], y0 + hh * 0.93, cxz[1]])          # 꼭대기 가운데 오목
    for q in range(32): hf.append([c2 + q, c2 + (q + 1) % 32, tc])
    hv_ = np.array(hv_)
    src = REST[hvb]; dst = P3[hvb]; ms, md = src.mean(0), dst.mean(0)
    U_, _, Vt_ = np.linalg.svd((src - ms).T @ (dst - md)); dd = np.sign(np.linalg.det(Vt_.T @ U_.T))
    Rk = Vt_.T @ np.diag([1, 1, dd]) @ U_.T
    tilt = H_.get("tilt", 0.0)  # 앞으로 숙임(도), 머리 x축
    ct, st_ = np.cos(np.radians(tilt)), np.sin(np.radians(tilt))
    piv_ = np.array([cxz[0], y0, cxz[1]]); hl = hv_ - piv_
    hl = np.c_[hl[:, 0], hl[:, 1] * ct + hl[:, 2] * st_, -hl[:, 1] * st_ + hl[:, 2] * ct] + piv_
    sk_ = np.sqrt(((dst - md) ** 2).sum() / ((src - ms) ** 2).sum())   # 크기도 맞춤 (자세 메시 단위가 다를 수 있음)
    hpos = sk_ * (hl - ms) @ Rk.T + md
    base_ = len(P3)
    P3 = np.vstack([P3, hpos]); REST = np.vstack([REST, hl])
    REG = np.r_[REG, np.full(len(hl), 7)]; TT = np.r_[TT, np.zeros(len(hl))]
    F = F + [[base_ + i for i in f] for f in hf]
    n = len(P3)
PAL = CFG["palette"]
if CFG.get("dump"):
    # Blender 비교용: 자세 잡힌 메시 + 면마다 칠 이름 (면 정점의 부위 다수결, t·쉬는 y·z 평균)
    idx = {v: i for i, v in enumerate(sorted({i for f in F for i in f}))}
    fr = np.array([np.bincount(REG[list(f)]).argmax() for f in F])
    ft = np.array([TT[list(f)].mean() for f in F]); fy = np.array([REST[list(f), 1].mean() for f in F]); fz = np.array([REST[list(f), 2].mean() for f in F])
    lab = classify(fr, ft, fy, fz)
    with open(CFG["dump"], "w") as fo:
        fo.write("mtllib none.mtl\n")
        for v in sorted(idx): fo.write("v %.6f %.6f %.6f\n" % tuple(P3[v]))
        cur = None
        for f, l_ in sorted(zip(F, lab), key=lambda x: x[1]):
            if l_ != cur: fo.write(f"usemtl {l_}\ng {l_}\n"); cur = l_
            fo.write("f " + " ".join(str(idx[v] + 1) for v in f) + "\n")
SH = np.array(CFG["shadow"]) / 255.0

# 카메라
USED = np.array(sorted({i for f in F for i in f}))
YAW = np.radians(CFG.get("yaw", 45.0)); cy_, sy_ = np.cos(YAW), np.sin(YAW)
sx = P3[:, 0] * cy_ - P3[:, 2] * sy_; sy = P3[:, 1]; nearv = P3[:, 0] * sy_ + P3[:, 2] * cy_
SS = 2; Wd, Hd = 1000, 1150
k = 975 / (sy[USED].max() - sy[USED].min())
ox = 500 - k * np.median(sx[USED]); oy = 1060 + k * sy[USED].min()
if CFG.get("focus"):   # 손 확대 등: 그 쪽 손 정점만 화면에 맞춤 ("L" 또는 "R")
    fv = np.array([str(b).startswith(("wrist", "finger", "metacarpal")) and str(b).endswith("." + CFG["focus"]) for b in vb]) & np.isin(np.arange(len(vb)), USED)
    span = max(sx[fv].max() - sx[fv].min(), sy[fv].max() - sy[fv].min()) * 1.25
    k = 950 / span; ox = 500 - k * (sx[fv].max() + sx[fv].min()) / 2; oy = 575 + k * (sy[fv].max() + sy[fv].min()) / 2
px = (ox + k * sx) * SS; py = (oy - k * sy) * SS
# 정점 법선
tris = []
for f in F:
    for j in range(1, len(f) - 1): tris.append((f[0], f[j], f[j + 1]))
tris = np.array(tris)
fn = np.cross(P3[tris[:, 1]] - P3[tris[:, 0]], P3[tris[:, 2]] - P3[tris[:, 0]])
vn = np.zeros((n, 3))
for j in range(3): np.add.at(vn, tris[:, j], fn)
vn /= np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12
HANDV = np.array([str(b).startswith(("finger", "metacarpal", "wrist")) for b in vb])
vn_hand = vn.copy() if CFG.get("hand_smooth", None) == 0 else None
for it_ in range(CFG.get("normal_smooth", 0)):
    if it_ == CFG.get("hand_smooth", -1): vn_hand = vn.copy()   # 손은 덜 뭉개서 마디·너클·엄지 두덩이가 명암에 남게
    acc_ = np.zeros_like(vn); cnt_ = np.zeros(n)
    for a_, b_ in ((0, 1), (1, 2), (2, 0), (1, 0), (2, 1), (0, 2)):
        np.add.at(acc_, tris[:, a_], vn[tris[:, b_]]); np.add.at(cnt_, tris[:, a_], 1)
    vn = (vn + acc_) / (1 + cnt_)[:, None]; vn /= np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12
if vn_hand is not None: vn[HANDV] = vn_hand[HANDV]
# 손가락 무리: 손가락 n번 마디 k → 10n+k, 손바닥(손바닥뼈·손목) → 1, 나머지 0
def _fg(b):
    b = str(b)
    if b.startswith("finger"): return int(b[6]) * 10 + int(b[8])
    return 1 if b.startswith(("metacarpal", "wrist")) else 0
FG = np.array([_fg(b) for b in vb])
L = np.array(CFG.get("light", [0.55, 0.6, 0.6])); L /= np.linalg.norm(L)
lit = vn @ L
CID = {c_: i for i, c_ in enumerate(PAL)}

# z 버퍼 래스터 (보간한 깊이와 밝기)
Z = np.full((Hd * SS, Wd * SS), -np.inf); LB = np.zeros_like(Z); CB = np.full(Z.shape, -1); GB = np.zeros(Z.shape, int)
TB = np.zeros_like(Z); YB = np.zeros_like(Z); ZB = np.zeros_like(Z); XB = np.zeros_like(Z); RB = np.full(Z.shape, -1)
for t in tris:
    xs, ys = px[t], py[t]
    x0, x1 = int(max(np.floor(xs.min()), 0)), int(min(np.ceil(xs.max()), Wd * SS - 1))
    y0, y1 = int(max(np.floor(ys.min()), 0)), int(min(np.ceil(ys.max()), Hd * SS - 1))
    if x1 < x0 or y1 < y0: continue
    gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
    d = (ys[1] - ys[2]) * (xs[0] - xs[2]) + (xs[2] - xs[1]) * (ys[0] - ys[2])
    if abs(d) < 1e-9: continue
    a = ((ys[1] - ys[2]) * (gx - xs[2]) + (xs[2] - xs[1]) * (gy - ys[2])) / d
    b = ((ys[2] - ys[0]) * (gx - xs[2]) + (xs[0] - xs[2]) * (gy - ys[2])) / d
    g = 1 - a - b
    m = (a >= 0) & (b >= 0) & (g >= 0)
    if not m.any(): continue
    z = a * nearv[t[0]] + b * nearv[t[1]] + g * nearv[t[2]]
    sub = Z[y0:y1 + 1, x0:x1 + 1]
    upd = m & (z > sub)
    sub[upd] = z[upd]
    LB[y0:y1 + 1, x0:x1 + 1][upd] = (a * lit[t[0]] + b * lit[t[1]] + g * lit[t[2]])[upd]
    rr = REG[t]
    near_i = np.where(a >= np.maximum(b, g), 0, np.where(b >= g, 1, 2))
    # 같은 부위끼리면 t를 보간, 아니면 가까운 정점 값
    same = rr[0] == rr[1] == rr[2]
    RB[y0:y1 + 1, x0:x1 + 1][upd] = rr[near_i][upd]
    GB[y0:y1 + 1, x0:x1 + 1][upd] = FG[t][near_i][upd]
    tv = (a * TT[t[0]] + b * TT[t[1]] + g * TT[t[2]]) if same else TT[t][near_i]
    TB[y0:y1 + 1, x0:x1 + 1][upd] = tv[upd]
    YB[y0:y1 + 1, x0:x1 + 1][upd] = (a * REST[t[0], 1] + b * REST[t[1], 1] + g * REST[t[2], 1])[upd]
    ZB[y0:y1 + 1, x0:x1 + 1][upd] = (a * REST[t[0], 2] + b * REST[t[1], 2] + g * REST[t[2], 2])[upd]
    XB[y0:y1 + 1, x0:x1 + 1][upd] = (a * REST[t[0], 0] + b * REST[t[1], 0] + g * REST[t[2], 0])[upd]
body = RB >= 0
cl = classify(RB[body], TB[body], YB[body], ZB[body])
CB[body] = np.array([CID[c_] for c_ in cl])
# 등번호(앞): 쉬는 몸 앞면 (x, y)에 글자 모양을 찍어 옷 표면을 따라 휘게 한다
NUM = CFG.get("number")
if NUM and "number" in CID:
    from PIL import ImageFont
    neck_y = J["neck01____head"][1]; y_lo = HEM + (neck_y - HEM) * NUM.get("from", 0.38); y_hi = HEM + (neck_y - HEM) * NUM.get("to", 0.78)
    gh = 200; fnt = ImageFont.truetype(NUM.get("font", "/System/Library/Fonts/Supplemental/Arial Black.ttf"), gh)
    gw = int(fnt.getlength(NUM["text"])) + 10; gi = Image.new("L", (gw, gh + 40), 0); ImageDraw.Draw(gi).text((5, 0), NUM["text"], font=fnt, fill=255)
    bb = gi.getbbox(); gi = np.asarray(gi.crop(bb)) > 127; gH, gW = gi.shape
    half_w = (y_hi - y_lo) * gW / gH / 2
    fz = J["spine03____head"][2]
    m_ = body & (RB == 0) & (ZB > fz) & (CB == CID["shirt"]) & (YB > y_lo) & (YB < y_hi) & (np.abs(XB) < half_w)
    gx_ = np.clip(((XB[m_] + half_w) / (2 * half_w) * (gW - 1)).astype(int), 0, gW - 1)
    gy_ = np.clip(((y_hi - YB[m_]) / (y_hi - y_lo) * (gH - 1)).astype(int), 0, gH - 1)
    hit = gi[gy_, gx_]; yy_, xx_ = np.nonzero(m_); CB[yy_[hit], xx_[hit]] = CID["number"]
def hull2(pts):
    pts = sorted(map(tuple, pts)); cr = lambda o, a, b: (a[0]-o[0])*(b[1]-o[1]) - (a[1]-o[1])*(b[0]-o[0]); lo, up = [], []
    for p in pts:
        while len(lo) > 1 and cr(lo[-2], lo[-1], p) <= 0: lo.pop()
        lo.append(p)
    for p in reversed(pts):
        while len(up) > 1 and cr(up[-2], up[-1], p) <= 0: up.pop()
        up.append(p)
    return lo[:-1] + up[:-1]
SHOE = np.zeros(Z.shape, bool)
if CFG.get("shoes", True):
    for fr_ in (4, 8):
        yy, xx = np.nonzero(RB == fr_)
        if len(xx) < 10: continue
        hp_ = hull2(np.c_[xx, yy])
        hm = Image.new("L", (Z.shape[1], Z.shape[0]), 0); ImageDraw.Draw(hm).polygon([tuple(p) for p in hp_], fill=255)
        hm = np.asarray(hm) > 0
        fill = hm & (~body | (RB == fr_))
        SHOE |= fill
    nb = SHOE & ~body
    body = body | SHOE; CB[nb] = CID["boot"]; RB[nb] = 4; Z[nb] = np.inf
# 옷 늘어짐: 상의는 가슴에서 밑단으로 떨어지는 천이라 가슴 밑·허리 굴곡을 따라가지 않는다.
# 가슴 아래 ~ 밑단 화면 띠에서 몸통 상의 픽셀의 볼록 껍질을 채운다 (빈 바탕에만).
def _spread(A, known, want, iters):
    A = np.where(known, A, 0.0); K = known.astype(float)
    for _ in range(iters):
        if not (want & (K == 0)).any(): break
        s_ = np.zeros_like(A); c_ = np.zeros_like(A)
        for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
            s_ += np.roll(np.roll(A * K, dy, 0), dx, 1); c_ += np.roll(np.roll(K, dy, 0), dx, 1)
        grow = want & (K == 0) & (c_ > 0); A[grow] = s_[grow] / c_[grow]; K[grow] = 1
    return A
if CFG.get("drape"):
    def _sy(jn):
        d = np.linalg.norm(REST[USED] - J[jn], axis=1); return (oy - k * P3[USED[np.argsort(d)[:6]]].mean(0)[1]) * SS
    tor = body & (RB == 0) & (CB == CID["shirt"])
    ys_, xs_ = np.nonzero(tor)
    if len(xs_):
        y_top = _sy(CFG["drape"].get("from", "spine01____head") if isinstance(CFG["drape"], dict) else "spine01____head")
        band = ys_ >= y_top
        if band.sum() > 10:
            hp_ = hull2(np.c_[xs_[band], ys_[band]])
            hm = Image.new("L", (Z.shape[1], Z.shape[0]), 0); ImageDraw.Draw(hm).polygon([tuple(p) for p in hp_], fill=255)
            new_ = (np.asarray(hm) > 0) & ~body
            Zt = np.where(tor, Z, 0.0); Z[new_] = _spread(Zt, tor, new_, 200)[new_]
            LB[new_] = _spread(np.where(tor, LB, 0.0), tor, new_, 200)[new_]
            body = body | new_; CB[new_] = CID["shirt"]; RB[new_] = 0
# 그림자: 한 단계, 경계는 살짝 흐려 다시 자름 (그라데이션 없음)
sh = (LB < CFG.get("shadow_thr", 0.05)) & body
if CFG.get("cast"):
    # 드리운 그림자: 빛 쪽에서 본 깊이 지도(빛 방향 직교 투영)를 만들고, 화면 픽셀의 3D 자리가 그보다 뒤면 그림자.
    # 턱 밑 목, 든 팔 밑, 손가락 사이처럼 면 방향만으로는 밝게 남는 자리.
    C_ = CFG["cast"] if isinstance(CFG["cast"], dict) else {}
    up_ = np.array([0.0, 1.0, 0.0]); e1 = np.cross(up_, L); e1 /= np.linalg.norm(e1); e2 = np.cross(L, e1)
    lu, lv, ld = P3 @ e1, P3 @ e2, P3 @ L
    R_ = C_.get("res", 900); span_ = max(np.ptp(lu[USED]), np.ptp(lv[USED])) * 1.02
    su = (lu - lu[USED].min()) / span_ * (R_ - 1); sv = (lv - lv[USED].min()) / span_ * (R_ - 1)
    LD = np.full((R_, R_), -np.inf)
    for t in tris:
        xs, ys = su[t], sv[t]
        x0, x1 = int(max(np.floor(xs.min()), 0)), int(min(np.ceil(xs.max()), R_ - 1))
        y0, y1 = int(max(np.floor(ys.min()), 0)), int(min(np.ceil(ys.max()), R_ - 1))
        if x1 < x0 or y1 < y0: continue
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        d = (ys[1] - ys[2]) * (xs[0] - xs[2]) + (xs[2] - xs[1]) * (ys[0] - ys[2])
        if abs(d) < 1e-12: continue
        a = ((ys[1] - ys[2]) * (gx - xs[2]) + (xs[2] - xs[1]) * (gy - ys[2])) / d
        b = ((ys[2] - ys[0]) * (gx - xs[2]) + (xs[0] - xs[2]) * (gy - ys[2])) / d
        g = 1 - a - b; m = (a >= -0.01) & (b >= -0.01) & (g >= -0.01)
        z = a * ld[t[0]] + b * ld[t[1]] + g * ld[t[2]]
        sub_ = LD[y0:y1 + 1, x0:x1 + 1]; upd = m & (z > sub_); sub_[upd] = z[upd]
    yy, xx = np.nonzero(body)
    sxw = (xx / SS - ox) / k; yw = (oy - yy / SS) / k; nw = Z[yy, xx]
    Pw = np.c_[sxw * cy_ + nw * sy_, yw, -sxw * sy_ + nw * cy_]
    iu = np.clip(((Pw @ e1 - lu[USED].min()) / span_ * (R_ - 1)).astype(int), 0, R_ - 1)
    iv = np.clip(((Pw @ e2 - lv[USED].min()) / span_ * (R_ - 1)).astype(int), 0, R_ - 1)
    occ = LD[iv, iu] > Pw @ L + C_.get("bias", 0.25)
    cast_ = np.zeros(Z.shape, bool); cast_[yy, xx] = occ & np.isfinite(nw)
    sh = sh | cast_
shm = Image.fromarray((sh * 255).astype(np.uint8))
k_ = CFG.get("shadow_merge", 0)
if k_: shm = shm.filter(ImageFilter.MaxFilter(k_)).filter(ImageFilter.MinFilter(k_)).filter(ImageFilter.MinFilter(k_)).filter(ImageFilter.MaxFilter(k_))
shm = shm.filter(ImageFilter.GaussianBlur(CFG.get("shadow_blur", 3)))
sh = (np.asarray(shm) > 127) & body
def _small(m, r, keep):
    """m 안에서 지름 2r보다 작은 섬(또는 띠)을 찾는다: r만큼 깎은 뒤 m 안에서만 다시 키워 돌아오지 않은 자리."""
    im = Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.MinFilter(2 * r + 1))
    g = np.asarray(im) > 0
    for _ in range(3 * r):
        g = (np.asarray(Image.fromarray((g * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(3))) > 0) & m
    return m & ~g & keep
if CFG.get("island"):   # 그림자 속 작은 밝은 섬(귀 등)·밝은 곳 속 작은 그림자 섬을 둘레 쪽에 합침
    r_ = int(CFG["island"]) * SS
    lt = body & ~sh
    sh = sh | _small(lt, r_, body)
    sh = sh & ~_small(sh, r_, body)
paper = np.array(CFG.get("paper", [250, 247, 240])) / 255.0
img = np.ones(Z.shape + (3,)) * paper
pal = np.array([PAL[c_] for c_ in PAL]) / 255.0
img[body] = pal[CB[body]]
img[sh] = img[sh] * SH
# 선: 깊이 끊김(겉 윤곽·겹침) + 옷 경계
dz = np.zeros(Z.shape, bool)
Zf = np.where(body, np.where(SHOE, 1e3, Z), -1e3)
for dy, dx in ((0, 1), (1, 0)):
    Zs = np.roll(np.roll(Zf, dy, 0), dx, 1)
    dz |= np.abs(Zf - Zs) > CFG.get("depth_jump", 0.35)
dz &= ~SHOE
sil = np.zeros(Z.shape, bool)
for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
    sil |= body & ~np.roll(np.roll(body, dy, 0), dx, 1)
dz |= sil & SHOE
cb = np.zeros(Z.shape, bool)
for dy, dx in ((0, 1), (1, 0)):
    Cs = np.roll(np.roll(CB, dy, 0), dx, 1)
    cb |= (CB != Cs) & body & (Cs >= 0)
if CFG.get("finger_lines"):
    # 손가락 사이를 가르는 선: 다른 손가락끼리 맞닿은 자리, 손가락이 손바닥 위에 접힌 자리(깊이 차가 있을 때)
    fl = np.zeros(Z.shape, bool); kn = np.zeros(Z.shape, bool)
    for dy, dx in ((0, 1), (1, 0)):
        Gs = np.roll(np.roll(GB, dy, 0), dx, 1); Zs_ = np.roll(np.roll(Z, dy, 0), dx, 1)
        a_, b_ = GB // 10, Gs // 10
        both = body & (GB > 0) & (Gs > 0)
        fl |= both & (a_ > 0) & (b_ > 0) & (a_ != b_)
        fl |= both & (((a_ > 0) & (Gs == 1)) | ((b_ > 0) & (GB == 1))) & (np.abs(Z - Zs_) > CFG.get("finger_depth", 0.03))
        kn |= both & (a_ > 0) & (a_ == b_) & (GB != Gs) & (GB % 10 >= 2) & (LB < CFG.get("crease_lit", 0.5))   # 마디 주름 (안쪽·그늘 쪽만)
    cb = cb | fl
    KN = kn
else:
    KN = None
ink = np.array(CFG.get("ink", [70, 58, 60])) / 255.0
lm = Image.fromarray((dz * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.GaussianBlur(0.8))
la = np.asarray(lm) / 255.0 * 0.95
cm = Image.fromarray((cb * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.7))
ca = np.asarray(cm) / 255.0 * 0.55
als = [ca, la]
if KN is not None: als.append(np.asarray(Image.fromarray((KN * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.7))) / 255.0 * 0.3)
for al in als:
    img = img * (1 - al[..., None]) + ink * al[..., None]
out = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
# 얼굴: 단순 눈·눈썹·벌린 입
dr = ImageDraw.Draw(out)
def P2(p):
    return ((ox + k * (p[0] * cy_ - p[2] * sy_)) * SS, (oy - k * p[1]) * SS)
def pj(jn):
    if CFG.get("posed"):
        d = np.linalg.norm(REST[USED] - J[jn], axis=1)
        p = P3[USED[np.argsort(d)[:6]]].mean(0)
    else:
        p = posed(jn); p = piv + (p - piv) * hs
    return P2(p)
fw = k * SS * 0.28
INK = tuple(int(v * 255) for v in ink); ROAR = CFG.get("face_style") == "roar"
def face_on_mesh():
    """얼굴을 머리 메시에 붙여 그린다: 쉬는 몸 얼굴 표면 위 점 → 머리 정점의 닮음 변환(돌림·배율·옮김) → 화면.
    깊이 버퍼보다 뒤에 있는 점이 많은 부위(돌아간 쪽 눈 등)는 그리지 않는다."""
    hidx = np.array([i for i in USED if hw[i] > 0.9])
    A_, B_ = REST[hidx], P3[hidx]; ca, cb = A_.mean(0), B_.mean(0); A0, B0 = A_ - ca, B_ - cb
    U_, S_, Vt_ = np.linalg.svd(B0.T @ A0); D_ = np.diag([1, 1, np.sign(np.linalg.det(U_ @ Vt_))])
    R_ = U_ @ D_ @ Vt_; sc_ = (S_ * np.diag(D_)).sum() / (A0 ** 2).sum()
    front = hidx[REST[hidx, 2] > J["eye.L____head"][2] - 0.6]
    def surf(x, y):
        d = (REST[front, 0] - x) ** 2 + (REST[front, 1] - y) ** 2; j = front[np.argsort(d)[:4]]
        return np.array([x, y, REST[j, 2].max() + 0.02])
    def to2(pts):
        Q = np.array([cb + sc_ * R_ @ (surf(x, y) - ca) for x, y in pts])
        u = (ox + k * (Q[:, 0] * cy_ - Q[:, 2] * sy_)) * SS; v = (oy - k * Q[:, 1]) * SS; dep = Q[:, 0] * sy_ + Q[:, 2] * cy_
        iu, iv = np.clip(u.astype(int), 0, Z.shape[1] - 1), np.clip(v.astype(int), 0, Z.shape[0] - 1)
        vis = dep >= Z[iv, iu] - CFG.get("face_depth_tol", 0.12)
        return list(zip(u, v)), vis.mean()
    ex0, ey0 = J["eye.L____head"][0], J["eye.L____head"][1]
    my0 = J["oris04.L____head"][1] * 0.35 + J["jaw____tail"][1] * 0.0 + J["oris02____head"][1] * 0.65
    lw = max(2, int(k * SS * 0.05))
    for sx_ in (1, -1):
        cx = ex0 * sx_; inn = -sx_
        if ROAR:
            up = [(cx + inn * 0.16 + t * (-inn) * 0.36, ey0 + 0.07 * np.sin(np.pi * t) - 0.02 * t) for t in np.linspace(0, 1, 9)]
            lo = [(cx + inn * 0.16 + t * (-inn) * 0.36, ey0 - 0.04 * np.sin(np.pi * t)) for t in np.linspace(1, 0, 9)]
            brow = [(cx + inn * 0.18, ey0 + 0.12), (cx - inn * 0.25, ey0 + 0.26), (cx - inn * 0.25, ey0 + 0.34), (cx + inn * 0.18, ey0 + 0.22)]
        else:
            up = [(cx + inn * 0.13 + t * (-inn) * 0.28, ey0 + 0.07 * np.sin(np.pi * t)) for t in np.linspace(0, 1, 9)]
            lo = [(cx + inn * 0.13 + t * (-inn) * 0.28, ey0 - 0.05 * np.sin(np.pi * t)) for t in np.linspace(1, 0, 9)]
            brow = [(cx + inn * 0.15, ey0 + 0.22), (cx - inn * 0.22, ey0 + 0.25), (cx - inn * 0.22, ey0 + 0.28), (cx + inn * 0.15, ey0 + 0.26)]
        e2, v1 = to2(up + lo); b2, v2 = to2(brow)
        if v1 > 0.6: dr.polygon(e2, fill=INK)
        if v2 > 0.6: dr.polygon(b2, fill=INK)
    if CFG.get("mouth", True):
        w_, h_ = (0.3 * CFG.get("mouth_w", 1.0) / 1.25, 0.3 * CFG.get("mouth_h", 1.0) / 1.7) if ROAR else (0.16, 0.06)
        top = [(x, my0 + 0.06) for x in np.linspace(-w_, w_, 9)]
        bot = [(w_ * np.cos(a), my0 + 0.06 - h_ * np.sin(a)) for a in np.linspace(0, np.pi, 15)]
        m2, vm = to2(top + bot)
        if vm > 0.5:
            dr.polygon(m2, fill=(120, 40, 46))
            if ROAR:
                t2, _ = to2([(x, my0 + 0.06) for x in np.linspace(-w_ * 0.85, w_ * 0.85, 7)] + [(x, my0 + 0.015) for x in np.linspace(w_ * 0.85, -w_ * 0.85, 7)])
                dr.polygon(t2, fill=(250, 248, 244))
                g2, _ = to2([(w_ * 0.5 * np.cos(a), my0 - h_ * 0.55 - 0.05 * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 16)])
                dr.polygon(g2, fill=(196, 92, 96))
            dr.line(m2 + [m2[0]], fill=INK, width=lw)
eyes = {s: np.array(pj(f"eye.{s}____head")) for s in ("L", "R")}
FACE_MESH = CFG.get("face_mesh") and CFG.get("face", True)
if FACE_MESH: face_on_mesh()
for s in (("L", "R") if CFG.get("face", True) and not FACE_MESH else ()):
    ex, ey2 = eyes[s]
    if ROAR:   # 포효: 가늘게 뜬 눈, 미간 쪽이 내려간 눈썹
        o = eyes["R" if s == "L" else "L"]; inw = 1 if o[0] > ex else -1
        dr.ellipse([ex - fw * 0.3, ey2 - fw * 0.2, ex + fw * 0.3, ey2 + fw * 0.24], fill=INK)
        dr.line([ex - inw * fw * 0.6, ey2 - fw * 1.0, ex + inw * fw * 0.45, ey2 - fw * 0.5], fill=INK, width=max(2, int(fw * 0.22)))
    else:
        dr.ellipse([ex - fw * 0.28, ey2 - fw * 0.42, ex + fw * 0.28, ey2 + fw * 0.42], fill=INK)
        dr.line([ex - fw * 0.55, ey2 - fw * 0.85, ex + fw * 0.5, ey2 - fw * 0.95], fill=INK, width=max(2, int(fw * 0.16)))
em = np.mean([eyes["L"], eyes["R"]], axis=0); ch = np.array(pj("jaw____tail"))
mx, my = em + (ch - em) * CFG.get("mouth_at", 0.55)
if FACE_MESH: pass
elif CFG.get("mouth", True) and ROAR:   # 크게 벌린 입: 윗선은 곧고 아래는 둥글게, 윗니 띠
    w_, h_ = fw * CFG.get("mouth_w", 0.9), fw * CFG.get("mouth_h", 1.3)
    pts = [(mx - w_, my), (mx + w_, my)] + [(mx + w_ * np.cos(a), my + h_ * np.sin(a)) for a in np.linspace(0, np.pi, 17)]
    dr.polygon(pts, fill=(120, 40, 46))
    dr.rectangle([mx - w_ * 0.85, my, mx + w_ * 0.85, my + h_ * 0.18], fill=(250, 248, 244))
    dr.ellipse([mx - w_ * 0.5, my + h_ * 0.55, mx + w_ * 0.5, my + h_ * 0.95], fill=(196, 92, 96))
    dr.line(pts + [pts[0]], fill=INK, width=max(2, int(fw * 0.12)))
elif CFG.get("mouth", True): dr.ellipse([mx - fw * 0.7, my - fw * 0.3, mx + fw * 0.7, my + fw * 1.2], fill=(150, 70, 70), outline=INK, width=max(2, int(fw * 0.12)))
out = out.resize((Wd, Hd), Image.LANCZOS)
out.save(OUT)
print(json.dumps({"sec": round(time.time() - t0, 1), "shadow_px": int(sh.sum() / SS / SS)}))
