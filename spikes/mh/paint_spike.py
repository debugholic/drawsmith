"""채색 시험 (spike): MH 메시 자세 → 납작한 밑색 + 경계 딱 떨어지는 그림자 한 단계 + 가는 선.

drawsmith 명령이 아니다. 나중에 paint 명령으로 옮길 때의 기준 구현이다.
usage: python paint_spike.py '<설정 JSON>' out.png
설정: sk (drawsmith skeleton 출력, 필수), posed (drawsmith body 출력, 있으면 이 정점을 씀), palette, shadow,
muscle·weight·extra (쉬는 몸 변형 목표, 옷 경계 계산용), hat, shoes, face, normal_smooth, shadow_merge 등.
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
for _ in range(CFG.get("normal_smooth", 0)):
    acc_ = np.zeros_like(vn); cnt_ = np.zeros(n)
    for a_, b_ in ((0, 1), (1, 2), (2, 0), (1, 0), (2, 1), (0, 2)):
        np.add.at(acc_, tris[:, a_], vn[tris[:, b_]]); np.add.at(cnt_, tris[:, a_], 1)
    vn = (vn + acc_) / (1 + cnt_)[:, None]; vn /= np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12
L = np.array(CFG.get("light", [0.55, 0.6, 0.6])); L /= np.linalg.norm(L)
lit = vn @ L
CID = {c_: i for i, c_ in enumerate(PAL)}

# z 버퍼 래스터 (보간한 깊이와 밝기)
Z = np.full((Hd * SS, Wd * SS), -np.inf); LB = np.zeros_like(Z); CB = np.full(Z.shape, -1)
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
# 그림자: 한 단계, 경계는 살짝 흐려 다시 자름 (그라데이션 없음)
sh = (LB < CFG.get("shadow_thr", 0.05)) & body
shm = Image.fromarray((sh * 255).astype(np.uint8))
k_ = CFG.get("shadow_merge", 0)
if k_: shm = shm.filter(ImageFilter.MaxFilter(k_)).filter(ImageFilter.MinFilter(k_)).filter(ImageFilter.MinFilter(k_)).filter(ImageFilter.MaxFilter(k_))
shm = shm.filter(ImageFilter.GaussianBlur(CFG.get("shadow_blur", 3)))
sh = (np.asarray(shm) > 127) & body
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
ink = np.array(CFG.get("ink", [70, 58, 60])) / 255.0
lm = Image.fromarray((dz * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.GaussianBlur(0.8))
la = np.asarray(lm) / 255.0 * 0.95
cm = Image.fromarray((cb * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.7))
ca = np.asarray(cm) / 255.0 * 0.55
for al in (ca, la):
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
eyes = {s: np.array(pj(f"eye.{s}____head")) for s in ("L", "R")}
for s in (("L", "R") if CFG.get("face", True) else ()):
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
if CFG.get("mouth", True) and ROAR:   # 크게 벌린 입: 윗선은 곧고 아래는 둥글게, 윗니 띠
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
