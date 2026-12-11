"""크로키 시제품 — layer 1 (gesture) + layer 2 (construction), deterministic.
Units: head heights (H). World y-up; rendered y-down.
"""
import math, json, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

# ---------------- canon (rules) ----------------
CANON = {
    "torso_lower": 1.40, "torso_upper": 1.10, "neck": 0.30, "head_h": 1.0, "head_w": 0.80,
    "shoulder_half": 0.90, "hip_half": 0.55,
    "upper_arm": 1.25, "forearm": 0.95, "hand": 0.70,
    "thigh": 1.95, "shin": 1.60, "foot": 1.00,
    "r_upper_arm": (0.22, 0.17), "r_forearm": (0.17, 0.11),
    "r_thigh": (0.34, 0.22), "r_shin": (0.23, 0.13),
}
# joint limits (relative bend, degrees) — the anatomy rules the checker enforces
LIMITS = {"elbow": (0, 150), "knee": (0, 155)}

def up(a):   # direction pointing "up" rotated by a degrees (positive = toward +x)
    r = math.radians(a); return np.array([math.sin(r), math.cos(r)])
def down(a): # direction pointing "down" rotated by a degrees (positive = toward +x)
    r = math.radians(a); return np.array([math.sin(r), -math.cos(r)])

def build(p):
    """pose dict -> joints (world, y-up). Absolute angles; 'far' marks the far-side limbs."""
    C = CANON; J = {}
    J["pelvis"] = np.array([0.0, 0.0])
    J["chest"] = J["pelvis"] + up(p["spine_lower"]) * C["torso_lower"]
    J["neck"] = J["chest"] + up(p["spine_upper"]) * C["torso_upper"]
    J["head_base"] = J["neck"] + up(p["neck"]) * C["neck"]
    J["head_c"] = J["head_base"] + up(p["head"]) * (C["head_h"] / 2 - 0.12)
    f = p.get("facing", 0.0); fs = (1 if f > 0.5 else -1 if f < -0.5 else 0)
    fwd = up(p["spine_lower"] + 90) * fs            # body-forward direction in profile
    J["waist"] = J["pelvis"] + up(p["spine_lower"]) * 0.6 + up(p["spine_lower"] + 90) * fs * 0.10   # lumbar curve (lordosis)
    J["thor"] = J["chest"] + up(p["spine_upper"]) * 0.55 - up(p["spine_upper"] + 90) * fs * 0.13    # thoracic curve (kyphosis)
    J["head_c"] = J["head_c"] + up(p["head"] + 90) * fs * 0.06
    f_ = p.get("facing", 0.0); fs_ = (1 if f_ > 0.5 else -1 if f_ < -0.5 else 0)
    s0 = J["neck"] - up(p["spine_upper"]) * 0.25
    if fs_:   # profile: the shoulder axis points into the screen, so both shoulders overlap at mid-depth (slightly back)
        back = -up(p["spine_upper"] + 90) * fs_ * 0.06; sep = up(p["spine_upper"] + 90) * 0.05
        near = "r" if fs_ > 0 else "l"; farside = "l" if near == "r" else "r"
        J[f"sh_{near}"], J[f"sh_{farside}"] = s0 + back - sep * fs_, s0 + back + sep * fs_
        hb = up(p["spine_lower"] + 90) * 0.05
        J[f"hip_{near}"], J[f"hip_{farside}"] = J["pelvis"] - hb * fs_, J["pelvis"] + hb * fs_
    else:
        sh_dir = up(p["spine_upper"] + 90 + p.get("shoulder_tilt", 0)) * p.get("shoulder_width", 1.0)
        J["sh_r"], J["sh_l"] = s0 + sh_dir * C["shoulder_half"], s0 - sh_dir * C["shoulder_half"]
        # rule 22: raising an arm above horizontal rotates the scapula up, so the shoulder lifts with it
        for s in ("r", "l"):
            lift = max(0.0, min(1.0, (abs(((p[f"arm_{s}"][0] + 180) % 360) - 180) - 90) / 90))
            J[f"sh_{s}"] = J[f"sh_{s}"] + up(p["spine_upper"]) * 0.16 * lift
        hp_dir = up(p["spine_lower"] + 90 + p.get("hip_tilt", 0)) * p.get("hip_width", 1.0)
        J["hip_r"], J["hip_l"] = J["pelvis"] + hp_dir * C["hip_half"], J["pelvis"] - hp_dir * C["hip_half"]
    for s in ("r", "l"):
        a = p[f"arm_{s}"]  # (upper, fore, hand) absolute angles, down-based
        J[f"elb_{s}"] = J[f"sh_{s}"] + down(a[0]) * C["upper_arm"]
        J[f"wri_{s}"] = J[f"elb_{s}"] + down(a[1]) * C["forearm"]
        J[f"hnd_{s}"] = J[f"wri_{s}"] + down(a[2]) * C["hand"]
        g = p[f"leg_{s}"]  # (thigh, shin, foot) ; foot angle: 90 = pointing +x
        J[f"kne_{s}"] = J[f"hip_{s}"] + down(g[0]) * C["thigh"]
        J[f"ank_{s}"] = J[f"kne_{s}"] + down(g[1]) * C["shin"]
        J[f"toe_{s}"] = J[f"ank_{s}"] + down(g[2]) * C["foot"]
    return J

# ---------------- checks (rules that critique the drawing) ----------------
def bend(a_parent, a_child):
    d = (a_child - a_parent + 180) % 360 - 180
    return abs(d)

def check(p, J):
    notes = []
    ok = True
    for s in ("r", "l"):
        e = bend(p[f"arm_{s}"][0], p[f"arm_{s}"][1]); k = bend(p[f"leg_{s}"][0], p[f"leg_{s}"][1])
        if not (LIMITS["elbow"][0] <= e <= LIMITS["elbow"][1]): notes.append(f"팔꿈치({s}) {e:.0f}° 범위 밖"); ok = False
        if not (LIMITS["knee"][0] <= k <= LIMITS["knee"][1]): notes.append(f"무릎({s}) {k:.0f}° 범위 밖"); ok = False
    for s in ("r", "l"):
        a = p[f"arm_{s}"]
        if all(abs(x) <= 15 for x in a):  # arm hanging relaxed
            navel = J["pelvis"][1] + 0.9; hipj = J["pelvis"][1]; midthigh = J["pelvis"][1] - 0.9
            e, w_, f = J[f"elb_{s}"][1], J[f"wri_{s}"][1], J[f"hnd_{s}"][1]
            good = abs(e - navel) < 0.3 and abs(w_ - hipj) < 0.3 and abs(f - midthigh) < 0.35
            notes.append("팔 비례(팔꿈치=배꼽, 손목=고관절, 손끝=허벅지 중간) ✓" if good else
                         f"팔 비례 이탈: 팔꿈치 {e - navel:+.2f}, 손목 {w_ - hipj:+.2f}, 손끝 {f - midthigh:+.2f}")
            ok = ok and bool(good)
    if abs(p.get("facing", 0)) < 0.5:  # front view: knees converge a little, feet stay near hip width
        hip_w = abs(J["hip_r"][0] - J["hip_l"][0]); knee_w = abs(J["kne_r"][0] - J["kne_l"][0]); ank_w = abs(J["ank_r"][0] - J["ank_l"][0])
        if knee_w > hip_w * 1.05: notes.append(f"무릎이 고관절보다 벌어짐 ({knee_w / hip_w:.2f})"); ok = False
        elif ank_w < hip_w * 0.55: notes.append(f"발이 너무 모임/엇갈림 (발 간격 {ank_w / hip_w:.2f}×골반)"); ok = False
        else: notes.append("무릎 모임·발 간격 ✓")
    if p.get("support"):
        w = {"head_c": .08, "chest": .30, "pelvis": .25, "elb_r": .04, "elb_l": .04, "kne_r": .12, "kne_l": .12}
        cog = sum(J[k] * v for k, v in w.items()) / sum(w.values())
        sup = [J[f"ank_{s}"][0] for s in p["support"]] + [J[f"toe_{s}"][0] for s in p["support"]]
        lo, hi = min(sup) - 0.25, max(sup) + 0.25
        if lo <= cog[0] <= hi: notes.append("무게중심이 지지발 위 ✓")
        else: notes.append(f"무게중심이 지지발 밖({cog[0]:+.2f}) — 넘어짐"); ok = False
    if p.get("contrapposto"):
        st = p.get("shoulder_tilt", 0); ht = p.get("hip_tilt", 0)
        if st * ht < 0: notes.append("어깨·골반 역기울기 ✓")
        else: notes.append("어깨·골반이 같은 쪽으로 기울어 뻣뻣함"); ok = False
    return ok, notes

# ---------------- stroke engine ----------------
SS = 3  # supersampling

class Sheet:
    def __init__(self, w, h, seed):
        self.w, self.h = w, h
        rng = np.random.default_rng(seed)
        base = np.ones((h * SS, w * SS, 3), np.float32) * np.array([0.955, 0.93, 0.875])
        grain = rng.normal(0, 0.018, (h, w)).astype(np.float32)
        grain = np.kron(grain, np.ones((SS, SS), np.float32))[..., None]
        self.paper = np.clip(base + grain, 0, 1)
        self.ink = Image.new("RGBA", (w * SS, h * SS), (0, 0, 0, 0))
        self.rng = np.random.default_rng(seed + 1)

    def stroke(self, pts, width, color, alpha=0.8, jitter=0.6, passes=2, taper=True):
        pts = catmull(np.array(pts, np.float32), 10)
        n = len(pts)
        for k in range(passes):
            layer = Image.new("RGBA", self.ink.size, (0, 0, 0, 0)); d = ImageDraw.Draw(layer)
            ph = self.rng.uniform(0, 6.28, 2); fr = self.rng.uniform(1.5, 3.0)
            t = np.linspace(0, 1, n)
            off = np.stack([np.sin(t * fr * 6.28 + ph[0]), np.cos(t * fr * 6.28 + ph[1])], -1) * jitter * (0.6 + 0.4 * k)
            q = (pts + off) * SS
            for i in range(n - 1):
                tt = i / (n - 1)
                prof = (math.sin(math.pi * tt) ** 0.6) if taper else 1.0
                wpx = max(1, int(round(width * SS * (0.35 + 0.65 * prof))))
                a = int(255 * alpha * (0.55 + 0.45 * prof) / (1 + 0.6 * k))
                d.line([tuple(q[i]), tuple(q[i + 1])], fill=(*color, a), width=wpx)
            self.ink = Image.alpha_composite(self.ink, layer)

    def ellipse(self, c, rx, ry, rot, width, color, alpha=0.75, passes=2, start=0, end=360):
        ts = np.radians(np.linspace(start, end, 40))
        r = math.radians(rot)
        x = rx * np.cos(ts); y = ry * np.sin(ts)
        pts = np.stack([c[0] + x * math.cos(r) - y * math.sin(r), c[1] + x * math.sin(r) + y * math.cos(r)], -1)
        self.stroke(pts, width, color, alpha, jitter=0.5, passes=passes, taper=False)

    def occlude(self, polys, strength=0.9):
        m = Image.new("L", self.ink.size, 0); d = ImageDraw.Draw(m)
        for poly in polys:
            d.polygon([tuple(np.array(pt) * SS) for pt in poly], fill=255)
        m = m.filter(ImageFilter.GaussianBlur(SS * 1.5))
        ink = np.asarray(self.ink, np.float32)
        ink[..., 3] *= (1 - strength * np.asarray(m, np.float32) / 255)
        self.ink = Image.fromarray(ink.astype(np.uint8), "RGBA")

    def text(self, xy, s, size, color=(90, 70, 60)):
        d = ImageDraw.Draw(self.ink); d.text((xy[0] * SS, xy[1] * SS), s, font=font(size * SS), fill=(*color, 230))

    def image(self):
        ink = np.asarray(self.ink, np.float32) / 255
        a = ink[..., 3:4]
        out = self.paper * (1 - a) + ink[..., :3] * a * 0.98 + self.paper * a * 0.02
        im = Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8))
        return im.resize((self.w, self.h), Image.LANCZOS)

def catmull(P, seg):
    if len(P) < 3: return P
    P = np.vstack([P[0], P, P[-1]]); out = []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        for t in np.linspace(0, 1, seg, endpoint=False):
            t2, t3 = t * t, t * t * t
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    out.append(P[-2]); return np.array(out)

_fonts = {}
def font(sz):
    if sz not in _fonts:
        for f in ["/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
                  "/System/Library/Fonts/AppleSDGothicNeo.ttc", "/System/Library/Fonts/Supplemental/AppleGothic.ttf",
                  "C:/Windows/Fonts/malgun.ttf"]:
            try: _fonts[sz] = ImageFont.truetype(f, sz); break
            except Exception: pass
        else:
            _fonts[sz] = ImageFont.load_default()
    return _fonts[sz]

# ---------------- drawing a figure ----------------
GESTURE = (196, 60, 52)    # red pencil for the line of action
GRAPH = (52, 48, 56)       # graphite for construction

def draw_figure(sh, p, J, box):
    x0, y0, bw, bh = box
    ys = [v[1] for v in J.values()] + [J["head_c"][1] + 0.5]
    xs = [v[0] for v in J.values()]
    top, bot = max(ys), min(ys)
    scale = (bh * 0.80) / (top - bot)
    cx = (max(xs) + min(xs)) / 2
    def P(v):
        return np.array([x0 + bw / 2 + (v[0] - cx) * scale, y0 + bh * 0.08 + (top - v[1]) * scale])
    u = scale
    f = p.get("facing", 0.0); side = abs(f) > 0.5; fs = (1 if f > 0.5 else -1 if f < -0.5 else 0)
    back_vec = np.array([-fs, 0.0])                       # screen direction of the figure's back
    far = set(p.get("far", []))
    is_far = lambda s_: s_ in far

    # ---- limb contour with muscle bulges (asymmetric) ----
    PROF = {  # (back/outer bulge, t), (front/inner bulge, t)  as fraction of radius
        "upper_arm": ((0.16, 0.28), (0.14, 0.50)), "forearm": ((0.22, 0.22), (0.10, 0.18)),
        "thigh": ((0.12, 0.35), (0.18, 0.40)), "shin": ((0.38, 0.28), (0.02, 0.5)),
    }
    def limb_poly(a, b, r0, r1, kind):
        A, B = P(J[a]), P(J[b]); d = B - A; L = np.linalg.norm(d) + 1e-6; n = np.array([-d[1], d[0]]) / L
        if side:
            sb = 1.0 if np.dot(n, back_vec) >= 0 else -1.0
        else:  # front view: outer side away from the body center line
            sb = 1.0 if np.dot(n, A - P(J["pelvis"])) >= 0 else -1.0
        (bb, tb), (fb, tf) = PROF[kind]
        def side_pts(sign, bulge, tb_):
            pts = []
            for t in (0.0, tb_, 0.7, 1.0):
                r = r0 + (r1 - r0) * t
                extra = bulge * math.exp(-((t - tb_) / 0.22) ** 2)
                pts.append(A + d * t + n * sign * (r * (1 + extra)) * u)
            return pts
        return side_pts(sb, bb, tb), side_pts(-sb, fb, tf)

    def draw_limb(a, b, r0, r1, kind, s_):
        w, al = (u * 0.02, 0.42) if is_far(s_) else (u * 0.03, 0.82)
        A_side, B_side = limb_poly(a, b, r0, r1, kind)
        sh.stroke(A_side, w, GRAPH, alpha=al, jitter=u * 0.006)
        sh.stroke(B_side, w, GRAPH, alpha=al, jitter=u * 0.006)
        return A_side + B_side[::-1]

    def limbs_of(s_):
        polys = []
        polys.append(draw_limb(f"sh_{s_}", f"elb_{s_}", *CANON["r_upper_arm"], "upper_arm", s_))
        polys.append(draw_limb(f"elb_{s_}", f"wri_{s_}", *CANON["r_forearm"], "forearm", s_))
        polys.append(draw_limb(f"hip_{s_}", f"kne_{s_}", *CANON["r_thigh"], "thigh", s_))
        polys.append(draw_limb(f"kne_{s_}", f"ank_{s_}", *CANON["r_shin"], "shin", s_))
        w, al = (u * 0.02, 0.42) if is_far(s_) else (u * 0.03, 0.8)
        for j in (f"elb_{s_}", f"kne_{s_}"):
            sh.ellipse(P(J[j]), u * 0.12, u * 0.12, 0, w * 0.7, GRAPH, alpha=al * 0.55, passes=1)
        W_, Hn = P(J[f"wri_{s_}"]), P(J[f"hnd_{s_}"]); dd = Hn - W_; nn = np.array([-dd[1], dd[0]]) / (np.linalg.norm(dd) + 1e-6)
        hand = [W_ + nn * u * 0.09, Hn + nn * u * 0.12 - dd * 0.15, Hn, Hn - nn * u * 0.12 - dd * 0.15, W_ - nn * u * 0.09]
        sh.stroke(hand, w, GRAPH, alpha=al, jitter=u * 0.005, taper=False)
        A_ = P(J[f"ank_{s_}"])
        if side:
            T_ = P(J[f"toe_{s_}"]); heel = A_ + np.array([-(T_ - A_)[0] * 0.2, u * 0.13])
            foot = [heel, A_ - np.array([0, u * 0.06]), T_ - np.array([0, u * 0.02]), T_ + np.array([0, u * 0.08]), heel]
        else:  # front view: foot foreshortened, toes slightly out
            out = 1 if A_[0] >= P(J["pelvis"])[0] else -1
            foot = [A_ + np.array([-u * 0.14, 0]), A_ + np.array([u * 0.14, 0]),
                    A_ + np.array([out * u * 0.22 + u * 0.12, u * 0.32]), A_ + np.array([out * u * 0.22 - u * 0.12, u * 0.34]),
                    A_ + np.array([-u * 0.14, 0])]
        sh.stroke(foot, w, GRAPH, alpha=al, jitter=u * 0.005, taper=False)
        polys.append(foot)
        return polys

    # ---- 1) far-side limbs first (they will be partly hidden) ----
    for s_ in ("r", "l"):
        if is_far(s_):
            limbs_of(s_)

    # torso silhouette for occlusion: ribcage + abdomen + pelvis
    s0w = J["neck"] - up(p["spine_upper"]) * 0.25          # shoulder-line centre (sternal notch level)
    if side:
        rib_c = (J["chest"] + J["thor"]) / 2 + up(p["spine_upper"]) * 0.12; rib_w, rib_h = 0.40, 0.76
    else:   # rule 21: front ribcage is an egg taller than wide, its top tucked just under the shoulder line
        rib_w, rib_h = 0.60, 0.82
        rib_c = s0w - up(p["spine_upper"]) * (rib_h + 0.04)
    rib_poly = []
    rr = math.radians(p["spine_upper"])
    for t in np.linspace(0, 2 * math.pi, 28):
        x, y = rib_w * math.cos(t), rib_h * math.sin(t)
        if not side and y > 0: x *= 1 - 0.18 * (y / rib_h) ** 2   # narrower at the top (upper ribs), widest low
        rib_poly.append(P(rib_c + np.array([x * math.cos(rr) + y * math.sin(rr), -x * math.sin(rr) + y * math.cos(rr)])))
    hl, hr = P(J["hip_l"]), P(J["hip_r"])
    tilt = math.radians(10 * fs)  # anterior pelvic tilt in profile
    dn3 = down(p["spine_lower"] + 10 * fs) * 0.6 * u; dn = np.array([dn3[0], -dn3[1]])
    if side:  # pelvis seen from the side: a forward-tilted bowl, glutes behind
        pc = P(J["pelvis"]); pel = []
        rr_ = math.radians(p["spine_lower"] + 12 * fs)
        for t in np.linspace(0, 2 * math.pi, 26, endpoint=False):
            x, y = 0.50 * math.cos(t), 0.40 * math.sin(t)
            if x * fs < 0: x *= 1.12           # fuller at the back (glutes) as part of the same contour
            pel.append(pc + np.array([x * math.cos(rr_) - y * math.sin(rr_), x * math.sin(rr_) + y * math.cos(rr_)]) * u + np.array([-fs * u * 0.04, u * 0.10]))
    else:
        inset = (hr - hl) * 0.18
        pel = [hl, hr, hr + dn - inset, hl + dn + inset]
    waist_l = P(J["waist"]) + (hl - hr) * 0.42; waist_r = P(J["waist"]) - (hl - hr) * 0.42
    torso_occ = rib_poly + [waist_r, hr, hr + dn, hl + dn, hl, waist_l]

    # ---- 2) occlude far limbs behind the body ----
    if far:
        sh.occlude([torso_occ])

    # ---- 3) gesture (line of action) ----
    lead = p.get("lead_leg", "r")
    g = [J["head_c"] + up(p["head"]) * 0.45, J["head_base"], J["thor"], J["waist"], J["pelvis"], J[f"kne_{lead}"], J[f"ank_{lead}"]]
    sh.stroke([P(v) for v in g], u * 0.07, GESTURE, alpha=0.8, jitter=u * 0.02, passes=2)
    for s_ in ("r", "l"):
        if not is_far(s_):
            sh.stroke([P(J[f"sh_{s_}"]), P(J[f"elb_{s_}"]), P(J[f"wri_{s_}"])], u * 0.035, GESTURE, alpha=0.45, jitter=u * 0.02, passes=1)

    # ---- 4) torso construction ----
    sh.stroke(rib_poly + [rib_poly[0]], u * 0.03, GRAPH, alpha=0.75, jitter=u * 0.006, taper=False)
    sh.stroke(pel + [pel[0]], u * 0.03, GRAPH, alpha=0.75, jitter=u * 0.006, taper=False)
    if not side:
        for s_, sg in (("r", 1), ("l", -1)):
            sp_ = J[f"sh_{s_}"]; hp_ = J[f"hip_{s_}"]
            armpit = sp_ + down(p["spine_upper"]) * 0.42 - up(p["spine_upper"] + 90) * sg * 0.14
            waist = J["waist"] + up(p["spine_lower"] + 90) * sg * 0.48
            hip_out = hp_ + up(p["spine_lower"] + 90) * sg * 0.14 - up(p["spine_lower"]) * 0.05
            sh.stroke([P(armpit), P((armpit + waist) / 2 + up(p["spine_lower"] + 90) * sg * 0.03), P(waist), P(hip_out)], u * 0.026, GRAPH, alpha=0.7, jitter=u * 0.005)
    # S-curve spine
    sh.stroke([P(J["head_base"]), P(J["neck"]), P(J["thor"]), P(J["chest"]), P(J["waist"]), P(J["pelvis"])], u * 0.022, GRAPH, alpha=0.45, jitter=u * 0.006)
    # neck: in profile it leans forward; front: two lines
    nb, nh = P(J["neck"]), P(J["head_base"]); dd = nh - nb; nn = np.array([-dd[1], dd[0]]) / (np.linalg.norm(dd) + 1e-6)
    for sg in (1, -1):
        sh.stroke([nb + sg * nn * u * 0.19, nh + sg * nn * u * 0.15], u * 0.025, GRAPH, alpha=0.65, jitter=u * 0.005)
    # trapezius: slope from the neck down to the shoulders
    for s_ in ("r", "l"):
        if is_far(s_):
            continue
        shp = P(J[f"sh_{s_}"]); nk = (nb + nh) / 2
        if side:
            nk = nk + np.array([-fs * u * 0.12, 0])
        if side:
            mid = nk + (shp - nk) * 0.5 + np.array([0, -u * 0.10])
            sh.stroke([nk, mid, shp + np.array([0, -u * 0.12])], u * 0.028, GRAPH, alpha=0.75, jitter=u * 0.005)
        else:
            # rule 21: front trapezius runs from the side of the neck down to the shoulder top as a gently
            # concave slope (no dome); the clavicle below it is a shallow V, nearly level
            sgn = 1 if s_ == "r" else -1
            ax = up(p["spine_upper"] + 90) * sgn; ay = up(p["spine_upper"])
            n0 = P(J["neck"] + ax * 0.17 + ay * 0.10)
            s_top = P(J[f"sh_{s_}"] + ay * 0.10 - ax * 0.04)
            mid = (n0 + s_top) / 2 + np.array([0, u * 0.04])
            sh.stroke([n0, mid, s_top], u * 0.028, GRAPH, alpha=0.75, jitter=u * 0.005)
            notch = P(s0w - ay * 0.05)
            sh.stroke([notch + (shp - notch) * 0.06, notch + (shp - notch) * 0.55 + np.array([0, -u * 0.03]), shp - (shp - notch) * 0.10],
                      u * 0.02, GRAPH, alpha=0.45, jitter=u * 0.004)
        sh.ellipse(shp, u * 0.17, u * 0.17, 0, u * 0.02, GRAPH, alpha=0.4, passes=1)   # deltoid cap

    # ---- 5) head: profile is as deep as it is tall ----
    hc = P(J["head_c"]); rot = p["head"]
    rx = 0.40 + (0.07 if side else 0.0)
    hc2 = hc + (np.array([-fs * u * 0.05, 0]) if side else 0)
    sh.ellipse(hc2, u * rx, u * 0.50, rot, u * 0.03, GRAPH)
    if side:
        rr2 = math.radians(rot)
        def hp(x, y): return hc2 + np.array([x * math.cos(rr2) - y * math.sin(rr2), x * math.sin(rr2) + y * math.cos(rr2)]) * u
        sh.stroke([hp(-fs * 0.05, 0.22), hp(fs * 0.12, 0.47), hp(fs * 0.36, 0.44), hp(fs * 0.42, 0.18)], u * 0.025, GRAPH, alpha=0.7, jitter=u * 0.004)  # jaw
        sh.stroke([hp(-fs * 0.40, 0.02), hp(fs * 0.44, 0.02)], u * 0.015, GRAPH, alpha=0.4, jitter=u * 0.003, taper=False)  # brow line
        sh.ellipse(hp(-fs * 0.05, 0.08), u * 0.06, u * 0.09, 0, u * 0.015, GRAPH, alpha=0.5, passes=1)  # ear
    else:
        sh.ellipse(hc, u * 0.40 * abs(math.cos(math.radians(f * 90))) + 1, u * 0.50, rot, u * 0.02, GRAPH, alpha=0.5, passes=1, start=-90, end=90)
        sh.ellipse(hc, u * 0.40, u * 0.10, rot, u * 0.018, GRAPH, alpha=0.45, passes=1, start=0, end=180)

    # ---- 6) near limbs on top: they cover the torso lines behind them ----
    issues = []
    def inside(pt, poly):
        from matplotlib.path import Path
        return Path(np.array(poly)).contains_point(tuple(pt))
    for s_ in ("r", "l"):
        if not is_far(s_):
            W_ = P(J[f"wri_{s_}"])
            if not side and inside(W_, torso_occ):
                issues.append(f"손목({s_})이 몸통 안쪽 — 손이 몸을 뚫음")
            arm_polys = [limb_poly(f"sh_{s_}", f"elb_{s_}", *CANON["r_upper_arm"], "upper_arm"),
                         limb_poly(f"elb_{s_}", f"wri_{s_}", *CANON["r_forearm"], "forearm")]
            sh.occlude([a_ + b_[::-1] for a_, b_ in arm_polys], strength=0.95)
            limbs_of(s_)
    if p.get("support"):
        gy = max(P(J[f"ank_{s}"])[1] for s in p["support"]) + u * (0.14 if side else 0.36)
        sh.stroke([(x0 + bw * 0.12, gy), (x0 + bw * 0.88, gy)], u * 0.02, GRAPH, alpha=0.3, jitter=u * 0.01)
    return issues

# ---------------- canon checks (static) ----------------
def canon_check():
    C = CANON
    top_to_hip = C["head_h"] - 0.12 + C["neck"] + C["torso_lower"] + C["torso_upper"] + 0.12
    legs = C["thigh"] + C["shin"] + 0.15
    height = top_to_hip + legs
    half_span = C["shoulder_half"] - 0.05 + C["upper_arm"] + C["forearm"] + C["hand"]
    notes = []
    notes.append(f"키 {height:.2f}머리")
    notes.append(("다리=키의 1/2 ✓" if abs(legs / height - 0.5) < 0.02 else f"다리 비율 {legs / height:.2f} (기준 0.50)"))
    notes.append(("팔 벌린 폭=키 ✓" if abs(2 * half_span - height) < 0.25 else f"팔 벌린 폭 {2 * half_span:.2f} ≠ 키 {height:.2f}"))
    return notes

# ---------------- poses ----------------
POSES = json.load(open(sys.argv[1]))
CW, CH = 560, 760
cols = 3; rows = math.ceil(len(POSES) / cols)
sheet = Sheet(CW * cols, CH * rows + 110, seed=42)
sheet.text((24, 18), "크로키 연습 02 — S자 척추 · 승모근 · 근육 윤곽 · 겹침 · 측면 머리   [" + " · ".join(canon_check()) + "]", 28, (70, 50, 45))
report = []
for i, p in enumerate(POSES):
    J = build(p)
    ok, notes = check(p, J)
    box = (CW * (i % cols), 70 + (CH + 20) * (i // cols), CW, CH - 80)
    for iss in draw_figure(sheet, p, J, box):
        notes.append(iss); ok = False
    sheet.text((box[0] + 22, box[1] + box[3] + 6), f"{i + 1}. {p['name']}", 22, (70, 50, 45))
    for k, nline in enumerate(notes):
        sheet.text((box[0] + 22, box[1] + box[3] + 32 + k * 19), nline, 15, (40, 110, 60) if "✓" in nline else (180, 50, 40))
    report.append({"pose": p["name"], "ok": ok, "notes": notes})
sheet.image().save(sys.argv[2])
print(json.dumps(report, ensure_ascii=False, indent=1))
