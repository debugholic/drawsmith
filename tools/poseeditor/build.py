"""자세 편집기 만들기: 골격(체형 + 화풍) + 관절 범위 + 미리 넣을 자세 + 몸 메시 → index.html, mesh.json.

usage: python tools/poseeditor/build.py --body <골격 체형> [--style <화풍>] --mesh-body <몸 파일>
                                       [--preset "이름=자세.json" ...] -o <출력 폴더>
mesh.json은 drawsmith body와 같은 계산(뼈 맞춤 + 선형 스키닝)을 브라우저에서 하도록 쉬는 자세 자료를 담는다.
체형·자세 값은 입력 파일에서만 온다. 이 폴더에는 값을 두지 않는다."""
import argparse, base64, json, math, shutil, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
from drawsmith.io import style as st
from drawsmith.io.files import read_json, skeleton_from_data
from drawsmith.skeleton.schema import parse_pose
from drawsmith.skeleton.solve import solve
from drawsmith.figure import bodymesh as bm

ap = argparse.ArgumentParser()
ap.add_argument("--body", required=True); ap.add_argument("--style"); ap.add_argument("--mesh-body", required=True)
ap.add_argument("--preset", action="append", default=[]); ap.add_argument("--muscle", help="근육·지방 층 자료 (json, 몸 메시와 같은 정점 순서)"); ap.add_argument("--head", help="머리 메시 자료 (head.js가 읽는 json). 주면 몸 메시의 머리 대신 그림"); ap.add_argument("--start", help="처음 근육량,체지방 (예: 2.2,0.85). 없으면 근육 자료의 처음 값"); ap.add_argument("--expr", help="표정 자료 (--head와 함께)"); ap.add_argument("--hair", help="머리카락 자료 (--head와 함께)"); ap.add_argument("-o", "--out", required=True)
ARGS = ap.parse_args()
data = read_json(ARGS.body, "b")
if ARGS.style: data, _ = st.apply(data, st.load(ARGS.style))
sk = skeleton_from_data(data)
N = sk.names
out = {"names": list(N), "parents": list(sk.parents), "offsets": sk.offsets.round(6).tolist(),
       "root": sk.root_position.round(6).tolist(), "frames": sk.frames.round(6).tolist(),
       "chains": {k: list(v) for k, v in sk.chains.items()}, "ranges": data.get("joint_ranges", {}), "mass": data.get("segment_mass", {}),
       "sign": data.get("sign_conventions", {})}

def rot_about(W1, W0, d):
    R = W0 @ W1.T
    ang = math.degrees(math.atan2((R[2, 1] - R[1, 2]) * d[0] + (R[0, 2] - R[2, 0]) * d[1] + (R[1, 0] - R[0, 1]) * d[2], np.trace(R) - 1))
    return ang

def convert(path, label):
    src = json.load(open(path))
    s0 = solve(sk, parse_pose(src, sk))
    P0, W0 = s0.positions, s0.rotations
    ik = {}
    for c, (r, m, e) in sk.chains.items():
        ik[c] = {"target": P0[e].round(5).tolist(), "pole": (P0[m] - P0[r]).round(5).tolist(), "hinge": True}
    rots = {}
    curve_j = {j for cv in src.get("curves", []) for j in cv["joints"]}
    ikj = {N[i] for ch in sk.chains.values() for i in ch[:2]}
    for j, v in src.get("rotations", {}).items():
        if j in ikj: continue
        if j in curve_j:
            if "twist" in v: rots[j] = {"twist": v["twist"]}
            continue
        rots[j] = dict(v)
    pose = {"format": "drawsmith.pose/1", "camera": src.get("camera", {"view": "three_quarter_left"}),
            "curves": src["curves"], "ik": ik, "rotations": rots,
            "reference": {"subject": label, "source": "자세 편집기 미리 넣은 자세", "license": "own"}}
    if src.get("values"): pose["values"] = dict(src["values"])   # 손가락·발가락 값
    # 경첩 사슬: 뿌리 비틀림은 굽힘 평면이 정하므로, 가운데 비틀림만 원래 손·발 방향에 맞춤
    for c, (r, m, e) in sk.chains.items():
        for j in (m,):
            s1 = solve(sk, parse_pose(pose, sk))
            d = s1.positions[[k for k in range(len(N)) if sk.parents[k] == j][0]] - s1.positions[j]
            d = d / np.linalg.norm(d)
            tw = rot_about(s1.rotations[j], W0[j], d)
            prev = pose["rotations"].get(N[j], {}).get("twist", 0.0)
            pose["rotations"][N[j]] = {"twist": round(prev + tw, 3)}
    s2 = solve(sk, parse_pose(pose, sk))
    err = float(np.abs(s2.positions - P0).max())
    print(label, "최대 차이", round(err, 6), file=sys.stderr)
    return pose

out["presets"] = []
if not ARGS.preset:   # 자세 파일을 안 주면 골격 쉬는 자리로 선 자세 하나
    s0 = solve(sk, parse_pose({"format": "drawsmith.pose/1", "rotations": {}}, sk))
    J = {nm: s0.positions[i].round(5).tolist() for i, nm in enumerate(N)}
    curve = [j for j in ("pelvis", "waist", "chest", "neck", "head", "head_top") if j in J]
    # 곧게 편 팔다리는 닿음 경계: 팔은 손을 조금 안쪽으로, 다리는 몸통을 조금 내려 무릎을 살짝 굽힘
    ik = {c: {"target": (s0.positions[r] + (0.98 if c.startswith("arm") else 1.0) * (s0.positions[e] - s0.positions[r])).round(5).tolist(),
               "pole": (s0.positions[m] - s0.positions[r] + [0, 0, -0.3 if c.startswith("arm") else 0.3]).round(5).tolist(), "hinge": True}
          for c, (r, m, e) in sk.chains.items()}   # 팔꿈치는 뒤, 무릎은 앞
    out["presets"].append({"name": "선 자세", "pose": {"format": "drawsmith.pose/1", "camera": {"view": "three_quarter_left"},
                           "curves": [{"id": "gesture", "points": [[x, round(y - 0.02, 5), z] for x, y, z in (J[j] for j in curve)], "joints": curve}], "ik": ik, "rotations": {}}})
for p in ARGS.preset:
    name, path = p.split("=", 1)
    out["presets"].append({"name": name, "pose": convert(path, name)})

# ---------- 몸 메시 ----------
mb = Path(ARGS.mesh_body).resolve(); base = mb.parent
spec = json.load(open(mb))
V, F = bm.read_obj(bm._path(base, spec["mesh"]["obj"], "o"), spec["mesh"].get("groups"))
n = len(V)
for t in spec["targets"]:
    V = V + t["weight"] * bm.read_target(bm._path(base, t["file"], "t"), n)
sk = bm._json(base / spec["rig"]["skeleton"]); wts = bm._json(base / spec["rig"]["weights"])["weights"]
joints = {k: V[np.asarray(i)].mean(0) for k, i in sk["joints"].items()}
bones = bm.add_helpers(spec, dict(sk["bones"]), joints); wts = bm.reweight(bm._expand(spec.get("reweight", []), spec["sides"], "reweight"), wts, V, joints, bones)
unit = spec["place"]["unit"]; at = joints[spec["place"]["at"]]
L = lambda p: (p - at) / unit
aims = {}
for it, w in bm._expand(spec["aim"], spec["sides"], "aim"):
    aims[it["bone"]] = {"dir": it["dir"], "roll": it.get("roll"), "at": it.get("at"), "stretch": it.get("stretch"), "tailj": it.get("tail"),
                        "volume": it.get("volume", 0), "girth": it.get("girth", 1), "twist": it.get("twist", 1), "along": it.get("along")}
bends = {}
for it, w in bm._expand(spec.get("bend", []), spec["sides"], "bend"):
    ax = it["axis"]
    if isinstance(ax, dict) and "side" in ax: ax = ax["side"][0 if w.endswith(".left") else 1]
    ax = np.asarray(ax, float); ax = (ax / np.linalg.norm(ax)).round(6).tolist()
    bends.setdefault(it["bone"], {"bend": []})["bend"].append({"axis": ax, "angle": it.get("angle", 0), "factor": it.get("factor", 1.0)})
OWN = set(aims) | set(bends)
order = []
def visit(b):
    if b in order: return
    p = bones[b].get("parent")
    if p: visit(p)
    order.append(b)
for b in sorted(bones): visit(b)
eff = {}
for b in order:
    p = bones[b].get("parent")
    eff[b] = b if b in OWN else (eff[p] if p else None)
A = [b for b in order if b in OWN]
ai = {b: i + 1 for i, b in enumerate(A)}
def apar(b):
    p = bones[b].get("parent")
    while p and p not in OWN: p = bones[p].get("parent")
    return ai[p] if p else 0
bonelist = [{"name": b, "parent": apar(b), "head": L(joints[bones[b]["head"]]).round(6).tolist(),
             "tail": L(joints[(aims[b]["tailj"] if b in aims else None) or bones[b]["tail"]]).round(6).tolist(), **(aims[b] if b in aims else bends[b])} for b in A]
used = sorted({i for f in F for i in f}); remap = {v: i for i, v in enumerate(used)}; m = len(used)
acc = [dict() for _ in range(m)]
best = np.full(m, -1.0); bestb = [None] * m
for b in sorted(wts):
    arr = np.asarray(wts[b], dtype=float).reshape(-1, 2)
    for vi, w in arr:
        vi = int(vi)
        if vi not in remap: continue
        j = remap[vi]; e = ai.get(eff[b], 0) if eff[b] else 0
        acc[j][e] = acc[j].get(e, 0) + w
        if w > best[j]: best[j] = w; bestb[j] = b
K = 8   # 정점당 뼈 수 (어깨뼈 맞춤이 들어가면 6은 모자람)
idx = np.zeros((m, K), np.uint8); wt = np.zeros((m, K), np.float32); mx = 0; lost = 0
for j, d in enumerate(acc):
    if not d: d = {0: 1.0}
    it = sorted(d.items(), key=lambda x: -x[1]); mx = max(mx, len(it)); s = sum(w for _, w in it)
    lost = max(lost, sum(w for _, w in it[K:]) / s)
    it = it[:K]; s2 = sum(w for _, w in it)
    for k, (e, w) in enumerate(it): idx[j, k] = e; wt[j, k] = w / s2
# 머리 배율 가중치
sc = (spec.get("scale") or [{"bone": "head", "factor": 1.0}])[0]; sub = {sc["bone"]}
for c in order:
    if bones[c].get("parent") in sub: sub.add(c)
hw = np.zeros(m); ws = np.zeros(m)
for b in wts:
    arr = np.asarray(wts[b], dtype=float).reshape(-1, 2)
    for vi, w in arr:
        if int(vi) in remap:
            ws[remap[int(vi)]] += w
            if b in sub: hw[remap[int(vi)]] += w
hw = np.clip(hw / np.maximum(ws, 1e-12), 0, 1).astype(np.float32)
def pick(b):
    if b is None: return "pelvis"
    s = {"L": "left", "R": "right"}.get(b[-1]) if b[-2:-1] == "." else None
    k = b.split(".")[0]
    for pre, j in [("upperarm", "shoulder"), ("lowerarm", "elbow"), ("wrist", "wrist"), ("finger", "wrist"), ("metacarpal", "wrist"),
                   ("upperleg", "hip"), ("lowerleg", "knee"), ("foot", "ankle"), ("toe", "ankle"), ("clavicle", "clavicle"),
                   ("shoulder01", "clavicle")]:
        if k.startswith(pre): return f"{j}.{s}" if s else j
    if k == "breast": return "chest"
    if k in ("root", "pelvis", "spine05", "spine04"): return "pelvis"
    if k in ("spine03", "spine02"): return "waist"
    if k == "spine01": return "chest"
    if k.startswith("neck"): return "neck"
    return "head"
names = out["names"]
pj = np.array([names.index(pick(b)) for b in bestb], np.uint8)
tri = []
for f in F:
    f = [remap[i] for i in f]
    for k in range(1, len(f) - 1): tri.append([f[0], f[k], f[k + 1]])
tri = np.array(tri, np.uint16)
b64 = lambda a: base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()
Vl = L(V[used]).astype(np.float32)
keep = []
for z in bm.keep_zones(bm._expand(spec.get("keep", []), spec["sides"], "keep"), bones, wts, n, OWN, order):
    mk = bm.ellipsoid(z["where"], z["w"] + ".where", V[z["vertices"]], joints, bones) if z["where"] else np.ones(len(z["vertices"]))
    sel = [(remap[v], f, q) for v, f, q in zip(z["vertices"], z["frac"], mk) if v in remap]
    keep.append({"p": ai.get(eff[z["parent"]], 0) if eff[z["parent"]] else 0, "c": ai[z["bone"]],
                 "I": b64(np.array([v for v, _, _ in sel], np.uint16)), "F": b64(np.array([f for _, f, _ in sel], np.float32)),
                 "M": b64(np.array([q for _, _, q in sel], np.float32)),
                 "A": None if bm.keep_axis(z) is None else [float(x) for x in bm.keep_axis(z)]})
along = []   # along: roll을 뼈를 따라 나눔 (drawsmith bodymesh along과 같은 계산). 정점마다 되돌릴 몫(B)과 그 뼈 무게(W)
def under(g):   # 편집기 뼈 목록에서 g 아래에 달린 뼈들
    out = set()
    for b in A:
        p = bonelist[ai[b] - 1]["parent"]
        while p and p != ai[g]: p = bonelist[p - 1]["parent"]
        if p and b != g: out.add(ai[b])
    return out
for g in A:
    al = aims[g]["along"] if g in aims else None
    if not al or aims[g]["roll"] is None: continue
    back = 1 - bm.along_weight(V[used], joints[bones[g]["head"]], joints[aims[g]["tailj"] or bones[g]["tail"]], al[0], al[1])
    wg = (wt * (idx == ai[g])).sum(1); sel = np.nonzero((wg > 0) & (back > 0))[0]
    # 정점마다 이 돌림을 받은 몫 (이 뼈 몫은 뼈를 따른 자리만큼, 아래 뼈 몫은 전부): 근육 층이 살을 넓게 펼 때 돌림을 풀었다가 다시 돌리는 데 씀
    got = wg * (1 - back) + (wt * np.isin(idx, sorted(under(g)))).sum(1); rs = np.nonzero(got > 1e-4)[0]
    along.append({"b": ai[g], "I": b64(sel.astype(np.uint16)), "B": b64(back[sel].astype(np.float32)), "W": b64(wg[sel].astype(np.float32)),
                  "RI": b64(rs.astype(np.uint16)), "RF": b64(got[rs].astype(np.float32))})
corr = []   # correct: 자세별 보정 모양 (drawsmith bodymesh correct와 같은 계산)
for it in bm.correct_items(spec, base, bones, n):
    r = joints[bones[it["bone"]]["tail"]] - joints[bones[it["bone"]]["head"]]
    ks = []
    for d, D in it["keys"]:
        sel = [i for i in np.where(np.abs(D).sum(1) > 0)[0] if i in remap]
        ks.append({"d": [float(x) for x in d], "I": b64(np.array([remap[i] for i in sel], np.uint16)),
                   "D": b64((D[sel] / unit).astype(np.float32))})
    corr.append({"p": ai.get(eff[it["parent"]], 0) if eff[it["parent"]] else 0, "c": ai.get(eff[it["bone"]], 0) if eff[it["bone"]] else 0,
                 "r": (r / np.linalg.norm(r)).tolist(), "s": it["sigma"], "K": ks})
mesh = {"count": m, "keep": keep, "along": along, "correct": corr, "tris": len(tri), "bones": bonelist, "scale": {"bone": A.index(sc["bone"]) + 1 if sc["bone"] in A else 0, "factor": sc["factor"]},
        "V": b64(Vl), "I": b64(tri), "K": K, "BI": b64(idx), "BW": b64(wt), "HW": b64(hw), "PJ": b64(pj),
        "license": "MakeHuman 1.1 base mesh and targets, CC0",
        "vid": b64(np.array(used, np.uint16)), "unit": float(unit),   # 당기기 붓: 원래 정점 번호와 몸 단위 (저장한 값을 target으로)
        "landmarks": {k: remap[int(v)] for k, v in (spec.get("landmarks") or {}).items() if int(v) in remap}}
if ARGS.muscle:
    mesh["muscle"] = json.load(open(ARGS.muscle))
print("메시", m, "정점,", len(tri), "삼각형, 맞춘 뼈", len(A), ", 잘린 무게 최대", round(lost, 4), file=sys.stderr)

# ---------- 쪽 ----------
od = Path(ARGS.out); od.mkdir(parents=True, exist_ok=True)
json.dump(mesh, open(od / "mesh.json", "w"))
if ARGS.start: out["start"] = [float(x) for x in ARGS.start.split(",")]
if ARGS.head: shutil.copyfile(ARGS.head, od / "head.json"); out["head"] = "head.json"
if ARGS.head and ARGS.expr: shutil.copyfile(ARGS.expr, od / "expr.json"); out["expr"] = "expr.json"
if ARGS.head and ARGS.hair: shutil.copyfile(ARGS.hair, od / "hair.json"); out["hair"] = "hair.json"
page = (HERE / "page.html").read_text(encoding="utf-8")
for key, f in (("__SOLVER__", ("solver.js",)), ("__CHECKS__", ("checks.js",)), ("__APP__", ("muscle.js", "contact.js", "head.js", "app.js", "sculpt.js"))):
    page = page.replace(key, "\n".join((HERE / x).read_text(encoding="utf-8") for x in f))
page = page.replace("__DATA__", json.dumps(out, ensure_ascii=False).replace("<", "\\u003c"))
(od / "index.html").write_text(page, encoding="utf-8")
print("→", od / "index.html", od / "mesh.json", file=sys.stderr)
