"""입체 몸의 사본을 바라는 치수에 맞추고(resize), 다 된 몸을 기준에 견주어 잰다(gauge) (ARCHITECTURE.md D-37).

굵기의 배수를 손으로 찾지 않는다. 줄자를 대는 자리와 바라는 둘레를 적으면 잴 때마다 배수를 고쳐 맞춘다.
어디를 얼마로 할지, 무엇이 흠인지는 모두 파일이 정하고 도구는 부위 이름을 모른다. 길이는 모두 `unit`을 곱한 값이다.

치수 파일:
    {"format": "drawsmith.resize/1", "unit": 25.7,
     "soften": {"much": 0.6, "passes": 150, "behind": 0.33, "above": [110, 121]},   굴곡을 덜어 내는 몫. behind는 뒤쪽의 몫
     "still": {"labels": [9, 14], "above": [151, 157]},                             그대로 두는 곳
     "rows": [{"joints": ["a", "b", "c"], "sides": {"left": [7, 8], "right": [12, 13]}, "carry": ["d"],
               "at": [[0, 1.03], [0.3, {"tape": 31.5}], [1, 1]]}],                  관절을 잇는 줄. 0은 첫 관절, 1은 끝 관절
     "middle": {"at": [[100, {"tape": 93}], [113, {"tape": 83, "deep": 1.05}], [134, [0.97, 0.93]]], "carry": ["e.left"]},   높이마다
     "slope": {"by": 2.2, "at": [[4, 0], [8, 1], [32, 0]], "above": [132, 150], "below": [155, 160], "front": [1, 5, 147, 151]},   옆으로 간 거리마다 내리는 몫
     "stretch": {"by": 1.2, "between": [147.5, 155.5]},                             이 높이 사이를 늘인다
     "ridges": [{"path": [[6, 158, 1], [1, 146, 8]], "high": 0.4, "wide": 1.1}]}    살 위에 길을 따라 두두룩한 등(음수면 골)을 세운다. 양쪽을 함께

기준 파일:
    {"format": "drawsmith.gauge/1", "unit": 25.7, "look": [0, 90, 180],
     "tests": [{"name": "...", "tape": {"joints": ["a.left", "b.left"], "at": 0.5}, "min": 30, "max": 34},
               {"name": "...", "tape": {"level": 113}, "min": 78, "max": 90},
               {"name": "...", "apart": ["a.left", "a.right"], "axis": "y", "max": 0.6},
               {"name": "...", "sway": {"levels": [151, 157]}, "max": 0.3},
               {"name": "...", "swell": {"between": [9, 22], "below": 158}, "max": 0.3}]}

apart의 점은 관절 이름, `mark:8`(얼굴 기준점), `slope:10`(옆으로 10 간 자리의 윗면)이다. sway는 두 높이 사이에서 가운데 선이 수직에서 벗어난 거리,
swell은 바깥으로 가며 급해지던 윗면의 기울기가 도로 누그러진 정도다. 작을수록 한 번에 흘러내린다.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .blend import ease
from .figure import FigureError
from .figure import FORMAT as BODY

RESIZE, GAUGE = "drawsmith.resize/1", "drawsmith.gauge/1"
TURNS = 6                                     # 재고 고치기를 되풀이하는 횟수
NEAR = 0.005                                  # 바란 둘레와 이만큼(비) 안이면 그친다
SPREAD = 60                                   # 줄과 가운데가 만나는 자리를 번지게 하는 횟수
ROUND = 0.15                                  # 표의 마디를 둥글리는 폭(표 전체 길이의 비). 0이면 꺾인 자리가 띠로 남는다
STEP = 1.0                                    # 윗면을 읽는 간격


def read(path, form: str) -> dict:
    try:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise FigureError("파일이 없습니다.", str(path)) from None
    except json.JSONDecodeError as exc:
        raise FigureError(f"JSON이 아닙니다: {exc}", str(path)) from None
    if not isinstance(d, dict) or d.get("format") != form:
        raise FigureError(f"format은 {form!r}이어야 합니다.", str(path))
    return d


def need(d: dict, keys, where: str) -> None:
    if lost := [k for k in keys if k not in d]:
        raise FigureError(f"필요한 항목이 없습니다: {', '.join(lost)}", where)


class Net:
    """삼각형 그물. 이웃끼리 고르기와 평면으로 자른 둘레."""

    def __init__(self, tris, count: int):
        self.t, self.n = np.asarray(tris, int), count
        e = np.concatenate([self.t[:, [0, 1]], self.t[:, [1, 2]], self.t[:, [2, 0]]])
        self.a, self.b = np.unique(np.sort(e, 1), axis=0).T
        self.deg = np.maximum(np.bincount(self.a, minlength=count) + np.bincount(self.b, minlength=count), 1)[:, None]

    def even(self, x: np.ndarray, times: int) -> np.ndarray:
        for _ in range(times):
            x = np.stack([np.bincount(self.a, c[self.b], self.n) + np.bincount(self.b, c[self.a], self.n) for c in x.T], 1) / self.deg
        return x

    def loop(self, v: np.ndarray, at, along) -> np.ndarray:
        """평면으로 자른 선 가운데 at을 둘러싼(없으면 가장 가까운) 고리의 점들. 곁에 있는 다른 고리는 섞이지 않는다."""
        e, s = self.ring(v, at, along)
        return v[e[:, 0]] + (v[e[:, 1]] - v[e[:, 0]]) * s[:, None]

    def ring(self, v: np.ndarray, at, along) -> tuple[np.ndarray, np.ndarray]:
        """그 고리가 지나는 모서리와 모서리 위의 자리. 몸이 움직인 뒤에도 같은 살을 다시 잴 수 있다."""
        none = np.empty((0, 2), int), np.empty(0)
        at, along = np.asarray(at, float), np.asarray(along, float)
        h = (v - at) @ (along / np.linalg.norm(along))
        side = h[self.t] > 0
        cut = self.t[side.any(1) & ~side.all(1)]
        if not len(cut):
            return none
        pairs = np.concatenate([cut[:, [0, 1]], cut[:, [1, 2]], cut[:, [2, 0]]])
        tri = np.tile(np.arange(len(cut)), 3)
        on = (h[pairs[:, 0]] > 0) != (h[pairs[:, 1]] > 0)
        pairs, tri = np.sort(pairs[on], 1), tri[on]
        edge, which = np.unique(pairs, axis=0, return_inverse=True)
        which = which.reshape(-1)
        s_at = h[edge[:, 0]] / (h[edge[:, 0]] - h[edge[:, 1]])
        p = v[edge[:, 0]] + (v[edge[:, 1]] - v[edge[:, 0]]) * s_at[:, None]
        o = np.argsort(tri, kind="stable")
        link = which[o].reshape(-1, 2)                                   # 삼각형 하나는 두 점을 잇는다
        name = np.arange(len(p))
        while True:                                                      # 이어진 점끼리 가장 작은 번호로 모은다
            low = np.minimum(name[link[:, 0]], name[link[:, 1]])
            new = name.copy()
            np.minimum.at(new, link[:, 0], low)
            np.minimum.at(new, link[:, 1], low)
            new = new[new]
            if (new == name).all():
                break
            name = new
        best, score = None, None
        for k in np.unique(name):
            q = p[name == k] - at
            r = np.linalg.norm(q, axis=1)
            inside = np.linalg.norm(q.mean(0)) < 0.75 * r.mean()
            s = (not inside, r.min() if not inside else -np.ptp(q, 0).max())
            if len(q) > 5 and (score is None or s < score):
                best, score = name == k, s
        return (edge[best], s_at[best]) if best is not None else none

    def tape(self, v, at, along) -> float:
        """줄자를 두른 둘레. 움푹한 곳은 건너지른다."""
        from drawsmith.geometry.measure2d import hull

        p = self.loop(v, at, along)
        if not len(p):
            return float("nan")
        u = np.asarray(along, float) / np.linalg.norm(along)
        e = np.cross(u, [0, 0, 1.0] if abs(u[2]) < 0.9 else [1.0, 0, 0])
        e /= np.linalg.norm(e)
        h = np.array(hull(np.stack([p @ e, p @ np.cross(u, e)], 1).tolist()))
        return float(np.linalg.norm(h - np.roll(h, 1, 0), axis=1).sum())


def table(nodes, x):
    """마디 사이를 잇되 꺾인 자리를 둥글린다."""
    p, q = np.array([n[0] for n in nodes], float), np.array([n[1] for n in nodes], float)
    if len(p) < 2:
        return np.full(np.shape(x), q[0])
    g = np.linspace(p[0], p[-1], 801)
    k = 2 * int(400 * ROUND) + 1
    w = np.hanning(k + 2)[1:-1]
    return np.interp(x, g, np.convolve(np.pad(np.interp(g, p, q), k // 2, mode="edge"), w / w.sum(), "valid"))


def split(rows, where: str):
    """[[자리, 배수 | [너비, 두께] | {"tape": 둘레, "wide", "deep"}], …] → (너비 표, 두께 표, {차례: 바라는 둘레})."""
    wide, deep, want = [], [], {}
    for i, (at, how) in enumerate(rows):
        if isinstance(how, dict):
            if "tape" in how:
                want[i] = float(how["tape"])
            a, b = how.get("wide", 1), how.get("deep", 1)
        elif isinstance(how, (list, tuple)):
            a, b = how
        else:
            a = b = how
        wide.append([at, float(a)])
        deep.append([at, float(b)])
    if any(b[0] <= a[0] for a, b in zip(wide, wide[1:])):
        raise FigureError("자리는 작은 것부터 적어야 합니다.", where)
    return wide, deep, want


class Row:
    """관절을 잇는 줄 하나. 뼈 둘레로 굵기를 바꾼다."""

    def __init__(self, d: dict, side: str, joints: dict, where: str):
        need(d, ("joints", "sides", "at"), where)
        self.names = [f"{j}.{side}" for j in d["joints"]]
        if lost := [j for j in self.names if j not in joints]:
            raise FigureError(f"몸에 없는 관절입니다: {', '.join(lost)}", where)
        self.q = np.array([joints[j] for j in self.names], float)
        self.labels, self.carry = d["sides"][side], [f"{j}.{side}" for j in d.get("carry", [])]
        self.wide, _, self.want = split(d["at"], where + ".at")

    def spot(self, t: float, q=None):
        """줄에서의 자리(0~1) → (점, 방향)."""
        q = self.q if q is None else q
        k = min(int(t * (len(q) - 1)), len(q) - 2)
        s = t * (len(q) - 1) - k
        return q[k] + (q[k + 1] - q[k]) * s, q[k + 1] - q[k]

    def foot(self, p: np.ndarray):
        """점마다 가장 가까운 뼈 위의 자리."""
        best, t, foot, m = np.full(len(p), np.inf), np.zeros(len(p)), np.zeros_like(p), len(self.q) - 1
        for i in range(m):
            a, u = self.q[i], self.q[i + 1] - self.q[i]
            s = np.clip((p - a) @ u / (u @ u), 0, 1)
            g = a + s[:, None] * u
            r = np.linalg.norm(p - g, axis=1)
            on = r < best
            best[on], t[on], foot[on] = r[on], ((i + s) / m)[on], g[on]
        return foot, t


def ridge(v: np.ndarray, tris: np.ndarray, net: Net, r: dict, hold: np.ndarray) -> np.ndarray:
    """길을 따라 살을 겉에 수직으로 밀어 올리는 만큼. 길은 가까운 겉에 붙이고, 양 끝은 스러진다."""
    n = np.cross(v[tris[:, 1]] - v[tris[:, 0]], v[tris[:, 2]] - v[tris[:, 0]])
    up = np.stack([np.bincount(tris.reshape(-1), np.repeat(c, 3), len(v)) for c in n.T], 1)
    up = net.even(up, 6)
    up /= np.maximum(np.linalg.norm(up, axis=1, keepdims=True), 1e-9)
    path = np.asarray(r["path"], float)
    s = np.linspace(0, len(path) - 1, 24 * (len(path) - 1) + 1)
    line = np.stack([np.interp(s, np.arange(len(path)), c) for c in path.T], 1)
    out = np.zeros(len(v))
    for flip in ((1, -1) if r.get("both", True) else (1,)):
        q = line * [flip, 1, 1]
        near = np.linalg.norm(v[None] - q[::12, None], axis=2).min(0) < 4 * r["wide"] + 6
        w = v[near]
        on = np.linalg.norm(w[None] - q[:, None], axis=2).argmin(1)
        q, face = w[on], up[near][on]
        d = np.linalg.norm(w[None] - q[:, None], axis=2)
        k = d.argmin(0)
        t = k / (len(q) - 1)
        end = r.get("ends", 0.15)
        high = np.exp(-(d.min(0) / r["wide"]) ** 2) * ease(t, -0.02, end) * (1 - ease(t, 1 - end, 1.02)) * np.clip((up[near] * face[k]).sum(1), 0, 1)
        out[near] = np.maximum(out[near], high)
    return (out * r["high"] * (1 - hold))[:, None] * up


def resize(body, spec):
    """(몸 자료, 옮긴 거리를 얼굴에 옮기는 함수, 잰 값). body는 (meta, 배열들)."""
    meta, z = body
    u = float(spec.get("unit", 1))
    v0 = z["body_V"].astype(float) * u
    label, net = z["body_J"], Net(z["body_T"], len(z["body_V"]))
    joints = {k: np.array(q, float) * u for k, q in meta["joints"].items()}
    rows = [Row(d, s, joints, f"rows[{i}]") for i, d in enumerate(spec.get("rows", [])) for s in d.get("sides", {})]
    still = spec.get("still", {})
    mark = np.stack([np.isin(label, r.labels) for r in rows] + [np.isin(label, still.get("labels", []))], 1).astype(float)
    mark = net.even(mark, SPREAD)
    share, hold = mark[:, :-1], np.clip(1.6 * mark[:, -1], 0, 1)
    top = ease(v0[:, 1], *still["above"]) if "above" in still else np.zeros(len(v0))
    v = v0
    if soft := spec.get("soften"):
        much = np.full(len(v0), float(soft["much"]))
        if "behind" in soft:
            up = ease(v0[:, 1], *soft["above"]) if "above" in soft else 1
            much += (soft["behind"] - much) * (1 - ease(v0[:, 2], -0.2 * u, 0)) * up
        v = v0 + (net.even(v0, int(soft.get("passes", 150))) - v0) * (much * (1 - hold) * (1 - top))[:, None]
    mid = spec.get("middle", {})
    wide, deep, want = split(mid.get("at", [[0, 1]]), "middle.at")
    back = float(np.median(v0[:, 2]))

    def trunk(p):
        p = np.atleast_2d(p).copy()
        p[:, 0] *= table(wide, p[:, 1])
        p[:, 2] = back + (p[:, 2] - back) * table(deep, p[:, 1])
        return p

    feet = [r.foot(v) for r in rows]
    rest = np.clip(1 - share.sum(1), 0, 1)
    total = (rest + share.sum(1))[:, None]
    got = {}
    for turn in range(TURNS):
        new = trunk(v) * rest[:, None]
        moved = []
        for i, (r, (foot, t)) in enumerate(zip(rows, feet)):
            move = trunk(r.q[0])[0] - r.q[0]
            new += (foot + (v - foot) * table(r.wide, t)[:, None] + move) * share[:, i:i + 1]
            moved.append(move)
        new /= total
        new += (v0 - new) * hold[:, None]
        new += (v0 - new) * top[:, None]
        off = 0.0
        for i, w in want.items():                                        # 잰 만큼 배수를 고친다
            y = wide[i][0]
            g = net.tape(new, [0, y, back], [0, 1, 0])
            got[f"middle {y:g}"] = (w, g)
            if np.isfinite(g):
                off = max(off, abs(w / g - 1))
                if turn < TURNS - 1:
                    wide[i][1] *= w / g
                    deep[i][1] *= w / g
        for r, move in zip(rows, moved):
            for i, w in r.want.items():
                p, along = r.spot(r.wide[i][0], r.q + move)
                g = net.tape(new, p, along)
                got[f"{r.names[0]} {r.wide[i][0]:g}"] = (w, g)
                if np.isfinite(g):
                    off = max(off, abs(w / g - 1))
                    if turn < TURNS - 1:
                        r.wide[i][1] *= w / g
        if off < NEAR:
            break
    for r, move in zip(rows, moved):
        for j in r.names + r.carry:
            if j not in joints:
                raise FigureError(f"몸에 없는 관절입니다: {j}", "rows.carry")
            joints[j] = joints[j] + move
    for j in mid.get("carry", []):
        joints[j] = trunk(joints[j])[0]
    if d := spec.get("slope"):
        x, y = np.abs(new[:, 0]), new[:, 1]
        new = new.copy()
        new[:, 1] -= d["by"] * np.interp(x, *np.array(d["at"], float).T) * ease(y, *d["above"]) * (1 - ease(y, *d["below"]))
        on = ease(y, d["above"][0], (d["above"][0] + d["above"][1]) / 2) * (1 - ease(y, d["below"][0] - 3, d["below"][0] + 2)) * ease(x, d["at"][0][0] - 2, d["at"][0][0] + 2) * (1 - ease(x, d["at"][-1][0] - 12, d["at"][-1][0] - 3))
        if "front" in d:                                                 # 앞쪽 위는 고르지 않는다
            a, b, c, e = d["front"]
            on = on * (1 - ease(new[:, 2], a, b) * ease(y, c, e))
        on = on[:, None]
        for _ in range(3):                                               # 펴고 되밀어 줄어들지 않게 고른다
            new = new + (net.even(new, 25) - new) * on * 0.9
            new = new - (net.even(new, 25) - new) * on * 0.55
    for i, r in enumerate(spec.get("ridges", [])):
        need(r, ("path", "high", "wide"), f"ridges[{i}]")
        new = new + ridge(new, z["body_T"], net, r, hold)
    shift = new - v0
    lift = (lambda y: 0 * y) if "stretch" not in spec else (lambda y: spec["stretch"]["by"] * ease(y, *spec["stretch"]["between"]))
    new[:, 1] += lift(v0[:, 1])
    out = {**z, "body_V": (new / u).astype(z["body_V"].dtype)}
    for k in z:
        if k.endswith("_V") and k != "body_V":                            # 따로 붙은 덩어리는 늘어난 만큼만 오른다
            w = z[k].astype(float) * u
            w[:, 1] += lift(w[:, 1])
            out[k] = (w / u).astype(z[k].dtype)
    for j in joints:
        joints[j] = joints[j] + np.array([0, lift(joints[j][1]), 0])
    done = {**meta, "joints": {k: (q / u).round(6).tolist() for k, q in joints.items()}}

    def follow(p: np.ndarray) -> np.ndarray:
        """몸의 겉이 옮겨진 만큼 곁의 메시도 옮긴다. 위로 갈수록 제 모양을 지킨다."""
        from drawsmith.light.engine import Points

        f = spec.get("follow", {})
        far, which = Points(v0).near(p, 12)
        w = 1 / (far + 0.15) ** 2
        m = (shift[which] * (w / w.sum(1, keepdims=True))[..., None]).sum(1)
        keep = ease(p[:, 1], *f["below"]) if "below" in f else np.zeros(len(p))
        if "front" in f:
            a, b, c, e, s, t = f["front"]                                 # 앞(깊이 a~b), 위(높이 c~e), 가운데(옆으로 s~t 안쪽)
            keep = 1 - (1 - keep) * (1 - ease(p[:, 2], a, b) * ease(p[:, 1], c, e) * (1 - ease(np.abs(p[:, 0]), s, t)))
        q = p + m * (1 - keep)[:, None]
        q[:, 1] += lift(p[:, 1])
        return q

    return (done, out), follow, lift, got


def load(path):
    path = Path(path)
    meta = read(path, BODY)
    try:
        with np.load(path.parent / meta["arrays"]) as z:
            return meta, {k: z[k] for k in z.files}
    except (OSError, KeyError, ValueError) as exc:
        raise FigureError(f"몸을 읽을 수 없습니다: {exc}", str(path)) from None


def thing(path):
    """장면에 놓을 항목 파일과 그것이 가리키는 메시."""
    path = Path(path)
    try:
        t = json.loads(path.read_text(encoding="utf-8"))
        at = path.parent / t["file"]
        return t, json.loads(at.read_text(encoding="utf-8"))
    except (OSError, KeyError, ValueError) as exc:
        raise FigureError(f"얼굴 항목을 읽을 수 없습니다: {exc}", str(path)) from None


def run_resize(body, spec, out, face=None) -> dict:
    spec, out = read(spec, RESIZE), Path(out)
    (meta, z), follow, lift, got = resize(load(body), spec)
    np.savez(out.with_suffix(".npz"), **z)
    out.write_text(json.dumps({**meta, "arrays": out.with_suffix(".npz").name}, ensure_ascii=False), encoding="utf-8")
    info = {"out": str(out), "tapes": {k: [w, round(g, 1)] for k, (w, g) in got.items()}}
    if face:
        t, mesh = thing(face)
        k = t.get("unit", 0.01) * 100                                      # 얼굴 메시는 cm로 센다
        mesh["vertices"] = (follow(np.array(mesh["vertices"], float) * k) / k).round(4).tolist()
        for e in t.get("eyes", []):
            e["center"][1] = round(float(e["center"][1] + lift(e["center"][1] * k) / k), 4)
        for one in t["locks"] if isinstance(t.get("locks"), list) else [t.get("locks")]:
            if isinstance(one, dict) and "center" in one:
                one["center"][1] = round(float(one["center"][1] + lift(one["center"][1] * k) / k), 4)
        side = out.with_suffix(".mesh.json")
        side.write_text(json.dumps(mesh), encoding="utf-8")
        t["file"] = side.name
        out.with_suffix(".face.json").write_text(json.dumps(t, ensure_ascii=False), encoding="utf-8")
        info["face"] = str(out.with_suffix(".face.json"))
    return info


class Gauge:
    def __init__(self, body, unit: float, face=None):
        meta, z = body
        self.v, self.net = z["body_V"].astype(float) * unit, Net(z["body_T"], len(z["body_V"]))
        self.joints = {k: np.array(q, float) * unit for k, q in meta["joints"].items()}
        self.marks, self.f, self.quads = None, np.empty((0, 3)), np.empty((0, 3), int)
        if face:
            t, mesh = face
            self.f = np.array(mesh["vertices"], float) * t.get("unit", 0.01) * 100
            self.marks = self.f[t["marks"]] if "marks" in t else None
            q = [r if len(r) == 4 else [*r, r[2]] for r in mesh["faces"]]
            q = np.array(q, int)
            self.quads = np.concatenate([q[:, :3], q[:, [0, 2, 3]]])
            self.facenet = Net(self.quads, len(self.f))

    def slope(self, x, side: int, below: float) -> float:
        a = np.concatenate([self.v, self.f])
        q = a[(np.abs(a[:, 0] * side - x) < STEP / 2) & (a[:, 1] < below)]
        return float(q[:, 1].max()) if len(q) else float("nan")

    def point(self, name: str, where: str) -> np.ndarray:
        kind, _, at = name.partition(":")
        if kind == "mark" and at:
            if self.marks is None:
                raise FigureError("얼굴 기준점을 재려면 --face가 있어야 합니다.", where)
            return self.marks[int(at)]
        if kind == "slope" and at:
            x, _, below = at.partition("<")
            y = np.mean([self.slope(float(x), s, float(below or np.inf)) for s in (1, -1)])
            return np.array([0, y, 0])
        if name not in self.joints:
            raise FigureError(f"모르는 점입니다: {name}", where)
        return self.joints[name]

    def measure(self, t: dict, where: str) -> float:
        if "tape" in t:
            d = t["tape"]
            if "level" in d:
                return self.net.tape(self.v, [0, d["level"], float(np.median(self.v[:, 2]))], [0, 1, 0])
            a, b = (self.point(j, where) for j in d["joints"])
            return self.net.tape(self.v, a + (b - a) * d.get("at", 0.5), b - a)
        if "apart" in t:
            a, b = (self.point(j, where) for j in t["apart"])
            return abs(float((a - b)["xyz".index(t["axis"])])) if "axis" in t else float(np.linalg.norm(a - b))
        if "sway" in t:
            lo, hi = t["sway"]["levels"]
            net, v = (self.facenet, self.f) if len(self.f) else (self.net, self.v)
            mid = []
            for y in np.linspace(lo, hi, 5):
                p = net.loop(v, [0, y, -1], [0, 1, 0])
                if len(p):
                    p = p[p[:, 2] < np.median(p[:, 2]) + 1]
                    mid.append((p[:, 0].min() + p[:, 0].max()) / 2)
            foot = self.point(t["sway"]["over"], where)[0] if "over" in t["sway"] else 0.0
            return float(np.abs(np.array(mid) - foot).max()) if mid else float("nan")
        if "swell" in t:
            d, worst = t["swell"], 0.0
            w = np.hanning(9)[1:-1]
            for s in (1, -1):
                y = np.array([self.slope(k, s, d.get("below", np.inf)) for k in np.arange(*d["between"], STEP / 2)])
                y = np.convolve(np.pad(y, 3, mode="edge"), w / w.sum(), "valid")
                fall = -np.diff(y)[6:] / (STEP / 2)                       # 안쪽에서 휘어 드는 몫은 빼고 본다
                worst = max(worst, float((np.maximum.accumulate(fall) - fall).max()))
            return worst
        raise FigureError("tape, apart, sway, swell 가운데 하나가 있어야 합니다.", where)

    def look(self, turns, high: int = 900) -> "np.ndarray":
        """면을 채운 회색 그림. 점을 찍지 않아 뒤가 비치지 않는다. 가운데에 수직선을 긋는다."""
        from .sketch import raster, vertex_normals

        t = self.net.t
        if len(self.f):                                                  # 얼굴의 아래 가장자리보다 위에 있는 몸은 감춘다
            e = np.sort(np.concatenate([self.quads[:, [0, 1]], self.quads[:, [1, 2]], self.quads[:, [2, 0]]]), 1)
            e, many = np.unique(e[e[:, 0] != e[:, 1]], axis=0, return_counts=True)
            rim, back = self.f[np.unique(e[many == 1])], float(np.median(self.f[:, 2]))
            rim = rim[rim[:, 1] < self.f[:, 1].min() + 12]
            turn = np.arctan2(rim[:, 0], rim[:, 2] - back)
            k = np.argsort(turn)
            mid = self.v[t].mean(1)
            t = t[mid[:, 1] < np.interp(np.arctan2(mid[:, 0], mid[:, 2] - back), turn[k], rim[k, 1], period=2 * np.pi) + 4]
        v, t = np.concatenate([self.v, self.f]), np.concatenate([t, self.quads + len(self.v)])
        n = vertex_normals(v, t)
        lo, hi = v[:, 1].min(), v[:, 1].max()
        big, reach = 2 * high, np.abs(v[:, [0, 2]]).max()
        s = (big - 40) / (hi - lo)
        wide = int(2 * (reach * s + 20)) // 2 * 2
        out = []
        for deg in turns:
            c, d = np.cos(np.radians(deg)), np.sin(np.radians(deg))
            m = np.array([[c, 0, -d], [0, 1, 0], [d, 0, c]])
            p, q = v @ m.T, n @ m.T
            ids, a, b, _ = raster(np.stack([p[:, 0] * s + wide / 2, big - 20 - (p[:, 1] - lo) * s], 1), p[:, 2], t, (wide, big))
            k = t[np.maximum(ids, 0)]
            f = q[k[..., 0]] * a[..., None] + q[k[..., 1]] * b[..., None] + q[k[..., 2]] * (1 - a - b)[..., None]
            f /= np.linalg.norm(f, axis=2, keepdims=True) + 1e-9
            f *= np.where(f[..., 2:] < 0, -1, 1)                          # 이음매 틈으로 보이는 안쪽 면도 검게 두지 않는다
            g = np.where(ids >= 0, np.clip(f @ [-0.45, 0.6, 0.66], 0, 1) * 0.72 + np.clip(f[..., 2], 0, 1) * 0.1 + 0.12, 0.93)
            g = np.repeat(g.reshape(high, 2, wide // 2, 2).mean((1, 3))[..., None], 3, 2)
            g[:, wide // 4] = g[:, wide // 4] * 0.4 + np.array([0.8, 0.2, 0.16]) * 0.6
            out.append(g)
        return np.uint8(np.clip(np.concatenate(out, 1), 0, 1) * 255)


def run_gauge(body, spec, face=None, sheet=None) -> dict:
    spec = read(spec, GAUGE)
    g = Gauge(load(body), float(spec.get("unit", 1)), thing(face) if face else None)
    rows = []
    for i, t in enumerate(spec.get("tests", [])):
        need(t, ("name",), f"tests[{i}]")
        x = g.measure(t, f"tests[{i}]")
        ok = bool(np.isfinite(x) and t.get("min", -np.inf) <= x <= t.get("max", np.inf))
        rows.append({"name": t["name"], "value": round(x, 2) if np.isfinite(x) else None, **{k: t[k] for k in ("min", "max", "fix") if k in t}, "ok": ok})
    if sheet:
        from PIL import Image

        Image.fromarray(g.look(spec.get("look", [0, 90, 180]))).save(sheet)
    return {"tests": rows, "failed": sum(not r["ok"] for r in rows), **({"sheet": str(sheet)} if sheet else {})}
