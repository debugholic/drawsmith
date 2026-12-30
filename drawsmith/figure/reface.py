"""지은 얼굴의 기준점을 새 자리로 옮기고 나머지 살이 매끄럽게 따라오게 한다 (ARCHITECTURE.md D-41).

얼굴을 잡아 늘리지 않는다. 기준점 68개와 눈꺼풀 가장자리의 새 자리를 정하고, 멀리 떨어진 살은 제자리에 묶은 채 그 사이를 고르게 푼다.
어디를 얼마나 옮기는지는 모두 파일이 정한다. 길이의 단위는 두 눈알 가운데 사이의 거리라 크기가 다른 얼굴에도 같은 파일을 쓴다.

얼굴 고침 파일. 좌표는 두 눈 한가운데에서 x 옆, y 위, z 앞:
    {"format": "drawsmith.reface/1",
     "eyes": {"scale": 1, "move": [0, -0.1, 0], "apart": 0},           scale은 수 하나나 축마다 셋, apart는 두 눈을 저마다 바깥으로 미는 만큼
     "moves": [{"marks": [27, 36], "scale": [0.6, 0.7, 0.5], "about": [0, [27], [31, 35]], "move": [0, 0, 0]},   기준점 27~35.
               {"marks": [0, 17], "each": [[0, 0, 0], ...]}],         about = 축마다 수, 또는 평균할 기준점들. 없으면 그 점들의 가운데
     "meet": [{"pairs": [[61, 67], [62, 66], [63, 65]], "ends": [48, 54], "drop": 0, "gap": 0.002}],   위아래 기준점 짝을 한 높이로 모아 벌어진 틈을 다문다.
                                                                       ends는 그 높이에서 drop만큼 아래로, gap은 짝 사이에 남길 틈의 절반
     "push": [{"at": [0.66, -0.69], "move": [0.05, 0, 0.1]}],          기준점이 없는 살. 양쪽을 함께 민다
     "calm": {"times": 30, "height": [-1.6, 0.2], "front": [-0.15, 0.07],   골을 고르는 횟수와 자리. 앞의 둘은 y의 범위, z는 여기서부터 차오른다
              "spare": [{"marks": [[48, 68]], "far": [0.13, 0.27]}], "lids": [0.04, 0.14]},   기준점과 눈꺼풀에서 이만큼은 그대로 둔다. 여러 개면 목록으로 적는다
     "sides": [0.6, 1.1, 0.12],                                        먼저 옆을 좁힌다. 가운데에서 0.6보다 바깥이 차츰 밀려 1.1부터는 0.12만큼 (음수면 넓힌다)
     "soft": 0.1,                                                      많이 옮길 때 기준점마다 주름이 서면 적는다. 살이 이 폭으로 무디게 따라온다
     "form": {"to": "head.mesh.json", "wave": 0.35, "times": 3,       같은 자리에 놓인 다른 머리의 큰 형태를 가져온다. wave보다 짧은 굴곡(눈꺼풀, 콧구멍, 입술)은 제 것을 지킨다.
              "spare": [{"marks": [[31, 36], [48, 68]], "far": [0.08, 0.2]}]},   이 둘레는 재지 않고 옆의 살이 옮겨 가는 만큼만 따라간다
     "ridges": [{"path": [[0.86, -0.8], [0.6, -1.2]], "move": [0, 0, 0.07], "wide": 0.07}],   옮기고 고른 뒤의 겉에 길을 따라 등(앞으로)이나 골(뒤로)을 낸다. 양쪽을 함께.
     "skin": {...}, "hair": {...}}                                     장면 항목의 살갗과 털에서 바꿀 값
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .figure import FigureError

FORMAT = "drawsmith.reface/1"
KEYS = {"format", "note", "eyes", "moves", "push", "calm", "skin", "hair", "far", "sides", "ridges", "soft", "meet", "form"}
FAR = 0.63                    # 기준점에서 이보다 먼 살은 제자리에 묶는다
BACK = -1.05                  # 이보다 뒤에 있는 살도 묶는다
HOLD = 500                    # 묶을 점의 수
LOOSE = 0.003                 # 기준점을 꼭 맞추지 않고 풀어 주는 몫. 0이면 가까운 점끼리 다투어 주름이 진다
LID = 1.036                   # 눈꺼풀이 눈알 겉에서 뜨는 만큼(반지름의 배수)
MANY = 3500                   # 큰 형태를 옮길 때 재는 점의 수
AROUND = 2.4                  # 눈알의 반지름의 이 배수 안을 눈 둘레로 본다


def read(path: Path) -> dict:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise FigureError("파일이 없습니다.", str(path)) from None
    except json.JSONDecodeError as exc:
        raise FigureError(f"JSON이 아닙니다: {exc}", str(path)) from None


def check(d, where: str) -> dict:
    if not isinstance(d, dict) or d.get("format") != FORMAT:
        raise FigureError(f"format은 {FORMAT!r}이어야 합니다.", where)
    if lost := sorted(set(d) - KEYS):
        raise FigureError(f"모르는 항목: {', '.join(lost)}", where)
    if "form" in d:
        m = d["form"]
        if not isinstance(m, dict) or "to" not in m or set(m) - {"to", "wave", "times", "spare"} or not m.get("wave", 1) > 0:
            raise FigureError("form에는 to가 있어야 하고, 더 적을 수 있는 항목: wave(0보다 큰 수), times, spare", where)
        d = {**d, "form": {**m, "to": str((Path(where).parent / Path(m["to"]).expanduser()).resolve())}}
    return d


def ease(x, a, b):
    t = np.clip((np.asarray(x) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def ramp(x, a, b):
    return np.clip((np.asarray(x) - a) / (b - a), 0, 1)


def nearest(p, q) -> np.ndarray:
    return np.min(np.linalg.norm(p[:, None] - np.asarray(q)[None], axis=2), 1)


class Face:
    """두 눈 한가운데를 바탕으로 세운 얼굴. v = 꼭짓점, lm = 기준점, eyes = 눈알 [(가운데, 반지름)]."""

    def __init__(self, mesh: dict, thing: dict):
        if len(thing.get("eyes", [])) != 2:
            raise FigureError("눈알(eyes)이 둘 적힌 얼굴이어야 합니다.", "things")
        p, c = np.array(mesh["vertices"], float), np.array([e["center"] for e in thing["eyes"]], float)
        self.size = float(np.linalg.norm(c[0] - c[1]))
        x = (c[0] - c[1]) / self.size
        z = np.cross(x, [0, 1, 0])
        z /= np.linalg.norm(z)
        self.axes, self.mid = np.stack([x, np.cross(z, x), z]), c.mean(0)
        if (p[thing["marks"][30]] - self.mid) @ z < 0:                     # 눈이 거꾸로 적혔으면 옆과 앞을 함께 뒤집는다
            self.axes *= [[-1], [1], [-1]]
        self.v = self.enter(p)
        self.marks = np.array(thing["marks"], int)
        self.eyes = [(self.enter(a), e["radius"] / self.size) for a, e in zip(c, thing["eyes"])]
        flesh = {i for i, b in enumerate(mesh.get("bones", [])) if b in thing.get("flesh", [])}
        self.inner = np.array([b in flesh for b in mesh.get("vertex_bone", [0] * len(p))])
        self.faces = mesh["faces"]
        rim = set()
        for f in self.faces:
            f = np.array(f)
            if self.inner[f].any() and not self.inner[f].all():
                rim |= set(f[~self.inner[f]].tolist())
        self.rim = np.array(sorted(rim), int)                               # 눈꺼풀 가장자리

    def enter(self, p):
        return (p - self.mid) @ self.axes.T / self.size

    def leave(self, p):
        return self.mid + p @ self.axes * self.size

    def around(self, i: int) -> np.ndarray:
        c, r = self.eyes[i]
        return self.rim[np.linalg.norm(self.v[self.rim] - c, axis=1) < AROUND * r / 1.5]


def close(at: np.ndarray, m: dict, where: str) -> None:
    """위아래 짝을 한 높이, 한 깊이로 모은다. 끝의 점은 같은 높이에서 drop만큼 내려간다."""
    pairs, ends = np.array(m.get("pairs", []), int).reshape(-1, 2), m.get("ends", [])
    used = [*pairs.ravel().tolist(), *ends]
    if not len(pairs) or not all(0 <= i < len(at) for i in used):
        raise FigureError(f"pairs는 기준점 [위, 아래]의 목록이고 번호는 0~{len(at) - 1}입니다.", where)
    if set(used) & set(range(36, 48)):
        raise FigureError("눈의 기준점(36~47)은 eyes로 옮깁니다.", where)
    y, gap = at[pairs, 1].mean(), m.get("gap", 0.002)
    at[pairs, 2] = at[pairs, 2].mean(1, keepdims=True)
    at[pairs[:, 0], 1], at[pairs[:, 1], 1] = y + gap, y - gap
    at[ends, 1] = y - m.get("drop", 0)


def targets(face: Face, d: dict) -> tuple[np.ndarray, np.ndarray, list]:
    """(묶을 자리, 옮길 만큼, 새 눈알)."""
    lm = face.v[face.marks]
    new, at, to, eyes = lm.copy(), [], [], []
    scale, move = d.get("eyes", {}).get("scale", 1), np.array(d.get("eyes", {}).get("move", [0, 0, 0]), float)
    scale, apart = np.array(np.broadcast_to(scale, 3), float), d.get("eyes", {}).get("apart", 0)
    big = scale[0]                                                           # 눈알은 공이라 옆의 배수로 큰다
    left, right = (int(np.argmin([np.linalg.norm(lm[a:a + 6].mean(0) - c) for a in (36, 42)])) for c, _ in face.eyes)
    if left == right:
        raise FigureError("두 눈알이 같은 눈 기준점에 붙어 있습니다.", "eyes")
    for i, (c, r) in enumerate(face.eyes):
        shift = move + [apart * np.sign(c[0]), 0, r - r * big]                                 # 커지면 앞이 아니라 뒤로 커진다
        ids, near = np.arange(6) + 36 + 6 * (left, right)[i], face.around(i)
        new[ids] = c + (lm[ids] - c) * scale + shift
        at += list(face.v[near])
        to += list(c + (face.v[near] - c) * scale + shift)
        eyes.append((c + shift, r * big))
    for i, m in enumerate(d.get("moves", [])):
        where = f"moves[{i}]"
        a, b = m.get("marks", [0, 0])
        if not 0 <= a < b <= len(lm):
            raise FigureError("marks는 [처음, 끝 다음]입니다.", where)
        ids = np.arange(a, b)
        if len(np.intersect1d(ids, np.arange(36, 48))):
            raise FigureError("눈의 기준점(36~47)은 eyes로 옮깁니다.", where)
        about = [lm[ids, k].mean() if w is None else lm[w, k].mean() if isinstance(w, list) else w for k, w in enumerate(m.get("about", [None] * 3))]
        each = np.array(m.get("each", [[0, 0, 0]] * len(ids)), float)
        if each.shape != (len(ids), 3):
            raise FigureError(f"each는 기준점마다 한 줄씩 {len(ids)}줄이어야 합니다.", where)
        new[ids] += (lm[ids] - about) * (np.array(m.get("scale", [1, 1, 1]), float) - 1) + m.get("move", [0, 0, 0]) + each
    for i, m in enumerate(d.get("meet", [])):
        close(new, m, f"meet[{i}]")
    front = np.where((face.v[:, 2] > lm[[0, 16], 2].mean()) & ~face.inner)[0]
    for m in d.get("push", []):
        for s in (1, -1):
            q = face.v[front]
            i = front[np.argmin(np.hypot(q[:, 0] - s * m["at"][0], q[:, 1] - m["at"][1]) - 0.05 * q[:, 2])]
            at.append(face.v[i])
            to.append(face.v[i] + np.array(m["move"], float) * [s, 1, 1])
    far = np.where((nearest(face.v, lm) > d.get("far", FAR)) | (face.v[:, 2] < BACK))[0]
    far = far[np.random.default_rng(0).permutation(len(far))[:HOLD]]
    keep = np.r_[0:36, 48:68]                                               # 눈은 가장자리 전체가 이미 들어 있다
    p = np.concatenate([np.array(at).reshape(-1, 3), lm[keep], face.v[far]])
    q = np.concatenate([np.array(to).reshape(-1, 3), new[keep], face.v[far]])
    _, one = np.unique(p.round(6), axis=0, return_index=True)
    return p[one], (q - p)[one], eyes


def narrow(v: np.ndarray, sides) -> np.ndarray:
    """옆으로 멀수록 가운데로 당긴 자리."""
    return v - np.stack([np.sign(v[:, 0]) * sides[2] * ramp(np.abs(v[:, 0]), *sides[:2]), *np.zeros((2, len(v)))], 1)


def ridge(q: np.ndarray, front: np.ndarray, back: float, m: dict) -> np.ndarray:
    """앞에서 본 길에서 wide만큼 번지며 옮긴 만큼. 길의 양 끝은 그대로 잦아든다."""
    path, out = np.array(m["path"], float), np.zeros_like(q)
    for s in (1, -1):
        line, at = path * [s, 1], q[front, :2]
        far = np.full(len(front), np.inf)
        for a, b in zip(line[:-1], line[1:]):
            t = np.clip((at - a) @ (b - a) / max((b - a) @ (b - a), 1e-9), 0, 1)
            far = np.minimum(far, np.linalg.norm(at - a - t[:, None] * (b - a), axis=1))
        w = (np.exp(-(far / m["wide"]) ** 2) * ramp(q[front, 2], back, back + .35))[:, None] * np.array(m["move"], float) * [s, 1, 1]
        out[front] = np.where(np.abs(w) > np.abs(out[front]), w, out[front])          # 가운데에서 두 쪽이 겹쳐도 두 번 밀지 않는다
    return out


def follow(v: np.ndarray, p: np.ndarray, move: np.ndarray, soft: float = 0) -> np.ndarray:
    """p가 move만큼 옮겨 갈 때 v가 매끄럽게 따라간 자리. soft = 기준점마다 뾰족하게 서지 않게 무디게 하는 폭."""
    far = lambda d: np.sqrt((d ** 2).sum(2) + soft ** 2) if soft else np.linalg.norm(d, axis=2)
    line = np.c_[np.ones(len(p)), p]
    m = np.block([[far(p[:, None] - p[None]) - np.eye(len(p)) * LOOSE, line], [line.T, np.zeros((4, 4))]])
    w = np.linalg.solve(m, np.r_[move, np.zeros((4, 3))])
    return v + np.concatenate([far(a[:, None] - p[None]) @ w[:-4] for a in np.array_split(v, 1 + len(v) // 5000)]) + np.c_[np.ones(len(v)), v] @ w[-4:]


def calm(face: Face, q: np.ndarray, d: dict) -> np.ndarray:
    """눈 밑과 볼의 골을 고른다. 어디를 볼지는 옮기기 전의 자리로 정한다."""
    v, lm = face.v, face.v[face.marks]
    (low, high), (a, b) = d.get("height", [-9, 9]), d.get("front", [-9, -8])
    w = ramp(v[:, 2], a, b) * ramp(-v[:, 1], -high, -high + 0.15) * (v[:, 1] > low) * ~face.inner
    if len(face.rim) and "lids" in d:
        w = w * ramp(nearest(v, v[face.rim]), *d["lids"])
    for s in d.get("spare", []):
        w = w * ramp(nearest(v, np.concatenate([lm[i:j] for i, j in s["marks"]])), *s["far"])
    side = {(i, j) for f in face.faces for i, j in zip(f, [*f[1:], f[0]]) if i != j}
    side = np.array(sorted(side | {(j, i) for i, j in side}))
    many = np.maximum(np.bincount(side[:, 0], minlength=len(v)), 1)[:, None]
    for _ in range(d.get("times", 0)):
        q = q + (np.stack([np.bincount(side[:, 0], q[side[:, 1], k], len(v)) for k in range(3)], 1) / many - q) * 0.5 * w[:, None]
    return q


def normals(v: np.ndarray, faces) -> np.ndarray:
    """꼭짓점의 방향. 길이는 그 꼭짓점이 맡은 넓이에 비례한다."""
    f = np.array([[*r, r[2]][:4] for r in faces])
    c, n = np.cross(v[f[:, 2]] - v[f[:, 0]], v[f[:, 3]] - v[f[:, 1]]), np.zeros_like(v)
    flat = f[:, 2] == f[:, 3]
    c[flat] = np.cross(v[f[flat, 1]] - v[f[flat, 0]], v[f[flat, 2]] - v[f[flat, 0]])
    for k in range(4):
        n += np.stack([np.bincount(f[:, k], c[:, j] * ~(flat & (k == 3)), len(v)) for j in range(3)], 1)
    return n


def form(face: Face, q: np.ndarray, d: dict) -> np.ndarray:
    """다른 머리의 큰 형태로 옮긴다. 겉까지의 거리를 wave만 한 폭으로 뭉개어 옮기므로 그보다 짧은 굴곡은 남는다."""
    from drawsmith.light.engine import Points

    other = read(d["to"])
    p = face.enter(np.array(other["vertices"], float))
    along = normals(p, other["faces"])
    along /= np.maximum(np.linalg.norm(along, axis=1, keepdims=True), 1e-12)
    wide, near = d.get("wave", .35) / 2, Points(p)
    lm = q[face.marks]
    for _ in range(d.get("times", 3)):
        n = normals(q, face.faces)
        size = np.linalg.norm(n, axis=1)
        n = n / np.maximum(size, 1e-12)[:, None]
        far, i = near.near(q)
        gap = ((p[i] - q) * along[i]).sum(1)                                  # 옆으로 미끄러지지 않게 곧은 쪽만 잰다
        w = size * ramp((n * along[i]).sum(1), .4, .8) * np.exp(-(far / (2 * wide)) ** 2) * ~face.inner
        for s in d.get("spare", []):
            w = w * ramp(nearest(q, np.concatenate([lm[a:b] for a, b in s["marks"]])), *s["far"])
        move = along[i] * gap[:, None]
        if len(face.rim):                                                     # 눈꺼풀은 눈알에 붙어 있어야 한다
            w[face.rim], move[face.rim] = size[face.rim] + np.percentile(size, 75), 0
        k = np.flatnonzero(w > 1e-9)
        if len(k) > MANY:                                                     # 꼭짓점마다 차례를 정해 둔다. 얼굴이 조금 달라져도 같은 점으로 잰다
            k = k[np.argsort(np.random.default_rng(0).random(len(q))[k])[:MANY]]
        step = []
        at, by = np.float32(q[k]), np.float32(w[k])
        for a in np.array_split(np.float32(q), 1 + len(q) // 2000):
            g = np.exp(((a ** 2).sum(1)[:, None] + (at ** 2).sum(1) - 2 * a @ at.T) / np.float32(-2 * wide ** 2)) * by
            much = g.sum(1, keepdims=True)
            step.append(g @ move[k] / np.maximum(much, 1e-12) * ramp(much, 0, np.median(w[k]) * .5))
        step = np.concatenate(step)
        step[face.inner] = 0
        q = q + step
    return q


def reface(mesh: dict, thing: dict, d: dict) -> tuple[dict, dict]:
    """(새 메시, 새 장면 항목). 받은 것은 고치지 않는다."""
    if "marks" not in thing or len(thing["marks"]) != 68:
        raise FigureError("얼굴 기준점(marks) 68개가 적힌 항목이어야 합니다.", "things")
    face = Face(mesh, thing)
    face.v = narrow(face.v, d.get("sides", (0, 1, 0)))
    p, move, eyes = targets(face, d)
    q = follow(face.v, p, move, d.get("soft", 0))
    if "form" in d:
        q = form(face, q, d["form"])
    for c in d["calm"] if isinstance(d.get("calm"), list) else [d["calm"]] if "calm" in d else []:
        q = calm(face, q, c)
    back = face.v[face.marks[[0, 16]], 2].mean() - .3                        # 이 뒤의 머리와 목은 등과 골이 닿지 않는다
    front = np.where((q[:, 2] > back) & ~face.inner)[0]
    for m in d.get("ridges", []):
        q = q + ridge(q, front, back, m)
    for (old, _), (c, r) in zip(face.eyes, eyes):                             # 눈알 속으로 파고든 눈꺼풀을 밀어낸다
        out = q - c
        far = np.linalg.norm(out, axis=1)
        hit = (far < r * LID) & (out[:, 2] > -0.3 * r) & (np.linalg.norm(face.v - old, axis=1) < AROUND * r)
        q[hit] = c + out[hit] / far[hit, None] * r * LID
    thing = {**thing, "eyes": [{"center": face.leave(c).round(5).tolist(), "radius": round(r * face.size, 5)} for c, r in eyes]}
    for k in ("skin", "hair"):
        if k in d:
            own = thing.get(k, {})
            thing[k] = {**({"like": own} if isinstance(own, str) else own), **d[k]}
    return {**mesh, "vertices": face.leave(q).round(5).tolist()}, thing


def run(scene, spec, out) -> dict:
    """장면의 얼굴을 고쳐 새 장면으로 남긴다. 새 메시는 곁의 .mesh.json이다."""
    scene, out = Path(scene), Path(out)
    s, d = read(scene), check(read(spec), str(spec))
    rows = [i for i, t in enumerate(s.get("things", [])) if "marks" in t]
    if len(rows) != 1:
        raise FigureError(f"기준점(marks)이 적힌 얼굴이 하나여야 합니다: {len(rows)}개", "things")
    t = s["things"][rows[0]]
    mesh, thing = reface(read(scene.parent / Path(t["file"]).expanduser()), t, d)
    side = out.with_suffix(".mesh.json")
    side.write_text(json.dumps(mesh), encoding="utf-8")
    s["things"][rows[0]] = {**thing, "file": side.name}

    def moved(o, key):
        if isinstance(o.get(key), str) and not Path(o[key]).expanduser().is_absolute():
            o[key] = str((scene.parent / o[key]).resolve())
    if scene.parent.resolve() != out.parent.resolve():                         # 다른 폴더로 남기면 곁의 파일을 찾을 수 있게 적는다
        moved(s, "warp")
        for i, o in enumerate(s["things"]):
            if isinstance(o.get("locks"), list):
                o["locks"] = [str((scene.parent / k).resolve()) if isinstance(k, str) and not Path(k).expanduser().is_absolute() else k for k in o["locks"]]
            moved(o, "locks")
            if i != rows[0]:
                moved(o, "file")
    out.write_text(json.dumps(s, ensure_ascii=False), encoding="utf-8")
    return {"out": str(out), "mesh": str(side), "vertices": len(mesh["vertices"])}
