"""손으로 자루를 감아쥔다 (ARCHITECTURE.md D-55).

칼자루, 지팡이, 난간처럼 둥근 것을 쥔 손은 마디의 각도를 짐작해 적으면 자루가 손바닥을 뚫거나 손가락이 떠 있다. 굵기와 놓일 자리만 적으면 마디 열다섯의 각도와
손 안에서 자루가 지나갈 자리를 함께 풀고, 그 손이 적은 자리에 오도록 팔과 손목을 거꾸로 푼다. 손 겉의 모든 점과 면의 가운데를 재므로 어디로도 파고들지 않는다.

쥐기 파일:
    {"format": "drawsmith.hold/1", "unit": 25.7,                            몸의 길이에 곱하면 cm
     "handle": {"at": [x, y, z], "along": [x, y, z], "radius": 1.45},       자루에서 손바닥 한가운데가 닿을 자리와 새끼손가락 쪽으로 가는 방향(cm, 장면 좌표), 반지름
     "fingers": [{"bones": ["finger2-1.L", ...셋], "values": ["hand.left.index.1", ...셋], "spread": "hand.left.index.spread", "thick": 0.8}, ...],
                                                                            검지부터 새끼까지. thick = 마디의 반지름(cm)
     "thumb": {"bones": [...셋], "values": [이름, ...], "natural": [...], "limits": [[낮은, 높은], ...], "starts": [[...], ...], "thick": 0.82},
     "palm": ["wrist.L", "metacarpal1.L", ...],                             손바닥을 이루는 뼈
     "natural": [48, 78, 45], "limits": [[15, 92], [30, 110], [8, 80]],     손가락 마디의 편한 굽힘과 한도(도)
     "zero": ["hand.left.index", ...],                                      마디를 따로 적으므로 0으로 둘 값
     "reach": {"chain": "arm.left", "bend": "elbow.left", "end": "wrist.left"}}   뻗는 갈래와 그 굽는 마디, 끝 마디

자세 파일(`drawsmith.pose/1`)을 읽어 같은 형식으로 내놓는다. 나머지 관절은 그대로 둔다. `figure`가 그 자세로 몸을 짓는다.
"""
from __future__ import annotations

import base64
import copy
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from .bodymesh import _about, _axis_angle, bend_angle, ends
from .figure import FigureError

FORMAT = "drawsmith.hold/1"
CLEAR = 0.10                                  # 살이 자루에 눌리는 깊이로 봐주는 cm
STUCK = 0.6                                   # 이보다 깊으면 눌린 살이 아니라 자루 속에 갇힌 손가락이다(cm)
DEEP = 10                                     # 마디마다 가장 깊이 파고든 점을 이만큼 본다
NEEDS = {"handle": ("at", "along", "radius"), "thumb": ("bones", "values", "natural", "limits", "starts"), "reach": ("chain", "bend", "end")}


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def read(path) -> dict:
    try:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise FigureError("파일이 없습니다.", str(path)) from None
    except json.JSONDecodeError as exc:
        raise FigureError(f"JSON이 아닙니다: {exc}", str(path)) from None
    if not isinstance(d, dict) or d.get("format") != FORMAT:
        raise FigureError(f"format은 {FORMAT!r}이어야 합니다.", str(path))
    for k in ("handle", "fingers", "thumb", "palm", "natural", "limits", "reach"):
        if k not in d:
            raise FigureError("필요한 항목이 없습니다.", k)
    for k, keys in NEEDS.items():
        if lost := [x for x in keys if x not in d[k]]:
            raise FigureError(f"필요한 항목이 없습니다: {', '.join(lost)}", k)
    for i, f in enumerate(d["fingers"]):
        if len(f.get("bones", [])) != 3 or len(f.get("values", [])) != 3 or "spread" not in f:
            raise FigureError("손가락마다 bones 셋, values 셋, spread가 있어야 합니다.", f"fingers[{i}]")
    if len(d["fingers"]) < 2 or not d["handle"]["radius"] > 0:
        raise FigureError("손가락은 둘 이상, 자루의 반지름은 0보다 커야 합니다.", "handle")
    return d


def solve(f, x, low, high, scale, times: int = 40):
    """한도 안에서 f(x)의 제곱합을 줄인다(레벤버그·마쿼트). (제곱합의 절반, x)."""
    x, damp = np.clip(x, low, high), 1e-2
    r = f(x)
    for _ in range(times):
        step = 1e-3 * np.maximum(np.abs(x), scale)
        step = np.where(x + step > high, -step, step)
        J = np.stack([(f(x + np.eye(len(x))[i] * step[i]) - r) / step[i] * scale[i] for i in range(len(x))], 1)
        g, H, was = J.T @ r, J.T @ J, r @ r
        still = (x <= low + 1e-9) & (g > 0) | (x >= high - 1e-9) & (g < 0)                 # 한도에 닿아 더 갈 수 없는 값은 빼고 푼다
        k = np.flatnonzero(~still)
        for _ in range(8):
            d = np.zeros(len(x))
            d[k] = np.linalg.solve(H[np.ix_(k, k)] + damp * np.diag(np.diag(H)[k] + 1e-9), -g[k])
            y = np.clip(x + d * scale, low, high)
            s = f(y)
            if s @ s < was:
                x, r, damp = y, s, max(damp / 4, 1e-7)
                break
            damp *= 4
        if was - r @ r < 1e-4 * was:
            break
    return float(r @ r) / 2, x


def least(q: np.ndarray, k: int) -> float:
    """가장 가까운 k개의 평균. 점 하나에 휘둘리지 않는 거리."""
    return np.partition(q, k)[:k].mean() if len(q) > k else q.mean()


def apart(a, b, c, d, n: int = 6) -> float:
    """두 토막 사이의 거리."""
    t = np.linspace(0, 1, n)[:, None]
    return np.linalg.norm((a + (b - a) * t)[:, None] - (c + (d - c) * t)[None], axis=2).min()


class Hand:
    """꾸러미 메시의 손. 손목은 가만히 두고 자세의 values만으로 손가락을 굽힌다. 길이는 cm."""

    def __init__(self, mesh: dict, spec: dict):
        load = lambda k, t: np.frombuffer(base64.b64decode(mesh[k]), t)
        many, self.bones, self.cm = mesh["K"], mesh["bones"], spec.get("unit", 25.7)
        self.at = {b["name"]: i for i, b in enumerate(self.bones)}
        self.fingers, self.thumb = [f["bones"] for f in spec["fingers"]], spec["thumb"]["bones"]
        mine = [n for f in [self.thumb, *self.fingers] for n in f] + spec["palm"]
        if lost := sorted(set(mine) - set(self.at)):
            raise FigureError(f"몸에 없는 뼈입니다: {', '.join(lost)}", "bones")
        self.move = [i for i, b in enumerate(self.bones) if b["name"] in mine and b.get("bend")]
        index, weight = load("BI", np.uint8).reshape(-1, many).astype(int), load("BW", np.float32).reshape(-1, many).astype(float)
        hand = np.isin(index, [self.at[n] + 1 for n in mine])
        v = load("V", np.float32).reshape(-1, 3).astype(float)
        self.on = np.flatnonzero((weight * hand)[: len(v)].sum(1) > 0.9)
        self.w = weight[self.on] * hand[self.on]
        self.w /= self.w.sum(1, keepdims=True)
        self.i, self.v = index[self.on], np.c_[v[self.on], np.ones(len(self.on))]
        to = np.full(len(index), -1)
        to[self.on] = np.arange(len(self.on))
        raw = base64.b64decode(mesh["I"])
        t = np.frombuffer(raw, np.uint32 if len(raw) >= mesh["tris"] * 12 else np.uint16).reshape(-1, 3).astype(int)
        t = to[t[(t < len(to)).all(1)]]
        self.t = t[(t >= 0).all(1)]
        own = self.i[np.arange(len(self.on)), self.w.argmax(1)] - 1                          # 점마다 가장 많이 따르는 뼈
        self.rigid = own
        part = {self.at[n]: (k, j) for k, f in enumerate([self.thumb, *self.fingers], 1) for j, n in enumerate(f, 1)}
        tag = np.array([part.get(b, (0, 0)) for b in own])
        self.tag = np.concatenate([tag, tag[self.t[:, 0]], tag[self.t[:, 0]], tag[self.t[:, 1]]])

    def turns(self, values: dict) -> np.ndarray:
        """뼈마다 쉬는 자리에서 새 자리로 가는 변환. 굽힘은 적힌 차례대로 뼈의 지금 축에 대고 돌린다."""
        out = np.tile(np.eye(4), (len(self.bones) + 1, 1, 1))
        for i in self.move:
            b, r = self.bones[i], np.eye(3)
            for x in b["bend"]:
                r = r @ _axis_angle(unit(np.array(x["axis"], float)), np.radians(bend_angle(x["angle"], {}, b["name"], values) * x.get("factor", 1)))
            out[i + 1] = out[b["parent"]] @ _about(r, ends(b)[0])
        return out

    def skin(self, turns: np.ndarray) -> np.ndarray:
        return np.einsum("nk,nkij,nj->ni", self.w, turns[self.i], self.v)[:, :3] * self.cm

    def dense(self, x: np.ndarray) -> np.ndarray:
        """점과 면의 가운데, 두 모서리의 가운데. 성긴 점 사이로 자루가 파고드는 것까지 잰다."""
        a, b, c = x[self.t].transpose(1, 0, 2)
        return np.concatenate([x, (a + b + c) / 3, (a + b) / 2, (b + c) / 2])

    def joints(self, turns: np.ndarray, names: list) -> np.ndarray:
        """마디 셋의 첫 관절부터 손끝까지 네 점."""
        p = [(turns[self.at[n] + 1] @ np.r_[ends(self.bones[self.at[n]])[e], 1])[:3] for n, e in [*((n, 0) for n in names), (names[-1], 1)]]
        return np.array(p) * self.cm


class Wrap:
    """값 묶음 x = [자루가 옮길 거리 둘, 기울 정도 둘, 손가락 마디들, 엄지, 벌림]의 좋고 나쁨."""

    def __init__(self, hand: Hand, spec: dict, base: dict, along: np.ndarray):
        self.hand, self.spec, self.base, self.c, self.d = hand, spec, base, np.zeros(3), unit(along)
        self.r = spec["handle"]["radius"]
        self.u = unit(np.cross(self.d, np.eye(3)[np.abs(self.d).argmin()]))
        self.v = np.cross(self.d, self.u)
        n, thumb = len(spec["fingers"]), spec["thumb"]
        many = 10 * hand.tag[:, 0] + hand.tag[:, 1]
        self.parts = [m for k in np.unique(many) if len(m := np.flatnonzero(many == k)) > DEEP]
        self.names = [k for f in spec["fingers"] for k in f["values"]] + thumb["values"] + [f["spread"] for f in spec["fingers"]]
        self.bends, self.thumbs = slice(4, 4 + 3 * n), slice(4 + 3 * n, 4 + 3 * n + len(thumb["values"]))
        self.natural = np.r_[np.zeros(4), np.tile(spec["natural"], n), thumb["natural"], np.zeros(n)]
        wide = np.array([[-5, 5], [-5, 5], [-0.9, 0.9], [-0.9, 0.9], *spec["limits"] * n, *thumb["limits"], *[[-12, 12]] * n], float)
        self.low, self.high = wide.T
        self.scale = np.r_[1, 1, 0.2, 0.2, np.full(len(wide) - 4, 15.0)]

    def values(self, x) -> dict:
        return {**self.base, **{k: 0.0 for k in self.spec.get("zero", [])}, **dict(zip(self.names, map(float, x[4:])))}

    def axis(self, x):
        return self.c + x[0] * self.u + x[1] * self.v, unit(self.d + x[2] * self.u + x[3] * self.v)

    def gap(self, x, turns=None):
        """손 겉의 점마다 자루의 겉까지 거리와 자루를 따라간 자리."""
        turns = self.hand.turns(self.values(x)) if turns is None else turns
        c, d = self.axis(x)
        q = self.hand.dense(self.hand.skin(turns)) - c
        s = q @ d
        return np.linalg.norm(q - s[:, None] * d, axis=1) - self.r, s

    def __call__(self, x) -> np.ndarray:
        hand, spec, turns = self.hand, self.spec, self.hand.turns(self.values(x))
        q, s = self.gap(x, turns)
        finger, joint = hand.tag.T
        deep = np.minimum(q + CLEAR, 0)
        out = [np.partition(deep[m], DEEP)[:DEEP] * 2.2 for m in self.parts]                  # 파고든 것이 가장 나쁘다. 마디마다 따로 재야 한 마디를 빼다가 다른 마디에 박히지 않는다
        touch = [(least(q[(finger == k) & (joint == j)], 10) + 0.05) * (0.4 if j == 1 else 1.1) for k in range(2, len(spec["fingers"]) + 2) for j in (1, 2, 3)]
        out.append(touch + [(least(q[(finger == 0) & (s > -3)], 30) + 0.05) * 1.5, least(q[(finger == 1) & (joint > 1)], 10) * 0.8])
        line = [hand.joints(turns, f) for f in hand.fingers]
        thumb, fat = hand.joints(turns, hand.thumb), spec["thumb"].get("thick", 0.82)
        rest = line[0][2] * 0.65 + line[0][3] * 0.35                                        # 엄지는 자루를 돌아 검지의 끝마디 위에 눕는다
        wide = [f.get("thick", 0.8) for f in spec["fingers"]]
        out.append([np.linalg.norm((thumb[2] + thumb[3]) / 2 - rest) - (fat + wide[0]) * 1.02])
        out.append([min(apart(*thumb[i:i + 2], *line[k][j:j + 2]) - fat - wide[k], 0) * 3 for i in (1, 2) for k in (0, 1) for j in (0, 1, 2)])
        out.append([min(apart(*line[k][j:j + 2], *line[k + 1][j:j + 2]) - (wide[k] + wide[k + 1]) * 0.93, 0) * 2 for k in range(len(line) - 1) for j in (0, 1)])
        off = x - self.natural
        a = x[self.bends].reshape(-1, 3)
        out += [(off[self.bends].reshape(-1, 3) * [0.008, 0.016, 0.014]).ravel(), (a[:, 2] - 0.55 * a[:, 1]) * 0.015, np.diff(a[:, 0]) * 0.03, np.diff(a[:, 1]) * 0.03]
        out += [off[self.thumbs] * 0.012, x[self.thumbs.stop:] * 0.03, x[2:4] * 0.4]                # 편한 손에서 멀어진 만큼
        return np.concatenate([np.asarray(o, float) for o in out])


def one(job) -> tuple:
    """가는 심지를 먼저 쥐고 제 굵기까지 불려 간다. 처음부터 굵으면 살 속에 박힌 채 갇힌다."""
    wrap, x = job
    full = wrap.r
    for part in (0.2, 0.4, 0.6, 0.8, 1):
        wrap.r = full * part
        cost, x = solve(wrap, x, wrap.low, wrap.high, wrap.scale, 40 if part == 1 else 12)
    return cost, x


def free(wrap: Wrap, cost: float, x: np.ndarray) -> tuple:
    """자루 속에 갇힌 손가락을 꺼낸다. 심지가 살 한가운데를 지나면 어느 쪽으로 밀어도 같아 빠져나오지 못하므로, 잘 감은 손가락들의 굽힘을 빌려 다시 푼다. 안 되면 더 펴서 푼다."""
    thumb, starts = wrap.spec["thumb"], wrap.spec["thumb"]["starts"]
    for k, open_ in enumerate((1, 0.8, 0.6, 0.4)):
        q = wrap.gap(x)[0]
        stuck = np.array([-q[wrap.hand.tag[:, 0] == i].min() > STUCK for i in range(1, len(wrap.spec["fingers"]) + 2)])
        if not stuck.any():
            break
        y, lost = x.copy(), stuck[1:]
        bends, sides = y[wrap.bends].reshape(-1, 3), y[wrap.thumbs.stop:]
        if lost.any():
            bends[lost] = (np.asarray(wrap.spec["natural"]) if lost.all() else bends[~lost].mean(0)) * open_
            sides[lost] = 0
        if stuck[0]:
            y[wrap.thumbs] = (thumb["natural"], *starts)[k % (len(starts) + 1)]
        new, y = solve(wrap, y, wrap.low, wrap.high, wrap.scale)
        if new < cost:
            cost, x = new, y
    return cost, x


def fold(wrap: Wrap) -> np.ndarray:
    """여러 첫 자리에서 풀어 가장 나은 것. 첫 자리 = 반쯤 감은 손가락이 두른 한가운데에서 손바닥 쪽으로 조금씩 다르게 떨어진 곳."""
    hand, spec = wrap.hand, wrap.spec
    n = len(spec["fingers"])
    half = np.r_[np.zeros(4), np.tile([55, 65, 40], n), spec["thumb"]["natural"], np.zeros(n)]
    turns = hand.turns(wrap.values(half))
    line = np.array([hand.joints(turns, f) for f in hand.fingers])
    wrap.c = line.mean((0, 1))
    away = line[:, 0].mean(0) - wrap.c                                                      # 손가락 뿌리 쪽
    away = unit(away - (away @ wrap.d) * wrap.d)
    jobs = []
    for near, thumb in product((0, 0.6), spec["thumb"]["starts"]):
        x = half.copy()
        x[:2], x[wrap.thumbs] = (away @ wrap.u * near, away @ wrap.v * near), thumb
        jobs.append((wrap, x))
    with ProcessPoolExecutor() as pool:
        return free(wrap, *min(pool.map(one, jobs), key=lambda r: r[0]))[1]


def rigid(a: np.ndarray, b: np.ndarray) -> tuple:
    """a를 b에 겹치는 회전과 자리."""
    u, _, v = np.linalg.svd((a - a.mean(0)).T @ (b - b.mean(0)))
    r = v.T @ np.diag([1, 1, np.sign(np.linalg.det(v.T @ u.T))]) @ u.T
    return r, b.mean(0) - r @ a.mean(0)


def arm(put, pose: dict, names: dict, at, along, to, way) -> dict:
    """손목 관절의 좌표로 at에 있고 along으로 가는 자루가 to에서 way로 놓이도록 팔을 푼다. put(자세) → 관절 이름마다의 (자리, 회전)."""
    pose = copy.deepcopy(pose)
    chain, wrist, elbow = names["chain"], names["end"], names["bend"]
    if chain not in pose.get("ik", {}):
        raise FigureError(f"자세의 ik에 {chain}이 없습니다.", "reach.chain")
    turned = pose.setdefault("rotations", {})

    def set_(x):
        pose["ik"][chain]["target"] = [float(v) for v in x[:3]]
        turned.setdefault(wrist, {}).update(flex=float(x[3]), abduct=float(x[4]), twist=float(x[5]))
        turned.setdefault(elbow, {})["twist"] = float(x[6])
        return put(pose)[wrist]

    def f(x):
        p, r = set_(x)
        return np.r_[(p + r @ at - to) * 4, (r @ along - way) * 2, x[3:6] * [0.004, 0.0064, 0.0056], x[6] * 0.002, p - x[:3]]      # 손목은 되도록 곧게

    x = np.r_[to + [0, 0.05, -0.3], 0, 0, 0, 0]
    wide = np.r_[np.full(3, 9.0), np.full(4, 90.0)]
    _, x = solve(f, x, x - wide, x + wide, np.r_[0.1, 0.1, 0.1, 10, 10, 10, 10], 80)
    p, r = set_(x)
    return pose, {"off": float(np.linalg.norm(p + r @ at - to)), "angle": float(np.degrees(np.arccos(np.clip(r @ along @ way, -1, 1)))), "turn": [round(float(v)) for v in x[3:6]]}


def lift(v) -> np.ndarray:
    """장면(z가 위)의 자리를 몸(y가 위)의 자리로."""
    return np.array([v[0], v[2], -v[1]], float)


def hold(mesh: dict, pose: dict, spec: dict, put, body) -> tuple:
    """쥔 자세와 잰 값. put(자세) → 관절 이름마다의 (자리, 회전), body(자세) → 지은 몸의 정점."""
    hand, cm = Hand(mesh, spec), spec.get("unit", 25.7)
    skin = lambda p: body(p)[hand.on].astype(float) * cm
    r, t = rigid(hand.skin(hand.turns(pose.get("values", {}))), skin(pose))
    at, turn = put(pose)[spec["reach"]["end"]]
    local = lambda v: turn.T @ v                                                             # 손이 놓인 틀 → 손목 관절의 틀
    way, to = unit(lift(spec["handle"]["along"])), lift(spec["handle"]["at"]) / cm
    line = [hand.joints(hand.turns({}), f)[0] for f in (hand.fingers[0], hand.fingers[-1])]
    wrap = Wrap(hand, spec, pose.get("values", {}), line[1] - line[0])
    x = fold(wrap)
    c, d = wrap.axis(x)
    q, s = wrap.gap(x)
    mid = c + d * float(np.median(s[(hand.tag[:, 0] > 1) & (hand.tag[:, 1] == 2)]))            # 네 손가락의 한가운데
    pose = {**pose, "values": {k: round(v, 2) for k, v in wrap.values(x).items()}}
    pose, got = arm(put, pose, spec["reach"], local(r @ mid + t) / cm - turn.T @ at, local(r @ d), to, way)
    far = skin(pose) - lift(spec["handle"]["at"])                                           # 지은 몸에서 다시 잰다
    far = np.linalg.norm(far - np.outer(far @ way, way), axis=1) - spec["handle"]["radius"]
    touch = {n: round(float(q[hand.tag[:, 0] == k].min()), 2) for k, n in enumerate(["palm", "thumb", *(f["bones"][0] for f in spec["fingers"])])}
    return pose, {"deep": round(float(-min(far.min(), 0)), 2), "off": round(got["off"] * cm, 2), "angle": round(got["angle"], 1), "turn": got["turn"], "touch": touch}


def run(folder, pose, spec, out, muscle=None, fat=None) -> dict:
    from ..io.files import skeleton_from_data
    from ..skeleton.schema import parse_pose
    from .figure import figure, load_pack, solve as stand
    folder, pack = load_pack(folder)
    sk, spec = skeleton_from_data(pack["skeleton"]), read(spec)
    try:
        pose = json.loads(Path(pose).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise FigureError(f"자세 파일을 읽지 못했습니다: {exc}", str(pose)) from None

    def put(p):
        s = stand(sk, parse_pose(p, sk))
        return dict(zip(sk.names, zip(s.positions, s.rotations)))

    new, info = hold(json.loads((folder / "mesh.json").read_text(encoding="utf-8")), pose, spec, put, lambda p: figure(folder, p, sk, muscle, fat, None, False)["parts"][0]["V"])
    Path(out).write_text(json.dumps(new, ensure_ascii=False, indent=1), encoding="utf-8")
    return {"out": str(out), **info}
