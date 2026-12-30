"""생김새를 적은 파일 → 입체 모양 (ARCHITECTURE.md D-36).

모양 하나를 밀고 당기는 길(결)이 여럿 든 바탕에서, 「이 폭은 넓게, 이 길이는 짧게」처럼 자로 잰 바람을 결의 값으로 푼다.
무엇의 어디를 재는지는 바탕 파일이 정하고, 도구는 부위 이름을 모른다.

바탕 파일:
    {"format": "drawsmith.mould/1", "shapes": "base.npz",            V(점, 3) · Q(면, 4) · ID(결, 점, 3)
     "faces": [[0, 14034]], "marks": [1225, ...],                    쓸 면의 구간, 자를 댈 점의 번호
     "rulers": {"폭": {"x": {"1": 1, "15": -1}}, ...},                marks의 차례마다 더하고 뺄 몫. 모두 1차식이다
     "points": [310, ...],                                           기준점은 아니지만 자를 댈 점. 차례는 marks 뒤로 이어진다
     "spread": [[40, 0.95], [60, 0.6]],                              결이 저마다 흩어지는 폭 (앞에서부터 몇 개씩)
     "balls": [[21451, 22221], ...], "place": {"scale": 1, "move": [0, 0, 0]},
     "inner": {"name": "...", "faces": [[13226, 14034]], "own": [[0, 13226]]}}   따로 이름 붙일 속 면. own의 점은 뺀다

생김새 파일:
    {"format": "drawsmith.blend/1", "mould": "...", "want": {"폭": 1.2}, "seed": 7, "own": 0.45,
     "nudge": [{"at": [48, 54], "move": [0.3, 0.3, 0], "size": 0.7}],
     "join": {"to": "body.npz", "unit": 1, "within": [138, 161], "band": [152, 159], "lean": 0.4, "center": [0, 0], "size": 1, "cut": 150},
     "thing": {"skin": "tan"}}

여러 사람이 함께 딛는 기본은 따로 적어 두고 "on"으로 가리킨다. 기본의 want에 이 사람의 want를 더하고, 나머지 항목은 이 사람의 것이 앞선다:
    {"format": "drawsmith.blend/1", "on": "basic.json", "want": {"폭": 0.6}, "seed": 11}
"rulers"는 바탕 파일에 더할 자({"rulers": {...}}), "reface"는 다 푼 모양을 끝으로 다듬을 얼굴 고침 파일(drawsmith.reface/1)이다.

want의 수는 표준편차다. 0은 보통, 1은 여섯 가운데 하나쯤, 2는 드문 생김새다. 적지 않은 자는 seed의 개성을 따른다.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

MOULD, FORMAT = "drawsmith.mould/1", "drawsmith.blend/1"
HOLD = 0.0525                 # 바람을 곧이곧대로 맞추지 않고 이만큼 늦춘다. 서로 어긋나는 바람에서 결이 튀지 않는다
LIMIT = 2.4                   # 결 하나가 갈 수 있는 끝(표준편차)
FAR = 0.5                     # 바란 값에서 이만큼 넘게 벗어나면 알린다(표준편차)
ALIKE = 0.4                   # 두 생김새의 자가 이보다 가까우면 거의 같다고 본다(표준편차)
WIDEST = 2.2                  # 기본과 사람의 바람을 더한 값의 끝(표준편차). 기본에 없는 자는 적은 그대로 둔다
KEYS = {"format", "on", "rulers", "reface", "mould", "want", "seed", "own", "nudge", "join", "thing", "name", "note"}


class BlendError(Exception):
    def __init__(self, message: str, where: str = ""):
        super().__init__(f"{where}: {message}" if where else message)
        self.message, self.where = message, where


def read(path, form: str) -> dict:
    try:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise BlendError("파일이 없습니다.", str(path)) from None
    except json.JSONDecodeError as exc:
        raise BlendError(f"JSON이 아닙니다: {exc}", str(path)) from None
    if not isinstance(d, dict) or d.get("format") != form:
        raise BlendError(f"format은 {form!r}이어야 합니다.", str(path))
    return d


def person(path) -> dict:
    """생김새 파일. on이 있으면 기본 위에 얹어 하나로 만들고, 그 안의 파일 이름은 적힌 폴더에서 찾은 자리로 바꾼다."""
    path = Path(path)
    d = read(path, FORMAT)
    if lost := sorted(set(d) - KEYS):
        raise BlendError(f"모르는 항목: {', '.join(lost)}", str(path))
    d = {k: str((path.parent / Path(v).expanduser()).resolve()) if k in ("on", "rulers", "reface", "mould") else v for k, v in d.items()}
    if "join" in d:
        d["join"] = {**d["join"], **({"to": str((path.parent / Path(d["join"]["to"]).expanduser()).resolve())} if "to" in d["join"] else {})}
    if "on" not in d:
        return d
    base = read(d["on"], FORMAT)
    if "on" in base:
        raise BlendError("기본이 또 다른 기본을 딛을 수 없습니다.", d["on"])
    base, mine = person(d.pop("on")), d.get("want", {})
    ours = base.get("want", {})
    want = {**mine, **{k: float(np.clip(v + mine.get(k, 0), -WIDEST, WIDEST)) for k, v in ours.items()}}
    return {**base, **d, "want": want, "thing": {**base.get("thing", {}), **d.get("thing", {})}}


def spans(rows) -> np.ndarray:
    return np.concatenate([np.arange(a, b) for a, b in rows])


def ease(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


class Mould:
    def __init__(self, path, more=None):
        path = Path(path)
        self.d = d = read(path, MOULD)
        if more:
            try:
                d["rulers"] = {**d["rulers"], **json.loads(Path(more).read_text(encoding="utf-8"))["rulers"]}
            except (OSError, KeyError, ValueError) as exc:
                raise BlendError(f"더할 자를 읽을 수 없습니다: {exc}", str(more)) from None
        try:
            z = np.load(path.parent / d["shapes"])
            self.rest, self.quads, self.ways = z["V"].astype(float), z["Q"].astype(int), z["ID"]
            self.marks = np.array([*d["marks"], *d.get("points", [])], int)
            self.names = list(d["rulers"])
        except (OSError, KeyError, ValueError) as exc:
            raise BlendError(f"바탕을 읽을 수 없습니다: {exc}", str(path)) from None
        n, m = len(self.ways), len(self.marks)
        self.rule = np.zeros((len(self.names), m, 3))
        for i, k in enumerate(self.names):
            for axis, row in d["rulers"][k].items():
                if axis not in ("x", "y", "z"):
                    raise BlendError("축은 x, y, z 가운데 하나여야 합니다.", f"rulers.{k}")
                for at, w in row.items():
                    if not 0 <= int(at) < m:
                        raise BlendError(f"marks에 없는 차례입니다: {at}", f"rulers.{k}")
                    self.rule[i, int(at), "xyz".index(axis)] = w
        a = np.einsum("imc,nmc->in", self.rule, self.ways[:, self.marks].astype(float))
        self.sd = np.sqrt((a ** 2).sum(1))
        if (self.sd < 1e-9).any():
            raise BlendError("어느 결로도 움직이지 않는 자입니다.", f"rulers.{self.names[int(self.sd.argmin())]}")
        self.pull = a / self.sd[:, None]
        width = np.concatenate([np.full(k, w) for k, w in d.get("spread", [[n, 1]])])
        self.width = np.pad(width, (0, max(n - len(width), 0)))[:n]

    def solve(self, want: dict, seed: int = 0, own: float = 0.45) -> np.ndarray:
        """바라는 생김새(자의 이름 → 표준편차)를 가장 적게 움직여 맞추는 결의 값. 나머지는 seed의 개성이다."""
        if lost := sorted(set(want) - set(self.names)):
            raise BlendError(f"모르는 자: {', '.join(lost)}. 쓸 수 있는 것: {', '.join(self.names)}", "want")
        mix = np.random.default_rng(seed).normal(0, 1, len(self.ways)) * self.width * own
        if want:
            b, t = self.pull[[self.names.index(k) for k in want]], np.array(list(want.values()), float)
            mix = mix + b.T @ np.linalg.solve(b @ b.T + HOLD * np.eye(len(t)), t - b @ mix)
        return np.clip(mix, -LIMIT, LIMIT)

    def shape(self, mix: np.ndarray) -> np.ndarray:
        return self.rest + np.tensordot(mix.astype("f4"), self.ways.astype("f4"), 1)

    def measure(self, v: np.ndarray) -> dict:
        """자마다 보통에서 벗어난 만큼(표준편차)."""
        got = np.einsum("imc,mc->i", self.rule, v[self.marks] - self.rest[self.marks]) / self.sd
        return {k: round(float(x), 2) for k, x in zip(self.names, got)}


def nudge(v: np.ndarray, spots: np.ndarray, rows) -> np.ndarray:
    """자로 말할 수 없는 작은 손질. 점 둘레를 함께 옮긴다. x는 바깥쪽이 양수라 좌우가 거울처럼 움직인다."""
    for i, w in enumerate(rows):
        if lost := {"at", "move", "size"} - set(w):
            raise BlendError(f"필요한 항목이 없습니다: {', '.join(sorted(lost))}", f"nudge[{i}]")
        for k in w["at"]:
            c = spots[k]
            side = np.sign(c[0]) if abs(c[0]) > 0.02 * np.ptp(spots[:, 0]) else 0
            near = np.exp(-((v - c) ** 2).sum(1) / (2 * w["size"] ** 2))[:, None]
            v = v + near * np.array(w["move"], float) * [side, 1, 1]
    return v


def balls(v: np.ndarray, rows) -> list[tuple[np.ndarray, float]]:
    """점 묶음마다 앞면에 맞는 공의 가운데와 반지름."""
    out = []
    for a, b in rows:
        x = v[a:b]
        x = x[x[:, 2] < np.percentile(x[:, 2], 75)]
        s = np.linalg.lstsq(np.c_[2 * x, np.ones(len(x))], (x ** 2).sum(1), rcond=None)[0]
        out.append((s[:3], float(np.sqrt(s[3] + s[:3] @ s[:3]))))
    return out


def join(v: np.ndarray, d: dict, folder: Path) -> np.ndarray:
    """아래 끝을 다른 몸의 겉으로 부드럽게 옮겨 잇는다. band의 아래는 그 몸, 위는 제 모양이다."""
    from drawsmith.light.engine import Points

    if lost := {"to", "within", "band"} - set(d):
        raise BlendError(f"필요한 항목이 없습니다: {', '.join(sorted(lost))}", "join")
    path = folder / d["to"]
    try:
        if path.suffix == ".npz":
            z = np.load(path)
            p = np.concatenate([z[k] for k in sorted(z.files, reverse=True) if k.endswith("_V")]).astype(float)
        else:
            p = np.array(json.loads(path.read_text(encoding="utf-8"))["vertices"], float)
    except (OSError, KeyError, ValueError):
        raise BlendError("이을 몸을 읽을 수 없습니다.", "join.to") from None
    p = p * d.get("unit", 1)
    p = p[(p[:, 1] > d["within"][0]) & (p[:, 1] < d["within"][1])]
    if len(p) < 6:
        raise BlendError("within 안에 이을 점이 없습니다.", "join.within")
    far, which = Points(p).near(v, 6)
    w = 1 / (far + 0.15)
    to = (p[which] * (w / w.sum(1, keepdims=True))[..., None]).sum(1)
    size, mid = d.get("size", 1), np.array([d.get("center", [0, 0])[0], 0, d.get("center", [0, 0])[1]], float)
    to = (to - mid) * [size, 1, size] + mid
    keep = ease(v[:, 1] + d.get("lean", 0) * v[:, 2], *d["band"])[:, None]
    return v * keep + to * (1 - keep)


def blend(path) -> tuple[dict, dict, dict]:
    """(메시, 장면에 놓을 항목, 잰 값)."""
    path = Path(path)
    d = person(path)
    if "mould" not in d:
        raise BlendError("바탕 파일이 있어야 합니다.", "mould")
    m = Mould(d["mould"], d.get("rulers"))
    want = d.get("want", {})
    v = m.shape(m.solve(want, d.get("seed", 0), d.get("own", 0.45)))
    got = m.measure(v)
    v = nudge(v, v[m.marks].copy(), d.get("nudge", []))
    eyes = balls(v, m.d.get("balls", []))
    place = m.d.get("place", {})
    scale, move = place.get("scale", 1), np.array(place.get("move", [0, 0, 0]), float)
    v = v * scale + move
    q = m.quads[spans(m.d["faces"])] if "faces" in m.d else m.quads
    if "join" in d:
        v = join(v, d["join"], path.parent)
        q = q[v[q][:, :, 1].mean(1) > d["join"].get("cut", -np.inf)]
    bone, names = np.zeros(len(v), int), ["main"]
    if inner := m.d.get("inner"):
        names.append(inner["name"])
        one = np.unique(m.quads[spans(inner["faces"])])
        bone[np.setdiff1d(one, np.unique(m.quads[spans(inner["own"])])) if "own" in inner else one] = 1
        if "whole" in inner:
            bone[np.unique(m.quads[spans(inner["whole"])])] = 1
    used, q = np.unique(q, return_inverse=True)
    q, at = q.reshape(-1, 4), {int(x): i for i, x in enumerate(used)}
    if lost := [int(x) for x in m.marks if int(x) not in at]:
        raise BlendError(f"남긴 면에 없는 점입니다: {lost[:5]}. faces나 cut을 고치세요.", "marks")
    mesh = {"format": "drawsmith.mesh/1", "camera": {"yaw": 0, "pitch": 0, "target": [0, 0, 0], "scale": 20, "origin": [200, 250], "size": [400, 500]},
            "vertices": v[used].round(4).tolist(), "faces": [r[:3] if r[2] == r[3] else r for r in q.tolist()], "bones": names, "vertex_bone": bone[used].tolist()}
    thing = {"use": "mesh", "marks": [at[int(x)] for x in m.d["marks"]],
             **({"eyes": [{"center": (c * scale + move).round(4).tolist(), "radius": round(r * scale, 4)} for c, r in eyes]} if eyes else {}),
             **({"flesh": names[1:]} if inner else {}), **m.d.get("thing", {}), **d.get("thing", {})}
    if "reface" in d:
        from . import reface
        from .figure import FigureError
        try:
            mesh, thing = reface.reface(mesh, thing, reface.check(reface.read(d["reface"]), d["reface"]))
        except FigureError as exc:
            raise BlendError(str(exc), "reface") from None
    return mesh, thing, {"got": got, "missed": {k: [want[k], got[k]] for k in want if abs(want[k] - got[k]) > FAR}}


def beside(path, others) -> dict:
    """같은 자로 잰 다른 생김새와 얼마나 떨어져 있는가. apart = 자마다의 차이(표준편차)의 제곱평균, alike = 거의 같은 자."""
    path = Path(path)
    d = person(path)
    m = Mould(d["mould"], d.get("rulers"))

    def told(f):
        q = person(f)
        return m.measure(m.shape(m.solve(q.get("want", {}), q.get("seed", 0), q.get("own", 0.45))))
    mine, out = told(path), {}
    for f in map(Path, others):
        gap = {k: abs(v - mine[k]) for k, v in told(f).items()}
        out[str(f)] = {"apart": round(float(np.sqrt(np.mean([g * g for g in gap.values()]))), 2), "alike": [k for k, g in sorted(gap.items(), key=lambda r: r[1]) if g < ALIKE]}
    return out


def run(path, out, others=()) -> dict:
    """메시는 out에, 장면 파일의 things에 그대로 넣을 항목은 곁의 .thing.json에 남긴다."""
    mesh, thing, info = blend(path)
    if others:
        info["beside"] = beside(path, others)
    out = Path(out)
    out.write_text(json.dumps(mesh), encoding="utf-8")
    side = out.with_suffix(".thing.json")
    side.write_text(json.dumps({"use": thing.pop("use"), "file": str(out.resolve()), **thing}, ensure_ascii=False), encoding="utf-8")
    return {"vertices": len(mesh["vertices"]), "faces": len(mesh["faces"]), "out": str(out), "thing": str(side), **info}
