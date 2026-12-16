"""덩어리: 3D 축 + 단면표 → 화면 바깥선 (ARCHITECTURE.md D-17).

덩어리 파일(`drawsmith.masses/1`)은 데이터다. 어떤 덩어리를 어느 관절 사이에 세울지, 앞 방향을 어디로 볼지는
파일을 쓰는 쪽이 정한다. 이 모듈은 식을 계산하고 투영하고 합칠 뿐이다.

식 (벡터 또는 숫자)
- 숫자, `[x, y, z]`
- `"관절이름"` (`{side}`는 `--side` 값으로 바뀜), `"틀.x"`, `"틀.up"`, `"틀.front"`, `"$변수"`
- `{"add": [..]}`, `{"sub": [a, b]}`, `{"mul": [a, b]}`, `{"mid": [a, b]}`, `{"unit": e}`, `{"neg": e}`,
  `{"reject": [v, a]}` (v에서 a 방향 성분 빼기), `{"cross": [a, b]}`
- `{"landmark": 이름}` (체형 파일 landmarks 높이), `{"rest": 관절}` (체형 파일 skeleton 관절 position의 y),
  `{"section": [키, 번호...]}` (체형 파일 sections 값)

파일
- `frames`: `[{"name", "x", "up"}]` (front = x × up) 또는 `[{"name", "up", "front"}]` (x = up × front)
- `let`: `{"이름": 식}`, 순서대로 계산
- `masses`: `[{"name", "axis": [식...], "front", "out", "section": 키 또는 표, "bulges": 키 또는 목록}]`
  또는 `{"name", "ellipsoid": {"center", "radii": 키 또는 [rx, ry, rz], "frame"}}`
- `groups`: `{"이름": [덩어리·그룹 이름...]}`. 그룹 바깥선은 구성원을 합친 바깥선이다.
- `balance` (선택): `{"segments": [{"at": 식, "mass": 숫자 또는 {"segment_mass": 키}, "both": 참}...],
  "support": [식 또는 {"at": 식, "both": 참}...]}`. both면 `{side}`를 left·right로 두 번 센다.
  → 무게중심 픽셀과 지지점 화면 x 범위, 범위 안인지 (`mass --json`의 balance).
- `marks` (선택): `{"이름": 식}`. 이름 붙은 점. `mass --corners`가 꺾인 자리마다 가장 가까운 점(관절과 marks)을 알린다.
  어디에 어떤 이름을 둘지는 파일을 쓰는 쪽이 정한다.

시험 (`mass --set 덩어리.키 JSON`, `mass --section-mul 덩어리 면 배율`): 파일을 고치지 않고 값을 바꾼 사본으로 돌린다.
"""
from __future__ import annotations

import math

import numpy as np

from drawsmith.figure.outline import union_outline
from drawsmith.geometry import measure2d

FORMAT = "drawsmith.masses/1"
NT = 96
FACE = {"front": 0, "back": 1, "out": 2, "in": 3}


class MassError(Exception):
    def __init__(self, message: str, where: str = ""):
        super().__init__(f"{where}: {message}" if where else message)
        self.message, self.where = message, where


def _unit(v):
    v = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        raise MassError("길이가 0인 벡터는 단위 벡터로 만들 수 없습니다.")
    return v / n


def _rej(v, a):
    a = _unit(a)
    v = np.asarray(v, dtype=np.float64)
    return v - (v @ a) * a


def bezier(ctrl, t):
    c = [np.asarray(p, dtype=np.float64) for p in ctrl]
    t = np.asarray(t, dtype=np.float64)[:, None]
    n = len(c) - 1
    return sum(math.comb(n, k) * (1 - t) ** (n - k) * t ** k * c[k] for k in range(n + 1))


def bump(t, t0, t1, p):
    """t0~t1에서 p가 꼭대기인 sin² 언덕."""
    u = np.where(t < p, (t - t0) / max(p - t0, 1e-6), (t1 - t) / max(t1 - p, 1e-6))
    return np.where((t > t0) & (t < t1), np.sin(np.clip(u, 0, 1) * np.pi / 2) ** 2, 0.0)


def tube(axis, front, out, table, bulges=(), n: int = 161) -> dict:
    """축 제어점(3D), 앞·바깥 방향, 단면표 [t, front, back, out, in], 볼록 [면, t0, t1, 꼭대기, 크기, 메모...]
    → 축 표본 A3 (n, 3)과 단면 고리 ring (n, NT, 3)."""
    if len(axis) < 2:
        raise MassError("축 제어점은 2개 이상이어야 합니다.", "axis")
    s = np.linspace(0, 1, n)
    A3 = bezier(axis, s)
    T = np.gradient(A3, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    f = np.array([_unit(_rej(front, t)) for t in T])
    l = np.cross(T, f)
    l *= np.sign((l @ np.asarray(out, dtype=np.float64))[:, None] + 1e-12)
    tb = np.asarray(table, dtype=np.float64)
    if tb.ndim != 2 or tb.shape[1] != 5:
        raise MassError("단면표는 [t, front, back, out, in] 행 목록이어야 합니다.", "section")
    R = np.stack([np.interp(s, tb[:, 0], tb[:, k]) for k in range(1, 5)], 1)
    for b in bulges:
        face, t0, t1, p, amp = b[:5]
        if face not in FACE:
            raise MassError(f"볼록 면은 {', '.join(FACE)} 중 하나여야 합니다: {face!r}", "bulges")
        R[:, FACE[face]] += amp * bump(s, t0, t1, p)
    th = np.linspace(0, 2 * np.pi, NT, endpoint=False)
    c, sn = np.cos(th), np.sin(th)
    rl = np.where(c[None] > 0, R[:, 2:3], R[:, 3:4])
    rf = np.where(sn[None] > 0, R[:, 0:1], R[:, 1:2])
    ring = (rl * c)[..., None] * l[:, None] + (rf * sn)[..., None] * f[:, None]
    return {"A3": A3, "ring": ring}


def tube_hulls(g: dict, px, every: int = 4) -> list:
    """단면 고리를 every개마다 투영하고 이웃 고리 쌍마다 화면 볼록 껍질을 잡는다."""
    rings = [px(g["A3"][i] + g["ring"][i]) for i in range(0, len(g["A3"]), every)]
    return [measure2d.hull(np.vstack([a, b])) for a, b in zip(rings[:-1], rings[1:])]


def ellipsoid_hull(center, radii, frame, px) -> np.ndarray:
    Rm = np.stack(frame, 1)
    rr = np.asarray(radii, dtype=np.float64)
    a, b = np.meshgrid(np.linspace(0, np.pi, 24), np.linspace(0, 2 * np.pi, 96), indexing="ij")
    local = np.stack([np.sin(a) * np.cos(b), np.cos(a), np.sin(a) * np.sin(b)], -1).reshape(-1, 3) * rr
    return measure2d.hull(px(np.asarray(center) + local @ Rm.T))


def _get(obj, keys, where):
    for k in keys:
        try:
            obj = obj[k]
        except (KeyError, IndexError, TypeError):
            raise MassError(f"체형 파일에 없는 값입니다: {'.'.join(map(str, keys))}", where) from None
    return obj


class Evaluator:
    def __init__(self, positions: dict, body: dict, side: str):
        self.P, self.body, self.side = positions, body, side
        self.rest = {j["name"]: j["position"] for j in body.get("skeleton", {}).get("joints", [])
                     if "position" in j}
        self.vars: dict = {}
        self.frames: dict = {}

    def __call__(self, e, where: str = ""):
        if isinstance(e, bool):
            raise MassError("식에 참·거짓은 쓸 수 없습니다.", where)
        if isinstance(e, (int, float)):
            return float(e)
        if isinstance(e, list):
            if len(e) == 3 and all(isinstance(x, (int, float)) for x in e):
                return np.asarray(e, dtype=np.float64)
            raise MassError("목록 식은 숫자 3개 [x, y, z]여야 합니다.", where)
        if isinstance(e, str):
            name = e.replace("{side}", self.side)
            if name.startswith("$"):
                if name[1:] not in self.vars:
                    raise MassError(f"정의되지 않은 변수입니다: {name}", where)
                return self.vars[name[1:]]
            if name in self.P:
                return self.P[name]
            fr, _, ax = name.rpartition(".")
            if fr in self.frames and ax in ("x", "up", "front"):
                return self.frames[fr][ax]
            raise MassError(f"관절도 틀 축도 아닙니다: {name!r}", where)
        if isinstance(e, dict) and len(e) == 1:
            (op, a), = e.items()
            w = f"{where}.{op}"
            if op == "landmark":
                return float(_get(self.body, ["landmarks", a], w))
            if op == "rest":
                if a not in self.rest:
                    raise MassError(f"체형 파일 골격에 position이 있는 관절이 아닙니다: {a!r}", w)
                return float(self.rest[a][1])
            if op == "section":
                v = _get(self.body, ["sections", *(a if isinstance(a, list) else [a])], w)
                return float(v) if isinstance(v, (int, float)) else np.asarray(v, dtype=np.float64)
            if op == "unit":
                return _unit(self(a, w))
            if op == "neg":
                return -self(a, w)
            if not isinstance(a, list):
                raise MassError(f"{op}의 값은 목록이어야 합니다.", w)
            args = [self(x, f"{w}[{i}]") for i, x in enumerate(a)]
            if op == "add" and args:
                return sum(args[1:], args[0])
            if len(args) == 2 and op in ("sub", "mul", "mid", "reject", "cross"):
                x, y = args
                return {"sub": lambda: x - y, "mul": lambda: x * y, "mid": lambda: (x + y) / 2,
                        "reject": lambda: _rej(x, y), "cross": lambda: np.cross(x, y)}[op]()
            raise MassError(f"모르는 연산이거나 인자 수가 틀렸습니다: {op}", w)
        raise MassError("식 형식이 아닙니다.", where)

    def vec(self, e, where):
        v = self(e, where)
        if not (isinstance(v, np.ndarray) and v.shape == (3,)):
            raise MassError("3D 벡터가 나와야 합니다.", where)
        return v


def _frames_and_lets(ev: "Evaluator", spec: dict) -> None:
    for i, fr in enumerate(spec.get("frames", [])):
        w = f"frames[{i}]"
        up = _unit(ev.vec(fr["up"], w + ".up"))
        if "x" in fr:
            x = _unit(_rej(ev.vec(fr["x"], w + ".x"), up))
            ev.frames[fr["name"]] = {"x": x, "up": up, "front": np.cross(x, up)}
        else:
            f = _unit(_rej(ev.vec(fr["front"], w + ".front"), up))
            ev.frames[fr["name"]] = {"x": np.cross(up, f), "up": up, "front": f}
    for k, e in spec.get("let", {}).items():
        ev.vars[k] = ev(e, f"let.{k}")


def override(spec, body: dict, sets=(), section_muls=()):
    """덩어리 파일을 바꾸지 않고 값을 바꾼 사본을 돌려준다 (`mass --set`, `--section-mul`).

    sets: [("덩어리.키", "JSON 글자"), ...]. 키는 점으로 더 들어갈 수 있다 (예: `pelvis.ellipsoid.radii`).
    section_muls: [("덩어리", "면", "배율"), ...]. 단면표가 키 글자면 체형 파일 sections에서 표를 꺼내 곱한다.
    """
    import copy
    import json

    if not sets and not section_muls:
        return spec
    if not isinstance(spec, dict):
        raise MassError(f"format이 {FORMAT}이어야 합니다.", "format")
    out = copy.deepcopy(spec)
    by_name = {m.get("name"): m for m in out.get("masses", []) if isinstance(m, dict)}

    def mass_of(name, where):
        if name not in by_name:
            raise MassError(f"덩어리가 없습니다: {name!r}", where)
        return by_name[name]

    for path, text in sets:
        name, _, rest = path.partition(".")
        if not rest:
            raise MassError(f"덩어리.키 꼴이어야 합니다: {path!r}", "--set")
        try:
            value = json.loads(text)
        except json.JSONDecodeError as exc:
            raise MassError(f"JSON 값이 아닙니다: {text!r} ({exc.msg})", "--set") from None
        node, keys = mass_of(name, "--set"), rest.split(".")
        for k in keys[:-1]:
            if not isinstance(node.get(k), dict):
                raise MassError(f"들어갈 수 없는 키입니다: {path!r}", "--set")
            node = node[k]
        node[keys[-1]] = value
    for name, face, factor in section_muls:
        if face not in FACE:
            raise MassError(f"면은 {', '.join(FACE)} 중 하나여야 합니다: {face!r}", "--section-mul")
        try:
            k = float(factor)
        except ValueError:
            raise MassError(f"배율은 숫자여야 합니다: {factor!r}", "--section-mul") from None
        m = mass_of(name, "--section-mul")
        table = m.get("section")
        if isinstance(table, str):
            table = _get(body, ["sections", table], "--section-mul")
        if not isinstance(table, list):
            raise MassError(f"단면표가 없는 덩어리입니다: {name!r}", "--section-mul")
        col = FACE[face] + 1
        m["section"] = [[*r[:col], r[col] * k, *r[col + 1:]] for r in table]
    return out


def build(spec: dict, positions: dict, body: dict, px, side: str = "left") -> dict:
    """덩어리 파일 → {이름: 화면 바깥선 (닫힌 선, 픽셀)}. 덩어리 하나하나와 그룹 모두."""
    if not isinstance(spec, dict) or spec.get("format") != FORMAT:
        raise MassError(f"format이 {FORMAT}이어야 합니다.", "format")
    ev = Evaluator(positions, body, side)
    try:
        _frames_and_lets(ev, spec)
        parts: dict = {}
        for i, m in enumerate(spec.get("masses", [])):
            w = f"masses[{i}]"
            name = m.get("name")
            if not isinstance(name, str):
                raise MassError("name이 필요합니다.", w)
            if "ellipsoid" in m:
                el = m["ellipsoid"]
                radii = el["radii"]
                radii = ev({"section": radii}, w) if isinstance(radii, str) else np.asarray(radii, float)
                fr = ev.frames.get(el.get("frame"))
                if fr is None:
                    raise MassError(f"틀이 없습니다: {el.get('frame')!r}", w + ".ellipsoid.frame")
                parts[name] = [ellipsoid_hull(ev.vec(el["center"], w + ".center"), radii,
                                              [fr["x"], fr["up"], fr["front"]], px)]
                continue
            axis = [ev.vec(a, f"{w}.axis[{j}]") for j, a in enumerate(m["axis"])]
            table = m["section"]
            if isinstance(table, str):
                table = _get(body, ["sections", table], w + ".section")
            bul = m.get("bulges") or []
            if isinstance(bul, str):
                bul = body.get("muscle_bulges", {}).get("masses", {}).get(bul, [])
            g = tube(axis, ev.vec(m["front"], w + ".front"), ev.vec(m["out"], w + ".out"), table, bul)
            parts[name] = tube_hulls(g, px)
    except KeyError as exc:
        raise MassError(f"필요한 키가 없습니다: {exc.args[0]}", "masses") from None
    groups = spec.get("groups", {})
    out: dict = {}

    def outline(name, stack=()):
        if name in out:
            return out[name]
        if name in stack:
            raise MassError(f"그룹이 서로를 부릅니다: {name}", "groups")
        if name in groups:
            polys = []
            for member in groups[name]:
                if member in groups:
                    polys.append(outline(member, stack + (name,)))
                elif member in parts:
                    polys += parts[member]
                else:
                    raise MassError(f"없는 덩어리·그룹입니다: {member!r}", f"groups.{name}")
        else:
            polys = parts[name]
        out[name] = union_outline(polys)
        return out[name]

    for name in list(parts) + list(groups):
        outline(name)
    return out


def marks(spec: dict, positions: dict, body: dict, px, side: str = "left") -> dict:
    """관절과 `marks`의 픽셀 → {이름: [x, y]}. 같은 이름이면 marks가 덮는다."""
    out = {n: [float(v) for v in px(q)] for n, q in positions.items()}
    if "marks" not in spec:
        return out
    if not isinstance(spec["marks"], dict):
        raise MassError("marks는 {이름: 식} 객체여야 합니다.", "marks")
    ev = Evaluator(positions, body, side)
    _frames_and_lets(ev, spec)
    for k, e in spec["marks"].items():
        out[k.replace("{side}", side)] = [float(v) for v in px(ev.vec(e, f"marks.{k}"))]
    return out


def nearest_mark(x: float, y: float, named: dict) -> dict:
    """(x, y)에서 가장 가까운 이름 붙은 점 → {"name", "px"(거리)}."""
    k = min(named, key=lambda n: (named[n][0] - x) ** 2 + (named[n][1] - y) ** 2)
    return {"name": k, "px": round(math.hypot(named[k][0] - x, named[k][1] - y), 1)}


def fit(uv, size, scale: float, pad: float = 0.75):
    """화면 좌표 범위를 종이 가운데 둔다. 인물이 크면 종이를 늘린다. → (W, H, origin)."""
    uv = np.asarray(uv, dtype=np.float64)
    lo, hi = uv.min(0) - pad, uv.max(0) + pad
    W = max(int(size[0]), math.ceil((uv.max(0)[0] - uv.min(0)[0] + 0.2) * scale))
    H = max(int(size[1]), math.ceil((uv.max(0)[1] - uv.min(0)[1] + 0.2) * scale))
    cx, cy = (lo + hi) / 2
    return W, H, (W / 2 - cx * scale, H / 2 + cy * scale)


def balance(spec: dict, positions: dict, body: dict, px, side: str = "left") -> dict:
    """`balance`: {"segments": [{"at": 식, "mass": 숫자 또는 {"segment_mass": 키}}...], "support": [식...]}
    → 무게중심(3D, 픽셀)과 지지점들의 화면 x 범위. inside면 무게중심이 지지 범위 위, offset_px는 범위 밖으로 나간 거리."""
    ev = Evaluator(positions, body, side)
    b = spec["balance"]
    _frames_and_lets(ev, spec)
    pts, ws = [], []
    for i, sg in enumerate(b.get("segments", [])):
        w = f"balance.segments[{i}]"
        m = sg.get("mass")
        if isinstance(m, dict) and set(m) == {"segment_mass"}:
            m = _get(body, ["segment_mass", m["segment_mass"]], w + ".mass")
        if not isinstance(m, (int, float)) or m < 0:
            raise MassError("mass는 0 이상의 숫자 또는 {\"segment_mass\": 키}여야 합니다.", w + ".mass")
        for s in (["left", "right"] if sg.get("both") else [side]):
            ev.side = s
            pts.append(ev.vec(sg["at"], w + ".at"))
            ws.append(float(m))
    ev.side = side
    if not ws or sum(ws) <= 0:
        raise MassError("질량 합이 0입니다.", "balance.segments")
    c = sum(w * q for w, q in zip(ws, pts)) / sum(ws)
    sup = []
    for i, q in enumerate(b.get("support", [])):
        for s in (["left", "right"] if isinstance(q, dict) and q.get("both") else [side]):
            ev.side = s
            sup.append(px(ev.vec(q["at"] if isinstance(q, dict) else q, f"balance.support[{i}]")))
    ev.side = side
    cpx = px(c)
    out = {"position": [round(float(v), 4) for v in c], "pixel": [round(float(v), 2) for v in cpx]}
    if sup:
        xs = [float(p[0]) for p in sup]
        lo, hi = min(xs), max(xs)
        off = 0.0 if lo <= cpx[0] <= hi else (cpx[0] - hi if cpx[0] > hi else cpx[0] - lo)
        out.update({"support_x": [round(lo, 2), round(hi, 2)], "inside": off == 0.0, "offset_px": round(float(off), 2)})
    return out
