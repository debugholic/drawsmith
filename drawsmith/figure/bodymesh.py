"""몸 메시 자세 (ARCHITECTURE.md D-24).

몸 파일(`drawsmith.bodymesh/1`)은 아트 담당 스킬의 데이터다. 메시, 변형 목표와 값, 골격, 스킨 가중치,
뼈를 어느 방향에 맞출지(aim), 부위 배율(scale)을 적는다. 도구는 파일을 읽고, 변형 목표를 더하고,
골격 계산(`skeleton`)이 낸 관절 위치·회전으로 뼈를 맞춰 선형 스키닝을 한다. 어느 뼈가 머리·팔인지는 모른다.

    {"format": "drawsmith.bodymesh/1",
     "mesh": {"obj": "base.obj", "groups": ["body"]},
     "targets": [{"file": "a.target", "weight": 0.5}],
     "rig": {"skeleton": "default.mhskel", "weights": "default_weights.mhw"},
     "place": {"joint": "pelvis", "at": "root____head", "unit": 2.36},
     "sides": {"left": "L", "right": "R"},
     "aim": [{"bone": "upperarm01.{S}", "dir": {"sub": ["elbow.{side}", "shoulder.{side}"]},
              "at": "shoulder.{side}", "stretch": "elbow.{side}", "tail": "lowerarm01.{S}____head"},
             {"bone": "head", "dir": {"sub": ["head_top", "head"]}, "roll": {"turn": ["head", [0, 0, 1]]}}],
     "scale": [{"bone": "head", "factor": 1.08}],
     "keep": [{"bone": "lowerarm01.{S}"}]}

bend: 맞추지 않는 뼈(손가락 등)를 부모를 따른 뒤 제 머리 관절에서 축 둘레로 더 굽힌다.
  한 뼈에 여러 개를 적으면 적힌 순서대로 돈다 (손가락: 벌림 다음 굽힘). keep도 bend 뼈에 쓸 수 있다.
`{"bone", "axis": 식 (쉬는 자세 메시 좌표 방향, 부모 회전을 따라 돎), "angle": 숫자 또는 {"pose": [관절, "flex"]},
"factor": 배수}`. `pose`는 자세 파일 rotations의 그 관절 값 (없으면 0). angle은 `{"value": 이름, "default": 각도}`도 된다:
자세 파일 `values`의 그 이름 값, 없으면 default. 예: 손가락마다 `hand.right.index` 같은 값을 두고 마디마다 배수를 달리 준다.

keep: 그 뼈의 머리 관절을 크게 굽힐 때 섞임 자리(부모 쪽과 이 뼈 쪽 가중치가 섞인 정점)의 굵기를 지킨다.
선형 스키닝은 두 뼈 자리를 직선으로 섞어 굽힘 자리를 오그라뜨린다. keep은 그 정점을 관절 둘레로 가중치만큼
돌려 섞는다 (두 뼈 이중 쿼터니언 스키닝과 같은 생각). 늘림·옮김 차이는 가중치만큼 더한다.
`"where": {"center", "offset", "radius"}`(reweight와 같은 타원체)를 주면 그 안 정점만 고친다 (가운데 전부, 밖으로 갈수록 0).
axis [x, y, z]: 관절이 이 축 둘레로 도는 몫(|cos|)만큼만 고친다. 예: 위팔 keep에 axis [0, 0, 1]이면
팔을 옆으로 벌릴 때는 고치고 앞으로 들 때는 거의 안 고친다 (앞으로 들 때 어깨 뒤가 불룩해지지 않게).
예: 위팔 keep을 어깨 꼭대기에만 걸어 팔을 들 때 승모근 끝과 삼각근 윗선이 꺾이지 않고 이어지게 (등·겨드랑이는 그대로).

correct: 자세별 보정 모양. `{"bone": 움직이는 뼈, "parent": 기준 뼈, "sigma": 도 (기본 45),
"keys": [{"dir": [x, y, z], "file": 타깃 파일}, ...]}`. dir은 그 자세에서 뼈가 가리키는 방향을 부모 뼈 기준
쉬는 자세 좌표로 적은 것 (오른쪽은 x가 뒤집힌다). 파일은 targets와 같은 꼴이고 쉬는 자세에서 부모 뼈 기준 메시 단위
옮김이다. 지금 뼈 방향과 각 dir 사이 각도로 가우스 몫을 매기고 쉬는 방향(몫 0)과 함께 나눠 맞춰 더한다
(어느 열쇠에서도 멀면 0으로 줄어든다).
선형 스키닝으로 잡을 수 없는 큰 관절의 모양(팔을 들 때 어깨 접힘)을 자세마다 다듬어 둘 때 쓴다.

helpers: 골격 파일에 없는 도움 뼈를 더한다. `{"bone": 이름, "parent": 부모 뼈, "head": 메시 관절, "tail": 메시 관절}`.
가중치는 처음에 없고 reweight로 옮겨 받으며, aim으로 움직인다. 예: 광배근 자리 정점을 위팔과 따로 움직이는 뼈
(팔을 옆에 내렸을 때는 몸통을 따르고, 들 때만 위팔 쪽으로 돈다).

aim에 stretch가 있으면 `volume`(0~2)과 `girth`(0.5~2)로 근육 굵기를 정한다: 뼈 방향 길이가 k배일 때
뼈 둘레 굵기는 girth × k^(-volume/2)배 (volume 1 = 부피 지킴, 짧아지면 두툼해짐). 예: 목 뒤→견봉 도움 뼈로
팔을 들 때 상부승모근이 짧고 두툼해지게, 가슴→어깨 도움 뼈(girth > 1)로 소흉근 볼륨을 받치고 팔 들면 늘어나며 얇아지게.
aim에 roll이 있으면 `twist`(0~1, 기본 1)로 그 돌림의 몫만 따른다: 부모를 따라 방향만 맞춘 자리에서 roll까지 도는
각도의 twist배. 예: 위팔 윗뼈는 0.3, 아랫뼈는 1로 두면 팔이 돌 때 어깨에서 한꺼번에 비틀려 가늘어지지 않고 위팔을 따라 나눠 돈다.
aim에 roll과 `along: [t0, t1]`(-1 ≤ t0 < t1 ≤ 1)이 있으면 그 돌림을 뼈 하나 안에서 뼈를 따라 나눈다: 이 뼈(와 이 뼈를 그대로
따르는 자손 뼈)에 붙은 정점은 뼈 머리에서 꼬리 쪽 자리 t가 t0 이하면 돌지 않고, t1 이상이면 다 돌고, 사이는 매끄럽게 이어진다.
자식 뼈는 다 돈 자세를 물려받는다. keep·correct는 이 뼈를 돌기 전 자세로 본다 (머리 관절 둘레 섞임 자리는 돌지 않으므로).
예: 위팔에 두면 삼각근·겨드랑이 살은 그대로이고 이두·삼두만 팔꿈치가 굽는 쪽을 따라 돈다.
t0가 0보다 작으면 머리 관절 자리(t = 0)의 살도 이미 얼마쯤 돈다: 어깨 살이 팔을 따라 조금 함께 돌게 할 때 쓴다.

경로는 몸 파일 기준. 메시 좌표는 x 몸 왼쪽, y 위, z 앞이라고 본다 (drawsmith 골격과 같음).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from drawsmith.figure import mass as fm

FORMAT = "drawsmith.bodymesh/1"
MESH_FORMAT = "drawsmith.mesh/1"
KEYS = {"format", "mesh", "targets", "rig", "place", "sides", "aim", "bend", "scale", "keep", "reweight", "helpers", "correct", "landmarks", "note"}   # landmarks: 이름 붙인 정점 번호 (편집기 등이 씀, 여기서는 읽지 않음)


class BodyMeshError(Exception):
    def __init__(self, message: str, where: str = ""):
        super().__init__(f"{where}: {message}" if where else message)
        self.message, self.where = message, where


def _path(base: Path, p, w) -> Path:
    if not isinstance(p, str) or not p:
        raise BodyMeshError("파일 경로(문자열)가 필요합니다.", w)
    q = Path(p)
    q = q if q.is_absolute() else base / q
    if not q.is_file():
        raise BodyMeshError(f"파일이 없습니다: {q}", w)
    return q


def read_obj(path: Path, groups) -> tuple[np.ndarray, list]:
    """OBJ의 v·g·f만 읽는다. groups가 있으면 그 묶음의 면만. 면 정점 번호는 0부터."""
    V, F, grp = [], [], None
    want = set(groups) if groups else None
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("v "):
                V.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("g "):
                grp = line.split()[1] if len(line.split()) > 1 else None
            elif line.startswith("f ") and (want is None or grp in want):
                F.append([int(p.split("/")[0]) - 1 for p in line.split()[1:]])
    if not V or not F:
        raise BodyMeshError(f"정점이나 면이 없습니다 (groups {sorted(want) if want else '전체'})", "mesh")
    return np.asarray(V, dtype=np.float64), F


def read_target(path: Path, n: int) -> np.ndarray:
    d = np.zeros((n, 3))
    with open(path, encoding="utf-8", errors="replace") as fh:
        for k, line in enumerate(fh, 1):
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            if len(parts) != 4:
                raise BodyMeshError(f"줄 {k}: '정점 dx dy dz'가 아닙니다", str(path))
            i = int(parts[0])
            if not 0 <= i < n:
                raise BodyMeshError(f"줄 {k}: 정점 번호가 범위 밖입니다: {i}", str(path))
            d[i] = [float(x) for x in parts[1:]]
    return d


def _json(path: Path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _expand(items, sides: dict, w: str) -> list:
    """{side}가 든 항목을 left·right 두 번 펼친다. {S}는 sides 값."""
    out = []
    for i, it in enumerate(items):
        if not isinstance(it, dict) or "bone" not in it:
            raise BodyMeshError("항목은 bone이 있는 객체여야 합니다.", f"{w}[{i}]")
        text = json.dumps(it, ensure_ascii=False)
        if "{side}" in text or "{S}" in text:
            for side in ("left", "right"):
                if side not in sides:
                    raise BodyMeshError(f"sides에 {side!r}가 없습니다.", f"{w}[{i}]")
                t = text.replace("{side}", side).replace("{S}", str(sides[side]))
                out.append((json.loads(t), f"{w}[{i}].{side}"))
        else:
            out.append((it, f"{w}[{i}]"))
    return out


def _rot_between(a, b) -> np.ndarray:
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    v = np.cross(a, b)
    c = float(a @ b)
    s = float(np.linalg.norm(v))
    if s < 1e-12:
        if c > 0:
            return np.eye(3)
        p = np.cross(a, [1.0, 0, 0] if abs(a[0]) < 0.9 else [0, 1.0, 0])
        return _axis_angle(p / np.linalg.norm(p), np.pi)
    return _axis_angle(v / s, float(np.arctan2(s, c)))


def _axis_angle(k, ang) -> np.ndarray:
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * (K @ K)


def _about(R, p) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p - R @ p
    return T


def ends(bone: dict) -> tuple:
    """뼈의 시작과 끝."""
    return np.array(bone["head"], float), np.array(bone["tail"], float)


def bend_angle(a, angles: dict, w: str, values: dict | None = None) -> float:
    """bend 각도: 숫자, {"pose": [관절, 축], "default": 각도} = 자세 rotations 값 (없으면 default, 그것도 없으면 0),
    {"value": 이름, "default": 각도} = 자세 values 값 (없으면 default, 그것도 없으면 0),
    {"add": [각도, ...]} = 합, {"mul": [수, 각도]} = 곱, {"max": [...]}·{"min": [...]} = 가장 큰·작은 값
    (예: 굽힐 때와 젖힐 때 마디마다 몫을 다르게)."""
    if isinstance(a, (int, float)) and not isinstance(a, bool):
        return float(a)
    if isinstance(a, dict) and "pose" in a and set(a) <= {"pose", "default"} and isinstance(a["pose"], list) \
            and len(a["pose"]) == 2 and all(isinstance(x, str) for x in a["pose"]) \
            and a["pose"][1] in ("flex", "abduct", "twist"):
        r = angles.get(a["pose"][0]) or {}
        if a["pose"][1] in r:
            return float(r[a["pose"][1]])
        return bend_angle(a.get("default", 0), angles, w + ".default", values)
    if isinstance(a, dict) and "value" in a and set(a) <= {"value", "default"} and isinstance(a["value"], str):
        vals = values or {}
        if a["value"] in vals:
            return float(vals[a["value"]])
        return bend_angle(a.get("default", 0), angles, w + ".default", values)
    if isinstance(a, dict) and set(a) == {"add"} and isinstance(a["add"], list):
        return sum(bend_angle(x, angles, f"{w}.add[{i}]", values) for i, x in enumerate(a["add"]))
    if isinstance(a, dict) and set(a) == {"mul"} and isinstance(a["mul"], list) and len(a["mul"]) == 2 \
            and isinstance(a["mul"][0], (int, float)) and not isinstance(a["mul"][0], bool):
        return float(a["mul"][0]) * bend_angle(a["mul"][1], angles, w + ".mul[1]", values)
    for k, f in (("max", max), ("min", min)):
        if isinstance(a, dict) and set(a) == {k} and isinstance(a[k], list) and a[k]:
            return f(bend_angle(x, angles, f"{w}.{k}[{i}]", values) for i, x in enumerate(a[k]))
    raise BodyMeshError('angle은 숫자, {"pose": [관절, "flex"|"abduct"|"twist"], "default": 각도}, '
                        '{"value": 이름, "default": 각도}, {"add": [...]}, {"mul": [수, 각도]}, {"max": [...]}, {"min": [...]} 중 하나여야 합니다.', w)


def keep_zones(items, bones: dict, wts: dict, n: int, aims, order: list) -> list:
    """keep 항목 → [{"parent", "bone", "vertices", "frac"}]. frac: 그 정점 가중치 중 이 뼈 쪽(자손 포함) 몫."""
    tot = np.zeros(n)
    for b in wts:
        arr = np.asarray(wts[b], dtype=np.float64).reshape(-1, 2)
        np.add.at(tot, arr[:, 0].astype(int), arr[:, 1])
    out = []
    for it, w in items:
        c = it["bone"]
        if c not in bones:
            raise BodyMeshError(f"뼈가 없습니다: {c!r}", w + ".bone")
        if c not in aims:
            raise BodyMeshError(f"keep 뼈는 aim이나 bend가 있어야 합니다: {c!r}", w + ".bone")
        p = bones[c].get("parent")
        if p is None:
            raise BodyMeshError(f"keep 뼈는 부모가 있어야 합니다: {c!r}", w + ".bone")
        sub = {c}
        for d in order:
            if bones[d].get("parent") in sub:
                sub.add(d)
        cw = np.zeros(n)
        for d in sorted(sub):
            if d in wts:
                arr = np.asarray(wts[d], dtype=np.float64).reshape(-1, 2)
                np.add.at(cw, arr[:, 0].astype(int), arr[:, 1])
        f = cw / np.maximum(tot, 1e-12)
        idx = np.nonzero((f > 1e-6) & (f < 1 - 1e-6))[0]
        out.append({"parent": p, "bone": c, "vertices": idx, "frac": f[idx], "where": it.get("where"),
                    "axis": it.get("axis"), "w": w})
    return out


def keep_axis(z: dict):
    """keep 항목의 axis → 단위 벡터 (쉴 때 몸 기준, 오른쪽은 좌우 거울) 또는 None."""
    if z.get("axis") is None:
        return None
    ax = np.asarray(z["axis"], dtype=np.float64)
    if ax.shape != (3,) or not np.all(np.isfinite(ax)) or np.linalg.norm(ax) < 1e-12:
        raise BodyMeshError("axis는 0이 아닌 [x, y, z]여야 합니다.", z["w"] + ".axis")
    if z["w"].endswith(".right"):
        ax = ax * [1, -1, -1]   # 회전축은 좌우 거울에서 x는 그대로, y·z가 뒤집힌다
    return ax / np.linalg.norm(ax)


def correct_items(spec: dict, base: Path, bones: dict, n: int) -> list:
    """correct 항목 → [{w, parent, bone, sigma, keys: [(dir, delta)]}] (delta는 메시 단위, 쉴 때 부모 뼈 기준)."""
    out = []
    for it, w in _expand(spec.get("correct", []), spec.get("sides") or {}, "correct"):
        p, c = it.get("parent"), it["bone"]
        if c not in bones:
            raise BodyMeshError(f"뼈가 없습니다: {c!r}", w + ".bone")
        if p not in bones:
            raise BodyMeshError(f"부모 뼈가 없습니다: {p!r}", w + ".parent")
        sg = it.get("sigma", 45)
        if not isinstance(sg, (int, float)) or isinstance(sg, bool) or not 1 <= sg <= 180:
            raise BodyMeshError("sigma는 1~180 도여야 합니다.", w + ".sigma")
        keys = it.get("keys")
        if not isinstance(keys, list) or not keys:
            raise BodyMeshError("keys는 비어 있지 않은 목록이어야 합니다.", w + ".keys")
        ks = []
        for j, k in enumerate(keys):
            kw = f"{w}.keys[{j}]"
            d = np.asarray(k.get("dir") if isinstance(k, dict) else None, dtype=np.float64)
            if d.shape != (3,) or not np.all(np.isfinite(d)) or np.linalg.norm(d) < 1e-12:
                raise BodyMeshError("dir은 0이 아닌 [x, y, z]여야 합니다.", kw + ".dir")
            if w.endswith(".right"):
                d = d * [-1, 1, 1]   # 방향은 좌우 거울에서 x가 뒤집힌다
            ks.append((d / np.linalg.norm(d), read_target(_path(base, k.get("file"), kw + ".file"), n)))
        out.append({"w": w, "parent": p, "bone": c, "sigma": float(sg), "keys": ks})
    return out


def correct_weights(rel, rest, dirs, sigma: float) -> np.ndarray:
    """자세별 보정 모양의 섞는 몫: 지금 방향과 각 열쇠 방향 사이 각도의 가우스를 쉬는 방향(몫 0)과 함께 나눠 맞춤.
    합이 1보다 작으면(어느 열쇠에서도 멀면) 나누지 않아 몫이 0으로 줄어든다."""
    g = lambda d: float(np.exp(-(np.arccos(np.clip(float(rel @ d), -1.0, 1.0)) / np.radians(sigma)) ** 2))
    ks = np.array([g(d) for d in dirs])
    return ks / max(1.0, ks.sum() + g(rest))


def add_helpers(spec: dict, bones: dict, joints: dict) -> dict:
    """helpers 항목을 뼈 목록에 더한 새 dict (가중치 없음)."""
    for it, w in _expand(spec.get("helpers", []), spec.get("sides") or {}, "helpers"):
        b = it["bone"]
        if not isinstance(b, str) or b in bones:
            raise BodyMeshError(f"도움 뼈 이름이 골격에 이미 있거나 문자열이 아닙니다: {b!r}", w + ".bone")
        if it.get("parent") not in bones:
            raise BodyMeshError(f"부모 뼈가 없습니다: {it.get('parent')!r}", w + ".parent")
        for k in ("head", "tail"):
            if it.get(k) not in joints:
                raise BodyMeshError(f"메시 관절이 없습니다: {it.get(k)!r}", f"{w}.{k}")
        bones[b] = {"head": it["head"], "tail": it["tail"], "parent": it["parent"]}
    return bones


def ellipsoid(it: dict, w: str, V: np.ndarray, joints: dict, bones: dict) -> np.ndarray:
    """{"center", "offset", "radius"} 타원체 → 정점마다 1(가운데)~0(밖) 부드러운 값."""
    cs = it.get("center")
    if not isinstance(cs, list) or not cs:
        raise BodyMeshError("center는 [{bone, t, w}, ...]이어야 합니다.", w + ".center")
    acc, tw = np.zeros(3), 0.0
    for k, c in enumerate(cs):
        if not isinstance(c, dict) or c.get("bone") not in bones:
            raise BodyMeshError("center 항목에 있는 뼈가 없습니다.", f"{w}.center[{k}]")
        b = bones[c["bone"]]; t = float(c.get("t", 0)); cw = float(c.get("w", 1))
        acc += cw * ((1 - t) * joints[b["head"]] + t * joints[b["tail"]]); tw += cw
    ctr = acc / tw
    off = np.asarray(it.get("offset", [0, 0, 0]), dtype=np.float64)
    if off.shape != (3,):
        raise BodyMeshError("offset은 [x, y, z]여야 합니다.", w + ".offset")
    if w.endswith(".right") or ".right." in w:   # keep where는 "keep[i].right.where"
        off = off * [-1, 1, 1]
    ctr = ctr + off
    rad = np.asarray(it.get("radius"), dtype=np.float64)
    if rad.shape != (3,) or np.any(rad <= 0):
        raise BodyMeshError("radius는 양수 [rx, ry, rz]여야 합니다.", w + ".radius")
    d = np.linalg.norm((V - ctr) / rad, axis=1)
    x = np.clip(1 - d, 0, 1)
    return x * x * (3 - 2 * x)


def reweight(items, wts: dict, V: np.ndarray, joints: dict, bones: dict) -> dict:
    """reweight 항목대로 가중치를 옮긴 새 wts. 항목: {"bone": 받는 뼈, "from": [주는 뼈, ...],
    "center": [{"bone": 뼈, "t": 0~1, "w": 무게}, ...] (뼈 머리→꼬리 t 자리의 가중 평균), "offset": [x, y, z]
    (x는 몸 왼쪽 +, {S} 항목의 오른쪽은 x를 뒤집음), "radius": [rx, ry, rz], "share": 0~1}.
    타원체 안 정점에서 주는 뼈 가중치의 share × (1 - 부드러운 거리) 만큼을 받는 뼈로 옮긴다 (합은 그대로)."""
    if not items:
        return wts
    n = len(V)
    out = {b: np.asarray(a, dtype=np.float64).reshape(-1, 2) for b, a in wts.items()}
    dense = {}
    def col(b):
        if b not in dense:
            c = np.zeros(n)
            if b in out and len(out[b]):
                np.add.at(c, out[b][:, 0].astype(int), out[b][:, 1])
            dense[b] = c
        return dense[b]
    for it, w in items:
        to = it["bone"]
        if to not in bones:
            raise BodyMeshError(f"뼈가 없습니다: {to!r}", w + ".bone")
        src = it.get("from")
        if not isinstance(src, list) or not src or not all(isinstance(b, str) and b in bones for b in src):
            raise BodyMeshError("from은 뼈 이름 목록이어야 합니다.", w + ".from")
        sh = it.get("share")
        if not isinstance(sh, (int, float)) or isinstance(sh, bool) or not 0 <= sh <= 1:
            raise BodyMeshError("share는 0~1이어야 합니다.", w + ".share")
        f = sh * ellipsoid(it, w, V, joints, bones)
        tc = col(to)
        for b in src:
            c = col(b); mv = c * f
            c -= mv; tc += mv
    for b, c in dense.items():
        idx = np.nonzero(c > 1e-9)[0]
        out[b] = np.c_[idx, c[idx]]
    return out


def along_weight(Vz, head, tail, t0: float, t1: float) -> np.ndarray:
    """roll을 뼈를 따라 나눌 때 정점마다 도는 몫 (0~1). 머리에서 꼬리 쪽 자리 t가 t0 이하면 0, t1 이상이면 1."""
    a = np.asarray(tail, dtype=np.float64) - head
    x = np.clip(((Vz - head) @ a / float(a @ a) - t0) / (t1 - t0), 0.0, 1.0)
    return x * x * (3 - 2 * x)


def along_delta(Vz, back, Xs, ax, ang: float, piv):
    """roll을 뼈를 따라 나눈 고침값: 다 돈 자리(스키닝 행렬 Xs)와, 거기서 정점마다 back(0~1) 몫만큼 축 둘레로 되돌린 자리의 차이.

    ax: 뼈 방향 (단위), ang: 다 돈 각도 (라디안), piv: 뼈 머리 자리."""
    u = Vz @ Xs[:3, :3].T + Xs[:3, 3] - piv
    th = -ang * np.asarray(back, dtype=np.float64)
    c, s = np.cos(th)[:, None], np.sin(th)[:, None]
    return u * c + np.cross(ax, u) * s + ax * (u @ ax)[:, None] * (1 - c) - u


def keep_delta(Vz, f, Xp, Xc, Rrel, piv):
    """섞임 정점의 고침값: 두 뼈 사이를 직선으로 섞는 대신 관절 둘레로 돌려 섞은 자리와의 차이.

    Xp·Xc: 부모 쪽·이 뼈 쪽 스키닝 행렬 (4x4), Rrel: 부모에서 이 뼈로 가는 회전 (늘림 없음), piv: 관절 자리.
    f=0이면 부모, f=1이면 이 뼈 행렬과 같아 섞임 밖과 이어진다."""
    if len(f) == 0:
        return np.zeros((0, 3))
    a = Vz @ Xp[:3, :3].T + Xp[:3, 3]
    c = Vz @ Xc[:3, :3].T + Xc[:3, 3]
    lin = (1 - f)[:, None] * a + f[:, None] * c
    cosv = np.clip((np.trace(Rrel) - 1) / 2, -1.0, 1.0)
    th = float(np.arccos(cosv))
    if th < 1e-9:
        return np.zeros_like(lin)
    k = np.array([Rrel[2, 1] - Rrel[1, 2], Rrel[0, 2] - Rrel[2, 0], Rrel[1, 0] - Rrel[0, 1]])
    if np.linalg.norm(k) < 1e-12:
        return np.zeros_like(lin)
    k = k / np.linalg.norm(k)
    u = a - piv
    rest = c - piv - u @ Rrel.T
    sl = np.empty_like(lin)
    for i in range(len(f)):
        sl[i] = piv + _axis_angle(k, f[i] * th) @ u[i] + f[i] * rest[i]
    return sl - lin


def pose(spec: dict, base: Path, positions: dict, body: dict, rotations: dict, angles: dict | None = None,
         values: dict | None = None) -> dict:
    """몸 파일 → {"vertices" (H 단위 월드), "faces", "bones", "vertex_bone", "info"}."""
    if not isinstance(spec, dict) or spec.get("format") != FORMAT:
        raise BodyMeshError(f"format은 {FORMAT!r}이어야 합니다.", "format")
    unknown = set(spec) - KEYS
    if unknown:
        raise BodyMeshError(f"모르는 키가 있습니다: {sorted(unknown)}", "")
    m = spec.get("mesh") or {}
    V, F = read_obj(_path(base, m.get("obj"), "mesh.obj"), m.get("groups"))
    n = len(V)
    for i, t in enumerate(spec.get("targets", [])):
        w = f"targets[{i}]"
        wt = t.get("weight") if isinstance(t, dict) else None
        if not isinstance(wt, (int, float)) or isinstance(wt, bool):
            raise BodyMeshError("weight는 숫자여야 합니다.", w + ".weight")
        if wt:
            V = V + float(wt) * read_target(_path(base, t.get("file"), w + ".file"), n)
    rig = spec.get("rig") or {}
    sk = _json(_path(base, rig.get("skeleton"), "rig.skeleton"))
    wts = _json(_path(base, rig.get("weights"), "rig.weights")).get("weights", {})
    joints = {}
    for name, idx in sk.get("joints", {}).items():
        idx = np.asarray(idx, dtype=int)
        if idx.size == 0 or idx.min() < 0 or idx.max() >= n:
            raise BodyMeshError(f"관절 정점 번호가 범위 밖입니다: {name}", "rig.skeleton")
        joints[name] = V[idx].mean(0)
    bones = add_helpers(spec, dict(sk.get("bones", {})), joints)
    for b, d in bones.items():
        for k in ("head", "tail"):
            if d.get(k) not in joints:
                raise BodyMeshError(f"뼈 {b}의 {k} 관절이 없습니다: {d.get(k)!r}", "rig.skeleton")
    wts = reweight(_expand(spec.get("reweight", []), spec.get("sides") or {}, "reweight"), wts, V, joints, bones)
    order: list = []
    seen = set()

    def visit(b, stack=()):
        if b in seen:
            return
        if b in stack:
            raise BodyMeshError(f"뼈 부모가 돌고 있습니다: {b}", "rig.skeleton")
        p = bones[b].get("parent")
        if p is not None:
            if p not in bones:
                raise BodyMeshError(f"부모 뼈가 없습니다: {p}", f"rig.skeleton.bones.{b}")
            visit(p, stack + (b,))
        seen.add(b)
        order.append(b)

    for b in sorted(bones):
        visit(b)

    # 놓기: 메시 단위 → H, 메시 관절을 골격 관절 자리에
    pl = spec.get("place") or {}
    unit = pl.get("unit")
    if not isinstance(unit, (int, float)) or isinstance(unit, bool) or unit <= 0:
        raise BodyMeshError("unit은 양수여야 합니다 (메시 단위 / H).", "place.unit")
    if pl.get("at") not in joints:
        raise BodyMeshError(f"메시 관절이 없습니다: {pl.get('at')!r}", "place.at")
    if pl.get("joint") not in positions:
        raise BodyMeshError(f"골격 관절이 없습니다: {pl.get('joint')!r}", "place.joint")
    off = np.asarray(positions[pl["joint"]], dtype=np.float64) - joints[pl["at"]] / unit
    Vraw, jraw = V, joints
    V = V / unit + off
    joints = {k: v / unit + off for k, v in joints.items()}
    head = {b: joints[bones[b]["head"]] for b in bones}
    tail = {b: joints[bones[b]["tail"]] for b in bones}

    ev = fm.Evaluator(positions, body, "left", rotations)
    sides = spec.get("sides") or {}
    aims = {}
    for it, w in _expand(spec.get("aim", []), sides, "aim"):
        if it["bone"] not in bones:
            raise BodyMeshError(f"뼈가 없습니다: {it['bone']!r}", w + ".bone")
        try:
            d = ev.vec(it["dir"], w + ".dir")
            r = ev.vec(it["roll"], w + ".roll") if "roll" in it else None
            at = ev.vec(it["at"], w + ".at") if "at" in it else None
            to = ev.vec(it["stretch"], w + ".stretch") if "stretch" in it else None
        except fm.MassError as exc:
            raise BodyMeshError(exc.message, exc.where) from None
        if np.linalg.norm(d) < 1e-12:
            raise BodyMeshError("dir이 0 벡터입니다.", w + ".dir")
        tj = it.get("tail")
        if tj is not None and tj not in joints:
            raise BodyMeshError(f"메시 관절이 없습니다: {tj!r}", w + ".tail")
        vol = it.get("volume", 0)
        if not isinstance(vol, (int, float)) or isinstance(vol, bool) or not 0 <= vol <= 2 or (vol and to is None):
            raise BodyMeshError("volume은 0~2 숫자이고 stretch와 함께 씁니다.", w + ".volume")
        gir = it.get("girth", 1)
        if not isinstance(gir, (int, float)) or isinstance(gir, bool) or not 0.5 <= gir <= 2 or (gir != 1 and to is None):
            raise BodyMeshError("girth는 0.5~2 숫자이고 stretch와 함께 씁니다.", w + ".girth")
        tw = it.get("twist", 1)
        if not isinstance(tw, (int, float)) or isinstance(tw, bool) or not 0 <= tw <= 1 or (tw != 1 and r is None):
            raise BodyMeshError("twist는 0~1 숫자이고 roll과 함께 씁니다.", w + ".twist")
        al = it.get("along")
        if al is not None and (r is None or not isinstance(al, (list, tuple)) or len(al) != 2
                               or any(not isinstance(x, (int, float)) or isinstance(x, bool) for x in al)
                               or not -1 <= al[0] < al[1] <= 1):
            raise BodyMeshError("along은 [t0, t1] (-1 ≤ t0 < t1 ≤ 1)이고 roll과 함께 씁니다.", w + ".along")
        aims[it["bone"]] = (d, r, at, to, joints[tj] if tj is not None else None, float(vol), float(gir), float(tw),
                            None if al is None else (float(al[0]), float(al[1])))

    bends = {}
    for it, w in _expand(spec.get("bend", []), sides, "bend"):
        b = it["bone"]
        if b not in bones:
            raise BodyMeshError(f"뼈가 없습니다: {b!r}", w + ".bone")
        if b in aims:
            raise BodyMeshError(f"aim으로 맞추는 뼈는 bend로 굽히지 않습니다: {b!r}", w + ".bone")
        side = w.rsplit(".", 1)[-1] if w.endswith((".left", ".right")) else "left"
        try:
            ax = fm.Evaluator(positions, body, side, rotations).vec(it.get("axis"), w + ".axis")
        except fm.MassError as exc:
            raise BodyMeshError(exc.message, exc.where) from None
        if np.linalg.norm(ax) < 1e-12:
            raise BodyMeshError("axis가 0 벡터입니다.", w + ".axis")
        ang = bend_angle(it.get("angle", 0), angles or {}, w + ".angle", values)
        fac = it.get("factor", 1.0)
        if not isinstance(fac, (int, float)) or isinstance(fac, bool):
            raise BodyMeshError("factor는 숫자여야 합니다.", w + ".factor")
        bends.setdefault(b, []).append((ax / np.linalg.norm(ax), np.radians(ang * float(fac))))

    W, Ws = {}, {}   # W: 뼈 자세(자식이 물려받음), Ws: 스키닝 행렬(stretch는 이 뼈와 맞추지 않은 자손 뼈에만)
    along = {}       # roll을 뼈를 따라 나누는 뼈: (뼈 방향, 다 돈 각도, 머리 자리, t0, t1)
    for b in order:
        p = bones[b].get("parent")
        T = W[p] if p is not None else np.eye(4)
        S = None
        if b in aims:
            ph = T[:3, :3] @ head[b] + T[:3, 3]
            tb = aims[b][4] if aims[b][4] is not None else tail[b]
            cur = T[:3, :3] @ (tb - head[b])
            if np.linalg.norm(cur) > 1e-12:
                T = _about(_rot_between(cur, aims[b][0]), ph) @ T
            r = aims[b][1]
            if r is not None:
                ax = aims[b][0] / np.linalg.norm(aims[b][0])
                f = T[:3, :3] @ np.array([0.0, 0.0, 1.0])
                f, g = f - (f @ ax) * ax, r - (r @ ax) * ax
                if np.linalg.norm(f) > 1e-9 and np.linalg.norm(g) > 1e-9:
                    ang = float(np.arctan2(np.cross(f, g) @ ax, f @ g)) * aims[b][7]
                    T = _about(_axis_angle(ax, ang), ph) @ T
                    if aims[b][8] is not None and abs(ang) > 1e-12:
                        along[b] = (ax, ang)
            at, to = aims[b][2], aims[b][3]
            if at is not None:
                T = T.copy()
                T[:3, 3] += at - (T[:3, :3] @ head[b] + T[:3, 3])
            if b in along:
                along[b] += (T[:3, :3] @ head[b] + T[:3, 3], *aims[b][8])
            if to is not None:
                L0 = float(np.linalg.norm(tb - head[b]))
                if L0 > 1e-12:
                    a0 = (tb - head[b]) / L0
                    k = float(np.linalg.norm(to - (T[:3, :3] @ head[b] + T[:3, 3]))) / L0
                    q = aims[b][6] * (k ** (-aims[b][5] / 2) if k > 1e-9 else 1.0)   # 굵기: girth × k^(-volume/2)
                    S = _about(q * np.eye(3) + (k - q) * np.outer(a0, a0), head[b])
        for ax, ang in bends.get(b, ()):   # 같은 뼈에 여럿이면 적힌 순서대로 (예: 벌림 다음 굽힘)
            if ang:
                ph = T[:3, :3] @ head[b] + T[:3, 3]
                T = _about(_axis_angle(T[:3, :3] @ ax, ang), ph) @ T
        W[b] = T
        Ws[b] = T @ S if S is not None else (Ws[p] if p is not None and b not in aims and b not in bends else T)

    names = sorted(bones)
    bi = {b: i for i, b in enumerate(names)}
    acc = np.zeros((n, 3))
    ws = np.zeros(n)
    best = np.full(n, -1.0)
    vb = np.full(n, -1)
    Vh = np.c_[V, np.ones(n)]
    for b in sorted(wts):
        if b not in W:
            continue
        arr = np.asarray(wts[b], dtype=np.float64).reshape(-1, 2)
        idx = arr[:, 0].astype(int)
        w = arr[:, 1]
        if idx.size and (idx.min() < 0 or idx.max() >= n):
            raise BodyMeshError(f"가중치 정점 번호가 범위 밖입니다: {b}", "rig.weights")
        np.add.at(acc, idx, w[:, None] * (Vh[idx] @ Ws[b].T)[:, :3])
        np.add.at(ws, idx, w)
        upd = w > best[idx]
        best[idx[upd]] = w[upd]
        vb[idx[upd]] = bi[b]
    P = np.where(ws[:, None] > 0, acc / np.maximum(ws, 1e-12)[:, None], V)

    # along: roll을 뼈를 따라 나눔. 다 돈 자세로 옮긴 정점을 자리(t)에 따라 축 둘레로 되돌림
    W0, Ws0 = dict(W), dict(Ws)   # 돌기 전 자세 (keep·correct가 이 뼈를 볼 때)
    for g, (ax, ang, piv, t0, t1) in along.items():
        U = _about(_axis_angle(ax, -ang), piv)
        W0[g], Ws0[g] = U @ W[g], U @ Ws[g]
        sub = {g}   # 이 뼈의 스키닝 행렬을 그대로 쓰는 자손 (aim·bend 없는 뼈)
        for d in order:
            if bones[d].get("parent") in sub and d not in aims and d not in bends:
                sub.add(d)
        gw = np.zeros(n)
        for d in sorted(sub):
            if d in wts:
                arr = np.asarray(wts[d], dtype=np.float64).reshape(-1, 2)
                np.add.at(gw, arr[:, 0].astype(int), arr[:, 1])
        tb = aims[g][4] if aims[g][4] is not None else tail[g]
        back = 1 - along_weight(V, head[g], tb, t0, t1)
        idx = np.nonzero((gw > 0) & (back > 0))[0]
        P[idx] += (gw[idx] / np.maximum(ws[idx], 1e-12))[:, None] * along_delta(V[idx], back[idx], Ws[g], ax, ang, piv)

    zones = keep_zones(_expand(spec.get("keep", []), sides, "keep"), bones, wts, n, set(aims) | set(bends), order)
    for z in zones:
        p, c, idx = z["parent"], z["bone"], z["vertices"]
        piv = W[c][:3, :3] @ head[c] + W[c][:3, 3]
        dl = keep_delta(V[idx], z["frac"], Ws[p], Ws0[c], W0[c][:3, :3] @ W[p][:3, :3].T, piv)
        if z["where"] is not None:   # where: 이 타원체 안 정점만 (가운데 전부, 밖으로 갈수록 0)
            if not isinstance(z["where"], dict):
                raise BodyMeshError("where는 {center, offset, radius}여야 합니다.", z["w"] + ".where")
            dl = dl * ellipsoid(z["where"], z["w"] + ".where", Vraw[idx], jraw, bones)[:, None]
        ax = keep_axis(z)
        if ax is not None:   # axis: 관절이 이 축 둘레로 도는 몫만큼만 고침 (팔 벌림은 고치고 앞으로 들기는 덜)
            Rr = W0[c][:3, :3] @ W[p][:3, :3].T
            k = np.array([Rr[2, 1] - Rr[1, 2], Rr[0, 2] - Rr[2, 0], Rr[1, 0] - Rr[0, 1]])
            if np.linalg.norm(k) > 1e-12:
                dl = dl * abs(float(k @ (W[p][:3, :3] @ ax)) / np.linalg.norm(k))
        P[idx] += dl

    # correct: 크게 든 자세에서 다듬어 둔 모양을 관절 방향에 따라 섞어 더함 (부모 뼈를 따라 돎)
    for it in correct_items(spec, base, bones, n):
        p, c = it["parent"], it["bone"]
        rest = tail[c] - head[c]
        rest = rest / np.linalg.norm(rest)
        cur = W0[c][:3, :3] @ rest
        rel = W[p][:3, :3].T @ cur
        wk = correct_weights(rel / np.linalg.norm(rel), rest, [d for d, _ in it["keys"]], it["sigma"])
        for q, (_, D) in zip(wk, it["keys"]):
            if q > 1e-6:
                P += q * (D @ W[p][:3, :3].T) / unit

    scaled = []
    for it, w in _expand(spec.get("scale", []), sides, "scale"):
        b, k = it["bone"], it.get("factor")
        if b not in bones:
            raise BodyMeshError(f"뼈가 없습니다: {b!r}", w + ".bone")
        if not isinstance(k, (int, float)) or isinstance(k, bool) or k <= 0:
            raise BodyMeshError("factor는 양수여야 합니다.", w + ".factor")
        sub = {b}
        for c in order:
            if bones[c].get("parent") in sub:
                sub.add(c)
        hw = np.zeros(n)
        for c in sorted(sub):
            if c in wts:
                arr = np.asarray(wts[c], dtype=np.float64).reshape(-1, 2)
                np.add.at(hw, arr[:, 0].astype(int), arr[:, 1])
        hw = np.clip(hw / np.maximum(ws, 1e-12), 0.0, 1.0)
        piv = W[b][:3, :3] @ head[b] + W[b][:3, 3]
        P = piv + (P - piv) * (1.0 + (float(k) - 1.0) * hw)[:, None]
        scaled.append(b)

    used = sorted({i for f in F for i in f})
    return {"vertices": P, "faces": F, "bones": names, "vertex_bone": vb, "used": used,
            "rot": {b: W[b][:3, :3] for b in names},
            "info": {"vertices": n, "faces": len(F), "aimed": len(aims), "scaled": scaled,
                     "kept": [z["bone"] for z in zones], "bent": sorted(bends),
                     "targets": len(spec.get("targets", []))}}


def to_file(res: dict, camera: dict) -> dict:
    """자세 잡힌 메시 → drawsmith.mesh/1 객체. 면에 쓰인 정점만 남기고 번호를 다시 매긴다."""
    used = res["used"]
    remap = {v: i for i, v in enumerate(used)}
    P = res["vertices"][used]
    return {"format": MESH_FORMAT, "camera": camera,
            "vertices": [[round(float(c), 6) for c in p] for p in P],
            "faces": [[remap[i] for i in f] for f in res["faces"]],
            "bones": res["bones"],
            "vertex_bone": [int(res["vertex_bone"][v]) for v in used]}
