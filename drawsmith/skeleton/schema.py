"""골격·자세 입력 형식과 검사 (ARCHITECTURE.md D-03).

골격 객체 `drawsmith.skeleton/1` (체형 파일의 `skeleton` 키. 체형 파일의 나머지 키는 읽지 않는다)
    {"format": "drawsmith.skeleton/1",
     "joints": [{"name": "pelvis", "position": [0, 4, 0]},
                {"name": "knee.left", "parent": "hip.left", "length": 1.8, "direction": [0, -1, 0],
                 "flex_axis": [-1, 0, 0]}, ...],
     "chains": {"leg.left": ["hip.left", "knee.left", "ankle.left"]}}

- `joints`: 관절 목록. 부모는 자식보다 앞에 온다. 처음 관절이 뿌리(부모 없음)이고 `position`(기준 자세의
  3D 위치)을 갖는다. 나머지는 `parent`, `length`(부모에서 이 관절까지 거리, 양수), `direction`(기준 자세에서
  부모 → 이 관절 방향)을 갖는다. 기준 자세는 모든 관절 회전이 0인 자세다.
- 관절 로컬 축 (core.quat의 해부학 축): 관절의 회전은 그 관절 아래 전체를 돌린다. 로컬 +y(`bone`)는 이 관절이
  움직이는 뼈의 기준 방향이고, 로컬 +x(`flex_axis`)는 굽힘 축이다. 로컬 +z는 x × y다.
  - `bone`을 안 쓰면 자식이 하나일 때 그 자식의 `direction`, 자식이 없으면 자기 `direction`, 그 밖에는 +y다.
  - `flex_axis`를 안 쓰면 +x에서 `bone` 성분을 뺀 방향이다 (`bone`이 x축과 나란하면 +z를 쓴다).
  - `flex_axis`는 `bone`과 나란하면 안 된다. `bone`에 수직이 아니면 수직 성분만 쓴다.
  - 양수 굽힘이 어느 쪽인지는 `flex_axis` 방향(오른손 법칙)으로 체형 파일이 정한다.
- `chains`: 두 마디 IK 사슬. 이름 → [뿌리, 가운데, 끝]. 앞 관절이 다음 관절의 부모여야 한다.

자세 파일 `drawsmith.pose/1`
    {"format": "drawsmith.pose/1",
     "curves": [{"id": "gesture", "points": [[x, y, z], ...], "joints": ["head", "neck", ...]}],
     "ik": {"arm.right": {"target": [x, y, z], "pole": [x, y, z]}},
     "rotations": {"arm.left.shoulder": {"flex": 20, "abduct": 10}},
     "overrides": {"arm.left.elbow": {"flex": 40}},
     "camera": {"view": "three_quarter_left", "pitch": -5},
     "reference": {"source": "...", "subject": "...", "trial": "...", "frame": 0, "license": "..."},
     "values": {"hand.right.index": 90}}

- `curves[].joints`: 이웃한 두 관절이 부모·자식 사이인 관절 사슬. 한 관절은 곡선 하나에만 놓인다.
- `ik`: 골격의 `chains` 이름 → 목표점과 굽힘 방향 힌트(`pole`, 가운데 관절이 나갈 방향).
  `"hinge": true`면 가운데 관절을 경첩으로 푼다: 뿌리의 비틀림을 굽힘 평면에서 정해, 가운데 관절은
  굽힘 축(골격 frames의 x)으로만 접힌다 (옆 꺾임 0). 그때 뿌리의 `rotations` twist는 쓰지 않는다.
  사슬의 가운데·끝 관절은 곡선에 놓이거나 다른 사슬과 겹칠 수 없다. 사슬 뿌리는 곡선에 놓여도 되지만,
  곡선에서 자식 쪽 이웃을 가지면 안 된다 (그 관절의 방향을 곡선과 IK가 함께 정하게 되므로).
- `rotations`, `overrides`: 관절 이름 → `flex`/`abduct`/`twist`(도) 중 하나 이상.
- `camera`: 키 모양만 검사한다. 시점 이름은 카메라(geometry 층)가 검사한다.
- `reference`: 레퍼런스 출처. 쓰면 `source`와 `license`가 있어야 한다.
- `values`: 이름 → 숫자. 골격 계산은 쓰지 않고, 몸 파일(`bend`의 `{"value": 이름}`)처럼 다른 파일이 읽는다.
  이름 뜻은 그 파일이 정한다 (예: 손가락 마디 굽힘).
- 가동 범위는 검사하지 않는다 (스킬 규칙이 측정으로 검사한다).

오류는 `SkeletonError`이고 `where`는 JSON 경로다. 이름 키는 `rotations["arm.left.shoulder"].flex`처럼 쓴다.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field

import numpy as np

SKELETON_FORMAT = "drawsmith.skeleton/1"
POSE_FORMAT = "drawsmith.pose/1"

NAME_RE = re.compile(r"\S+")
MAX_NAME_LENGTH = 200
MIN_LENGTH = 1e-6
PARALLEL_SIN = math.sin(math.radians(1.0))
"""`flex_axis`와 `bone` 사이 각이 1° 아래면 나란한 것으로 본다."""

ROOT_KEYS = ("name", "position", "bone", "flex_axis")
JOINT_KEYS = ("name", "parent", "length", "direction", "bone", "flex_axis")
SKELETON_KEYS = ("format", "joints", "chains")
POSE_KEYS = ("format", "curves", "ik", "rotations", "overrides", "camera", "reference", "values")
CURVE_KEYS = ("id", "points", "joints")
IK_KEYS = ("target", "pole", "hinge")
IK_REQUIRED = ("target", "pole")
ROTATION_KEYS = ("flex", "abduct", "twist")
CAMERA_KEYS = ("view", "pitch", "target")
REFERENCE_KEYS = ("source", "subject", "trial", "frame", "license")


class SkeletonError(Exception):
    """골격·자세 입력 오류. `where`는 JSON 경로다 (예: `skeleton.joints[3].parent`)."""

    def __init__(self, message: str, where: str = ""):
        super().__init__(f"{where}: {message}" if where else message)
        self.message = message
        self.where = where


@dataclass(frozen=True)
class Skeleton:
    """검사를 통과한 골격. 배열의 i번째는 `names[i]` 관절이다. 뿌리는 0번이다."""

    names: tuple[str, ...]
    parents: tuple[int, ...]
    """부모 번호. 뿌리는 -1. 부모 번호는 늘 자식 번호보다 작다."""
    offsets: np.ndarray
    """(n, 3) 기준 자세에서 부모 → 관절 벡터. 뿌리는 0."""
    root_position: np.ndarray
    frames: np.ndarray
    """(n, 3, 3) 관절 로컬 축. 열이 x(굽힘), y(뼈), z 축의 기준 자세 방향이다."""
    chains: dict[str, tuple[int, int, int]]
    index: dict[str, int] = field(repr=False)

    def children(self, i: int) -> list[int]:
        return [j for j, p in enumerate(self.parents) if p == i]

    def rest_positions(self) -> np.ndarray:
        """(n, 3) 기준 자세의 관절 위치."""
        pos = np.zeros((len(self.names), 3))
        pos[0] = self.root_position
        for i in range(1, len(self.names)):
            pos[i] = pos[self.parents[i]] + self.offsets[i]
        return pos


@dataclass(frozen=True)
class Curve:
    id: str
    points: np.ndarray
    joints: tuple[int, ...]


@dataclass(frozen=True)
class Pose:
    """검사를 통과한 자세. 관절은 골격의 번호로 바뀌어 있다. 회전 값은 {축: 도}."""

    curves: tuple[Curve, ...]
    ik: dict[str, dict[str, np.ndarray]]
    rotations: dict[int, dict[str, float]]
    overrides: dict[int, dict[str, float]]
    camera: dict | None
    reference: dict | None
    values: dict[str, float] = field(default_factory=dict)


# ---------- 골격 ----------

def parse_body(data, where: str = "") -> Skeleton:
    """체형 파일(객체)에서 `skeleton`만 읽는다. 나머지 키는 보지 않는다."""
    if not isinstance(data, dict):
        raise SkeletonError("체형 파일은 객체여야 합니다.", where)
    if "skeleton" not in data:
        raise SkeletonError("필수 키가 없습니다.", join(where, "skeleton"))
    return parse_skeleton(data["skeleton"], join(where, "skeleton"))


def parse_skeleton(obj, where: str = "skeleton") -> Skeleton:
    require_object(obj, where, SKELETON_KEYS, required=("format", "joints"))
    if obj["format"] != SKELETON_FORMAT:
        raise SkeletonError(f"{SKELETON_FORMAT}이어야 합니다: {obj['format']!r}", join(where, "format"))
    joints = obj["joints"]
    jw = join(where, "joints")
    if not (isinstance(joints, list) and joints):
        raise SkeletonError("관절 목록(1개 이상)이어야 합니다.", jw)

    names: list[str] = []
    index: dict[str, int] = {}
    parents: list[int] = []
    offsets = np.zeros((len(joints), 3))
    root_position = None
    given: list[tuple[np.ndarray | None, np.ndarray | None]] = []
    for i, j in enumerate(joints):
        w = f"{jw}[{i}]"
        if not isinstance(j, dict):
            raise SkeletonError("객체여야 합니다.", w)
        if i == 0:
            if "parent" in j:
                raise SkeletonError("처음 관절은 뿌리라서 부모를 쓰지 않습니다.", join(w, "parent"))
            require_object(j, w, ROOT_KEYS, required=("name", "position"))
        else:
            if "parent" not in j:
                raise SkeletonError("필수 키가 없습니다. 뿌리 관절은 목록의 처음 하나뿐입니다.", join(w, "parent"))
            require_object(j, w, JOINT_KEYS, required=("name", "parent", "length", "direction"))
        name = j["name"]
        check_name(name, join(w, "name"))
        if name in index:
            raise SkeletonError(f"관절 이름이 겹칩니다: {name!r} (joints[{index[name]}])", join(w, "name"))
        if i == 0:
            root_position = point3(j["position"], join(w, "position"))
            parents.append(-1)
        else:
            parent = j["parent"]
            check_name(parent, join(w, "parent"))
            if parent not in index:
                raise SkeletonError(f"앞에 나온 관절이어야 합니다 (부모는 자식보다 앞에 둡니다): {parent!r}",
                                    join(w, "parent"))
            length = j["length"]
            if not (is_number(length) and length > MIN_LENGTH):
                raise SkeletonError(f"양수여야 합니다: {length!r}", join(w, "length"))
            offsets[i] = direction3(j["direction"], join(w, "direction")) * float(length)
            parents.append(index[parent])
        bone = direction3(j["bone"], join(w, "bone")) if "bone" in j else None
        flex = direction3(j["flex_axis"], join(w, "flex_axis")) if "flex_axis" in j else None
        given.append((bone, flex))
        index[name] = i
        names.append(name)

    frames = np.zeros((len(names), 3, 3))
    for i, (bone, flex) in enumerate(given):
        w = f"{jw}[{i}]"
        if bone is None:
            kids = [k for k, p in enumerate(parents) if p == i]
            if len(kids) == 1:
                bone = _unit(offsets[kids[0]])
            elif not kids and i > 0:
                bone = _unit(offsets[i])
            else:
                bone = np.array([0.0, 1.0, 0.0])
        if flex is None:
            flex = _reject(np.array([1.0, 0.0, 0.0]), bone)
            if np.linalg.norm(flex) < PARALLEL_SIN:
                flex = _reject(np.array([0.0, 0.0, 1.0]), bone)
        else:
            flex = _reject(flex, bone)
            if np.linalg.norm(flex) < PARALLEL_SIN:
                raise SkeletonError("뼈 방향(bone)과 나란하면 안 됩니다.", join(w, "flex_axis"))
        x = _unit(flex)
        frames[i] = np.column_stack([x, bone, np.cross(x, bone)])

    chains = {}
    if "chains" in obj:
        cw = join(where, "chains")
        if not isinstance(obj["chains"], dict):
            raise SkeletonError("객체(사슬 이름 → [뿌리, 가운데, 끝])여야 합니다.", cw)
        for cname, members in obj["chains"].items():
            w = key_path(cw, cname)
            check_name(cname, w)
            if not (isinstance(members, list) and len(members) == 3):
                raise SkeletonError("관절 이름 세 개 [뿌리, 가운데, 끝]여야 합니다.", w)
            ids = []
            for k, m in enumerate(members):
                check_name(m, f"{w}[{k}]")
                if m not in index:
                    raise SkeletonError(f"모르는 관절입니다: {m!r}", f"{w}[{k}]")
                ids.append(index[m])
            for k in (1, 2):
                if parents[ids[k]] != ids[k - 1]:
                    raise SkeletonError(f"{members[k - 1]!r}이 {members[k]!r}의 부모여야 합니다.", f"{w}[{k}]")
            chains[cname] = tuple(ids)

    return Skeleton(tuple(names), tuple(parents), offsets, root_position, frames, chains, index)


# ---------- 자세 ----------

def parse_pose(obj, skeleton: Skeleton, where: str = "") -> Pose:
    require_object(obj, where, POSE_KEYS, required=("format",))
    if obj["format"] != POSE_FORMAT:
        raise SkeletonError(f"{POSE_FORMAT}이어야 합니다: {obj['format']!r}", join(where, "format"))

    def joint_id(name, w):
        check_name(name, w)
        if name not in skeleton.index:
            raise SkeletonError(f"골격에 없는 관절입니다: {name!r}", w)
        return skeleton.index[name]

    curves: list[Curve] = []
    on_curve: dict[int, str] = {}
    curve_children: dict[int, str] = {}
    """곡선에서 자식 쪽 이웃을 가진 관절 → 곡선 ID. 그 관절의 방향은 곡선이 정한다."""
    if "curves" in obj:
        cw = join(where, "curves")
        if not isinstance(obj["curves"], list):
            raise SkeletonError("곡선 목록이어야 합니다.", cw)
        seen: set[str] = set()
        for i, c in enumerate(obj["curves"]):
            w = f"{cw}[{i}]"
            require_object(c, w, CURVE_KEYS, required=CURVE_KEYS)
            check_name(c["id"], join(w, "id"))
            if c["id"] in seen:
                raise SkeletonError(f"곡선 ID가 겹칩니다: {c['id']!r}", join(w, "id"))
            seen.add(c["id"])
            pw = join(w, "points")
            if not (isinstance(c["points"], list) and len(c["points"]) >= 2):
                raise SkeletonError("3D 점 2개 이상이어야 합니다.", pw)
            points = np.array([point3(p, f"{pw}[{k}]") for k, p in enumerate(c["points"])])
            for k in range(1, len(points)):
                if np.linalg.norm(points[k] - points[k - 1]) < MIN_LENGTH:
                    raise SkeletonError(f"{k - 1}번 점과 같은 위치입니다.", f"{pw}[{k}]")
            nw = join(w, "joints")
            if not (isinstance(c["joints"], list) and c["joints"]):
                raise SkeletonError("관절 이름 목록(1개 이상)이어야 합니다.", nw)
            ids: list[int] = []
            for k, n in enumerate(c["joints"]):
                jid = joint_id(n, f"{nw}[{k}]")
                if jid in on_curve:
                    raise SkeletonError(f"관절이 이미 곡선 {on_curve[jid]!r}에 있습니다: {n!r}", f"{nw}[{k}]")
                if ids:
                    prev = ids[-1]
                    if skeleton.parents[jid] != prev and skeleton.parents[prev] != jid:
                        raise SkeletonError(f"앞 관절 {c['joints'][k - 1]!r}과 부모·자식 사이여야 합니다: {n!r}",
                                            f"{nw}[{k}]")
                    curve_children[prev if skeleton.parents[jid] == prev else jid] = c["id"]
                on_curve[jid] = c["id"]
                ids.append(jid)
            curves.append(Curve(c["id"], points, tuple(ids)))

    ik: dict[str, dict[str, np.ndarray]] = {}
    if "ik" in obj:
        iw = join(where, "ik")
        if not isinstance(obj["ik"], dict):
            raise SkeletonError("객체(사슬 이름 → {target, pole})여야 합니다.", iw)
        used: dict[int, str] = {}
        for cname, spec in obj["ik"].items():
            w = key_path(iw, cname)
            if cname not in skeleton.chains:
                known = ", ".join(skeleton.chains) or "없음"
                raise SkeletonError(f"골격 chains에 없는 사슬입니다 (가능: {known})", w)
            require_object(spec, w, IK_KEYS, required=IK_REQUIRED)
            target = point3(spec["target"], join(w, "target"))
            pole = direction3(spec["pole"], join(w, "pole"))
            root = skeleton.chains[cname][0]
            if root in curve_children:
                raise SkeletonError(f"사슬 뿌리 {skeleton.names[root]!r}의 방향을 곡선 {curve_children[root]!r}도 "
                                    "정합니다. 곡선에서 사슬 뿌리는 곡선의 끝 관절이어야 합니다.", w)
            for jid in skeleton.chains[cname][1:]:
                name = skeleton.names[jid]
                if jid in on_curve:
                    raise SkeletonError(f"사슬 관절 {name!r}이 곡선 {on_curve[jid]!r}에 있습니다. "
                                        "곡선에는 사슬의 뿌리만 둘 수 있습니다.", w)
                if jid in used:
                    raise SkeletonError(f"사슬 관절 {name!r}이 사슬 {used[jid]!r}과 겹칩니다.", w)
                used[jid] = cname
            hinge = spec.get("hinge", False)
            if not isinstance(hinge, bool):
                raise SkeletonError("hinge는 true나 false여야 합니다.", join(w, "hinge"))
            ik[cname] = {"target": target, "pole": pole, "hinge": hinge}

    rotations = _rotation_map(obj, "rotations", where, joint_id)
    overrides = _rotation_map(obj, "overrides", where, joint_id)

    camera = None
    if "camera" in obj:
        cw = join(where, "camera")
        cam = obj["camera"]
        require_object(cam, cw, CAMERA_KEYS, required=())
        if "view" in cam:
            check_name(cam["view"], join(cw, "view"))
        if "pitch" in cam and not (is_number(cam["pitch"]) and -90 < cam["pitch"] < 90):
            raise SkeletonError(f"-90과 90 사이 숫자여야 합니다: {cam['pitch']!r}", join(cw, "pitch"))
        if "target" in cam:
            point3(cam["target"], join(cw, "target"))
        camera = dict(cam)

    reference = None
    if "reference" in obj:
        rw = join(where, "reference")
        ref = obj["reference"]
        require_object(ref, rw, REFERENCE_KEYS, required=("source", "license"))
        for key in ("source", "subject", "trial", "license"):
            if key in ref and not (isinstance(ref[key], str) and ref[key].strip()):
                raise SkeletonError("빈 문자열이 아닌 문자열이어야 합니다.", join(rw, key))
        frame = ref.get("frame", 0)
        if not (isinstance(frame, int) and not isinstance(frame, bool) and frame >= 0):
            raise SkeletonError(f"0 이상 정수여야 합니다: {frame!r}", join(rw, "frame"))
        reference = dict(ref)

    values: dict[str, float] = {}
    if "values" in obj:
        vw = join(where, "values")
        if not isinstance(obj["values"], dict):
            raise SkeletonError("객체(이름 → 숫자)여야 합니다.", vw)
        for name, v in obj["values"].items():
            check_name(name, key_path(vw, name))
            if not isinstance(v, (int, float)) or isinstance(v, bool) or not np.isfinite(v):
                raise SkeletonError(f"숫자여야 합니다: {v!r}", key_path(vw, name))
            values[name] = float(v)

    return Pose(tuple(curves), ik, rotations, overrides, camera, reference, values)


def _rotation_map(obj, key, where, joint_id) -> dict[int, dict[str, float]]:
    out: dict[int, dict[str, float]] = {}
    if key not in obj:
        return out
    mw = join(where, key)
    if not isinstance(obj[key], dict):
        raise SkeletonError("객체(관절 이름 → {flex, abduct, twist})여야 합니다.", mw)
    for name, rot in obj[key].items():
        w = key_path(mw, name)
        jid = joint_id(name, w)
        require_object(rot, w, ROTATION_KEYS, required=())
        if not rot:
            raise SkeletonError("flex, abduct, twist 중 하나 이상이 있어야 합니다.", w)
        for axis, v in rot.items():
            if not is_number(v):
                raise SkeletonError(f"유한한 숫자(도)여야 합니다: {v!r}", join(w, axis))
        out[jid] = {axis: float(v) for axis, v in rot.items()}
    return out


# ---------- 검사 도우미 ----------

def require_object(obj, where: str, allowed, *, required) -> None:
    if not isinstance(obj, dict):
        raise SkeletonError("객체여야 합니다.", where)
    for key in obj:
        if key not in allowed:
            raise SkeletonError(f"모르는 키입니다 (가능: {', '.join(allowed)})", join(where, key))
    for key in required:
        if key not in obj:
            raise SkeletonError("필수 키가 없습니다.", join(where, key))


def join(where: str, key: str) -> str:
    return f"{where}.{key}" if where else key


def key_path(where: str, name) -> str:
    """이름 키 경로. 이름에 점이 있어도 헷갈리지 않게 `where["name"]`로 쓴다."""
    return f"{where}[{json.dumps(name, ensure_ascii=False)}]"


def is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def check_name(value, where: str) -> None:
    if not isinstance(value, str) or not NAME_RE.fullmatch(value) or len(value) > MAX_NAME_LENGTH:
        raise SkeletonError(f"공백 없는 문자열(최대 {MAX_NAME_LENGTH}자)이어야 합니다: {value!r}", where)


def point3(p, where: str) -> np.ndarray:
    if not (isinstance(p, list) and len(p) == 3 and all(is_number(v) for v in p)):
        raise SkeletonError(f"[x, y, z] 유한한 숫자 세 개여야 합니다: {p!r}", where)
    return np.array(p, dtype=np.float64)


def direction3(p, where: str) -> np.ndarray:
    v = point3(p, where)
    if np.linalg.norm(v) < MIN_LENGTH:
        raise SkeletonError("길이가 0인 방향입니다.", where)
    return _unit(v)


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def _reject(v: np.ndarray, axis: np.ndarray) -> np.ndarray:
    return v - np.dot(v, axis) * axis
