"""자세 잡힌 몸 메시(`drawsmith.mesh/1`, D-24)를 빛 엔진의 모양으로 바꾸고 살갗을 입힌다 (ARCHITECTURE.md D-27).

어느 뼈가 무엇인지, 어디를 옷으로 덮을지는 장면 파일이 정한다. 도구는 이름을 맞춰 볼 뿐이다.
"""
from __future__ import annotations

import hashlib
import json
import os
from fnmatch import fnmatchcase
from pathlib import Path

import numpy as np

from . import eyes, face, hair, locks, shape, skin
from .engine import LightError, cache

FORMAT = "drawsmith.mesh/1"
KEEP = 6                     # 남겨 둘 몸의 수. 넘으면 오래 안 쓴 것부터 지운다
CLOTH_GAP = 0.004            # 천이 살에서 떠 있는 거리(m)
HAIR = {"brows": 1, "lashes": 1, "beard": 0, "down": 1, "grey": 0.15}
"""털. brows 눈썹, lashes 속눈썹, beard 수염, down 솜털의 숱(1이 보통, 0이면 없음. beard는 1을 넘으면 길게 기른 수염), grey 옅은 올의 비율."""


def turned(v: np.ndarray) -> np.ndarray:
    """메시 좌표(x 몸 왼쪽, y 위, z 앞) → 장면 좌표(x 오른쪽, y 뒤, z 위). 몸의 앞은 -y를 본다."""
    return np.stack([v[..., 0], -v[..., 2], v[..., 1]], -1)


def check(mesh, where: str) -> None:
    if not isinstance(mesh, dict) or mesh.get("format") != FORMAT:
        raise LightError(f"format은 {FORMAT!r}이어야 합니다.", where)
    for k in ("camera", "vertices", "faces", "bones", "vertex_bone"):
        if k not in mesh:
            raise LightError(f"{k}가 없습니다.", where)


def covered(mesh: dict, names: list[str], where: str) -> np.ndarray:
    """옷으로 덮을 뼈에 붙은 꼭짓점. 이름에 *를 쓸 수 있다."""
    on = np.zeros(len(mesh["bones"]), bool)
    for name in names:
        hit = [fnmatchcase(b, name) for b in mesh["bones"]]
        if not any(hit):
            raise LightError(f"메시에 없는 뼈입니다: {name!r}", where)
        on |= hit
    return on[np.asarray(mesh["vertex_bone"], int)].astype(float)


def marks_of(mesh: dict, thing: dict, where: str) -> np.ndarray | None:
    if "marks" not in thing:
        for k in ("eyes", "hair", "squint", "gaze"):
            if k in thing:
                raise LightError(f"{k}를 쓰려면 얼굴 기준점(marks)이 있어야 합니다.", where)
        return None
    marks = np.asarray(thing["marks"], int)
    if len(marks) != 68 or marks.min() < 0 or marks.max() >= len(mesh["vertices"]):
        raise LightError("얼굴 기준점(marks)은 메시 정점 번호 68개여야 합니다.", f"{where}.marks")
    return marks


def eyes_of(thing: dict, size: float, where: str) -> list[tuple[np.ndarray, float]]:
    """눈알마다 (가운데, 반지름). 메시 좌표로 적힌 것을 장면 좌표 cm로."""
    out = []
    for i, e in enumerate(thing.get("eyes", [])):
        if not isinstance(e, dict) or set(e) != {"center", "radius"} or len(e["center"]) != 3 or not e["radius"] > 0:
            raise LightError("눈은 {\"center\": [x, y, z], \"radius\": 수}로 적습니다.", f"{where}.eyes[{i}]")
        out.append((turned(np.array(e["center"], float)) * size * 100, e["radius"] * size * 100))
    return out


def hair_of(thing: dict, where: str) -> dict | None:
    if "hair" not in thing:
        return None
    want = thing["hair"]
    if not isinstance(want, dict) or (lost := set(want) - set(HAIR)):
        raise LightError(f"hair에 적을 수 있는 항목: {', '.join(HAIR)}", f"{where}.hair")
    return {**HAIR, **want}


def corners(q: np.ndarray, *values) -> np.ndarray:
    """네모 번호표 → 삼각형 꼭짓점마다의 값(n, 3, 칸들)."""
    t = np.concatenate([q[:, :3], q[q[:, 2] != q[:, 3]][:, [0, 2, 3]]])
    return np.concatenate(values, 1)[t]


def solid(c: np.ndarray) -> np.ndarray:
    """넓이가 없는 삼각형을 뺀다."""
    return c[np.linalg.norm(np.cross(c[:, 1, :3] - c[:, 0, :3], c[:, 2, :3] - c[:, 0, :3]), axis=1) > 1e-12]


def packed(c: np.ndarray) -> tuple:
    """칸 = 자리 3, 방향 3, 색 3, 살결 4 → (삼각형, 면 값, 꼭짓점 방향과 색)."""
    c = solid(c)
    return c[..., :3], c[..., 9:].mean(1), np.concatenate([c[..., 3:6].reshape(-1, 9), c[..., 6:9].reshape(-1, 9)], 1)


def bare(figure: np.ndarray, look, seed: int) -> tuple:
    """옷 밖으로 드러난 살의 삼각형(자리 9칸, 방향 9칸, m) → 엔진에 넣을 모양. look = 살갗. 없으면 재질의 색 그대로 둔다."""
    color, feel = np.ones((len(figure), 9)), np.zeros((len(figure), 4))
    if look is not None and len(figure):
        c, f = skin.body(figure[:, :9].reshape(-1, 3).astype(float) * 100, seed, skin.who(look))
        color, feel = c.reshape(-1, 9), f.reshape(-1, 3, 4).mean(1)
    return figure[:, :9], feel, np.c_[figure[:, 9:], color]


def frame_of(thing: dict, size: float, where: str) -> tuple[np.ndarray, np.ndarray]:
    """세워 지은 메시를 옮긴 (회전, 옮김 cm). 장면 좌표. 머리카락의 각은 세운 모양에서 재므로, 자세를 잡은 머리에는 이것이 있어야 획이 따라온다."""
    f = thing.get("frame", {"turn": np.eye(3), "move": [0, 0, 0]})
    try:
        r, to = np.array(f["turn"], float), np.array(f["move"], float)
        if r.shape != (3, 3) or to.shape != (3,) or np.abs(r @ r.T - np.eye(3)).max() > 1e-3:
            raise ValueError
    except (KeyError, TypeError, ValueError):
        raise LightError('frame은 {"turn": 회전 3x3, "move": [x, y, z]}로 적습니다.', f"{where}.frame") from None
    m = turned(np.eye(3))                                                # 행마다 메시의 축이 가는 장면의 쪽
    return m.T @ r @ m, turned(to) * size * 100


def posed(faces: dict, strands: dict, lies: dict, to: dict, where: str) -> tuple[dict, dict, dict]:
    """세워 지은 메시를 통째로 옮긴다. to = {"turn": 회전 3x3, "move": [x, y, z]}, 장면 좌표 m. 눈꺼풀과 주름은 선 자리에서 셈하므로, 고개를 숙이거나 기울인 얼굴은 메시를 돌려 적지 않고 이것으로 옮긴다."""
    try:
        r, by = np.array(to["turn"], float), np.array(to["move"], float)
        if r.shape != (3, 3) or by.shape != (3,) or np.abs(r @ r.T - np.eye(3)).max() > 1e-3:
            raise ValueError
    except (KeyError, TypeError, ValueError):
        raise LightError('posed는 {"turn": 회전 3x3, "move": [x, y, z]}로 적습니다.', f"{where}.posed") from None
    faces = {m: (np.float32(a @ r.T + by), feel, np.float32(np.concatenate([(w[:, :9].reshape(-1, 3, 3) @ r.T).reshape(-1, 9), w[:, 9:]], 1))) for m, (a, feel, w) in faces.items()}
    lies = {m: np.float32(np.c_[s[:, :3] @ r.T + by, s[:, 3:6] @ r.T, s[:, 6:]]) for m, s in lies.items()}
    return faces, {m: np.float32(np.c_[s[:, :3] @ r.T + by, s[:, 3:6] @ r.T + by, s[:, 6:]]) for m, s in strands.items()}, lies


def kept(mesh: dict, thing: dict, where: str) -> tuple[dict, dict, dict]:
    """build의 결과를 `$DRAW_WORK/light/`에 남겨 두고 다시 쓴다. 메시, 장면의 그 항목, 이 폴더의 코드가 모두 같을 때만 같은 것으로 본다."""
    code = b"".join(f.read_bytes() for f in sorted(Path(__file__).parent.glob("*.py")))
    own = {k: v for k, v in thing.items() if k not in ("file", "at", "turn")}
    mark = hashlib.sha1(code + json.dumps([own, {k: v for k, v in mesh.items() if k != "camera"}], sort_keys=True).encode()).hexdigest()[:16]
    at = cache() / f"body-{mark}.npz"
    if at.exists():
        os.utime(at)
        with np.load(at) as z:
            data = {k: z[k] for k in z.files}
        return ({k[2:-2]: tuple(data[k[:-1] + str(i)] for i in range(3)) for k in data if k.startswith("f/") and k.endswith("/0")},
                {k[2:]: v for k, v in data.items() if k.startswith("s/")}, {k[2:]: v for k, v in data.items() if k.startswith("w/")})
    faces, strands, lies = build(mesh, thing, where)
    faces = {m: tuple(np.asarray(a, "f4") for a in v) for m, v in faces.items()}
    strands, lies = ({m: v.astype("f4") for m, v in s.items()} for s in (strands, lies))
    part = at.with_suffix(f".{os.getpid()}.part.npz")
    np.savez(part, **{f"f/{m}/{i}": a for m, v in faces.items() for i, a in enumerate(v)}, **{f"s/{m}": v for m, v in strands.items()}, **{f"w/{m}": v for m, v in lies.items()})
    os.replace(part, at)
    old = sorted((f for f in cache().glob("body-????????????????.npz")), key=lambda f: f.stat().st_mtime)
    for f in old[:-KEEP]:
        f.unlink(missing_ok=True)
    return faces, strands, lies


def build(mesh: dict, thing: dict, where: str) -> tuple[dict, dict, dict]:
    """({재질: (삼각형, 면 값, 꼭짓점 방향과 색)}, {재질: 털 토막}). 장면 좌표, 단위 m, 옮기거나 돌리기 전."""
    size, look, seed = thing.get("unit", 0.24), thing.get("skin"), thing.get("seed", 0)
    if look is not None and "cover" not in thing:
        raise LightError("살갗을 입히려면 옷으로 덮을 뼈 목록(cover)을 적어야 합니다. 얼굴처럼 덮을 곳이 없으면 []로 적습니다.", where)
    marks, eyeballs, want = marks_of(mesh, thing, where), eyes_of(thing, size, where), hair_of(thing, where)
    gaze = eyes.look(*thing.get("gaze", [0, 0]))
    q = shape.quads(mesh["faces"])
    p = turned(np.asarray(mesh["vertices"], float)) * size * 100                       # 여기서부터 cm
    lids = thing.get("squint", [0, 0])                                                 # 눈마다 달리 감으면 [[위, 아래], [위, 아래]]
    for (c, r), lid in zip(eyeballs, lids if isinstance(lids[0], list) else [lids] * len(eyeballs)):
        p = eyes.squint(p, c, r, *lid)
    wear = shape.spread(q, covered(mesh, thing.get("cover", []), f"{where}.cover"), 6)
    p = np.c_[p, wear, covered(mesh, thing.get("flesh", []), f"{where}.flesh")]
    for _ in range(thing.get("smooth", 2)):
        q, p = shape.smoother(q, p)
    p, wear, flesh = p[:, :3], p[:, 3], p[:, 4]
    for c, r in eyeballs:
        p = eyes.fit_lids(p, c, r, gaze, flesh > 0.5, (thing.get("iris") or {}).get("size", 1))
    n = shape.normals(q, p)
    color, feel, strands = np.ones_like(p), np.zeros((len(p), 4)), {}
    if marks is not None:
        lm, who = p[marks], skin.who(look or {"crease": .001, "smile": .001})     # 살갗을 적지 않은 얼굴은 형태만 보는 것이라 잔주름을 파지 않는다
        fine = face.Relief(p, n, lm, who, seed)
        bristle = hair.beard(p, lm, min(max(want["beard"] - 1, 0), 1)) * (1 - fine.lips) * min(want["beard"], 1) if want else None
        if look is not None:
            color, feel = skin.face(p, n, lm, seed, who, bristle, fine.lips)
            color *= 1 - 0.18 * fine.crease[:, None] * [0.8, 1.1, 1.2]
        p = p + n * fine.push[:, None]
        n = shape.normals(q, p)
        if want:
            strands = hair.Hair(p, n, q, lm, fine.lips, eyeballs, want, seed).shapes()
    elif look is not None:
        color, feel = skin.body(p, seed, skin.who(look))
    scalps, tresses, lies = [], [], {}
    many = thing.get("locks", [])
    for i, one in enumerate(many if isinstance(many, list) else [many]):
        want = locks.check(one, f"{where}.locks" + f"[{i}]" * isinstance(many, list))
        r, to = frame_of(thing, size, where)                             # 세운 자리에서 심고 자세 잡은 자리로 옮긴다
        want = {**want, "wind": list(np.array(want["wind"], float) @ r)}
        grown = locks.Locks((p - to) @ r, n @ r, q, turned(np.array(want["center"], float)) * size * 100, want)
        for k, s in grown.shapes().items():
            s = np.c_[s[:, :3] @ r.T + to, s[:, 3:6] @ r.T + to, s[:, 6:]]
            strands = {**strands, k: np.concatenate([strands[k], s]) if i and k in strands else s}
        if want["solid"]:
            tresses += [(m, v @ r.T + to, f, w @ r.T, way @ r.T, late) for m, v, f, w, way, late in grown.tresses()]
        under, on = grown.bare()
        under = under @ r.T + to
        scalps.append(shape.cut(corners(q, under / 100, n, np.ones_like(p), np.zeros((len(p), 4))), corners(q, on[:, None])[..., 0])[0])
    full = corners(q, p / 100, n, color, feel)
    wear, flesh = corners(q, wear[:, None])[..., 0], corners(q, flesh[:, None])[..., 0]
    inner = (flesh > 0.5).any(1)
    cloth, bare = shape.cut(full[~inner], wear[~inner])
    cloth[..., :3] += cloth[..., 3:6] * CLOTH_GAP
    cloth[..., 6:] = [1, 1, 1, 0, 0, 0, 0]
    wet = full[inner]
    wet[..., 6:] = [1, 1, 1, 0, 0, 0, 0]
    groups = {}
    for name, c in ((thing.get("material", "skin" if look is not None else "clay"), bare), (thing.get("cloth", "shorts"), cloth), ("flesh", wet), *((locks.BARE, c) for c in scalps)):
        if c is not None and len(c):
            groups.setdefault(name, []).append(c)
    for c, r in eyeballs:
        for name, v, f, way, tint, clear in eyes.build(c, r, gaze, iris=thing.get("iris")):
            groups.setdefault(name, []).append(corners(f, v / 100, way, tint, np.tile([clear, 0, 0, 0], (len(v), 1))))
    for name, v, f, way, along, late in tresses:
        c = solid(corners(f, v / 100, way, np.ones_like(v), np.zeros((len(v), 4)), along, late[:, None]))
        groups.setdefault(name, []).append(c[..., :13])
        lies.setdefault(name, []).append(np.c_[c[..., :3].mean(1), c[..., 13:].mean(1)])
    return {m: packed(np.concatenate(c)) for m, c in groups.items()}, {m: s / 100 for m, s in strands.items()}, {m: np.concatenate(v) for m, v in lies.items()}
