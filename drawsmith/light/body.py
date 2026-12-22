"""자세 잡힌 몸 메시(`drawsmith.mesh/1`, D-24)를 빛 엔진의 모양으로 바꾸고 살갗을 입힌다 (ARCHITECTURE.md D-27).

어느 뼈가 무엇인지, 어디를 옷으로 덮을지는 장면 파일이 정한다. 도구는 이름을 맞춰 볼 뿐이다.
"""
from __future__ import annotations

from fnmatch import fnmatchcase

import numpy as np

from . import face, shape, skin
from .engine import LightError

FORMAT = "drawsmith.mesh/1"
CLOTH_GAP = 0.004            # 천이 살에서 떠 있는 거리(m)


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


def build(mesh: dict, thing: dict, where: str) -> dict:
    """재질마다 (삼각형, 면 값, 꼭짓점 방향과 색). 장면 좌표, 단위 m, 옮기거나 돌리기 전."""
    size, look = thing.get("unit", 0.24), thing.get("skin")
    if look is not None and "cover" not in thing:
        raise LightError("살갗을 입히려면 옷으로 덮을 뼈 목록(cover)을 적어야 합니다. 얼굴처럼 덮을 곳이 없으면 []로 적습니다.", where)
    q = shape.quads(mesh["faces"])
    p = turned(np.asarray(mesh["vertices"], float)) * size
    wear = shape.spread(q, covered(mesh, thing.get("cover", []), f"{where}.cover"), 6)
    p = np.c_[p, wear]
    for _ in range(thing.get("smooth", 2)):
        q, p = shape.smoother(q, p)
    p, wear = p[:, :3], p[:, 3]
    n = shape.normals(q, p)
    color, feel = np.ones_like(p), np.zeros((len(p), 4))
    if look is not None:
        who, seed, cm = skin.who(look), thing.get("seed", 0), p * 100
        if "marks" in thing:
            marks = np.asarray(thing["marks"], int)
            if len(marks) != 68 or marks.min() < 0 or marks.max() >= len(mesh["vertices"]):
                raise LightError("얼굴 기준점(marks)은 메시 정점 번호 68개여야 합니다.", where)
            fine = face.Relief(cm, n, cm[marks], who, seed)
            color, feel = skin.face(cm, n, cm[marks], seed, who, lips=fine.lips)
            color *= 1 - 0.18 * fine.crease[:, None] * [0.8, 1.1, 1.2]
            p = p + n * fine.push[:, None] / 100
            n = shape.normals(q, p)
        else:
            color, feel = skin.body(cm, seed, who)
    t = np.concatenate([q[:, :3], q[q[:, 2] != q[:, 3]][:, [0, 2, 3]]])
    cloth, bare = shape.cut(np.concatenate([p, n, color, feel], 1)[t], wear[t])
    cloth[..., :3] += cloth[..., 3:6] * CLOTH_GAP
    cloth[..., 6:] = [1, 1, 1, 0, 0, 0, 0]
    out = {}
    for name, c in ((thing.get("material", "skin" if look is not None else "clay"), bare), (thing.get("cloth", "shorts"), cloth)):
        if len(c):
            c = c[np.linalg.norm(np.cross(c[:, 1, :3] - c[:, 0, :3], c[:, 2, :3] - c[:, 0, :3]), axis=1) > 1e-12]
            out[name] = c[..., :3], c[..., 9:].mean(1), np.concatenate([c[..., 3:6].reshape(-1, 9), c[..., 6:9].reshape(-1, 9)], 1)
    return out
