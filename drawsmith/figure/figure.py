"""몸 꾸러미 + 자세 → 입체 몸 (ARCHITECTURE.md D-25).

근육·체지방·맞닿음·얼굴·표정·머리카락까지 얹은 몸을 만든다. 셈은 `drawsmith/engine/*.js` 한 벌이고,
자세 편집기(`tools/poseeditor`)도 같은 파일을 쓰므로 편집기에 보이는 몸과 같다. 화면 없이 node로 돌린다.

몸 꾸러미는 폴더다: `pack.json`(골격, 관절 범위, 파일 이름) + `mesh.json`, 고를 수 있는 `head.json`·`hair.json`·`expr.json`.
`tools/poseeditor/build.py`가 만든다. 값은 모두 꾸러미와 자세 파일에서 온다.
"""
from __future__ import annotations

import json
import math
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from drawsmith.skeleton.schema import parse_pose
from drawsmith.skeleton.solve import solve

ENGINE = Path(__file__).resolve().parent.parent / "engine"
PACK_FORMAT = "drawsmith.figurepack/1"


class FigureError(Exception):
    def __init__(self, message: str, where: str = ""):
        super().__init__(f"{where}: {message}" if where else message)
        self.message, self.where = message, where


def rot_about(W1, W0, d) -> float:
    R = W0 @ W1.T
    return math.degrees(math.atan2((R[2, 1] - R[1, 2]) * d[0] + (R[0, 2] - R[2, 0]) * d[1] + (R[1, 0] - R[0, 1]) * d[2], np.trace(R) - 1))


def bend_side(P, W, frames, r, m, e, straight: float = 0.02, back: float = 0.1) -> np.ndarray:
    """사슬 가운데 관절이 튀어나온 쪽. 곧게 펴져 자리만으로 알 수 없거나(어긋남의 sin < straight) 굽는 쪽과 반대로 살짝(< back, 무릎으로 12도쯤) 젖혀졌으면 굽힘 축에서 구한다
    (그 자리를 그대로 따라가면 뿌리가 반 바퀴 돌아가 허벅지가 뒤집힌다)."""
    side, u = P[m] - P[r], P[e] - P[r]
    u = u / np.linalg.norm(u)
    off, want = side - side @ u * u, np.cross(u, W[r] @ frames[m][:, 0])
    if np.linalg.norm(off) >= straight * np.linalg.norm(side) and not (np.linalg.norm(off) < back * np.linalg.norm(side) and off @ want < 0):
        return side
    return want


def editor_pose(src: dict, sk, label: str = "") -> dict:
    """자세 파일 → 엔진 자세: 팔다리는 손·발 목표와 굽힘 평면(ik, 경첩), 척추는 곡선으로. 이미 그 꼴이면 그대로인 셈."""
    N = sk.names
    s0 = solve(sk, parse_pose(src, sk))
    P0, W0 = s0.positions, s0.rotations
    ik = {c: {"target": P0[e].round(5).tolist(), "pole": bend_side(P0, W0, sk.frames, r, m, e).round(5).tolist(), "hinge": True} for c, (r, m, e) in sk.chains.items()}
    rots = {}
    curve_j = {j for cv in src.get("curves", []) for j in cv["joints"]}
    ikj = {N[i] for ch in sk.chains.values() for i in ch[:2]}
    for j, v in src.get("rotations", {}).items():
        if j in ikj:
            continue
        if j in curve_j:
            if "twist" in v:
                rots[j] = {"twist": v["twist"]}
            continue
        rots[j] = dict(v)
    pose = {"format": "drawsmith.pose/1", "camera": src.get("camera", {"view": "three_quarter_left"}), "curves": src.get("curves", []), "ik": ik, "rotations": rots,
            "reference": {"subject": label or "자세", "source": "자세 편집기 미리 넣은 자세", "license": "own"}}
    if src.get("values"):
        pose["values"] = dict(src["values"])   # 손가락·발가락·표정 값
    # 경첩 사슬: 뿌리 비틀림은 굽힘 평면이 정하므로, 가운데 비틀림만 원래 손·발 방향에 맞춤
    for r, m, e in sk.chains.values():
        s1 = solve(sk, parse_pose(pose, sk))
        d = s1.positions[[k for k in range(len(N)) if sk.parents[k] == m][0]] - s1.positions[m]
        tw = rot_about(s1.rotations[m], W0[m], d / np.linalg.norm(d))
        pose["rotations"][N[m]] = {"twist": round(pose["rotations"].get(N[m], {}).get("twist", 0.0) + tw, 3)}
    return pose


def load_pack(folder):
    folder = Path(folder)
    try:
        pack = json.loads((folder / "pack.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise FigureError("pack.json이 없습니다. tools/poseeditor/build.py로 몸 꾸러미를 만드세요.", str(folder)) from None
    if pack.get("format") != PACK_FORMAT:
        raise FigureError(f"format이 {PACK_FORMAT}이어야 합니다.", str(folder / "pack.json"))
    return folder, pack


def figure(folder, pose: dict, sk, muscle=None, fat=None, face=None, hair: bool = True, unwring: bool = True, turns: bool = False) -> dict:
    """→ {"parts": [{"name", "V", "C", "J", "T"}], "names", "joints", "checks", "unwrung", "muscle", "fat", "face"}."""
    folder, pack = load_pack(folder)
    node = shutil.which("node")
    if node is None:
        raise FigureError("node를 찾지 못했습니다. 몸 셈 엔진은 node로 돌립니다.")
    if isinstance(face, str) and face.lstrip("-").isdigit():
        face = int(face)
    job = {"pack": str(folder.resolve()), "pose": editor_pose(pose, sk), "muscle": muscle, "fat": fat, "face": face, "hair": hair, "unwring": unwring, "turns": turns}
    with tempfile.TemporaryDirectory() as tmp:
        jf, of = Path(tmp) / "job.json", Path(tmp) / "out.bin"
        jf.write_text(json.dumps(job), encoding="utf-8")
        r = subprocess.run([node, "--max-old-space-size=4096", str(ENGINE / "run.js"), str(jf), str(of)], capture_output=True, text=True)
        if r.returncode:
            err = [x for x in r.stderr.splitlines() if "Error" in x]
            raise FigureError("몸 셈이 실패했습니다: " + (err[0] if err else r.stderr[-300:]))
        raw = of.read_bytes()
    k = raw.index(b"\n")
    head = json.loads(raw[:k])
    at, parts = k + 1, []

    def get(t, n):
        nonlocal at
        a = np.frombuffer(raw, dtype=t, count=n, offset=at)
        at += a.nbytes
        return a

    for p in head["parts"]:
        n, m = p["verts"], p["tris"]
        parts.append({**({"groups": p["groups"]} if "groups" in p else {}), "name": p["name"], "V": get("<f4", 3 * n).reshape(-1, 3), "C": get("<f4", 3 * n).reshape(-1, 3), "J": get("u1", n), "T": get("<u4", 3 * m).reshape(-1, 3)})
    return {**head, "parts": parts, "names": pack["names"]}


FORMAT = "drawsmith.figure/1"


def save(path, res: dict, camera: dict) -> None:
    """카메라와 덩어리 목록은 json, 정점·색·관절·삼각형은 옆의 .npz에."""
    path = Path(path)
    npz = path.with_suffix(".npz")
    np.savez(npz, **{f"{p['name']}_{k}": np.asarray(p[k]) for p in res["parts"] for k in ("V", "C", "J", "T")})
    meta = {"format": FORMAT, "camera": camera, "arrays": npz.name, "muscle": res["muscle"], "fat": res["fat"], "face": res["face"],
            "joints": dict(zip(res["names"], res["joints"])), "parts": [{k: p[k] for k in ("name", "groups") if k in p} for p in res["parts"]]}
    path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")


def load(path):
    """→ (덩어리들, 카메라)."""
    path = Path(path)
    try:
        meta = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise FigureError(f"몸 파일이 없습니다: {path}") from None
    if meta.get("format") != FORMAT:
        raise FigureError(f"format은 {FORMAT!r}이어야 합니다.", "format")
    z = np.load(path.parent / meta["arrays"])
    return [{**p, **{k: z[f"{p['name']}_{k}"] for k in ("V", "C", "J", "T")}} for p in meta["parts"]], meta["camera"]
