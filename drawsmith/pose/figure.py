"""몸 파일과 얼굴 파일 → 자세 잡은 몸과 얼굴 (ARCHITECTURE.md D-34)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import bend, bones, digits
from .bones import PoseError


def body_of(path: Path) -> tuple[dict, dict]:
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
        with np.load(path.with_suffix(".npz")) as z:
            arrays = {k: z[k] for k in z.files}
    except FileNotFoundError as exc:
        raise PoseError("몸 파일이 없습니다.", str(exc.filename)) from None
    except (json.JSONDecodeError, ValueError):
        raise PoseError("몸 파일이 아닙니다.", str(path)) from None
    if not isinstance(d.get("joints"), dict) or not any(k.endswith("_V") for k in arrays):
        raise PoseError("joints와 정점이 있어야 합니다.", str(path))
    return d, arrays


def face_of(path: Path) -> tuple[dict, dict]:
    """장면에 놓는 얼굴 한 덩이와 그 메시. 메시의 자리는 얼굴 파일이 있는 폴더 기준이다."""
    try:
        thing = json.loads(path.read_text(encoding="utf-8"))
        for k in ("file", "unit", "marks"):
            if k not in thing:
                raise PoseError(f"{k}가 없습니다.", str(path))
        mesh = json.loads((path.parent / thing["file"]).read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise PoseError("얼굴 파일이 없습니다.", str(exc.filename)) from None
    except json.JSONDecodeError as exc:
        raise PoseError(f"JSON이 아닙니다: {exc}", str(path)) from None
    return thing, mesh


def posed_face(b: dict, f: dict, thing: dict, mesh: dict) -> tuple[dict, dict, list[dict]]:
    if not b["parts"]:
        raise PoseError("얼굴을 붙이려면 뼈 파일에 parts가 있어야 합니다.", "parts")
    k, part = thing["unit"] / b["unit"], b["parts"][0]
    v = np.array(mesh["vertices"], float) * k
    marks = v[np.array(thing["marks"], int)]
    x = bend.move(b, f, v, bend.attached(b, part, v, marks))
    report = {"bone": part["bone"], **bend.measure(part, f, v, x, marks, b["unit"] * 1000)}
    most = part["check"]["most"]
    if report["off_mm"] > most or report["after_mm"] > report["before_mm"] + most:
        raise PoseError(f"얼굴 둘레의 살이 뼈에서 {report['off_mm']} mm 벗어났습니다(허용 {most} mm, 좌우 폭의 차이 {report['before_mm']} → {report['after_mm']} mm). "
                        "뼈 파일의 ease를 더 아래로 내리십시오.", "parts[0].check")
    r, to = f[part["bone"]]
    mesh = {**mesh, "vertices": (x / k).round(5).tolist()}
    thing = dict(thing)
    if "eyes" in thing:
        thing["eyes"] = [{**e, "center": ((r @ (np.array(e["center"], float) * k) + to) / k).round(5).tolist()} for e in thing["eyes"]]
    return thing, mesh, [report]


def pose(bones_path, turns_path, body_path, face_path, out: Path) -> dict:
    """자세를 잡아 파일로 남기고 보고를 돌려준다. 검사에 걸리면 아무것도 쓰지 않고 PoseError."""
    b = bones.bones(bones_path)
    t = bones.turns(turns_path, b)
    d, arrays = body_of(Path(body_path))
    reached = [k for k, v in t["limbs"].items() if "touch" in v]
    angles = {}
    f = bend.frames(b, t, d["joints"], angles)
    checks, warnings = [], []
    if face_path:
        thing, mesh, checks = posed_face(b, f, *face_of(Path(face_path)))
    elif t["turns"].keys() & {p["bone"] for p in b["parts"]}:
        warnings.append("얼굴 파일 없이 얼굴이 붙은 뼈를 돌렸습니다. 얼굴 둘레를 재지 못했습니다(--face).")
    count, new = 0, dict(arrays)
    for name in [k[:-2] for k in arrays if k.endswith("_V")]:
        v, faces = arrays[name + "_V"].astype(float), arrays[name + "_T"].astype(int)
        w = bend.shares(b, v, faces, arrays[name + "_J"].astype(int)) if name + "_J" in arrays else bend.stacked(b, v)
        if t["digits"] and name + "_J" in arrays:
            v = digits.bent(b, t["digits"], d["joints"], v, faces, arrays[name + "_J"].astype(int))
        new[name + "_V"], count = bend.move(b, f, v, w).astype("f4"), count + len(v)
    places = {k: np.array(p, float) for k, p in d["joints"].items()}
    w = dict(zip(places, bend.stacked(b, np.array(list(places.values())))))
    at = {n: bone for x in b["limbs"] for n, bone in zip(x["joints"], (*x["bones"], x["bones"][-1]))}
    names = [x["name"] for x in b["bones"]]
    own = {x["joint"]: x["name"] for x in b["bones"] if isinstance(x.get("joint"), str)}
    joints = {}
    for k, p in places.items():
        r, to = f[at.get(k) or own.get(k) or names[int(np.argmax(w[k]))]]
        joints[k] = (r @ p + to).tolist()
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out.with_name(out.name + ".npz"), **new)
    write = lambda tail, x: out.with_name(out.name + tail).write_text(json.dumps(x, ensure_ascii=False), encoding="utf-8")
    write(".json", {**d, "arrays": out.name + ".npz", "joints": joints})
    if face_path:
        write(".mesh.json", mesh)
        write(".face.json", {**thing, "file": out.name + ".mesh.json"})
    return {"points": count, "checks": checks, "warnings": warnings, "angles": angles, "solved": {k: t["limbs"][k] for k in reached},
            "frames": {k: [r.round(6).tolist(), to.round(6).tolist()] for k, (r, to) in f.items()}}
