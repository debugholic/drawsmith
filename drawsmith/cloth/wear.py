"""옷 한 벌 입히기: 옷 파일과 몸 파일 → 겉면, 실, 부속 (ARCHITECTURE.md D-32)."""
from __future__ import annotations

import json

import numpy as np

from . import fabric, garment, line, mesh, review
from .carry import Carry
from .drape import drape
from .figure import Figure, dress, outward, push
from .garment import GarmentError
from .pattern import Panel, Sewn, sew
from .sew import Sewing, Work

FORMAT = "drawsmith.worn/1"


def held(g: dict, s: Sewn) -> np.ndarray:
    """꼭짓점마다 1 붙든 자리(허리단), 2부터 여러 겹이라 뻣뻣한 단(굽힘이 몇 배인지), 0 나머지."""
    kind, w = np.zeros(s.count, int), Work(g, s.panels)
    for p, ids in zip(s.panels, s.ids):
        for i in w.items("hold", p):
            for c, _ in w.lines(p, i["along"]):
                kind[ids[line.near(c, p.points)[0] < i.get("wide", .02)]] = 1 if i.get("pin") else max(2, int(i.get("stiff", 8)))
        for i in w.items("patches", p):              # 덧댄 자리는 두 겹이라 몸판의 접힘이 그 앞에서 멈춘다
            if "stiff" in i:
                on = line.inside(np.concatenate([np.asarray(i["top"], float), np.asarray(i["bottom"], float)[::-1]]), p.points)
                kind[ids[on]] = np.maximum(kind[ids[on]], int(i["stiff"]))
    return kind


def led(g: dict, s: Sewn) -> np.ndarray:
    """꼭짓점마다 입힌 뒤 손으로 매만져 이끌 가로 자리(m). 열린 앞 끝의 hold에 apart = [[높이, 두 끝의 너비], …]를 적은 자리만 있고 나머지는 NaN이다.
    풀어 놓은 앞자락은 떨어질 때마다 다른 데 멈춘다. 사람도 옷을 걸치면 앞을 한 번 매만진다. 손은 셈이 끝나기 전에 떠나므로 그 자리에 머물지는 천이 정한다."""
    out, w = np.full(s.count, np.nan), Work(g, s.panels)
    for p, ids in zip(s.panels, s.ids):
        for i in w.items("hold", p):
            if "apart" not in i:
                continue
            z, wide = np.array(sorted(i["apart"]), float).T
            for c, _ in w.lines(p, i["along"]):
                far = line.near(c, p.points)[0]
                on = far < i.get("wide", .02)
                out[ids[on]] = (-1 if p.mirror else 1) * (np.interp(p.points[on, 1], z, wide) / 2 + far[on])
    return out


def worn_in(g: dict, s: Sewn) -> np.ndarray:
    """삼각형마다 (가로, 세로) 배율. 여러 번 입어 몸에 맞게 줄고 늘어난 정도."""
    c, out, wear = s.sheet.mean(1), np.ones((len(s.faces), 2)), g["wear"]
    for j, p in enumerate(s.panels):
        m, name = s.part == j, p.name.rstrip("~")
        if name in wear.get("fit", {}):
            y, by = np.array(wear["fit"][name], float).T
            out[m, 0] -= np.interp(c[m, 1], y, by)
        for i in wear.get("stretched", []):
            if i["panel"] == name:
                k = np.exp(-(((c[m] - i["at"]) / i["size"]) ** 2).sum(1))
                out[m] += k[:, None] * [i.get("wide", 0), i.get("long", 0)]
    return out


def wear(path, body, size: float | None = None, over: list = (), start=None, was=None, still: bool = False) -> tuple[dict, dict]:
    """(파일에 담을 배열, 보고). over = 먼저 입힌 옷 파일들. 그 자세의 몸 위에 겹쳐 입는다.
    start = 몸이 was의 자세일 때 입힌 이 옷. 살과 함께 옮긴 자리에서 셈을 이어 하므로, 늘어뜨린 팔처럼 옷본을 두르는 데 걸리는 것이 있어도 된다. still이면 옮기기만 한다."""
    g = garment.read(path)
    if (start is None) != (was is None) or (still and start is None):
        raise GarmentError("--from과 --was는 함께 적습니다. --still에도 둘이 있어야 합니다.", "--from")
    h, f, stance = size or g["size"], g["fabric"], g["wear"].get("stance")
    if start is not None:
        old = open_(start)
        carry = Carry(Figure(was, g["rig"]), Figure(body, g["rig"]))
        if still:
            return moved(g, carry.whole(old), Figure(body, g["rig"]), over)
    s, fig = sew(g, h), Figure(body, g["rig"])
    if any(p.data["on"] == "fork" for p in s.panels):
        stance = stance or {}
    for path in over:
        z = open_(path)
        if str(z["stance"]) != "null":
            if stance is not None:
                raise GarmentError("이미 자세를 잡은 옷 위에는 갈래에 두르는 옷을 입힐 수 없습니다.", str(path))
            fig.stance(json.loads(str(z["stance"])))
            fig.settle()
        fig.under.append((z["drape_x"].astype(float), z["drape_t"]))
    if stance is not None:
        fig.stance(stance)
    whole, kinds = fig.parts, {p.data["on"] for p in s.panels}
    if "fork" in kinds and "tube" in g["rig"] and "tube" not in kinds:
        fig.parts = fig.lifted()
    if start is None:
        x = dress(s, fig)
    elif len(old["drape_x"]) != s.count:
        raise GarmentError("--from의 옷이 이 옷 파일을 같은 size로 입힌 것이 아닙니다.", str(start))
    else:
        x = carry(old["drape_x"])
    field = fig.field(x.min(0) - .12, x.max(0) + .12, g["wear"].get("memory", {}))
    outward(s, x, field)
    kind = held(g, s)
    work = {k: f[k] for k in ("weight", "stretch", "shear", "friction", "crease")} | {"stiff": f["bend"] * 1e-6, "seconds": g["seconds"], "space": h, "thick": .0022, "slow": max((p.data["wind"].get("slow", .5) for p in s.panels if p.data["on"] == "coil"), default=0)}
    if fig.fork:
        work |= {k: v for k, v in fig.fork.items() if k != "root_x"}
    x, report = drape(x, s.faces, s.sheet, kind, worn_in(g, s), field, work, led(g, s))
    if not np.isfinite(x).all():
        raise GarmentError("입히기 셈이 흩어졌습니다. size를 키우거나 천의 stretch를 낮추십시오.", "옷")
    flat = mesh.iron(x, s.faces, s.sheet, kind > 0, f["iron"])
    if fig.fork is None:                         # 펴면서 살이나 밑의 옷에 파묻힌 곳을 다시 뺀다
        flat = push(flat, field, .0022)
    report["warnings"] = review.review(s, flat, report)
    look = Sewing(g, s.panels, flat, s.faces, s.sheet, s.part, [p.mirror != (p.data.get("face") == "back") for p in s.panels])
    look.everything()
    mats = fabric.materials(f)
    if f["look"].get("kind") != "woven":
        for k in {"fabric", "fabric-back"} & set(look.solids):
            look.solids[k] = [(a, hide(b)) for a, b in look.solids[k]]
    out = {"format": np.array(FORMAT), "drape_x": np.float32(flat), "drape_t": np.int32(s.faces), "stance": np.array(json.dumps(stance)),
           "drape_s": np.float32(s.sheet), "drape_p": np.int16(s.part), "sewn": np.array(sewn(s))}
    for k, v in look.solids.items():
        out[f"tri:{k}"], out[f"round:{k}"] = (np.concatenate([a[i] for a in v]) for i in (0, 1))
    for k, v in look.threads.items():
        e = np.concatenate(v)
        out[f"ends:thread-{k}"] = e[np.isfinite(e).all(1)]
    out["materials"] = np.array(json.dumps({k.split(":")[1]: mats[k.split(":")[1]] for k in out if k.startswith(("tri:", "ends:"))}, ensure_ascii=False))
    fig.parts = whole
    out["body"] = fig.bare([(flat, s.faces.astype(np.int64)), *((v, t.astype(np.int64)) for v, t in fig.under)])
    report |= {"triangles": sum(len(v) for k, v in out.items() if k.startswith("tri:")), "threads": sum(len(v) for k, v in out.items() if k.startswith("ends:"))}
    return out, report


def hide(r: np.ndarray) -> np.ndarray:
    """짜지 않은 천(가죽)은 색 자리에 옷본의 자리 대신 닳은 만큼 밝아진 배율을 담는다."""
    worn = r[:, [11, 14, 17]]
    return np.concatenate([r[:, :9], np.repeat(np.where(worn > 0, 1 + 1.6 * worn, np.exp(np.minimum(worn, 0))), 3, 1)], 1).astype("f4")


def sewn(s: Sewn) -> str:
    """손질(`tailor`)이 쓸 조각의 이름과 가장자리의 꼭짓점."""
    return json.dumps({"panels": [p.name for p in s.panels], "edges": {f"{p.name}.{k}": ids[v].tolist() for p, ids in zip(s.panels, s.ids) for k, v in p.on.items()}}, ensure_ascii=False)


def moved(g: dict, out: dict, fig: Figure, over: list) -> tuple[dict, dict]:
    """옮기기만 한 옷의 (배열, 보고). 드러난 살만 새 자세에서 다시 고른다."""
    clothes = [(out["drape_x"].astype(float), out["drape_t"].astype(np.int64))]
    for path in over:
        z = open_(path)
        clothes.append((z["drape_x"].astype(float), z["drape_t"].astype(np.int64)))
    if (stance := json.loads(str(out["stance"]))) is not None:
        fig.stance(stance)
    out["body"] = fig.bare(clothes)
    return out, {"warnings": [], "triangles": sum(len(v) for k, v in out.items() if k.startswith("tri:")), "threads": sum(len(v) for k, v in out.items() if k.startswith("ends:"))}


def open_(path):
    """입힌 옷 파일을 연다."""
    try:
        z = np.load(path)
        if str(z["format"]) != FORMAT:
            raise ValueError
        return z
    except FileNotFoundError:
        raise GarmentError("파일이 없습니다.", str(path)) from None
    except (KeyError, ValueError, OSError):
        raise GarmentError("wear 명령으로 만든 파일이 아닙니다.", str(path)) from None


def load(path) -> tuple[dict, dict, dict, np.ndarray]:
    """입힌 옷 파일 → (모양 {재질: (삼각형, 값, 방향과 색)}, 실 {재질: 토막}, 재질표, 자세 잡은 몸)."""
    z = open_(path)
    solids = {k[4:]: (z[k], np.zeros((len(z[k]), 4)), z["round:" + k[4:]]) for k in z.files if k.startswith("tri:")}
    threads = {k[5:]: z[k] for k in z.files if k.startswith("ends:")}
    return solids, threads, json.loads(str(z["materials"])), z["body"]
