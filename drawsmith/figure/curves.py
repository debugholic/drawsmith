"""선 파일 `drawsmith.curves/1` 평가 (`drawsmith curve`, ARCHITECTURE.md D-17).

탐색 선, 고친 선, 최종 선을 파일 하나에 적고 명령 한 번으로 선 파일과 측정 리포트를 얻는다.
점을 어디에 찍을지, 어떤 시도를 고를지, 얼마나 부풀릴지는 파일을 쓰는 쪽이 정한다. 여기서는 계산만 한다.

{
  "format": "drawsmith.curves/1",
  "scale": 165,                         // 1H당 픽셀. crowd·shelf 측정 길이에 쓴다
  "lines": {"body": "masses.json#body"},   // 이름 → 폴리곤 파일 경로#ID (닫힌 선)
  "joints": "skeleton.json",            // 선택. `skeleton --json` 출력. 점 자리에 "j:knee.left"
  "curves": [ {...}, ... ]              // 순서대로. 앞 항목 ID를 뒤에서 이름으로 쓸 수 있다
}

항목 (선 하나). 모양은 아래 중 하나로 만든다.
- "chain": [점...]   손으로 찍은 점을 부드럽게 잇는다. 점은 [x, y], "j:관절", {"on": 선, "near": 점}(선 위 가장 가까운 점)
- "bridge": {"on": 선, "near": 점, "half": px, "bulge": 비율}   닫힌 선의 모서리를 잇는 선 (+ 부풀림, − 조임, 0 팽팽)
- "line": 선, 선택 "cut": [점, 점], "longer": 참   닫힌 선 그대로 또는 두 점 사이 조각
- "splice": {"on": 선, "with": [선...]}   닫힌 선의 구간을 고른 선들로 바꾼 닫힌 선
뒤처리 (선택): "fair": σ(열린 선 잔 굽음 펴기), "smooth": σ(닫힌 선 평활), "step": px
선으로 내기 (선택): "emit": 거짓이면 이름만 남김. "width", "alpha", 또는 "light": {"from": [x, y], "width": [lo, hi], "alpha": [lo, hi]}.
  "light"의 바깥쪽: 닫힌 선은 감김 방향, "cut" 조각은 부모 닫힌 선 기준, 그 밖의 열린 선은 선 자체 감김.
  "brush", "source"(메모·근거), "clip": {"outside": [선...]} 또는 {"inside": [...]}
측정 (자동): length, corner_deg, crowd_deg, shelf_px, concave_px, reversals, fair_shift,
  join(이음 꺾임: "join": 선 또는 chain·bridge의 "on"), "label": [선...] 이면 가까운 선 이름 구간,
  `curve --corners DEG`면 꺾임이 DEG 이상인 자리 corners: [{x, y, deg}]
시도 목록 (선택, bridge 전용): "try": {"near": [점...], "half": [...], "bulge": [...], "sigma": [...]}
  `curve --tries`면 조합마다 탐색 선 `explore/<id>/<값>`을 그 항목 바로 앞에 만들어 측정한다.
  값을 안 준 키는 bridge 값 그대로. 원래 항목은 그대로 평가한다. 플래그가 없으면 "try"는 무시한다.
  고르기는 부르는 쪽 몫이다. 탐색 선의 source.try에 그 조합 값이 있다.
금지 (선택, 최상위): "bans": {"corner_deg": 15, "crowd_deg": 35, "shelf_px": 8, "join_deg": 10}
  `curve --tries`면 try가 있는 항목마다 탐색 선이 모든 금지 값 미만인지 보고, 하나도 없으면 warnings에 알린다.
  한계값은 파일을 쓰는 쪽이 정한다. 도구에는 기본값이 없다. join_deg는 양 끝 중 큰 값으로 본다.
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np

from drawsmith.figure import curve as cv

FORMAT = "drawsmith.curves/1"
SHAPES = ("chain", "bridge", "line", "splice")
KEYS = set(SHAPES) | {"id", "layer", "cut", "longer", "fair", "smooth", "step", "emit", "width", "alpha", "light",
                      "brush", "source", "clip", "join", "label", "closed", "note", "try"}
TRY_KEYS = {"near": "n", "half": "h", "bulge": "b", "sigma": "s"}
TRY_DROP = ("try", "emit", "source", "layer", "light")
BAN_KEYS = ("corner_deg", "crowd_deg", "shelf_px", "join_deg")


class CurveError(Exception):
    def __init__(self, message: str, where: str = ""):
        super().__init__(f"{where}: {message}" if where else message)
        self.message, self.where = message, where


def _read(path: Path, kind: str):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise CurveError(f"{kind}이 없습니다: {path}") from None
    except json.JSONDecodeError as exc:
        raise CurveError(f"{kind}이 JSON이 아닙니다: {path} ({exc.msg})") from None


def load_lines(refs: dict, base: Path) -> dict:
    from drawsmith.geometry import clip
    from drawsmith.geometry.shape2d import GeometryError

    out, cache = {}, {}
    for name, ref in refs.items():
        path, _, pid = str(ref).partition("#")
        p = (base / path) if not Path(path).is_absolute() else Path(path)
        if p not in cache:
            try:
                cache[p] = dict(clip.read_polygons(_read(p, "폴리곤 파일"), str(p)))
            except GeometryError as exc:
                raise CurveError(exc.message, f"lines.{name}") from None
        polys = cache[p]
        if not pid:
            if len(polys) != 1:
                raise CurveError(f"폴리곤이 여러 개라 '#ID'가 필요합니다 ({', '.join(polys)})", f"lines.{name}")
            pid = next(iter(polys))
        if pid not in polys:
            raise CurveError(f"폴리곤 ID가 없습니다: {pid!r}", f"lines.{name}")
        out[name] = {"points": polys[pid], "closed": True, "side": cv.closed_side(polys[pid])}
    return out


def _tag(vals: dict) -> str:
    """조합 값 → ID 조각. 예: {"half": 40, "bulge": 0.1} → "h40_b0.1", near [978, 1218] → "n978,1218"."""
    def text(v):
        if isinstance(v, list):
            return ",".join(text(x) for x in v)
        return v if isinstance(v, str) else f"{float(v):g}"
    return "_".join(TRY_KEYS[k] + text(v) for k, v in vals.items())


def expand_tries(items: list) -> list:
    """bridge 항목의 "try" 조합마다 탐색 항목을 그 항목 바로 앞에 넣은 목록. 원래 항목은 그대로 둔다."""
    out = []
    for i, c in enumerate(items):
        w = f"curves[{i}].try"
        t = c.get("try") if isinstance(c, dict) else None
        if t is not None:
            if "bridge" not in c or not isinstance(c["bridge"], dict):
                raise CurveError("try는 bridge 항목에만 씁니다.", w)
            if not isinstance(t, dict) or not t:
                raise CurveError(f"try는 {', '.join(TRY_KEYS)} 중 키가 있는 객체여야 합니다.", w)
            bad = set(t) - set(TRY_KEYS)
            if bad:
                raise CurveError(f"모르는 키입니다: {', '.join(sorted(bad))} (가능: {', '.join(TRY_KEYS)})", w)
            keys = [k for k in TRY_KEYS if k in t]
            for k in keys:
                if not isinstance(t[k], list) or not t[k]:
                    raise CurveError("값 목록은 비어 있지 않은 배열이어야 합니다.", f"{w}.{k}")
            for combo in itertools.product(*(t[k] for k in keys)):
                vals = dict(zip(keys, combo))
                e = {k: v for k, v in c.items() if k not in TRY_DROP}
                e["id"] = f"explore/{c['id']}/{_tag(vals)}"
                e["bridge"] = {**c["bridge"], **vals}
                e["source"] = {"try": vals, "of": c["id"]}
                out.append(e)
        out.append(c)
    return out


def _bans(spec: dict) -> dict:
    b = spec.get("bans")
    if b is None:
        return {}
    if not isinstance(b, dict):
        raise CurveError("bans는 {측정값: 한계} 객체여야 합니다.", "bans")
    bad = set(b) - set(BAN_KEYS)
    if bad:
        raise CurveError(f"모르는 키입니다: {', '.join(sorted(bad))} (가능: {', '.join(BAN_KEYS)})", "bans")
    for k, v in b.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise CurveError("한계는 숫자여야 합니다.", f"bans.{k}")
    return b


def passes(r: dict, bans: dict) -> bool:
    """리포트 r의 측정값이 모든 금지 한계 미만인가. 리포트에 없는 값(열린 선이 아니라 join_deg 없음 등)은 건너뛴다."""
    for k, lim in bans.items():
        v = r.get(k)
        if v is None:
            continue
        if (max(v) if isinstance(v, list) else v) >= lim:
            return False
    return True


def try_notices(spec: dict, report: list) -> list[str]:
    """try가 있는 항목 중 금지를 통과한 탐색 선이 하나도 없는 것을 알린다. bans가 없으면 그 사실을 알린다."""
    items = [c for c in spec.get("curves", []) if isinstance(c, dict) and c.get("try") is not None]
    if not items:
        return []
    bans = _bans(spec)
    if not bans:
        return ["bans가 없어 탐색 선이 금지를 통과했는지 보지 않았습니다."]
    out = []
    for c in items:
        rs = [r for r in report if r["id"].startswith(f"explore/{c['id']}/")]
        if rs and not any(passes(r, bans) for r in rs):
            out.append(f"{c['id']}: 탐색 선 {len(rs)}개 중 금지를 통과한 것이 없습니다. "
                       "값을 넓히기 전에 이 자리 분류(이음인지 겹침인지)를 다시 보세요.")
    return out


def evaluate(spec: dict, base: Path, made: dict | None = None, corners: tuple[float, float] | None = None,
             tries: bool = False) -> tuple[list, list]:
    """→ (선 목록, 리포트 목록). made를 주면 항목 ID별 {"points", "closed"}를 채운다.
    corners=(최소 꺾임°, 묶는 거리 px)를 주면 항목마다 그 이상 꺾인 자리 목록 "corners"를 리포트에 넣는다.
    tries가 참이면 bridge 항목의 "try" 조합을 탐색 선으로 펼친다 (expand_tries)."""
    if not isinstance(spec, dict) or spec.get("format") != FORMAT:
        raise CurveError(f"format이 {FORMAT}이어야 합니다.", "format")
    _bans(spec)
    scale = float(spec.get("scale", 165))
    named = load_lines(spec.get("lines", {}), base)
    joints = {}
    if spec.get("joints"):
        p = Path(spec["joints"])
        sk = _read(p if p.is_absolute() else base / p, "관절 파일")
        joints = {j["name"]: np.asarray(j["pixel"], dtype=np.float64) for j in sk.get("joints", [])}

    def line(name, w):
        if name not in named:
            raise CurveError(f"없는 선 이름입니다: {name!r} (가능: {', '.join(named)})", w)
        return named[name]

    def point(q, w):
        if isinstance(q, str) and q.startswith("j:"):
            if q[2:] not in joints:
                raise CurveError(f"없는 관절입니다: {q[2:]!r}", w)
            return joints[q[2:]]
        if isinstance(q, dict):
            S = line(q.get("on"), w + ".on")["points"]
            return S[cv.nearest(S, point(q.get("near"), w + ".near"))]
        if isinstance(q, list) and len(q) == 2 and all(isinstance(x, (int, float)) for x in q):
            return np.asarray(q, dtype=np.float64)
        raise CurveError("점은 [x, y], \"j:관절\", {\"on\": 선, \"near\": 점} 중 하나여야 합니다.", w)

    items = spec.get("curves", [])
    if tries:
        if not isinstance(items, list):
            raise CurveError("curves는 배열이어야 합니다.", "curves")
        items = expand_tries(items)
    strokes, report = [], []
    for i, c in enumerate(items):
        w = f"curves[{i}]"
        if not isinstance(c, dict) or not isinstance(c.get("id"), str):
            raise CurveError("id가 있는 객체여야 합니다.", w)
        bad = set(c) - KEYS
        if bad:
            raise CurveError(f"모르는 키입니다: {', '.join(sorted(bad))}", w)
        kinds = [k for k in SHAPES if k in c]
        if len(kinds) != 1:
            raise CurveError(f"모양은 {', '.join(SHAPES)} 중 하나만 있어야 합니다.", w)
        kind = kinds[0]
        step = float(c.get("step", 3.0))
        raw = None
        side = None
        join_on = c.get("join")
        if kind == "chain":
            Q = np.array([point(q, f"{w}.chain[{j}]") for j, q in enumerate(c["chain"])])
            if len(Q) < 2:
                raise CurveError("점이 2개 이상이어야 합니다.", w + ".chain")
            P, closed = cv.chain(Q), False
            join_on = join_on or next((q["on"] for q in c["chain"] if isinstance(q, dict)), None)
        elif kind == "bridge":
            b = c["bridge"]
            S = line(b.get("on"), w + ".bridge.on")["points"]
            P = cv.bridge(S, point(b.get("near"), w + ".bridge.near"), float(b.get("half", 45)),
                          float(b.get("bulge", 0)), step, float(b.get("sigma", 2)))
            closed, join_on = False, join_on or b.get("on")
        elif kind == "line":
            L = line(c["line"], w + ".line")
            P, closed, side = L["points"], L["closed"], L.get("side")
            if "cut" in c:
                a, z = (point(q, f"{w}.cut[{j}]") for j, q in enumerate(c["cut"]))
                parent, was_closed = P, closed
                P, closed = cv.cut_open(P, a, z, longer=bool(c.get("longer"))), False
                if was_closed:
                    side = cv.piece_side(parent, P)
        else:
            sp = c["splice"]
            P = line(sp.get("on"), w + ".splice.on")["points"]
            for j, name in enumerate(sp.get("with", [])):
                P = cv.splice(P, line(name, f"{w}.splice.with[{j}]")["points"], step)
            closed = True
        if "fair" in c:
            if closed:
                raise CurveError("fair는 열린 선 전용입니다. 닫힌 선은 smooth를 씁니다.", w + ".fair")
            raw = cv.resample(P, step)
            P = cv.fair(P, float(c["fair"]), step=step)
        if "smooth" in c:
            P = cv.resample(P, step, closed=closed)
            P = cv.cyc_smooth(P, float(c["smooth"])) if closed else cv.gsmooth(P, float(c["smooth"]))
        P = cv.as_points(P)
        if closed:
            side = cv.closed_side(P)
        named[c["id"]] = {"points": P, "closed": closed, "side": side}
        if made is not None:
            made[c["id"]] = named[c["id"]]

        loop = np.vstack([P, P[:1]]) if closed else P
        m = cv.bend(loop, scale, step)
        r = {"id": c["id"], "length": cv.length(loop), **m, "reversals": cv.reversals(loop, step)}
        if raw is not None:
            r["fair_shift"] = cv.shift(raw, P)
        if join_on and not closed:
            r["join_deg"] = list(cv.join_deg(P, line(join_on, w + ".join")["points"]))
        if c.get("label"):
            r["runs"] = _runs(P, {n: line(n, w + ".label")["points"] for n in c["label"]})
        if c.get("note"):
            r["note"] = c["note"]
        r = _round(r)
        if corners:
            r["corners"] = cv.corners(P, corners[0], step, corners[1], closed=closed)
        report.append(r)

        if c.get("emit", True) is False:
            continue
        strokes += _emit(c, P, closed, side, named, line, w, r)
    return strokes, report


def _emit(c, P, closed, side, named, line, w, r):
    layer = c.get("layer") or c["id"].split("/")[0]
    source = dict(c.get("source") or {})
    if c.get("note"):
        source.setdefault("note", c["note"])
    source.setdefault("measures", {k: v for k, v in r.items() if k not in ("id", "note", "runs", "corners")})
    if "light" in c:
        lt = c["light"]
        fr = lt.get("from") if isinstance(lt, dict) else None
        if not (isinstance(fr, list) and len(fr) == 2 and np.hypot(*map(float, fr)) > 1e-9):
            raise CurveError("light.from은 길이가 0이 아닌 화면 방향 [x, y]여야 합니다.", w + ".light.from")
        pts, width, alpha = cv.light_weight(P, lt["from"], lt.get("width", [1.3, 3.6]), lt.get("alpha"), closed=closed,
                                               side=side)
        width = [round(float(x), 2) for x in width]
        alpha = [round(float(x), 3) for x in alpha]
    else:
        pts = np.vstack([P, P[:1]]) if closed else P
        width, alpha = c.get("width", 1.0), c.get("alpha", 0.35)
    s = {"id": c["id"], "layer": layer, "points": [[round(float(x), 2), round(float(y), 2)] for x, y in pts],
         "width": width, "alpha": alpha, "brush": c.get("brush", {}), "source": source}
    if "clip" not in c:
        return [s]
    from drawsmith.geometry import clip
    inside = "inside" in c["clip"]
    polys = [line(n, w + ".clip")["points"] for n in c["clip"].get("inside" if inside else "outside", [])]
    pieces = [p for p, _ in clip.clip_stroke(s, polys, inside=inside)]
    for k, p in enumerate(pieces):
        p["id"] = f"{c['id']}/{k}" if len(pieces) > 1 else c["id"]
    return pieces


def _runs(P, lines):
    names = list(lines)
    lab = [names[int(np.argmin([cv.dist_to_poly(q, lines[n]) for n in names]))] for q in P]
    runs, s = [], 0
    for i in range(1, len(P) + 1):
        if i == len(P) or lab[i] != lab[s]:
            runs.append({"line": lab[s], "from": P[s].tolist(), "to": P[i - 1].tolist(), "points": i - s})
            s = i
    return runs


def _round(v):
    if isinstance(v, float):
        return round(v, 2)
    if isinstance(v, dict):
        return {k: _round(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_round(x) for x in v]
    if isinstance(v, (np.floating, np.integer)):
        return _round(float(v))
    return v
