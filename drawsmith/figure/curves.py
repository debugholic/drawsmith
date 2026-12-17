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
  "light"의 바깥쪽: 닫힌 선은 감김 방향, "cut" 조각은 부모 닫힌 선 기준, chain·bridge는 닿는 닫힌 선(join 또는 on) 안팎으로
  정하고 (정할 수 없으면 선 자체 감김), 그 밖의 열린 선은 선 자체 감김.
  "brush", "source"(메모·근거), "clip": {"outside": [선...]} 또는 {"inside": [...]}
측정 (자동): length, corner_deg, crowd_deg, shelf_px, concave_px, reversals, fair_shift,
  join(이음 꺾임: "join": 선 또는 chain·bridge의 "on"), "label": [선...] 이면 가까운 선 이름 구간,
  `curve --corners DEG`면 꺾임이 DEG 이상인 자리 corners: [{x, y, deg}]
끝 종류 (선택, 열린 선): "ends": [앞, 뒤], 끝마다 "join" | "T" | "overlap" | "open" 또는 {"type": 종류, "on": 선}
  join: 다른 선과 한 흐름으로 이어지는 끝. join_deg를 잰다 (닿는 선은 "on" 또는 항목의 join/on).
  T·overlap: 다른 선에 닿아 끝나거나 그 뒤로 숨는 끝. "on"을 주면 그 선까지 거리 end_gap_px와
  닫힌 선 안쪽인지 end_inside를 잰다. open: 아무 데도 닿지 않는 끝.
  join이 아닌 끝은 "end_px"(호 길이 px, 필수) 안의 꺾임을 corner_deg·crowd_deg에서 빼고
  end_corner_deg [앞, 뒤]로 따로 낸다. ends가 있으면 join_deg·end_gap_px·end_inside도 [앞, 뒤]이고 재지 않은 끝은 null.
  `--corners`의 열린 선 자리에는 가까운 끝까지 호 길이 from_end(px)가 붙는다.
시도 목록 (선택): "try"   `curve --tries`면 조합마다 탐색 선 `explore/<id>/<값>`을 그 항목 바로 앞에 만들어 측정한다.
  bridge 항목: {"near": [점...], "half": [...], "bulge": [...], "sigma": [...]}
  line 항목: {"from": [점...], "to": [점...], "fair": [...]}  (from·to는 cut의 앞·뒤 점, cut이 있을 때만)
  값을 안 준 키는 항목 값 그대로. 원래 항목은 그대로 평가한다. 플래그가 없으면 "try"는 무시한다.
  고르기는 부르는 쪽 몫이다. 탐색 선의 source.try에 그 조합 값이 있다.
금지 (선택, 최상위): "bans": {"corner_deg": 15, "crowd_deg": 35, "shelf_px": 8, "join_deg": 10, "end_gap_px": 2}
  `curve --tries`면 try가 있는 항목마다 탐색 선이 모든 금지 값 미만인지 보고, 하나도 없으면 warnings에 알린다.
  한계값은 파일을 쓰는 쪽이 정한다. 도구에는 기본값이 없다. 목록 값(join_deg, end_gap_px)은 null을 빼고 큰 값으로 본다.
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np

from drawsmith.figure import curve as cv
from drawsmith.geometry import clip

FORMAT = "drawsmith.curves/1"
SHAPES = ("chain", "bridge", "line", "splice")
KEYS = set(SHAPES) | {"id", "layer", "cut", "longer", "fair", "smooth", "step", "emit", "width", "alpha", "light",
                      "brush", "source", "clip", "join", "label", "closed", "note", "try", "ends", "end_px"}
TRY_KEYS = {"near": "n", "half": "h", "bulge": "b", "sigma": "s", "from": "a", "to": "z", "fair": "f"}
TRY_FOR = {"bridge": ("near", "half", "bulge", "sigma"), "line": ("from", "to", "fair")}
TRY_DROP = ("try", "emit", "source", "layer", "light")
BAN_KEYS = ("corner_deg", "crowd_deg", "shelf_px", "join_deg", "end_gap_px")
END_TYPES = ("join", "T", "overlap", "open")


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
    from drawsmith.geometry.shape2d import GeometryError

    out, cache = {}, {}
    for name, ref in refs.items():
        path, _, pid = str(ref).partition("#")
        p = (base / path) if not Path(path).is_absolute() else Path(path)
        if p not in cache:
            try:
                cache[p] = {i: (q, c) for i, q, c in clip.read_items(_read(p, "폴리곤 파일"), str(p))}
            except GeometryError as exc:
                raise CurveError(exc.message, f"lines.{name}") from None
        polys = cache[p]
        if not pid:
            if len(polys) != 1:
                raise CurveError(f"폴리곤이 여러 개라 '#ID'가 필요합니다 ({', '.join(polys)})", f"lines.{name}")
            pid = next(iter(polys))
        if pid not in polys:
            raise CurveError(f"폴리곤 ID가 없습니다: {pid!r}", f"lines.{name}")
        pts, closed = polys[pid]
        out[name] = {"points": pts, "closed": closed, "side": cv.closed_side(pts) if closed else None}
    return out


def _tag(vals: dict) -> str:
    """조합 값 → ID 조각. 예: {"half": 40, "bulge": 0.1} → "h40_b0.1", near [978, 1218] → "n978,1218"."""
    def text(v):
        if isinstance(v, list):
            return ",".join(text(x) for x in v)
        return v if isinstance(v, str) else f"{float(v):g}"
    return "_".join(TRY_KEYS[k] + text(v) for k, v in vals.items())


def expand_tries(items: list) -> list:
    """bridge·line 항목의 "try" 조합마다 탐색 항목을 그 항목 바로 앞에 넣은 목록. 원래 항목은 그대로 둔다."""
    out = []
    for i, c in enumerate(items):
        w = f"curves[{i}].try"
        t = c.get("try") if isinstance(c, dict) else None
        if t is not None:
            kind = next((k for k in TRY_FOR if k in c), None)
            if kind is None or (kind == "bridge" and not isinstance(c["bridge"], dict)):
                raise CurveError("try는 bridge 항목이나 line 항목에만 씁니다.", w)
            allowed = TRY_FOR[kind]
            if not isinstance(t, dict) or not t:
                raise CurveError(f"try는 {', '.join(allowed)} 중 키가 있는 객체여야 합니다.", w)
            bad = set(t) - set(allowed)
            if bad:
                raise CurveError(f"모르는 키입니다: {', '.join(sorted(bad))} ({kind} 항목에 가능: {', '.join(allowed)})", w)
            if kind == "line" and ({"from", "to"} & set(t)) and "cut" not in c:
                raise CurveError("from·to 시도는 cut이 있는 line 항목에만 씁니다.", w)
            keys = [k for k in allowed if k in t]
            for k in keys:
                if not isinstance(t[k], list) or not t[k]:
                    raise CurveError("값 목록은 비어 있지 않은 배열이어야 합니다.", f"{w}.{k}")
            for combo in itertools.product(*(t[k] for k in keys)):
                vals = dict(zip(keys, combo))
                e = {k: v for k, v in c.items() if k not in TRY_DROP}
                e["id"] = f"explore/{c['id']}/{_tag(vals)}"
                if kind == "bridge":
                    e["bridge"] = {**c["bridge"], **vals}
                else:
                    if "cut" in c:
                        e["cut"] = [vals.get("from", c["cut"][0]), vals.get("to", c["cut"][1])]
                    if "fair" in vals:
                        e["fair"] = vals["fair"]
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
    """리포트 r의 측정값이 모든 금지 한계 미만인가. 리포트에 없는 값(열린 선이 아니라 join_deg 없음,
    겹침 끝이라 null 등)은 건너뛴다."""
    for k, lim in bans.items():
        v = r.get(k)
        if isinstance(v, list):
            v = max((x for x in v if x is not None), default=None)
        if v is None:
            continue
        if v >= lim:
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
    tries가 참이면 bridge·line 항목의 "try" 조합을 탐색 선으로 펼친다 (expand_tries)."""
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
        elif side is None and kind in ("chain", "bridge") and join_on in named and named[join_on]["closed"]:
            side = cv.side_near(named[join_on]["points"], P)   # 닿는 닫힌 선 기준 바깥 (오목한 선에서 감김이 거꾸로라서)
        named[c["id"]] = {"points": P, "closed": closed, "side": side}
        if made is not None:
            made[c["id"]] = named[c["id"]]

        ends = _ends(c, closed, w)
        loop = np.vstack([P, P[:1]]) if closed else P
        skip = None
        if ends:
            px = float(c.get("end_px", 0.0))
            skip = tuple(px if e["type"] != "join" else 0.0 for e in ends)
        m = cv.bend(loop, scale, step, skip=skip)
        r = {"id": c["id"], "length": cv.length(loop), **m, "reversals": cv.reversals(loop, step)}
        if raw is not None:
            r["fair_shift"] = cv.shift(raw, P)
        if ends:
            r["ends"] = [e["type"] for e in ends]
            jd = []
            for k, e in enumerate(ends):
                base = e.get("on") or join_on
                if e["type"] != "join" or not base:
                    jd.append(None)
                    continue
                jd.append(cv.join_deg(P, line(base, f"{w}.ends[{k}].on")["points"])[k])
            if any(v is not None for v in jd):
                r["join_deg"] = jd
            gaps, inside = [], []
            for k, e in enumerate(ends):
                base = e.get("on") or (join_on if e["type"] == "join" else None)
                if e["type"] == "open" or not base:
                    gaps.append(None)
                    inside.append(None)
                    continue
                L = line(base, f"{w}.ends[{k}].on")
                q = P[-1 if k else 0]
                gaps.append(cv.dist_to_poly(q, L["points"], closed=L["closed"]))
                inside.append(bool(clip.contains(L["points"], q[None])[0]) if L["closed"] else None)
            if any(v is not None for v in gaps):
                r["end_gap_px"] = gaps
                r["end_inside"] = inside
        elif join_on and not closed:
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
    inside = "inside" in c["clip"]
    polys = [line(n, w + ".clip")["points"] for n in c["clip"].get("inside" if inside else "outside", [])]
    pieces = [p for p, _ in clip.clip_stroke(s, polys, inside=inside)]
    for k, p in enumerate(pieces):
        p["id"] = f"{c['id']}/{k}" if len(pieces) > 1 else c["id"]
    return pieces


def _ends(c: dict, closed: bool, w: str) -> list | None:
    """"ends": [앞, 뒤]. 끝마다 종류 문자열 또는 {"type": 종류, "on": 선}. → [{"type", "on"?}, ...] 또는 None."""
    if "ends" not in c:
        if "end_px" in c:
            raise CurveError("end_px는 ends가 있을 때만 씁니다.", w + ".end_px")
        return None
    if closed:
        raise CurveError("ends는 열린 선 전용입니다.", w + ".ends")
    e = c["ends"]
    if not isinstance(e, list) or len(e) != 2:
        raise CurveError("ends는 [앞 끝, 뒤 끝] 두 개여야 합니다.", w + ".ends")
    out = []
    for k, x in enumerate(e):
        x = {"type": x} if isinstance(x, str) else x
        if not isinstance(x, dict) or x.get("type") not in END_TYPES or set(x) - {"type", "on"}:
            raise CurveError(f"끝은 {', '.join(END_TYPES)} 중 하나이거나 {{\"type\": 종류, \"on\": 선}}이어야 합니다.",
                             f"{w}.ends[{k}]")
        if x["type"] == "open" and "on" in x:
            raise CurveError("open 끝은 닿는 선이 없습니다.", f"{w}.ends[{k}].on")
        out.append(x)
    if any(x["type"] != "join" for x in out) and "end_px" not in c:
        raise CurveError("join이 아닌 끝이 있으면 end_px(끝에서 측정에서 뺄 호 길이 px)를 적어야 합니다. "
                         "도구에 기본값은 없습니다.", w + ".end_px")
    if "end_px" in c and (isinstance(c["end_px"], bool) or not isinstance(c["end_px"], (int, float))
                          or c["end_px"] < 0):
        raise CurveError("end_px는 0 이상 숫자여야 합니다.", w + ".end_px")
    return out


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
