"""명령 진입점 (ARCHITECTURE.md 명령 표).

실행: python3 -m drawsmith <명령> ...
종료 코드: 0 성공, 1 파일·형식 오류, 2 인자 오류, 3 아직 구현되지 않은 명령,
4 `check`에서 규칙 하나 이상이 위반(fail)이거나 측정 실패(error).
"""
from __future__ import annotations

import argparse
import json
import sys

NOT_IMPLEMENTED = 3
FAILED = 1
RULE_FAILED = 4
SKELETON_SCALE = 1.0
"""`skeleton` 기본 1H당 픽셀. 중립값이며 그림 크기에 맞는 배율은 호출자가 `--scale`로 정한다."""
SKELETON_ORIGIN = (0.0, 0.0)
"""`skeleton` 기본 목표점 픽셀 위치. 중립값이며 배치는 호출자가 `--origin`으로 정한다."""


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="drawsmith", description="Drawsmith: AI가 명령과 데이터 파일로 쓰는 헤드리스 그림 도구")
    sub = p.add_subparsers(dest="command", required=True, metavar="<명령>")

    s = sub.add_parser("new", help="빈 그림 파일 만들기")
    s.add_argument("file", metavar="그림파일")
    s.add_argument("--size", nargs=2, type=int, required=True, metavar=("W", "H"))
    s.add_argument("--paper", action="store_true", help="종이 질감 켜기")
    s.add_argument("--layer", action="append", default=[], metavar="ID",
                   help="레이어 (여러 번, 아래부터 위 순서). 'ID:hidden'이면 숨김")
    s.add_argument("--view", metavar="시점", help="그린 시점 이름 (check의 applies.views와 맞춤)")
    s.add_argument("--force", action="store_true", help="이미 있는 파일 덮어쓰기")
    s.add_argument("--json", action="store_true")

    s = sub.add_parser("stroke", help="선 넣기, 빼기")
    ss = s.add_subparsers(dest="action", required=True, metavar="<add|remove>")
    a = ss.add_parser("add", help="선 파일(선 객체 또는 목록)의 선을 넣기. '-'면 표준 입력")
    a.add_argument("file", metavar="그림파일")
    a.add_argument("strokes", metavar="선파일")
    a.add_argument("--json", action="store_true")
    a = ss.add_parser("remove", help="선 ID로 선 빼기")
    a.add_argument("file", metavar="그림파일")
    a.add_argument("ids", nargs="+", metavar="선ID")
    a.add_argument("--json", action="store_true")

    s = sub.add_parser("landmark", help="기준점")
    ss = s.add_subparsers(dest="action", required=True, metavar="<set>")
    a = ss.add_parser("set", help="기준점 넣기, 옮기기")
    a.add_argument("file", metavar="그림파일")
    a.add_argument("name", metavar="이름")
    a.add_argument("x", type=float, metavar="X")
    a.add_argument("y", type=float, metavar="Y")
    a.add_argument("--json", action="store_true")

    s = sub.add_parser("apply", help="명령 묶음 적용. 하나라도 실패하면 그림 파일은 그대로")
    s.add_argument("file", metavar="그림파일")
    s.add_argument("commands", metavar="명령파일")
    s.add_argument("--json", action="store_true")

    s = sub.add_parser("render", help="그림 파일 렌더, 소요 시간 리포트")
    s.add_argument("file", metavar="그림파일")
    s.add_argument("--layers", nargs="+", metavar="ID", help="보일 레이어 (기본: 그림 파일의 visible)")
    s.add_argument("-o", "--out", required=True, metavar="PNG")
    s.add_argument("--json", action="store_true")

    s = sub.add_parser("skeleton", help="관절 3D 위치, 화면 좌표, 깊이, 단축 비율, 픽셀 좌표")
    s.add_argument("body", metavar="골격파일")
    s.add_argument("pose", metavar="자세파일")
    s.add_argument("--view", metavar="시점", help="자세 파일 camera.view 대신 쓸 시점 (pitch·target은 파일 값 유지)")
    s.add_argument("--scale", type=float, default=SKELETON_SCALE, metavar="PX",
                   help=f"1단위(H)당 픽셀 (기본 {SKELETON_SCALE:g})")
    s.add_argument("--origin", nargs=2, type=float, default=SKELETON_ORIGIN, metavar=("X", "Y"),
                   help="카메라 목표점의 픽셀 위치 (기본 %g %g)" % SKELETON_ORIGIN)
    s.add_argument("--json", action="store_true")

    s = sub.add_parser("project", help="임의 3D 점 투영")
    s.add_argument("points", metavar="점파일")
    s.add_argument("--view", required=True, metavar="시점")
    s.add_argument("--json", action="store_true")

    s = sub.add_parser("shape", help="중심선 + 굵기 표 → 윤곽 폴리곤")
    s.add_argument("spec", metavar="도형파일")
    s.add_argument("--json", action="store_true")

    s = sub.add_parser("clip", help="폴리곤 클리핑")
    s.add_argument("lines", metavar="선파일")
    g = s.add_mutually_exclusive_group(required=True)
    g.add_argument("--inside", nargs="+", metavar="폴리곤파일")
    g.add_argument("--outside", nargs="+", metavar="폴리곤파일")
    s.add_argument("--json", action="store_true")

    s = sub.add_parser("erase", help="선 지우기(ID, 접두어), 지우개 획 넣기")
    s.add_argument("file", metavar="그림파일")
    g = s.add_mutually_exclusive_group(required=True)
    g.add_argument("--stroke", nargs="+", metavar="ID", help="선·지우개 획 ID로 빼기")
    g.add_argument("--prefix", metavar="접두어", help="ID가 이 접두어로 시작하는 선·지우개 획 빼기")
    g.add_argument("--path", metavar="획파일", help="지우개 획 파일(객체 또는 목록)의 획 넣기. '-'면 표준 입력")
    s.add_argument("--json", action="store_true")

    s = sub.add_parser("measure", help="측정식 평가")
    s.add_argument("file", metavar="그림파일")
    s.add_argument("expr", metavar="측정식", help="'{'로 시작하면 JSON, '-'면 표준 입력, 나머지는 파일 경로")
    s.add_argument("--json", action="store_true")

    s = sub.add_parser("check", help="규칙 파일 평가. 위반·측정 실패가 있으면 종료 코드 4")
    s.add_argument("file", metavar="그림파일")
    s.add_argument("rules", metavar="규칙파일·폴더")
    s.add_argument("--view", metavar="시점", help="그림 파일 view 대신 쓸 시점")
    s.add_argument("--json", action="store_true")

    s = sub.add_parser("trace", help="선 출처 조회")
    s.add_argument("file", metavar="그림파일")
    g = s.add_mutually_exclusive_group(required=True)
    g.add_argument("stroke_id", nargs="?", metavar="선ID")
    g.add_argument("--at", nargs=2, type=float, metavar=("X", "Y"))
    s.add_argument("--json", action="store_true")

    s = sub.add_parser("diff", help="차이 이미지, 바운딩 박스, 픽셀 수")
    s.add_argument("a")
    s.add_argument("b")

    s = sub.add_parser("regress", help="이미지 회귀 검사와 기준 갱신")
    s.add_argument("folder", nargs="?", metavar="그림폴더",
                   help="`<이름>.drawing.json`이 있는 폴더. 빼면 고정 선 묶음")
    s.add_argument("--baselines", metavar="기준폴더", help="기준 이미지 폴더. 빼면 그림 폴더")
    s.add_argument("--candidates", metavar="후보폴더", help="--update 후보와 차이 이미지를 둘 폴더")
    s.add_argument("--update", action="store_true")
    s.add_argument("--approve", action="store_true")

    s = sub.add_parser("import-bvh", help="레퍼런스 자세 가져오기")
    s.add_argument("file")
    s.add_argument("--frame", type=int, required=True)
    s.add_argument("--map", required=True, metavar="대응파일")

    s = sub.add_parser("sheet", help="시트 배치")
    s.add_argument("files", nargs="+", metavar="그림파일")
    s.add_argument("-o", "--out", required=True, metavar="PNG")
    return p


DRAWING_COMMANDS = ("new", "stroke", "landmark", "apply", "erase")
DIGITS = 6
"""계산 명령 JSON의 3D·화면 좌표, 깊이, 단축 비율 소수 자릿수 (D-06)."""


def _run_skeleton(args) -> int:
    """골격 계산과 투영. 성공하면 0, 골격·자세 파일·카메라 오류면 1. 파일을 쓰지 않는다."""
    import numpy as np

    from drawsmith.core.quant import quantize
    from drawsmith.geometry.camera import Camera
    from drawsmith.io.files import load_pose, load_skeleton
    from drawsmith.skeleton.schema import SkeletonError
    from drawsmith.skeleton.solve import solve

    try:
        sk = load_skeleton(args.body)
        pose = load_pose(args.pose, sk)
        spec = dict(pose.camera or {})
        if args.view is not None:
            spec["view"] = args.view
        try:
            camera = Camera.from_spec(spec)
        except ValueError as exc:
            raise SkeletonError(str(exc), "--view" if args.view is not None else "camera") from None
        try:
            px, _ = camera.to_pixels(np.zeros(3), args.scale, args.origin)
        except ValueError as exc:
            raise SkeletonError(str(exc), "--scale") from None
        solved = solve(sk, pose)
    except SkeletonError as exc:
        if args.json:
            print(json.dumps({"ok": False, "command": "skeleton", "error": exc.message, "where": exc.where},
                             ensure_ascii=False))
        else:
            print(f"drawsmith skeleton: {exc}", file=sys.stderr)
        return FAILED

    r = lambda a: np.round(np.asarray(a, dtype=float), DIGITS).tolist()
    P = solved.positions
    uv, depth = camera.project(P)
    pixels, _ = camera.to_pixels(P, args.scale, args.origin)
    pixels = quantize(pixels)
    joints = [{"name": n, "position": r(P[i]), "screen": r(uv[i]), "depth": r(depth[i]),
               "pixel": pixels[i].tolist()} for i, n in enumerate(sk.names)]
    bones = []
    for i, p in enumerate(sk.parents):
        if p >= 0:
            bones.append({"from": sk.names[p], "to": sk.names[i],
                          "length": r(np.linalg.norm(P[i] - P[p])),
                          "foreshortening": r(camera.foreshortening(P[p], P[i]))})
    ik = {name: {"target": r(v["target"]), "distance": r(v["distance"])} for name, v in solved.ik.items()}
    view = {"view": spec.get("view", "front"), "yaw": camera.yaw, "pitch": camera.pitch,
            "target": list(camera.target), "scale": args.scale, "origin": list(args.origin)}
    warnings = list(solved.warnings)
    if args.json:
        print(json.dumps({"ok": True, "command": "skeleton", "camera": view, "joints": joints, "bones": bones,
                          "ik": ik, "warnings": warnings}, ensure_ascii=False))
    else:
        for msg in warnings:
            print(f"drawsmith skeleton: 경고: {msg}", file=sys.stderr)
        print(f"skeleton: 관절 {len(joints)}개, 뼈 {len(bones)}개, 시점 {view['view']} "
              f"(yaw {camera.yaw:g}, pitch {camera.pitch:g}), IK {len(ik)}개, 경고 {len(warnings)}개")
        for j in joints:
            print(f"  {j['name']}: 픽셀 {j['pixel'][0]:g}, {j['pixel'][1]:g}  깊이 {j['depth']:g}")
    return 0


def _run_drawing(args) -> int:
    """그림 파일 명령. 성공하면 0, 그림 파일·명령 오류면 1 (그림 파일은 그대로)."""
    from drawsmith.drawing import document, edit
    from drawsmith.drawing.document import DrawingError
    from drawsmith.io import batch

    name = args.command + (f" {args.action}" if getattr(args, "action", None) else "")
    try:
        if args.command == "new":
            result = _new(args, document, edit)
        elif args.command == "apply":
            result = batch.apply_file(args.file, args.commands)
        else:
            doc = document.load(args.file)
            if args.command == "stroke" and args.action == "add":
                result = edit.add_strokes(doc, _read_json(args.strokes, DrawingError), "strokes")
            elif args.command == "stroke":
                result = edit.remove_strokes(doc, args.ids, "ids")
            elif args.command == "erase" and args.path is not None:
                result = edit.add_erasers(doc, _read_json(args.path, DrawingError, "획 파일"), "erasers")
            elif args.command == "erase" and args.prefix is not None:
                result = edit.erase_items(doc, prefix=args.prefix)
            elif args.command == "erase":
                result = edit.erase_items(doc, ids=args.stroke)
            else:
                result = edit.set_landmark(doc, args.name, [args.x, args.y])
            document.save(doc, args.file)
    except DrawingError as exc:
        if args.json:
            print(json.dumps({"ok": False, "command": name, "error": exc.message, "where": exc.where},
                             ensure_ascii=False))
        else:
            print(f"drawsmith {name}: {exc}", file=sys.stderr)
        return FAILED
    if args.json:
        print(json.dumps({"ok": True, "command": name, **result.to_json()}, ensure_ascii=False))
    else:
        bbox = "없음" if result.bbox is None else ", ".join(f"{v:g}" for v in result.bbox)
        print(f"{name}: {len(result.changed)}개 바뀜 ({', '.join(result.changed)}), 범위 {bbox}")
    return 0


def _run_render(args) -> int:
    """그림 파일 렌더. 성공하면 0, 그림 파일·브러시·레이어 오류면 1 (PNG는 쓰지 않음)."""
    import time

    from drawsmith.drawing import document
    from drawsmith.drawing.document import DrawingError
    from drawsmith.render import compose

    start = time.perf_counter()
    try:
        t = time.perf_counter()
        doc = document.load(args.file)
        load_s = time.perf_counter() - t
        result = compose.render(doc, args.layers)
    except DrawingError as exc:
        if args.json:
            print(json.dumps({"ok": False, "command": "render", "error": exc.message, "where": exc.where},
                             ensure_ascii=False))
        else:
            print(f"drawsmith render: {exc}", file=sys.stderr)
        return FAILED
    t = time.perf_counter()
    compose.save(result.image, args.out)
    save_s = time.perf_counter() - t
    timings = {"load": load_s, **result.timings, "save": save_s, "total": time.perf_counter() - start}
    h, w = result.ink.shape
    if args.json:
        print(json.dumps({"ok": True, "command": "render", "out": args.out, "size": [w, h],
                          "layers": result.layers, "strokes": result.strokes, "passes": result.passes,
                          "erasers": result.erasers,
                          "labels": len(doc["labels"]), "pixels_sha256": compose.image_digest(result.image),
                          "seconds": {k: round(v, 4) for k, v in timings.items()},
                          "warnings": result.warnings}, ensure_ascii=False))
    else:
        for msg in result.warnings:
            print(f"drawsmith render: 경고: {msg}", file=sys.stderr)
        parts = ", ".join(f"{k} {v:.3f}" for k, v in timings.items() if k != "total")
        print(f"render: {args.out} {w}×{h}, 레이어 {', '.join(result.layers) or '없음'}, "
              f"선 {result.strokes}개 (패스 {result.passes}), 지우개 획 {result.erasers}개, {timings['total']:.3f}초 ({parts})")
    return 0


def _run_geometry(args) -> int:
    """도형·클리핑 계산. 성공하면 0, 입력 파일 오류면 1. 파일을 쓰지 않는다."""
    from drawsmith.geometry import clip, shape2d
    from drawsmith.geometry.shape2d import GeometryError

    try:
        if args.command == "shape":
            data = _read_json(args.spec, GeometryError, "도형 파일")
            found = shape2d.outlines(shape2d.parse_shape_file(data))
            warnings = [w for o in found for w in o.warnings]
            result = {"format": clip.POLYGONS_FORMAT, "polygons": [o.to_json() for o in found]}
            summary = f"shape: 폴리곤 {len(found)}개 (" + ", ".join(f"{o.id} 점 {len(o.points)}개" for o in found) + ")"
        else:
            strokes = _read_json(args.lines, GeometryError, "선 파일")
            if isinstance(strokes, dict):
                strokes = [strokes]
            if not (isinstance(strokes, list) and strokes):
                raise GeometryError("선 객체 또는 선 목록(1개 이상)이어야 합니다.", "strokes")
            for i, s in enumerate(strokes):
                clip.check_stroke(s, f"strokes[{i}]")
            inside = args.inside is not None
            polys = []
            for path in args.inside or args.outside:
                polys += [pts for _, pts in clip.read_polygons(_read_json(path, GeometryError, "폴리곤 파일"),
                                                               path)]
            pieces, spans = [], []
            for s in strokes:
                for piece, span in clip.clip_stroke(s, polys, inside=inside):
                    pieces.append(piece)
                    spans.append({"id": piece["id"], "from": s["id"], "range": span})
            warnings = []
            result = {"mode": "inside" if inside else "outside", "strokes": pieces, "pieces": spans}
            summary = (f"clip: 선 {len(strokes)}개 → 조각 {len(pieces)}개 "
                       f"({'안' if inside else '밖'}, 폴리곤 {len(polys)}개)")
    except GeometryError as exc:
        if args.json:
            print(json.dumps({"ok": False, "command": args.command, "error": exc.message, "where": exc.where},
                             ensure_ascii=False))
        else:
            print(f"drawsmith {args.command}: {exc}", file=sys.stderr)
        return FAILED
    if args.json:
        print(json.dumps({"ok": True, "command": args.command, **result, "warnings": warnings},
                         ensure_ascii=False))
    else:
        for msg in warnings:
            print(f"drawsmith {args.command}: 경고: {msg}", file=sys.stderr)
        print(summary)
    return 0


def _run_check(args) -> int:
    """measure·check. 그림 파일·측정식·규칙 파일 오류면 1. check는 위반·측정 실패가 있으면 4."""
    from drawsmith.check import report
    from drawsmith.check.expr import MeasureError, evaluate
    from drawsmith.check.rules import RuleError, check, load_rules
    from drawsmith.drawing import document
    from drawsmith.drawing.document import DrawingError
    from drawsmith.geometry.camera import VIEWS

    try:
        doc = document.load(args.file)
        if args.command == "measure":
            text = args.expr.lstrip()
            expr = json.loads(text) if text.startswith("{") else _read_json(args.expr, MeasureError, "측정식 파일")
            value, evidence = evaluate(doc, expr)
        else:
            if args.view is not None and args.view not in VIEWS:
                raise RuleError(f"모르는 시점입니다: {args.view!r}. 가능한 값: {', '.join(VIEWS)}", "--view")
            rules = load_rules(args.rules)
            results, warnings = check(doc, rules, view=args.view)
    except json.JSONDecodeError as exc:
        return _fail(args, f"JSON이 아닙니다: {exc.msg} (줄 {exc.lineno}, 칸 {exc.colno})", "expr")
    except (DrawingError, MeasureError, RuleError) as exc:
        return _fail(args, exc.message, exc.where)

    if args.command == "measure":
        if args.json:
            print(json.dumps({"ok": True, "command": "measure", "kind": value.kind, "value": value.to_json(),
                              "evidence": evidence.to_json()}, ensure_ascii=False))
        else:
            print(f"measure: {value.kind} {json.dumps(value.to_json(), ensure_ascii=False)}")
        return 0

    counts = report.summary(results)
    view = args.view if args.view is not None else doc.get("view")
    if args.json:
        print(json.dumps({"ok": True, "command": "check", "view": view, "summary": counts,
                          "results": [r.to_json() for r in results], "warnings": warnings}, ensure_ascii=False))
    else:
        for msg in warnings:
            print(f"drawsmith check: 경고: {msg}", file=sys.stderr)
        print(f"check: 규칙 {len(results)}개, " + ", ".join(
            f"{report.STATUS_LABEL[k]} {v}" for k, v in counts.items()) + f" (시점 {view or '없음'})")
        for r in results:
            print(f"  {report.label(r)}")
    return RULE_FAILED if counts["fail"] or counts["error"] else 0


def _run_trace(args) -> int:
    """출처 조회. 그림 파일 오류, 없는 ID, 캔버스 밖 좌표면 1."""
    from drawsmith.drawing import document
    from drawsmith.drawing.document import DrawingError
    from drawsmith.render import trace

    try:
        doc = document.load(args.file)
        if args.at is not None:
            result = trace.trace_at(doc, args.at[0], args.at[1])
        else:
            result = trace.trace_id(doc, args.stroke_id)
    except DrawingError as exc:
        return _fail(args, exc.message, exc.where)
    if args.json:
        print(json.dumps({"ok": True, "command": "trace", **result}, ensure_ascii=False))
        return 0
    if args.at is not None:
        x, y = result["pixel"]
        print(f"trace: 픽셀 {x}, {y}, 잉크 {result['ink']:.4f}, 선 {len(result['strokes'])}개")
        for r in result["strokes"]:
            erased = f", 지운 획 {', '.join(r['erased_by'])}" if r["erased_by"] else ""
            print(f"  {r['id']} (레이어 {r['layer']}, 순서 {r['order']}): 잉크 {r['ink']:.4f}{erased}  "
                  f"출처 {_source_text(r['source'])}")
        return 0
    if result["kind"] == "stroke":
        print(f"trace: 선 {result['id']}, 레이어 {result['layer']}"
              f"{'' if result['visible'] else ' (숨김)'}, 순서 {result['order']}")
        print(f"  출처 {_source_text(result['source'])}")
        hits = result["erasers"]
        print(f"  덮은 지우개 획 {len(hits)}개" + "".join(
            f"\n    {e['id']} (순서 {e['order']}, 세기 {e['strength']:g}, 겹친 픽셀 {e['pixels']}): "
            f"출처 {_source_text(e['source'])}" for e in hits))
    else:
        print(f"trace: 지우개 획 {result['id']}, 레이어 {', '.join(result['layers'])}, 순서 {result['order']}, "
              f"세기 {result['strength']:g}")
        print(f"  출처 {_source_text(result['source'])}")
        hits = result["strokes"]
        print(f"  덮은 선 {len(hits)}개" + "".join(
            f"\n    {s['id']} (레이어 {s['layer']}, 순서 {s['order']}, 겹친 픽셀 {s['pixels']})" for s in hits))
    return 0


def _source_text(source) -> str:
    return "없음" if source is None else json.dumps(source, ensure_ascii=False)


def _fail(args, message: str, where: str) -> int:
    if args.json:
        print(json.dumps({"ok": False, "command": args.command, "error": message, "where": where},
                         ensure_ascii=False))
    else:
        print(f"drawsmith {args.command}: {where + ': ' if where else ''}{message}", file=sys.stderr)
    return FAILED


def _new(args, document, edit):
    from pathlib import Path
    from drawsmith.drawing.document import DrawingError

    if Path(args.file).exists() and not args.force:
        raise DrawingError(f"파일이 이미 있습니다: {args.file} (덮어쓰려면 --force)")
    layers = []
    for spec in args.layer:
        lid, _, flag = spec.partition(":")
        if flag not in ("", "hidden"):
            raise DrawingError(f"레이어는 'ID' 또는 'ID:hidden'이어야 합니다: {spec!r}", "--layer")
        layers.append((lid, flag != "hidden"))
    try:
        doc = document.new_drawing(args.size[0], args.size[1], paper=args.paper, layers=layers, view=args.view)
    except DrawingError as exc:
        if exc.where.startswith("canvas."):
            raise DrawingError(exc.message, "--size") from None
        if exc.where == "view":
            raise DrawingError(exc.message, "--view") from None
        raise
    document.save(doc, args.file)
    return edit.EditResult([lid for lid, _ in layers], None)


def _read_json(path: str, error, kind: str = "선 파일"):
    try:
        text = sys.stdin.read() if path == "-" else open(path, encoding="utf-8").read()
    except FileNotFoundError:
        raise error(f"{kind}이 없습니다: {path}") from None
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise error(f"JSON이 아닙니다: {exc.msg} (줄 {exc.lineno}, 칸 {exc.colno})") from None


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command in DRAWING_COMMANDS:
        return _run_drawing(args)
    if args.command == "render":
        return _run_render(args)
    if args.command == "skeleton":
        return _run_skeleton(args)
    if args.command in ("shape", "clip"):
        return _run_geometry(args)
    if args.command in ("measure", "check"):
        return _run_check(args)
    if args.command == "trace":
        return _run_trace(args)
    if args.command == "regress":
        from drawsmith import regress
        return regress.run(update_flag=args.update, approve_flag=args.approve, folder=args.folder,
                           baselines=args.baselines, candidates=args.candidates)
    print(f"drawsmith {args.command}: 아직 구현되지 않았습니다.", file=sys.stderr)
    return NOT_IMPLEMENTED
