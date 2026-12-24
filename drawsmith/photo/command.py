"""`photo` 명령 묶음 (ARCHITECTURE.md D-33). cli.py는 여기로 넘기기만 한다."""
from __future__ import annotations

import json
import sys
import time


def add_parsers(sub) -> None:
    group = sub.add_parser("photo", help="사진에서 재고, 모델을 맞추고, 어긋남을 검사 (D-33)").add_subparsers(dest="photo_command", required=True)
    s = group.add_parser("look", help="사진을 잘라 키우고 원본 화소 눈금을 얹기")
    s.add_argument("photo", metavar="사진")
    s.add_argument("--box", nargs=4, type=float, metavar=("X0", "Y0", "X1", "Y1"))
    s.add_argument("--size", type=int, default=1400, metavar="PX")
    s.add_argument("--sight", metavar="잰파일", help="잰 선을 겹쳐 보기. 못 믿을 자리는 빨갛게 나온다")
    s.add_argument("-o", "--out", required=True, metavar="그림")
    s.add_argument("--json", action="store_true")
    s = group.add_parser("measure", help="대강 그은 선 → 사진의 경계에 붙은 선")
    s.add_argument("plan", metavar="재기계획")
    s.add_argument("-o", "--out", required=True, metavar="잰파일")
    s.add_argument("--json", action="store_true")
    s = group.add_parser("fit", help="모델을 잰 선과 점에 단계대로 맞추기")
    s.add_argument("plan", metavar="맞추기계획")
    s.add_argument("-o", "--out", required=True, metavar="NPZ")
    s.add_argument("--json", action="store_true")
    s = group.add_parser("check", help="맞춘 결과의 어긋남 표와 여러 쪽에서 본 그림. 어긋난 것이 있으면 종료 코드 4")
    s.add_argument("plan", metavar="맞추기계획")
    s.add_argument("fitted", metavar="NPZ")
    s.add_argument("-o", "--out", metavar="그림")
    s.add_argument("--json", action="store_true")


def _work(args) -> dict:
    if args.photo_command == "look":
        from .look import look
        return look(args.photo, args.out, args.box, args.size, args.sight)
    if args.photo_command == "measure":
        from .sight import measure
        got = measure(args.plan)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(got, f, ensure_ascii=False)
        return {"lines": {k: {"moved": v["moved"], "sure": round(sum(v["sure"]) / len(v["sure"]), 2)} for k, v in got["lines"].items()},
                "points": len(got["points"]), "warnings": got["warnings"]}
    if args.photo_command == "fit":
        import numpy as np

        from .fit import fit
        arrays, info = fit(args.plan)
        np.savez(args.out, **arrays)
        return info
    from .check import check
    return check(args.plan, args.fitted, args.out)


def run(args) -> int:
    """성공하면 0, 검사에서 어긋난 것이 있으면 4, 입력이나 실행 환경의 잘못이면 1."""
    from drawsmith.light.engine import LightError

    from .files import PhotoError
    name, t0 = f"photo {args.photo_command}", time.perf_counter()
    try:
        info = _work(args)
    except (PhotoError, LightError, OSError, ValueError, TypeError, KeyError, IndexError) as exc:
        message, where = getattr(exc, "message", f"값이 형식에 맞지 않습니다 ({type(exc).__name__}: {exc})"), getattr(exc, "where", "")
        if args.json:
            print(json.dumps({"ok": False, "command": name, "error": message, "where": where}, ensure_ascii=False))
        else:
            print(f"drawsmith {name}: {where + ': ' if where else ''}{message}", file=sys.stderr)
        return 1
    dt = round(time.perf_counter() - t0, 2)
    code = 4 if info.get("failed") else 0
    if args.json:
        print(json.dumps({"ok": code == 0, "command": name, "out": args.out, **info, "seconds": dt}, ensure_ascii=False))
        return code
    for w in info.get("warnings", []):
        print("주의:", w, file=sys.stderr)
    for r in info.get("results", []):
        got = "보이지 않음" if r["mean"] is None else f"평균 {r['mean']} px, 큰 곳 {r['worst']} px (기준 {r['limit']})"
        print(f"{'통과  ' if r['ok'] else '어긋남'} {r['name']}: {got}{'' if r['used'] else ', 맞출 때 안 씀'}{', 짐작한 선' if r['guess'] else ''}")
    for r in info.get("steps", []):
        print(f"{r['step']}: 어긋남 {r['before']} → {r['after']}")
    print(f"{name}: {dt}초" + (f" → {args.out}" if args.out else ""))
    return code
