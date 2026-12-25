"""`pose` 명령 (ARCHITECTURE.md D-34). cli.py는 여기로 넘기기만 한다."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path


def add_parsers(sub) -> None:
    s = sub.add_parser("pose", help="몸과 얼굴을 함께 돌리고, 얼굴 둘레가 어긋나지 않았는지 잰다 (D-34)")
    s.add_argument("bones", metavar="뼈파일")
    s.add_argument("turns", metavar="돌림파일")
    s.add_argument("--body", required=True, metavar="몸파일", help="joints가 있는 몸. 같은 이름의 npz를 함께 읽는다")
    s.add_argument("--face", metavar="얼굴파일", help="장면에 놓는 mesh 한 덩이(file, unit, marks)")
    s.add_argument("-o", "--out", required=True, metavar="이름", help="이름.json·.npz(몸), 이름.face.json·.mesh.json(얼굴)")
    s.add_argument("--json", action="store_true")


def run(args) -> int:
    """성공하면 0, 파일의 잘못이나 검사에 걸린 자세면 1. 걸리면 파일을 남기지 않는다."""
    from drawsmith.light.engine import LightError

    from .figure import pose

    t0 = time.perf_counter()
    try:
        info = pose(args.bones, args.turns, args.body, args.face, Path(args.out))
    except (LightError, OSError, ValueError, TypeError, KeyError, IndexError) as exc:
        message, where = getattr(exc, "message", f"값이 형식에 맞지 않습니다 ({type(exc).__name__}: {exc})"), getattr(exc, "where", "")
        if args.json:
            print(json.dumps({"ok": False, "command": "pose", "error": message, "where": where}, ensure_ascii=False))
        else:
            print(f"drawsmith pose: {where + ': ' if where else ''}{message}", file=sys.stderr)
        return 1
    dt = round(time.perf_counter() - t0, 2)
    if args.json:
        print(json.dumps({"ok": True, "command": "pose", "out": args.out, **info, "seconds": dt}, ensure_ascii=False))
    else:
        for w in info["warnings"]:
            print("주의:", w, file=sys.stderr)
        seen = "".join(f", 얼굴 둘레 {c['off_mm']} mm" for c in info["checks"])
        print(f"pose: 몸의 점 {info['points']}{seen} → {args.out}.json ({dt}초)")
    return 0
