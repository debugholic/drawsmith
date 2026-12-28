"""`wear`, `fit`, `tailor`, `gear` 명령 (ARCHITECTURE.md D-32, D-45, D-46, D-56). cli.py는 여기로 넘기기만 한다."""
from __future__ import annotations

import json
import sys
import time


def add_parsers(sub) -> None:
    s = sub.add_parser("wear", help="옷 파일 → 몸에 입혀 바느질까지 끝낸 옷 (D-32)")
    s.add_argument("garment", metavar="옷파일")
    s.add_argument("--on", required=True, metavar="몸파일", help="joints가 있는 몸 메시")
    s.add_argument("-o", "--out", required=True, metavar="NPZ", help="장면 파일의 garment가 읽는 파일")
    s.add_argument("--size", type=float, metavar="m", help="천을 나누는 삼각형의 크기. 살필 때는 0.014")
    s.add_argument("--over", action="append", default=[], metavar="NPZ", help="먼저 입힌 옷. 그 위에 겹쳐 입는다")
    s.add_argument("--from", dest="start", metavar="NPZ", help="다른 자세의 몸에 이미 입힌 이 옷. 살과 함께 옮긴 자리에서 천 셈을 이어 한다")
    s.add_argument("--was", metavar="몸파일", help="--from의 옷을 입혔던 몸. --on의 몸과 점이 하나씩 짝이 맞아야 한다")
    s.add_argument("--still", action="store_true", help="옮기기만 하고 천 셈은 다시 하지 않는다. 옷이 덮은 자리가 거의 움직이지 않은 자세에")
    s.add_argument("--json", action="store_true")
    s = sub.add_parser("fit", help="입힌 옷이 옷답게 지어졌는지 잰다. 하나라도 틀리면 종료 코드 1 (D-46)")
    s.add_argument("garment", metavar="옷파일")
    s.add_argument("--worn", required=True, metavar="NPZ", help="그 옷 파일을 wear로 입힌 것")
    s.add_argument("--on", required=True, metavar="몸파일")
    s.add_argument("--with", dest="checks", required=True, metavar="검사파일")
    s.add_argument("--over", action="append", default=[], metavar="NPZ", help="옷 밑에 신거나 입은 것. 살과 함께 천을 뚫고 나왔는지 본다. 여러 번 쓸 수 있다")
    s.add_argument("--mark", metavar="옷파일", help="가봉한 옷본을 쓸 곳. 입은 자리에서 앞 끝과 밑단과 덧댄 조각을 바르게 표시해 옷본에 옮긴다")
    s.add_argument("--part", type=float, default=1, metavar="0~1", help="표시한 자리까지 옮기는 몫. 거의 맞은 옷은 0.5 (기본 1)")
    s.add_argument("--json", action="store_true")
    s = sub.add_parser("tailor", help="입힌 옷을 손질한다: 늘어뜨리기, 바램, 깃, 속이 비치는 가죽 (D-45)")
    s.add_argument("worn", metavar="NPZ", help="wear로 입힌 옷")
    s.add_argument("--with", dest="steps", required=True, metavar="손질파일")
    s.add_argument("--on", metavar="몸파일", help="옷을 입은 몸. 늘어뜨리거나 깃을 달 때 적는다")
    s.add_argument("--over", action="append", default=[], metavar="NPZ", help="바짓단이 얹히는 신발처럼 옷이 닿는 다른 것")
    s.add_argument("-o", "--out", required=True, metavar="NPZ")
    s.add_argument("--json", action="store_true")
    s = sub.add_parser("gear", help="허리띠, 매단 칼, 보호대, 장화를 몸과 옷에 맞추어 짓는다 (D-56)")
    s.add_argument("gear", metavar="띠파일", help="drawsmith.gear/1")
    s.add_argument("--on", required=True, metavar="몸파일")
    s.add_argument("--over", action="append", default=[], metavar="NPZ", help="띠가 두를 옷. 여러 번 쓸 수 있다")
    s.add_argument("-o", "--out", required=True, metavar="사물파일", help="장면에 object로 놓는다")
    s.add_argument("--json", action="store_true")


def run(args) -> int:
    return {"wear": wear_, "fit": fit_, "tailor": tailor_, "gear": gear_}[args.command](args)


def fail(args, exc) -> int:
    message, where = getattr(exc, "message", f"값이 형식에 맞지 않습니다 ({type(exc).__name__}: {exc})"), getattr(exc, "where", "")
    if args.json:
        print(json.dumps({"ok": False, "command": args.command, "error": message, "where": where}, ensure_ascii=False))
    else:
        print(f"drawsmith {args.command}: {where + ': ' if where else ''}{message}", file=sys.stderr)
    return 1


def tailor_(args) -> int:
    """성공하면 0, 손질 파일이나 옷이나 몸의 잘못이면 1."""
    import numpy as np

    from drawsmith.light.engine import LightError

    from .tailor import tailor

    t0 = time.perf_counter()
    try:
        arrays, info = tailor(args.worn, args.steps, args.on, args.over)
        np.savez(args.out, **arrays)
    except (LightError, OSError, ValueError, TypeError, KeyError, IndexError) as exc:
        return fail(args, exc)
    dt = round(time.perf_counter() - t0, 2)
    if args.json:
        print(json.dumps({"ok": True, "command": "tailor", "out": args.out, **info, "seconds": dt}, ensure_ascii=False))
    else:
        for s in info["steps"]:
            print(f"{s['do']}: " + ", ".join(f"{k} {v}" for k, v in s.items() if k != "do"))
        print(f"tailor: → {args.out} ({dt}초)")
    return 0


def gear_(args) -> int:
    """지었으면 0, 띠 파일이나 몸이나 옷의 잘못이면 1."""
    from drawsmith.light.engine import LightError

    from .gear import gear

    t0 = time.perf_counter()
    try:
        d, info = gear(args.gear, args.on, args.over)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(d, f, ensure_ascii=False)
    except (LightError, OSError, ValueError, TypeError, KeyError, IndexError) as exc:
        return fail(args, exc)
    dt = round(time.perf_counter() - t0, 2)
    if args.json:
        print(json.dumps({"ok": True, "command": "gear", "out": args.out, **info, "seconds": dt}, ensure_ascii=False))
    else:
        print(f"gear: {', '.join(m['name'] for m in info['made'])} → {args.out} ({dt}초)")
    return 0


def fit_(args) -> int:
    """모두 맞으면 0, 하나라도 틀리거나 파일이 잘못되면 1."""
    from drawsmith.light.engine import LightError

    from .fit import fit

    try:
        rows = fit(args.garment, args.worn, args.on, args.checks, args.mark, args.part, args.over)
    except (LightError, OSError, ValueError, TypeError, KeyError, IndexError) as exc:
        return fail(args, exc)
    good = all(r["ok"] for r in rows)
    if args.json:
        print(json.dumps({"ok": good, "command": "fit", "checks": rows}, ensure_ascii=False))
    else:
        for r in rows:
            value = f"{r['value'] * 100:.1f} cm" if r["unit"] == "m" else f"{r['value']:.1f}{r['unit']}"
            print(f"{'맞음' if r['ok'] else '틀림'}  {r['what']} {value}" + (f"  → {r['why']}" if r.get("why") else ""))
        print(f"fit: {len(rows)}개 가운데 {sum(not r['ok'] for r in rows)}개 틀림")
    return 0 if good else 1


def wear_(args) -> int:
    """성공하면 0, 옷 파일이나 몸 파일이나 실행 환경의 잘못이면 1."""
    import numpy as np

    from drawsmith.light.engine import LightError

    from .wear import wear

    t0 = time.perf_counter()
    try:
        arrays, info = wear(args.garment, args.on, args.size, args.over, args.start, args.was, args.still)
        np.savez(args.out, **arrays)
    except (LightError, OSError, ValueError, TypeError, KeyError, IndexError) as exc:
        return fail(args, exc)
    dt = round(time.perf_counter() - t0, 2)
    if args.json:
        print(json.dumps({"ok": True, "command": "wear", "out": args.out, **info, "seconds": dt}, ensure_ascii=False))
    else:
        for w in info["warnings"]:
            print("주의:", w, file=sys.stderr)
        pull = f", 늘어남 {info['stretch'][2]}배" if "stretch" in info else ", 옮기기만 함"
        print(f"wear: 삼각형 {info['triangles']}, 실 {info['threads']}토막{pull} → {args.out} ({dt}초)")
    return 0
