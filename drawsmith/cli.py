"""명령 진입점 (ARCHITECTURE.md 명령 표).

실행: python3 -m drawsmith <명령> ...
아직 구현되지 않은 명령은 그 사실을 알리고 종료 코드 3으로 끝난다. (2는 인자 오류)
"""
from __future__ import annotations

import argparse
import sys

NOT_IMPLEMENTED = 3


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="drawsmith", description="Drawsmith: 헤드리스 인체 드로잉 엔진")
    sub = p.add_subparsers(dest="command", required=True, metavar="<명령>")

    s = sub.add_parser("render", help="4단계 실행 후 그림과 규칙 리포트 출력")
    s.add_argument("pose")
    s.add_argument("--body")
    s.add_argument("--view")
    s.add_argument("-o", "--out")

    s = sub.add_parser("edit", help="부위 지정 수정, 새 자세 파일 저장")
    s.add_argument("pose")
    s.add_argument("--set", action="append", metavar="경로=값", required=True)

    s = sub.add_parser("check", help="규칙 검사만 실행")
    s.add_argument("pose")

    s = sub.add_parser("trace", help="선 출처 조회")
    g = s.add_mutually_exclusive_group(required=True)
    g.add_argument("stroke_id", nargs="?", metavar="선ID")
    g.add_argument("--at", nargs=2, type=float, metavar=("X", "Y"))

    s = sub.add_parser("diff", help="차이 이미지, 바운딩 박스, 픽셀 수")
    s.add_argument("a")
    s.add_argument("b")

    s = sub.add_parser("regress", help="이미지 회귀 검사와 기준 갱신")
    s.add_argument("--update", action="store_true")
    s.add_argument("--approve", action="store_true")

    s = sub.add_parser("import-bvh", help="레퍼런스 자세 가져오기")
    s.add_argument("file")
    s.add_argument("--frame", type=int, required=True)

    s = sub.add_parser("rules", help="규칙 목록 문서 생성")
    s.add_argument("--md", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "regress":
        from drawsmith import regress
        return regress.run(update_flag=args.update, approve_flag=args.approve)
    print(f"drawsmith {args.command}: 아직 구현되지 않았습니다.", file=sys.stderr)
    return NOT_IMPLEMENTED
