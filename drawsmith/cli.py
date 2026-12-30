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
    s.add_argument("--fit", nargs=2, type=int, metavar=("W", "H"),
                   help="인물을 W×H 종이 가운데 두는 origin을 계산 (--origin 무시, 인물이 크면 종이를 늘림)")
    s.add_argument("--pad", type=float, default=0.75, metavar="H", help="--fit 여백 (기본 0.75H)")
    s.add_argument("--style", metavar="화풍파일", help="화풍 파일의 체형 변형(body)을 적용 (D-20)")
    s.add_argument("-o", "--out", metavar="JSON", help="--json 결과를 파일로도 저장 (curve의 joints로 씀)")
    s.add_argument("--json", action="store_true")

    s = sub.add_parser("mass", help="덩어리 파일 → 덩어리·그룹 바깥선 폴리곤 파일")
    s.add_argument("body", metavar="체형파일")
    s.add_argument("pose", metavar="자세파일")
    s.add_argument("spec", metavar="덩어리파일")
    s.add_argument("--view", metavar="시점")
    s.add_argument("--scale", type=float, default=SKELETON_SCALE, metavar="PX")
    s.add_argument("--origin", nargs=2, type=float, default=SKELETON_ORIGIN, metavar=("X", "Y"))
    s.add_argument("--fit", nargs=2, type=int, metavar=("W", "H"))
    s.add_argument("--pad", type=float, default=0.75, metavar="H")
    s.add_argument("--side", default="left", choices=("left", "right", "both"),
                   help="식의 {side} 값 (기본 left). both면 두 쪽을 계산해 이름에 .left·.right를 붙이고 그룹은 두 쪽을 합친 것도 냄")
    s.add_argument("--style", metavar="화풍파일", help="화풍 파일의 체형 변형(body)을 적용 (D-20)")
    s.add_argument("-o", "--out", required=True, metavar="폴리곤파일")
    s.add_argument("--landmarks", metavar="그림파일",
                   help="관절과 덩어리 파일 marks의 픽셀을 그림 파일 기준점으로 넣음 (같은 이름은 옮김, 규칙 check용)")
    s.add_argument("--corners", type=float, metavar="DEG", help="바깥선마다 꺾임이 DEG 이상인 자리 (이음매 찾기)")
    s.add_argument("--merge", type=float, default=20.0, metavar="PX",
                   help="--corners·--marks에서 호 길이 PX 안의 꺾인 자리를 하나로 묶음 (기본 20)")
    s.add_argument("--set", nargs=2, action="append", default=[], metavar=("덩어리.키", "JSON"),
                   help="덩어리 하나의 키를 JSON 값으로 바꿔 돌림 (파일은 그대로, 여러 번 가능)")
    s.add_argument("--section-mul", nargs=3, action="append", default=[], metavar=("덩어리", "면", "배율"),
                   help="덩어리 단면표의 한 면(front back out in)에 배율을 곱해 돌림 (여러 번 가능)")
    s.add_argument("--json", action="store_true")

    s = sub.add_parser("place", help="부위 템플릿(drawsmith.template/1) → 시점에 맞춰 놓은 선 (D-22)")
    s.add_argument("body", metavar="체형파일")
    s.add_argument("pose", metavar="자세파일")
    s.add_argument("spec", metavar="템플릿파일")
    s.add_argument("--view", metavar="시점")
    s.add_argument("--scale", type=float, default=SKELETON_SCALE, metavar="PX")
    s.add_argument("--origin", nargs=2, type=float, default=SKELETON_ORIGIN, metavar=("X", "Y"))
    s.add_argument("--fit", nargs=2, type=int, metavar=("W", "H"))
    s.add_argument("--pad", type=float, default=0.75, metavar="H")
    s.add_argument("--side", default="left", choices=("left", "right", "both"),
                   help="식의 {side} 값 (기본 left). both면 {side} 부위를 두 번 놓고 ID에 .left·.right")
    s.add_argument("--style", metavar="화풍파일", help="화풍 파일의 체형 변형(body)을 적용 (D-20)")
    s.add_argument("-o", "--out", metavar="선파일")
    s.add_argument("--add", metavar="그림파일", help="그림 파일에 넣기 (같은 ID는 바꿈)")
    s.add_argument("--json", action="store_true")

    s = sub.add_parser("body", help="몸 파일(drawsmith.bodymesh/1) + 자세 → 자세 잡힌 메시 (D-24)")
    s.add_argument("body", metavar="체형파일")
    s.add_argument("pose", metavar="자세파일")
    s.add_argument("spec", metavar="몸파일")
    s.add_argument("--view", metavar="시점")
    s.add_argument("--scale", type=float, default=SKELETON_SCALE, metavar="PX")
    s.add_argument("--origin", nargs=2, type=float, default=SKELETON_ORIGIN, metavar=("X", "Y"))
    s.add_argument("--fit", nargs=2, type=int, metavar=("W", "H"), help="관절 기준으로 종이 가운데 (skeleton·mass와 같은 자리)")
    s.add_argument("--pad", type=float, default=0.75, metavar="H")
    s.add_argument("--style", metavar="화풍파일", help="화풍 파일의 체형 변형(body)을 적용 (D-20)")
    s.add_argument("-o", "--out", required=True, metavar="메시파일")
    s.add_argument("--json", action="store_true")

    s = sub.add_parser("outline", help="자세 잡힌 메시 → 보이는 윤곽 폴리선과 실루엣 (D-24)")
    s.add_argument("mesh", metavar="메시파일")
    s.add_argument("-o", "--out", required=True, metavar="폴리곤파일")
    s.add_argument("--tol", type=float, default=0.15, metavar="H", help="보임 판정 깊이 여유 (기본 0.15H)")
    s.add_argument("--min-px", type=float, default=6.0, metavar="PX", help="이보다 짧은 선은 뺌 (기본 6)")
    s.add_argument("--json", action="store_true")

    s = sub.add_parser("figure", help="꾸러미 폴더 + 자세 → 다 얹은 입체 몸 (D-25)")
    s.add_argument("pack", metavar="꾸러미폴더", help="tools/poseeditor/build.py가 만든 폴더 (pack.json, mesh.json, ...)")
    s.add_argument("pose", metavar="자세파일")
    s.add_argument("--muscle", type=float, metavar="값", help="근육량 (기본: 꾸러미의 처음 값)")
    s.add_argument("--fat", type=float, metavar="값", help="체지방 (기본: 꾸러미의 처음 값)")
    s.add_argument("--face", metavar="번호|이름", help="얼굴형")
    s.add_argument("--no-hair", action="store_true")
    s.add_argument("--keep-twist", action="store_true", help="많이 꼬인 관절을 풀지 않고 자세 파일 그대로 둠")
    s.add_argument("--view", metavar="시점")
    s.add_argument("--yaw", type=float, metavar="DEG", help="시점 이름 대신 수평 각도")
    s.add_argument("--pitch", type=float, metavar="DEG")
    s.add_argument("--look", metavar="관절", help="종이 가운데에 둘 관절 (기본: 몸 전체의 가운데)")
    s.add_argument("--shift", nargs=2, type=float, default=(0.0, 0.0), metavar=("X", "Y"), help="가운데에서 옮길 거리 (px)")
    s.add_argument("--scale", type=float, metavar="PX", help="1H당 픽셀 (기본: 종이에 몸 전체가 들어가게)")
    s.add_argument("--size", nargs=2, type=int, default=(1500, 2000), metavar=("W", "H"))
    s.add_argument("-o", "--out", required=True, metavar="몸파일", help="카메라와 덩어리 목록 (json). 정점은 옆에 .npz로")
    s.add_argument("--json", action="store_true")

    s = sub.add_parser("blend", help="생김새를 적은 파일 → 바탕에서 풀어 낸 입체 모양 (D-36)")
    s.add_argument("person", metavar="생김새파일", help="drawsmith.blend/1")
    s.add_argument("-o", "--out", required=True, metavar="메시파일", help="장면에 놓을 항목은 곁의 .thing.json에 남는다")
    s.add_argument("--beside", nargs="+", default=[], metavar="생김새파일", help="함께 나올 다른 생김새와 얼마나 다른지 같은 자로 견준다")
    s.add_argument("--json", action="store_true")
    s = sub.add_parser("resize", help="입체 몸의 사본을 적어 둔 치수에 맞춘다 (D-37)")
    s.add_argument("body", metavar="몸파일")
    s.add_argument("--to", required=True, metavar="치수파일", help="drawsmith.resize/1")
    s.add_argument("--face", metavar="항목파일", help="몸을 따라 함께 옮길 얼굴의 장면 항목")
    s.add_argument("-o", "--out", required=True, metavar="새몸파일", help="얼굴은 곁의 .mesh.json과 .face.json에 남는다")
    s.add_argument("--json", action="store_true")
    s = sub.add_parser("contour", help="여러 방향에서 본 그림의 바깥선과 입체 몸을 견주고, -o면 그 선에 맞춘다 (D-59)")
    s.add_argument("body", metavar="몸파일")
    s.add_argument("--with", dest="spec", required=True, metavar="선파일", help="drawsmith.contour/1")
    s.add_argument("-o", "--out", metavar="새몸파일", help="맞춘 몸. 없으면 재기만 한다")
    s.add_argument("--sheet", metavar="그림파일", help="그림 위에 몸의 바깥선을 얹는다. 초록은 맞은 곳, 빨강은 몸이 큰 곳, 파랑은 작은 곳, 회색은 재지 못한 곳")
    s.add_argument("--json", action="store_true")
    s = sub.add_parser("flaws", help="온몸에서 살결, 좌우, 뼈대, 움직임의 흠을 찾는다 (D-59)")
    s.add_argument("body", metavar="몸", help="몸 파일이나 꾸러미 폴더")
    s.add_argument("--with", dest="spec", metavar="검사파일", help="drawsmith.flaws/1")
    s.add_argument("--pose", nargs="+", default=[], metavar="파일", help="움직인 몸 파일. 꾸러미이면 자세 파일")
    s.add_argument("--than", metavar="몸파일", help="본보기 몸. 여기에도 있는 굴곡은 흠으로 세지 않는다")
    s.add_argument("--sheet", metavar="폴더", help="흠을 색칠한 온몸과 큰 흠의 가까운 그림을 남긴다")
    s.add_argument("--json", action="store_true")
    s = sub.add_parser("iron", help="살결의 잔물결만 펴고 너른 굴곡은 둔다 (D-59)")
    s.add_argument("body", metavar="몸", help="몸 파일이나 꾸러미 폴더")
    s.add_argument("--with", dest="spec", metavar="다림질파일", help="drawsmith.iron/1. 없으면 온몸")
    s.add_argument("--pose", nargs="+", default=[], metavar="몸파일", help="함께 펼 움직인 몸. 새 몸의 곁에 쓴다")
    s.add_argument("-o", "--out", required=True, metavar="새몸", help="몸 파일이나 꾸러미 폴더")
    s.add_argument("--sheet", metavar="그림파일", help="펴기 전과 뒤를 위아래로 견준다")
    s.add_argument("--json", action="store_true")
    s = sub.add_parser("nails", help="입체 몸의 손끝을 찾아 손톱을 얹는다 (D-39)")
    s.add_argument("body", metavar="몸파일")
    s.add_argument("--with", dest="spec", required=True, metavar="손톱파일", help="drawsmith.nails/1")
    s.add_argument("--points", metavar="이음점파일", help="손가락마다 끝과 뿌리의 자리를 남긴다. 비례 파일의 joints에 적는다 (D-40)")
    s.add_argument("-o", "--out", required=True, metavar="사물파일", help="장면에 object로 놓는다")
    s.add_argument("--json", action="store_true")
    s = sub.add_parser("hold", help="손이 자루를 감아쥐는 자세를 푼다 (D-55)")
    s.add_argument("pack", metavar="꾸러미폴더")
    s.add_argument("pose", metavar="자세파일")
    s.add_argument("--with", dest="spec", required=True, metavar="쥐기파일", help="drawsmith.hold/1")
    s.add_argument("--muscle", type=float, metavar="값")
    s.add_argument("--fat", type=float, metavar="값")
    s.add_argument("-o", "--out", required=True, metavar="새자세파일", help="figure에 넘긴다")
    s.add_argument("--json", action="store_true")
    s = sub.add_parser("reface", help="장면에 있는 얼굴의 기준점을 옮겨 새 얼굴로 고친다 (D-41)")
    s.add_argument("scene", metavar="장면파일")
    s.add_argument("--with", dest="spec", required=True, metavar="고침파일", help="drawsmith.reface/1")
    s.add_argument("-o", "--out", required=True, metavar="새장면파일", help="새 메시는 곁의 .mesh.json에 남는다")
    s.add_argument("--json", action="store_true")
    s = sub.add_parser("gauge", help="몸을 기준에 견주어 잰다. 벗어난 것이 있으면 종료 코드 4 (D-37)")
    s.add_argument("body", metavar="몸파일")
    s.add_argument("--with", dest="spec", required=True, metavar="기준파일", help="drawsmith.gauge/1")
    s.add_argument("--face", metavar="항목파일")
    s.add_argument("--sheet", metavar="그림파일", help="둘러본 회색 그림. 가운데에 수직선을 긋는다")
    s.add_argument("--json", action="store_true")
    s = sub.add_parser("sketch", help="입체 몸(figure) → 윤곽·골·가닥·그늘 선 (D-26)")
    s.add_argument("figure", metavar="몸파일")
    s.add_argument("spec", nargs="?", metavar="설정파일", help="drawsmith.sketch/1 (없으면 기본값)")
    s.add_argument("--add", required=True, metavar="그림파일", help="선을 넣을 그림 파일. 없으면 몸 파일의 종이 크기로 새로 만듦. 다시 돌리면 지난번 선을 바꿈")
    s.add_argument("--paper", action="store_true", help="새로 만들 때 종이 질감")
    s.add_argument("--json", action="store_true")

    s = sub.add_parser("tidy", help="뽑은 선 정리: 끊긴 획을 잇고, 겹친 획을 빼고, 떨림을 편다 (D-43)")
    s.add_argument("drawing", metavar="그림파일")
    s.add_argument("--join", type=float, metavar="PX", help="이만큼 떨어진 끝끼리 잇는다")
    s.add_argument("--double", type=float, metavar="PX", help="이만큼 가까이 나란하면 겹친 획으로 본다")
    s.add_argument("--least", type=float, metavar="PX", help="이보다 짧은 획은 뺀다")
    s.add_argument("--even", type=float, metavar="몫", help="획 길이의 이만큼을 고르는 폭으로 삼는다 (0이면 거의 펴지 않는다)")
    s.add_argument("--most", type=float, metavar="점", help="고르는 폭의 한도")
    s.add_argument("--corner", type=float, metavar="DEG", help="이만큼 꺾이면 모서리로 보고 뭉개지 않는다")
    s.add_argument("--stray", type=float, metavar="PX", help="펴면서 이보다 멀리 옮기지 않는다")
    s.add_argument("--jitter", type=float, metavar="0~1", help="펜처럼 고르게 그으려면 0")
    s.add_argument("--within", nargs=4, type=float, metavar=("X0", "Y0", "X1", "Y1"), help="이 자리에 다 든 획만 정리하고 나머지는 둔다")
    s.add_argument("-o", "--out", required=True, metavar="새그림파일")
    s.add_argument("--json", action="store_true")

    s = sub.add_parser("link", help="획의 구간, 부분의 경계, 적은 점을 이어 윤곽마다 한 획으로 다시 긋는다 (D-44)")
    s.add_argument("drawing", metavar="그림파일")
    s.add_argument("--with", dest="plan", required=True, metavar="잇기파일", help="drawsmith.link/1")
    s.add_argument("--cells", metavar="NPZ", help="paint --save-cells로 남긴 값. between을 쓸 때 있어야 한다")
    s.add_argument("-o", "--out", required=True, metavar="새그림파일")
    s.add_argument("--json", action="store_true")

    s = sub.add_parser("curve", help="선 파일(drawsmith.curves/1) → 선 + 측정 리포트")
    s.add_argument("spec", metavar="선계획파일")
    s.add_argument("-o", "--out", metavar="선파일", help="만든 선 저장")
    s.add_argument("--add", metavar="그림파일", help="만든 선을 그림 파일에 넣기. 같은 ID 선은 바꿈")
    s.add_argument("--polygons", metavar="폴리곤파일", help="닫힌 선을 폴리곤 파일로 저장 (다음 선 계획에서 씀)")
    s.add_argument("--only", nargs="+", metavar="ID", help="리포트에 보일 ID (접두어)")
    s.add_argument("--corners", type=float, metavar="DEG", help="선마다 꺾임이 DEG 이상인 자리를 리포트에 넣음")
    s.add_argument("--merge", type=float, default=20.0, metavar="PX",
                   help="--corners·--marks에서 호 길이 PX 안의 꺾인 자리를 하나로 묶음 (기본 20)")
    s.add_argument("--tries", action="store_true",
                   help="bridge 항목의 try 조합마다 탐색 선 explore/<id>/<값>을 만들어 측정")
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

    s = sub.add_parser("slice", help="폴리곤 단면: 자르는 선과 만나는 점, 안쪽 구간, 폭")
    s.add_argument("polygons", metavar="폴리곤파일")
    s.add_argument("--id", nargs="+", metavar="ID", help="이 ID의 폴리곤만 (기본: 전부)")
    g = s.add_mutually_exclusive_group(required=True)
    g.add_argument("--y", nargs="+", type=float, metavar="Y", help="가로선 y")
    g.add_argument("--x", nargs="+", type=float, metavar="X", help="세로선 x")
    g.add_argument("--every", type=float, metavar="PX", help="고른 폴리곤 높이 범위를 PX 간격 가로선으로")
    g.add_argument("--line", nargs=4, type=float, action="append", metavar=("X1", "Y1", "X2", "Y2"),
                   help="두 점 사이 선분 (여러 번 가능)")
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

    from drawsmith.light import command as light
    light.add_parsers(sub)
    from drawsmith.cloth import command as cloth
    cloth.add_parsers(sub)
    from drawsmith.pose import command as pose
    pose.add_parsers(sub)

    s = sub.add_parser("sheet", help="그림 여러 장, 또는 한 그림 위 시도 선마다 한 칸씩 늘어놓기")
    s.add_argument("files", nargs="+", metavar="그림파일")
    s.add_argument("-o", "--out", required=True, metavar="PNG")
    s.add_argument("--try", dest="tries", metavar="선파일",
                   help="선 파일의 선마다 한 칸. 그림 파일 첫 장 렌더 위에 빨갛게 겹침")
    s.add_argument("--crop", nargs=4, type=float, metavar=("X0", "Y0", "X1", "Y1"))
    s.add_argument("--around", type=float, default=0, metavar="PX",
                   help="--try에서 칸마다 그 선 둘레 PX 여백만큼 잘라 같은 크기로 맞춤")
    s.add_argument("--cols", type=int, default=3)
    s.add_argument("--width", type=int, default=0, metavar="PX", help="칸 너비 (0이면 원래 크기)")
    s.add_argument("--layers", nargs="+", metavar="ID")
    s.add_argument("--marks", type=float, metavar="DEG",
                   help="보이는 선마다 꺾임이 DEG 이상인 자리에 원과 좌표, 100px 격자를 그림")
    s.add_argument("--merge", type=float, default=20.0, metavar="PX",
                   help="--corners·--marks에서 호 길이 PX 안의 꺾인 자리를 하나로 묶음 (기본 20)")
    s.add_argument("--json", action="store_true")
    return p


DRAWING_COMMANDS = ("new", "stroke", "landmark", "apply", "erase")
DIGITS = 6
"""계산 명령 JSON의 3D·화면 좌표, 깊이, 단축 비율 소수 자릿수 (D-06)."""


def _load_body(args):
    """체형(골격) 파일을 읽고 --style이 있으면 체형 변형을 적용한다. → (Skeleton, 체형 dict, 적용 수 또는 None)."""
    from drawsmith.io import style as st
    from drawsmith.io.files import read_json, skeleton_from_data

    data = read_json(args.body, "골격 파일")
    counts = None
    if getattr(args, "style", None):
        if not (isinstance(data, dict) and "skeleton" in data):
            raise st.StyleError("--style은 체형 파일(skeleton 키가 있는 객체)에만 씁니다.", "--style")
        data, counts = st.apply(data, st.load(args.style))
    return skeleton_from_data(data), data, counts


def _run_skeleton(args) -> int:
    """골격 계산과 투영. 성공하면 0, 골격·자세 파일·카메라 오류면 1. 파일을 쓰지 않는다."""
    import numpy as np

    from drawsmith.core.quant import quantize
    from drawsmith.geometry.camera import Camera
    from drawsmith.io.files import load_pose
    from drawsmith.skeleton.schema import SkeletonError
    from drawsmith.skeleton.solve import solve

    from drawsmith.io.style import StyleError

    try:
        try:
            sk, _, style_counts = _load_body(args)
        except StyleError as exc:
            raise SkeletonError(exc.message, exc.where) from None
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
        size = None
        if args.fit is not None:
            from drawsmith.figure.mass import fit
            uv0, _ = camera.project(solved.positions)
            W, H, origin = fit(uv0, args.fit, args.scale, args.pad)
            args.origin, size = origin, [W, H]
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
            "target": list(camera.target), "scale": args.scale, "origin": r(args.origin)}
    if size is not None:
        view["size"] = size
    warnings = list(solved.warnings)
    out = {"ok": True, "command": "skeleton", "camera": view, "joints": joints, "bones": bones,
           "ik": ik, **({"style": style_counts} if style_counts is not None else {}), "warnings": warnings}
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(out, fh, ensure_ascii=False)
    if args.json:
        print(json.dumps(out, ensure_ascii=False))
    else:
        for msg in warnings:
            print(f"drawsmith skeleton: 경고: {msg}", file=sys.stderr)
        print(f"skeleton: 관절 {len(joints)}개, 뼈 {len(bones)}개, 시점 {view['view']} "
              f"(yaw {camera.yaw:g}, pitch {camera.pitch:g}), IK {len(ik)}개, 경고 {len(warnings)}개")
        if size is not None:
            print(f"  종이 {size[0]}×{size[1]}, origin {view['origin'][0]:g} {view['origin'][1]:g}")
        for j in joints:
            print(f"  {j['name']}: 픽셀 {j['pixel'][0]:g}, {j['pixel'][1]:g}  깊이 {j['depth']:g}")
    return 0


def _run_body(args) -> int:
    """몸 메시 자세 (D-24). 성공하면 0, 파일·식 오류면 1."""
    import time
    from pathlib import Path

    import numpy as np

    from drawsmith.figure import bodymesh, mass
    from drawsmith.geometry.camera import Camera
    from drawsmith.io.files import load_pose
    from drawsmith.io.style import StyleError
    from drawsmith.skeleton.schema import SkeletonError
    from drawsmith.skeleton.solve import solve

    t0 = time.perf_counter()
    try:
        try:
            sk, body, _ = _load_body(args)
        except StyleError as exc:
            raise SkeletonError(exc.message, exc.where) from None
        pose = load_pose(args.pose, sk)
        spec = dict(pose.camera or {})
        if args.view is not None:
            spec["view"] = args.view
        camera = Camera.from_spec(spec)
        solved = solve(sk, pose)
        P = solved.positions
        size = None
        if args.fit is not None:
            uv0, _ = camera.project(P)
            W, H, args.origin = mass.fit(uv0, args.fit, args.scale, args.pad)
            size = [W, H]
        data = _read_json(args.spec, bodymesh.BodyMeshError, "몸 파일")
        named = {n: P[i] for i, n in enumerate(sk.names)}
        turns = {n: solved.rotations[i] for i, n in enumerate(sk.names)}
        angles = {sk.names[i]: dict(v) for i, v in pose.rotations.items()}
        res = bodymesh.pose(data, Path(args.spec).resolve().parent, named, body, turns, angles, pose.values)
    except (SkeletonError, bodymesh.BodyMeshError) as exc:
        return _fail(args, exc.message, exc.where)
    except (ValueError, OSError) as exc:
        return _fail(args, str(exc), "")
    cam = {"view": spec.get("view", "front"), "yaw": camera.yaw, "pitch": camera.pitch,
           "target": list(camera.target), "scale": args.scale,
           "origin": [round(float(v), 3) for v in args.origin], **({"size": size} if size else {})}
    out = bodymesh.to_file(res, cam)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, separators=(",", ":"))
    dt = time.perf_counter() - t0
    if args.json:
        print(json.dumps({"ok": True, "command": "body", "camera": cam, "out": args.out, **res["info"],
                          "seconds": round(dt, 3)}, ensure_ascii=False))
    else:
        i = res["info"]
        print(f"body: 정점 {len(out['vertices'])}개, 면 {i['faces']}개, 맞춘 뼈 {i['aimed']}개, "
              f"변형 목표 {i['targets']}개 → {args.out} ({dt:.2f}초)")
    return 0


def _run_blend(args) -> int:
    """생김새 파일 → 메시 (D-36). 성공하면 0, 파일·값 오류면 1."""
    from pathlib import Path

    from drawsmith.figure import blend

    try:
        info = blend.run(args.person, args.out, args.beside)
    except blend.BlendError as exc:
        return _fail(args, exc.message, exc.where)
    if args.json:
        print(json.dumps({"ok": True, "command": "blend", **info}, ensure_ascii=False))
    else:
        print(f"blend: 정점 {info['vertices']}개, 면 {info['faces']}개 → {info['out']}, {info['thing']}")
        for k, (want, got) in info["missed"].items():
            print(f"주의: {k}는 {want:g}을 바랐으나 {got:g}까지 갔습니다.", file=sys.stderr)
        for k, q in info.get("beside", {}).items():
            print(f"{Path(k).name}와의 거리 {q['apart']:.2f}, 거의 같은 자 {len(q['alike'])}개: {', '.join(q['alike'])}")
    return 0


def _run_nails(args) -> int:
    """입체 몸의 손톱을 사물 파일로 (D-39). 손끝을 다 찾지 못하면 1."""
    from drawsmith.figure import nails
    from drawsmith.figure.figure import FigureError

    try:
        info = nails.run(args.body, args.spec, args.out, args.points)
    except FigureError as exc:
        return _fail(args, exc.message, exc.where)
    if args.json:
        print(json.dumps({"ok": True, "command": "nails", **info}, ensure_ascii=False))
    else:
        for h in info["hands"]:
            print("손끝마디의 너비: " + ", ".join(f"{w:g}" for w in h["widths"]))
        print(f"nails: {info['count']}개 → {info['out']}")
    return 0


def _run_hold(args) -> int:
    """자루를 쥔 자세 (D-55). 풀었으면 0, 파일이나 값이 잘못이면 1."""
    from drawsmith.figure import hold
    from drawsmith.figure.figure import FigureError
    from drawsmith.skeleton.schema import SkeletonError

    try:
        info = hold.run(args.pack, args.pose, args.spec, args.out, args.muscle, args.fat)
    except (FigureError, SkeletonError) as exc:
        return _fail(args, exc.message, exc.where)
    if args.json:
        print(json.dumps({"ok": True, "command": "hold", **info}, ensure_ascii=False))
    else:
        print(f"hold: 살에 눌린 깊이 {info['deep']:g}cm, 놓일 자리와 {info['off']:g}cm·{info['angle']:g}° 차이, 손을 돌린 각 {info['turn']} → {info['out']}")
    return 0


def _run_reface(args) -> int:
    """장면의 얼굴을 고쳐 새 장면으로 (D-41). 성공하면 0, 파일·값 오류면 1."""
    from drawsmith.figure import reface
    from drawsmith.figure.figure import FigureError

    try:
        info = reface.run(args.scene, args.spec, args.out)
    except FigureError as exc:
        return _fail(args, exc.message, exc.where)
    if args.json:
        print(json.dumps({"ok": True, "command": "reface", **info}, ensure_ascii=False))
    else:
        print(f"reface: 정점 {info['vertices']}개 → {info['out']}, {info['mesh']}")
    return 0


def _run_resize(args) -> int:
    """몸을 치수에 맞추거나(resize) 기준에 견주어 잰다(gauge) (D-37). 기준을 벗어나면 4, 파일·값 오류면 1."""
    from drawsmith.figure import resize
    from drawsmith.figure.figure import FigureError

    try:
        info = (resize.run_resize(args.body, args.to, args.out, args.face) if args.command == "resize"
                else resize.run_gauge(args.body, args.spec, args.face, args.sheet))
    except FigureError as exc:
        return _fail(args, exc.message, exc.where)
    if args.json:
        print(json.dumps({"ok": not info.get("failed"), "command": args.command, **info}, ensure_ascii=False))
    elif args.command == "resize":
        for k, (want, got) in info["tapes"].items():
            print(f"{k}: {got:g} (바란 값 {want:g})")
        print(f"resize: → {info['out']}")
    else:
        for r in info["tests"]:
            span = " ~ ".join(f"{r[k]:g}" if k in r else "" for k in ("min", "max"))
            print(f"{'통과' if r['ok'] else '벗어남'}  {r['name']}: {r['value']} (기준 {span})" + (f" → {r['fix']}" if not r["ok"] and "fix" in r else ""))
    return RULE_FAILED if info.get("failed") else 0


def _run_skin(args) -> int:
    """바깥선 맞추기(contour), 흠 찾기(flaws), 잔물결 펴기(iron) (D-59). 벗어난 곳이나 흠이 있으면 4, 파일·값 오류면 1."""
    from drawsmith.figure import contour, flaws, iron
    from drawsmith.figure.figure import FigureError

    try:
        if args.command == "contour":
            info = contour.run(args.body, args.spec, args.out, args.sheet)
        elif args.command == "flaws":
            info = flaws.run(args.body, args.spec, args.pose, args.than, args.sheet)
        else:
            info = iron.run(args.body, args.spec, args.out, args.pose, args.sheet)
    except FigureError as exc:
        return _fail(args, exc.message, exc.where)
    if args.json:
        print(json.dumps({"ok": not info.get("failed"), "command": args.command, **info}, ensure_ascii=False))
        return RULE_FAILED if info.get("failed") else 0
    if args.command == "contour":
        for when, k in (("맞추기 전", "before"), ("맞춘 뒤", "after")):
            for r in info.get(k, []):
                print(f"{when} {r['view']}: " + ("재지 못함" if r["median"] is None else f"가운데 {r['median']:g}, 먼 곳 {r['far']:g} (바깥선의 {r['measured']:.0%}를 잼)"))
        for p in [p for p in info["places"] if not p["ok"]][:20]:
            print(f"벗어남  {p['view']} {p['joint']} {p['side']}, 높이 {p['height']:g}: {p['mean']:+g} (먼 곳 {p['far']:g}, 기준 {info['within']:g})")
    elif args.command == "flaws":
        for x in info["flaws"]:
            where = f"{x['joint']} {x['side']}".strip() + (" (좌우 모두)" if x.get("both") else "") + (f" {x['places']}곳" if x.get("places") else "")
            print(f"흠  {x['body']}  {x['say']}: {where}, 높이 {x['at'][1]:g}, 값 {x['value']:g} (기준 {x['limit']:g})" + (f", {x['more']}" if x.get("more") else ""))
        for m in info["missed"]:
            print(f"재지 못함  {m}")
        if info["off"]:
            print(f"끈 검사  {', '.join(info['off'])}")
        print(f"flaws: 흠 {info['failed']}곳 ({', '.join(info['looked'])})")
    else:
        print(f"잔물결의 꺾임(도): {info['before']['turn']:g} → {info['after']['turn']:g}, 높이 {info['before']['high']:g} → {info['after']['high']:g}, 움직인 거리 {info['moved']['typical']:g} (가장 먼 곳 {info['moved']['most']:g})")
        print(f"iron: → {', '.join([info['out'], *info['also']])}")
    return RULE_FAILED if info.get("failed") else 0


def _run_figure(args) -> int:
    """몸 셈 엔진으로 입체 몸 만들기 (D-25). 성공하면 0, 파일·값 오류면 1."""
    import time

    import numpy as np

    from drawsmith.figure import figure as fg
    from drawsmith.geometry.camera import VIEWS, Camera
    from drawsmith.io.files import skeleton_from_data
    from drawsmith.skeleton.schema import SkeletonError

    t0 = time.perf_counter()
    try:
        folder, pack = fg.load_pack(args.pack)
        sk = skeleton_from_data(pack["skeleton"])
        pose = _read_json(args.pose, fg.FigureError, "자세 파일")
        res = fg.figure(folder, pose, sk, args.muscle, args.fat, args.face, not args.no_hair, not args.keep_twist)
        view = args.view or (pose.get("camera") or {}).get("view", "front")
        if view not in VIEWS:
            raise fg.FigureError(f"모르는 시점입니다: {view!r}. 가능한 값: {', '.join(VIEWS)}", "view")
        yaw = VIEWS[view][0] if args.yaw is None else args.yaw
        pitch = VIEWS[view][1] if args.pitch is None else args.pitch
        joints = dict(zip(res["names"], res["joints"]))
        if args.look is not None and args.look not in joints:
            raise fg.FigureError(f"없는 관절입니다: {args.look!r}", "look")
        cam = Camera(yaw=yaw, pitch=pitch)
        uv, _ = cam.project(np.concatenate([p["V"] for p in res["parts"]]))
        lo, hi = uv.min(0), uv.max(0)
        W, H = args.size
        scale = args.scale or 0.92 * min(W / (hi[0] - lo[0]), H / (hi[1] - lo[1]))
        mid = cam.project(np.asarray(joints[args.look]))[0] if args.look else (lo + hi) / 2
        origin = [round(float(W / 2 - mid[0] * scale + args.shift[0]), 3), round(float(H / 2 + mid[1] * scale + args.shift[1]), 3)]
        camera = {"view": view, "yaw": yaw, "pitch": pitch, "target": [0.0, 0.0, 0.0], "scale": round(float(scale), 4), "origin": origin, "size": [W, H]}
        fg.save(args.out, res, camera)
    except (fg.FigureError, SkeletonError) as exc:
        return _fail(args, exc.message, exc.where)
    except (ValueError, OSError) as exc:
        return _fail(args, str(exc), "")
    dt = time.perf_counter() - t0
    info = {"muscle": res["muscle"], "fat": res["fat"], "face": res["face"], "parts": {p["name"]: len(p["V"]) for p in res["parts"]}, "checks": res["checks"], "unwrung": res["unwrung"]}
    if args.json:
        print(json.dumps({"ok": True, "command": "figure", "camera": camera, "out": args.out, **info, "seconds": round(dt, 3)}, ensure_ascii=False))
    else:
        print(f"figure: 근육량 {res['muscle']:g}, 체지방 {res['fat']:g}" + (f", 얼굴 {res['face']}" if res["face"] else "")
              + ", 정점 " + ", ".join(f"{k} {v}" for k, v in info["parts"].items()) + f" → {args.out} ({dt:.1f}초)")
        for u in res["unwrung"]:
            print(f"  많이 꼬인 {'왼쪽' if u['side'] == 'left' else '오른쪽'} 관절을 풀었습니다: {u['from']}° → {u['to']}°", file=sys.stderr)
        for text, kind in res["checks"]:
            if kind != "good":
                print(f"  확인: {text}", file=sys.stderr)
    return 0


def _run_sketch(args) -> int:
    """입체 몸에서 선을 뽑아 그림 파일에 넣기 (D-26). 성공하면 0, 파일 오류면 1."""
    import time
    from collections import Counter
    from pathlib import Path

    from drawsmith.drawing import document, edit
    from drawsmith.drawing.document import DrawingError
    from drawsmith.figure import figure as fg
    from drawsmith.figure import sketch

    t0 = time.perf_counter()
    try:
        parts, camera = fg.load(args.figure)
        opt = sketch.settings(_read_json(args.spec, sketch.SketchError, "설정 파일") if args.spec else None)
        strokes = sketch.strokes(sketch.Scene(parts, camera, camera["size"]), opt)
        layers = sketch.layers(opt)
        if Path(args.add).exists():
            doc = document.load(args.add)
            if [doc["canvas"]["width"], doc["canvas"]["height"]] != list(camera["size"]):
                raise DrawingError(f"종이 크기가 몸 파일({camera['size'][0]}×{camera['size'][1]})과 다릅니다.", "canvas")
        else:
            doc = document.new_drawing(*camera["size"], paper=args.paper)
        have = {x["id"] for x in doc["layers"]}
        for x in layers:
            if x not in have:
                edit.add_layer(doc, x, True, "layers")
        doc["strokes"] = [s for s in doc["strokes"] if not (s.get("source") or {}).get("sketch")]
        edit.add_strokes(doc, strokes, "strokes")
        document.validate(doc)
        document.save(doc, args.add)
    except (fg.FigureError, sketch.SketchError, DrawingError) as exc:
        return _fail(args, exc.message, exc.where)
    except (ValueError, OSError) as exc:
        return _fail(args, str(exc), "")
    dt = time.perf_counter() - t0
    n = dict(Counter(s["source"]["note"] for s in strokes))
    if args.json:
        print(json.dumps({"ok": True, "command": "sketch", "out": args.add, "strokes": n, "seconds": round(dt, 3)}, ensure_ascii=False))
    else:
        print(f"sketch: 선 {len(strokes)}개 (" + ", ".join(f"{k} {v}" for k, v in n.items()) + f") → {args.add} ({dt:.1f}초)")
    return 0


def _run_tidy(args) -> int:
    """그림 파일의 선을 정리해 새 그림 파일로 (D-43). 성공하면 0, 파일·값 오류면 1."""
    from drawsmith.drawing import document, tidy
    from drawsmith.drawing.document import DrawingError

    try:
        doc = document.load(args.drawing)
        was, rest = doc["strokes"], []
        if args.within:
            x0, y0, x1, y1 = args.within
            inside = lambda s: all(x0 <= x <= x1 and y0 <= y <= y1 for x, y in s["points"])
            was, rest = [s for s in was if inside(s)], [s for s in was if not inside(s)]
        new = tidy.tidy(was, {k: v for k in tidy.OPTIONS if (v := getattr(args, k)) is not None})
        taken, top = {s["id"] for s in rest}, max((s["order"] for s in rest), default=-1) + 1
        for s in new:
            while s["id"] in taken:
                s["id"] += "t"
            taken.add(s["id"])
            s["order"] += top
            if args.jitter is not None:
                s["brush"] = {**s.get("brush", {}), "jitter": args.jitter}
        doc["strokes"] = rest + new
        document.validate(doc)
        document.save(doc, args.out)
    except DrawingError as exc:
        return _fail(args, exc.message, exc.where)
    except (ValueError, OSError) as exc:
        return _fail(args, str(exc), "")
    if args.json:
        print(json.dumps({"ok": True, "command": "tidy", "out": args.out, "strokes": {"before": len(was), "after": len(new), "kept": len(rest)}}, ensure_ascii=False))
    else:
        print(f"tidy: 선 {len(was)}개 → {len(new)}개 → {args.out}")
    return 0


def _run_link(args) -> int:
    """획의 구간을 이어 한 획으로 (D-44). 성공하면 0, 파일·값 오류면 1."""
    from drawsmith.drawing import document, link
    from drawsmith.drawing.document import DrawingError

    try:
        doc = document.load(args.drawing)
        doc["strokes"], report = link.link(doc, link.load(args.plan), args.cells)
        doc["erasers"] = []                                         # 옛 획의 흠을 지우던 지우개는 새 획까지 지운다
        document.validate(doc)
        document.save(doc, args.out)
    except DrawingError as exc:
        return _fail(args, exc.message, exc.where)
    except (ValueError, OSError, KeyError) as exc:
        return _fail(args, str(exc), "")
    if args.json:
        print(json.dumps({"ok": True, "command": "link", "out": args.out, **report}, ensure_ascii=False))
    else:
        print(f"link: 이은 선 {report['lines']}개, 그대로 둔 선 {report['kept']}개, 뺀 선 {report['dropped']}개 → {args.out}")
        if report["loose"]:
            print("  만날 선을 찾지 못한 끝: " + ", ".join(report["loose"]))
    return 0


def _run_outline(args) -> int:
    """메시 윤곽선 (D-24). 성공하면 0, 파일 오류면 1."""
    import time

    from drawsmith.figure import meshline
    from drawsmith.geometry.clip import POLYGONS_FORMAT

    t0 = time.perf_counter()
    try:
        mesh = _read_json(args.mesh, meshline.MeshLineError, "메시 파일")
        if not isinstance(mesh, dict) or mesh.get("format") != "drawsmith.mesh/1":
            raise meshline.MeshLineError("format은 'drawsmith.mesh/1'이어야 합니다.", "format")
        items, info = meshline.lines(mesh, tol=args.tol, min_px=args.min_px)
    except meshline.MeshLineError as exc:
        return _fail(args, exc.message, exc.where)
    except (ValueError, OSError) as exc:
        return _fail(args, str(exc), "")
    polys = {"format": POLYGONS_FORMAT, "camera": mesh["camera"], "polygons": [
        {"id": k, "points": [[round(float(x), 2), round(float(y), 2)] for x, y in v["points"]],
         **({"closed": False} if not v["closed"] else {}), "kind": v["kind"],
         **({"bone": v["bone"]} if v["bone"] else {})} for k, v in items.items()]}
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(polys, fh, ensure_ascii=False)
    dt = time.perf_counter() - t0
    if args.json:
        print(json.dumps({"ok": True, "command": "outline", "out": args.out, **info, "seconds": round(dt, 3)},
                         ensure_ascii=False))
    else:
        print(f"outline: 선 {info['lines']}개 (겉 {info['outer']}개), 윤곽 모서리 {info['edges']}개 → {args.out} ({dt:.2f}초)")
    return 0


def _run_mass(args) -> int:
    """덩어리 바깥선. 성공하면 0, 파일·식 오류면 1."""
    import time

    import numpy as np

    from drawsmith.figure import mass
    from drawsmith.geometry.camera import Camera
    from drawsmith.geometry.clip import POLYGONS_FORMAT
    from drawsmith.io.files import load_pose
    from drawsmith.skeleton.schema import SkeletonError
    from drawsmith.skeleton.solve import solve

    from drawsmith.io.style import StyleError

    t0 = time.perf_counter()
    try:
        try:
            sk, body, style_counts = _load_body(args)
        except StyleError as exc:
            raise SkeletonError(exc.message, exc.where) from None
        pose = load_pose(args.pose, sk)
        spec = dict(pose.camera or {})
        if args.view is not None:
            spec["view"] = args.view
        camera = Camera.from_spec(spec)
        solved = solve(sk, pose)
        P = solved.positions
        size = None
        if args.fit is not None:
            uv0, _ = camera.project(P)
            W, H, args.origin = mass.fit(uv0, args.fit, args.scale, args.pad)
            size = [W, H]
        px = lambda X: camera.to_pixels(np.asarray(X, dtype=np.float64), args.scale, args.origin)[0]
        data = _read_json(args.spec, mass.MassError, "덩어리 파일")
        data = mass.override(data, body, args.set, args.section_mul)
        named = {n: P[i] for i, n in enumerate(sk.names)}
        turns = {n: solved.rotations[i] for i, n in enumerate(sk.names)}
        info: dict = {}
        out = mass.build(data, named, body, px, args.side, info, turns, args.scale)
        balance = mass.balance(data, named, body, px, args.side, turns) if "balance" in data else None
    except (SkeletonError, mass.MassError) as exc:
        return _fail(args, exc.message, exc.where)
    except ValueError as exc:
        return _fail(args, str(exc), "")
    polys = {"format": POLYGONS_FORMAT,
             "polygons": [{"id": k, "points": [[round(float(x), 2), round(float(y), 2)] for x, y in v]}
                          for k, v in out.items()]}
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(polys, fh, ensure_ascii=False)
    landmarked = []
    if args.landmarks:
        from drawsmith.drawing import document, edit
        from drawsmith.drawing.document import DrawingError
        try:
            pts = mass.marks(data, named, body, px, args.side, turns)
            doc = document.load(args.landmarks)
            for k in sorted(pts):
                edit.set_landmark(doc, k, [round(float(pts[k][0]), 2), round(float(pts[k][1]), 2)], f"landmarks.{k}")
                landmarked.append(k)
            document.save(doc, args.landmarks)
        except mass.MassError as exc:
            return _fail(args, exc.message, exc.where)
        except DrawingError as exc:
            return _fail(args, exc.message, exc.where)
    found = None
    if args.corners is not None:
        from drawsmith.figure import curve as cv
        found = {k: cv.corners(v, args.corners, merge_px=args.merge, closed=True) for k, v in out.items()}
        try:
            pts = mass.marks(data, named, body, px, args.side, turns)
        except mass.MassError as exc:
            return _fail(args, exc.message, exc.where)
        for qs in found.values():
            for q in qs:
                q["near"] = mass.nearest_mark(q["x"], q["y"], pts)
    cam = {"scale": args.scale, "origin": [round(float(v), 3) for v in args.origin]}
    if size:
        cam["size"] = size
    dt = time.perf_counter() - t0
    if args.json:
        print(json.dumps({"ok": True, "command": "mass", "camera": cam, "out": args.out,
                          "polygons": {k: len(v) for k, v in out.items()}, "balance": balance,
                          **({"joints": info["joints"]} if info.get("joints") else {}),
                          **({"blend": info["blend"]} if info.get("blend") else {}),
                          **({"landmarks": landmarked} if args.landmarks else {}),
                          **({"style": style_counts} if style_counts is not None else {}),
                          **({"corners": found} if found is not None else {}),
                          "seconds": round(dt, 3),
                          "warnings": list(solved.warnings)}, ensure_ascii=False))
    else:
        print(f"mass: 바깥선 {len(out)}개 → {args.out} ({dt:.2f}초)"
              + (f", 종이 {size[0]}×{size[1]}" if size else "") + f", origin {cam['origin'][0]:g} {cam['origin'][1]:g}")
        print("  " + ", ".join(f"{k} {len(v)}" for k, v in out.items()))
        if balance:
            print(f"  무게중심 픽셀 {balance['pixel'][0]:g}, {balance['pixel'][1]:g}, 지지 x "
                  f"{balance['support_x'][0]:g}~{balance['support_x'][1]:g}, "
                  f"{'지지 안' if balance['inside'] else '지지 밖'} ({balance['offset_px']:+g}px)")
        for k, qs in (found or {}).items():
            print(f"  {k} 꺾인 자리: " + (", ".join(f"({q['x']:g}, {q['y']:g}) {q['deg']:g}° "
                                                 f"{q['near']['name']} {q['near']['px']:g}px" for q in qs) or "없음"))
    return 0


def _run_place(args) -> int:
    """부위 템플릿 배치. 성공하면 0, 파일·식 오류면 1."""
    import time

    import numpy as np

    from drawsmith.drawing import document, edit
    from drawsmith.drawing.document import DrawingError
    from drawsmith.figure import mass, template
    from drawsmith.geometry.camera import Camera
    from drawsmith.io.files import load_pose
    from drawsmith.io.style import StyleError
    from drawsmith.skeleton.schema import SkeletonError
    from drawsmith.skeleton.solve import solve

    t0 = time.perf_counter()
    if not args.out and not args.add:
        return _fail(args, "-o 또는 --add가 필요합니다.", "")
    try:
        try:
            sk, body, _ = _load_body(args)
        except StyleError as exc:
            raise SkeletonError(exc.message, exc.where) from None
        pose = load_pose(args.pose, sk)
        spec = dict(pose.camera or {})
        if args.view is not None:
            spec["view"] = args.view
        camera = Camera.from_spec(spec)
        solved = solve(sk, pose)
        P = solved.positions
        if args.fit is not None:
            uv0, _ = camera.project(P)
            _, _, args.origin = mass.fit(uv0, args.fit, args.scale, args.pad)
        px = lambda X: camera.to_pixels(np.asarray(X, dtype=np.float64), args.scale, args.origin)[0]
        data = _read_json(args.spec, template.TemplateError, "템플릿 파일")
        named = {n: P[i] for i, n in enumerate(sk.names)}
        turns = {n: solved.rotations[i] for i, n in enumerate(sk.names)}
        strokes = template.place(data, named, body, camera, px, args.side, turns)
        if args.out:
            with open(args.out, "w", encoding="utf-8") as fh:
                json.dump(strokes, fh, ensure_ascii=False)
        changed = []
        if args.add and strokes:
            doc = document.load(args.add)
            ids = {s["id"] for s in strokes}
            doc["strokes"] = [s for s in doc["strokes"] if s["id"] not in ids]
            changed = edit.add_strokes(doc, strokes, "place").changed
            document.save(doc, args.add)
    except (SkeletonError, template.TemplateError, DrawingError) as exc:
        return _fail(args, exc.message, exc.where)
    except ValueError as exc:
        return _fail(args, str(exc), "")
    dt = time.perf_counter() - t0
    if args.json:
        print(json.dumps({"ok": True, "command": "place", "strokes": [s["id"] for s in strokes], "added": changed,
                          "origin": [round(float(v), 3) for v in args.origin], "seconds": round(dt, 3)},
                         ensure_ascii=False))
        return 0
    print(f"place: 선 {len(strokes)}개" + (f", {args.add}에 {len(changed)}개 넣음" if args.add else "") + f" ({dt:.2f}초)")
    return 0


def _run_curve(args) -> int:
    """선 계획 평가. 성공하면 0, 파일 오류면 1. --add면 그림 파일에 넣는다 (같은 ID는 바꿈)."""
    import time
    from pathlib import Path

    from drawsmith.drawing import document, edit
    from drawsmith.drawing.document import DrawingError
    from drawsmith.figure import curves

    t0 = time.perf_counter()
    try:
        data = _read_json(args.spec, curves.CurveError, "선 계획 파일")
        base = Path(".") if args.spec == "-" else Path(args.spec).resolve().parent
        made: dict = {}
        strokes, report = curves.evaluate(data, base, made,
                                          (args.corners, args.merge) if args.corners is not None else None,
                                          tries=args.tries)
        notices = curves.try_notices(data, report) if args.tries else []
        if args.polygons:
            from drawsmith.geometry.clip import POLYGONS_FORMAT
            polys = [{"id": k, "points": [[round(float(x), 2), round(float(y), 2)] for x, y in v["points"]]}
                     for k, v in made.items() if v["closed"]]
            with open(args.polygons, "w", encoding="utf-8") as fh:
                json.dump({"format": POLYGONS_FORMAT, "polygons": polys}, fh, ensure_ascii=False)
        if args.out:
            with open(args.out, "w", encoding="utf-8") as fh:
                json.dump(strokes, fh, ensure_ascii=False)
        changed = []
        if args.add and strokes:
            doc = document.load(args.add)
            ids = {s["id"] for s in strokes}
            doc["strokes"] = [s for s in doc["strokes"] if s["id"] not in ids]
            changed = edit.add_strokes(doc, strokes, "curves").changed
            document.save(doc, args.add)
    except curves.CurveError as exc:
        return _fail(args, exc.message, exc.where)
    except DrawingError as exc:
        return _fail(args, exc.message, exc.where)
    if args.only:
        report = [r for r in report if any(r["id"].startswith(p) for p in args.only)]
    dt = time.perf_counter() - t0
    if args.json:
        print(json.dumps({"ok": True, "command": "curve", "report": report, "strokes": len(strokes),
                          "added": changed, "seconds": round(dt, 3), "warnings": notices}, ensure_ascii=False))
        return 0
    print(f"curve: 선 {len(strokes)}개" + (f", {args.add}에 {len(changed)}개 넣음" if args.add else "") + f" ({dt:.2f}초)")
    for r in report:
        extra = "".join(f"  {k} {r[k]}" for k in ("ends", "join_deg", "end_gap_px", "end_inside", "end_corner_deg",
                                                  "fair_shift") if k in r)
        print(f"  {r['id']}: 길이 {r['length']:g}  꺾임 {r['corner_deg']:g}  몰림 {r['crowd_deg']:g}  "
              f"선반 {r['shelf_px']:g}  오목 {r['concave_px']:g}  뒤집힘 {r['reversals']}{extra}")
        for run in r.get("runs", []):
            print(f"      {run['line']}: {run['points']}점 {run['from']} → {run['to']}")
        if "corners" in r:
            print("      꺾인 자리: " + (", ".join(f"({q['x']:g}, {q['y']:g}) {q['deg']:g}°"
                                            + (f" 끝에서 {q['from_end']:g}px" if "from_end" in q else "")
                                            for q in r["corners"]) or "없음"))
    for n in notices:
        print(f"  주의: {n}")
    return 0


def _draw_marks(im, doc: dict, layers: list[str], min_deg: float, merge: float) -> None:
    """보이는 선의 꺾인 자리(min_deg 이상)에 원·좌표, 100px 격자를 그림 좌표 그대로 그린다."""
    from PIL import ImageDraw, ImageFont

    from drawsmith.figure import curve as cv
    from drawsmith.render import compose

    dr = ImageDraw.Draw(im)
    for x in range(0, im.width, 100):
        dr.line([(x, 0), (x, im.height)], fill=(215, 225, 240))
    for y in range(0, im.height, 100):
        dr.line([(0, y), (im.width, y)], fill=(215, 225, 240))
    font = ImageFont.truetype(str(compose.FONT_PATH), 12)
    for s in doc["strokes"]:
        if s["layer"] not in layers or len(s["points"]) < 3:
            continue
        P = s["points"]
        closed = P[0] == P[-1]
        for q in cv.corners(P[:-1] if closed else P, min_deg, merge_px=merge, closed=closed):
            x, y = q["x"], q["y"]
            dr.ellipse([x - 7, y - 7, x + 7, y + 7], outline=(220, 20, 20), width=2)
            dr.text((x + 9, y - 7), f"{x:.0f},{y:.0f} {q['deg']:.0f}°", fill=(200, 0, 0), font=font)


def _run_sheet(args) -> int:
    """시트. 성공하면 0, 파일 오류면 1."""
    import time

    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    from drawsmith.drawing import document
    from drawsmith.drawing.document import DrawingError
    from drawsmith.render import compose

    t0 = time.perf_counter()
    try:
        tiles = []
        if args.tries:
            doc = document.load(args.files[0])
            base = Image.fromarray(compose.render(doc, args.layers).image)
            tries = _read_json(args.tries, DrawingError)
            tries = [tries] if isinstance(tries, dict) else tries
            for s in tries:
                im = base.copy()
                ImageDraw.Draw(im).line([tuple(q) for q in s["points"]], fill=(220, 20, 20), width=2)
                if args.around:
                    q = np.asarray(s["points"], dtype=np.float64)
                    (x0, y0), (x1, y1) = q.min(0), q.max(0)
                    r = max(x1 - x0, y1 - y0) / 2 + args.around
                    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
                    im = im.crop((int(cx - r), int(cy - r), int(cx + r), int(cy + r))).resize((360, 360))
                tiles.append((s["id"], im))
        else:
            for f in args.files:
                if f.lower().endswith(".png"):
                    tiles.append((f.rsplit("/", 1)[-1], Image.open(f).convert("RGB")))
                else:
                    doc = document.load(f)
                    im = Image.fromarray(compose.render(doc, args.layers).image)
                    if args.marks is not None:
                        _draw_marks(im, doc, compose.visible_layers(doc, args.layers), args.marks, args.merge)
                    tiles.append((f.rsplit("/", 1)[-1].split(".")[0], im))
    except (DrawingError, OSError) as exc:
        return _fail(args, getattr(exc, "message", str(exc)), getattr(exc, "where", ""))
    if args.crop:
        tiles = [(n, im.crop(tuple(int(v) for v in args.crop))) for n, im in tiles]
    if args.width:
        tiles = [(n, im.resize((args.width, max(1, round(im.height * args.width / im.width))))) for n, im in tiles]
    w = max(im.width for _, im in tiles)
    h = max(im.height for _, im in tiles)
    cols = max(1, min(args.cols, len(tiles)))
    rows = -(-len(tiles) // cols)
    sheet = Image.new("RGB", (w * cols, h * rows), "white")
    dr = ImageDraw.Draw(sheet)
    font = ImageFont.truetype(str(compose.FONT_PATH), 16)
    for k, (name, im) in enumerate(tiles):
        x, y = (k % cols) * w, (k // cols) * h
        sheet.paste(im, (x, y))
        dr.text((x + 6, y + 4), name, fill=(0, 0, 0), font=font)
    sheet.save(args.out)
    dt = time.perf_counter() - t0
    if args.json:
        print(json.dumps({"ok": True, "command": "sheet", "out": args.out, "tiles": [n for n, _ in tiles],
                          "size": [sheet.width, sheet.height], "seconds": round(dt, 3), "warnings": []},
                         ensure_ascii=False))
    else:
        print(f"sheet: {len(tiles)}칸 → {args.out} ({sheet.width}×{sheet.height}, {dt:.2f}초)")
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


def _run_slice(args) -> int:
    """폴리곤 단면 측정. 성공하면 0, 입력 오류면 1. 파일을 쓰지 않는다."""
    import numpy as np
    from drawsmith.geometry import clip
    from drawsmith.geometry.shape2d import GeometryError

    try:
        polys = clip.read_polygons(_read_json(args.polygons, GeometryError, "폴리곤 파일"), args.polygons)
        if args.id:
            missing = [i for i in args.id if i not in {pid for pid, _ in polys}]
            if missing:
                raise GeometryError(f"폴리곤 ID가 없습니다: {', '.join(missing)}", "--id")
            polys = [(pid, pts) for pid, pts in polys if pid in args.id]
        allpts = np.vstack([pts for _, pts in polys])
        (x0, y0), (x1, y1) = allpts.min(axis=0) - 1, allpts.max(axis=0) + 1
        if args.every is not None:
            if not args.every > 0:
                raise GeometryError("간격은 0보다 커야 합니다.", "--every")
            ys = np.arange(np.ceil(y0 / args.every) * args.every, y1, args.every)
            cuts = [("y", float(y), (x0, y), (x1, y)) for y in ys]
        elif args.y:
            cuts = [("y", y, (x0, y), (x1, y)) for y in args.y]
        elif args.x:
            cuts = [("x", x, (x, y0), (x, y1)) for x in args.x]
        else:
            cuts = [("line", list(v), (v[0], v[1]), (v[2], v[3])) for v in args.line]
        rows = []
        for kind, at, a, b in cuts:
            for pid, pts in polys:
                r = clip.slice_polygon(pts, a, b)
                if r["crossings"]:
                    rows.append({"id": pid, kind: at, **r})
    except GeometryError as exc:
        return _fail(args, exc.message, exc.where)
    if args.json:
        print(json.dumps({"ok": True, "command": "slice", "slices": rows}, ensure_ascii=False))
    else:
        for r in rows:
            key = next(k for k in ("y", "x", "line") if k in r)
            print(f"{r['id']} {key}={r[key]}: 폭 {r['width']} 양끝 {r['extent']} 구간 {len(r['spans'])}개")
        print(f"slice: 자르는 선 {len(cuts)}개, 폴리곤 {len(polys)}개, 결과 {len(rows)}줄")
    return 0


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
        if path == "-":
            text = sys.stdin.read()
        else:
            with open(path, encoding="utf-8") as fh:
                text = fh.read()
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
    if args.command == "slice":
        return _run_slice(args)
    if args.command == "mass":
        return _run_mass(args)
    if args.command == "curve":
        return _run_curve(args)
    if args.command == "place":
        return _run_place(args)
    if args.command == "body":
        return _run_body(args)
    if args.command == "outline":
        return _run_outline(args)
    if args.command == "figure":
        return _run_figure(args)
    if args.command == "blend":
        return _run_blend(args)
    if args.command == "nails":
        return _run_nails(args)
    if args.command == "hold":
        return _run_hold(args)
    if args.command == "reface":
        return _run_reface(args)
    if args.command in ("resize", "gauge"):
        return _run_resize(args)
    if args.command in ("contour", "flaws", "iron"):
        return _run_skin(args)
    if args.command == "sketch":
        return _run_sketch(args)
    if args.command == "tidy":
        return _run_tidy(args)
    if args.command == "link":
        return _run_link(args)
    if args.command == "sheet":
        return _run_sheet(args)
    if args.command == "pose":
        from drawsmith.pose import command
        return command.run(args)
    if args.command in ("wear", "fit", "tailor", "gear"):
        from drawsmith.cloth import command
        return command.run(args)
    if args.command in ("light", "skins", "paint", "touch"):
        from drawsmith.light import command
        return command.run(args)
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
