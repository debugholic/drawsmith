"""선 ID와 선별 난수 (ARCHITECTURE.md D-06, D-11).

선 ID 형식: `{단계}/{부위}/{종류}/{순번}`, 예: `line/arm.left.upper/outer/0`
- 단계: gesture, structure, contour, line
- 부위: 소문자 이름을 점으로 이은 것. 좌우는 인물 기준 (`left`/`right`)
- 종류: 소문자 이름
- 순번: 0 이상의 정수

난수 시드는 선 ID와 패스 번호에서만 만든다. 다른 선이 바뀌어도 이 선의 떨림은 바뀌지 않는다.
파이썬 내장 `hash()`는 실행마다 값이 달라지므로 쓰지 않고 blake2b를 쓴다.
시드 접두값은 `drawsmith-seed`다. 바꾸면 모든 선의 난수와 기준 이미지가 바뀐다.
"""
from __future__ import annotations

import hashlib
import re
from typing import NamedTuple

import numpy as np

STAGES = ("gesture", "structure", "contour", "line")

_NAME = r"[a-z][a-z0-9_]*"
_ID_RE = re.compile(rf"(?P<stage>{_NAME})/(?P<part>{_NAME}(?:\.{_NAME})*)/(?P<kind>{_NAME})/(?P<index>0|[1-9][0-9]*)")


class StrokeId(NamedTuple):
    stage: str
    part: str
    kind: str
    index: int

    def __str__(self) -> str:
        return f"{self.stage}/{self.part}/{self.kind}/{self.index}"


def make_stroke_id(stage: str, part: str, kind: str, index: int) -> str:
    """선 ID 문자열을 만든다. 형식이 틀리면 ValueError."""
    return str(parse_stroke_id(f"{stage}/{part}/{kind}/{index}"))


def parse_stroke_id(text: str) -> StrokeId:
    """선 ID 문자열을 나눈다. 형식이 틀리거나 단계가 없는 값이면 ValueError."""
    m = _ID_RE.fullmatch(text)
    if not m:
        raise ValueError(f"선 ID 형식이 아닙니다: {text!r} (예: line/arm.left.upper/outer/0)")
    if m["stage"] not in STAGES:
        raise ValueError(f"알 수 없는 단계: {m['stage']!r} (가능: {', '.join(STAGES)})")
    return StrokeId(m["stage"], m["part"], m["kind"], int(m["index"]))


def stroke_seed(stroke_id: str, pass_index: int = 0) -> int:
    """선 ID와 패스 번호로 만든 64비트 시드. 실행, 프로세스, 다른 선과 무관하게 같다."""
    parse_stroke_id(stroke_id)
    if pass_index < 0:
        raise ValueError(f"패스 번호는 0 이상이어야 합니다: {pass_index}")
    digest = hashlib.blake2b(f"{stroke_id}\x1f{pass_index}".encode("utf-8"),
                             digest_size=8, person=b"drawsmith-seed").digest()
    return int.from_bytes(digest, "little")


def stroke_rng(stroke_id: str, pass_index: int = 0) -> np.random.Generator:
    """그 선 전용 난수 생성기 (PCG64)."""
    return np.random.Generator(np.random.PCG64(stroke_seed(stroke_id, pass_index)))
