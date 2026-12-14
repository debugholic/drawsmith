"""골격·자세 파일 읽기 (ARCHITECTURE.md D-03).

파일을 읽어 `skeleton.schema`로 검사한다. 오류는 모두 `SkeletonError`다.
- 골격 파일: 체형 파일(`skeleton` 키를 가진 객체) 또는 골격 객체(`format`이 `drawsmith.skeleton/1`) 그대로.
- 자세 파일: `drawsmith.pose/1`. 관절 이름은 골격에 있어야 한다.
"""
from __future__ import annotations

import json
from pathlib import Path

from drawsmith.skeleton import schema
from drawsmith.skeleton.schema import Pose, Skeleton, SkeletonError


def read_json(path: str | Path, kind: str):
    try:
        text = Path(path).read_text(encoding="utf-8")
    except FileNotFoundError:
        raise SkeletonError(f"{kind}이 없습니다: {path}") from None
    except (IsADirectoryError, UnicodeDecodeError) as exc:
        raise SkeletonError(f"{kind}을 읽을 수 없습니다: {path} ({exc.__class__.__name__})") from None
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise SkeletonError(f"{kind}이 JSON이 아닙니다: {exc.msg} (줄 {exc.lineno}, 칸 {exc.colno})") from None


def skeleton_from_data(data) -> Skeleton:
    if isinstance(data, dict) and data.get("format") == schema.SKELETON_FORMAT:
        return schema.parse_skeleton(data, "")
    return schema.parse_body(data)


def load_skeleton(path: str | Path) -> Skeleton:
    return skeleton_from_data(read_json(path, "골격 파일"))


def load_pose(path: str | Path, skeleton: Skeleton) -> Pose:
    return schema.parse_pose(read_json(path, "자세 파일"), skeleton)
