"""사진 맞추기의 파일 읽기와 잘못 알리기 (ARCHITECTURE.md D-33)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


class PhotoError(Exception):
    """입력 파일의 잘못. 명령은 종료 코드 1로 끝난다."""

    def __init__(self, message: str, where: str = ""):
        super().__init__(f"{where}: {message}" if where else message)
        self.message, self.where = message, where


def read(path, form: str) -> dict:
    """형식 이름이 맞는 JSON 파일."""
    try:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise PhotoError(f"JSON이 아닙니다: {exc}", str(path)) from exc
    if not isinstance(d, dict) or d.get("format") != form:
        raise PhotoError(f"format이 {form}이어야 합니다.", str(path))
    return d


def known(d: dict, keys: set, where: str) -> dict:
    """모르는 키가 있으면 알린다. 오타가 조용히 묻히지 않게 한다."""
    extra = set(d) - keys
    if extra:
        raise PhotoError(f"모르는 키입니다: {', '.join(sorted(extra))}", where)
    return d


def beside(path, name: str) -> Path:
    """파일 안에 적힌 이름은 그 파일이 놓인 폴더에서 찾는다."""
    p = Path(name)
    return p if p.is_absolute() else Path(path).resolve().parent / p


def photo(path) -> np.ndarray:
    """사진을 바로 세워 (세로, 가로, 3) 8비트로 읽는다."""
    with Image.open(path) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
