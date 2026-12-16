"""고정 렌더 환경 검사 (ARCHITECTURE.md D-06).

실행: python3 -m drawsmith.env
종료 코드: 0 = 일치, 1 = 불일치. 불일치 항목은 표준 오류로 출력한다.
고정값 하나에 ` | `로 여러 값을 적으면 그중 하나와 같으면 일치다 (예: platform, 기록 20261216-2236).
"""
from __future__ import annotations

import platform
import re
import sys
from pathlib import Path

LOCK_PATH = Path(__file__).resolve().parent.parent / "requirements.lock"


def read_lock(path: Path = LOCK_PATH) -> dict[str, str]:
    """requirements.lock에서 고정 버전을 읽는다. 주석 줄의 `# 이름 == 값`도 읽는다."""
    pins: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.lstrip("#").strip()
        m = re.fullmatch(r"([A-Za-z0-9_.\-]+)\s*==\s*([^\s(|]+(?:\s[^\s(|]+)?(?:\s*\|\s*[^\s(|]+(?:\s[^\s(|]+)?)*)(?:\s+\(.*\))?", line)
        if m:
            pins[m.group(1).lower()] = " | ".join(v.strip() for v in m.group(2).split("|"))
    return pins


def current() -> dict[str, str]:
    """지금 실행 환경의 버전."""
    found = {
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.machine()}",
    }
    try:
        import numpy
        found["numpy"] = numpy.__version__
    except ImportError:
        found["numpy"] = "없음"
    try:
        import PIL
        from PIL import features
        found["pillow"] = PIL.__version__
        found["freetype2"] = features.version("freetype2") or "없음"
    except ImportError:
        found["pillow"] = "없음"
        found["freetype2"] = "없음"
    return found


def allowed(want: str) -> list[str]:
    """고정값 문자열에서 허용하는 값 목록. ` | `로 나눈다."""
    return [v.strip() for v in want.split("|")]


def mismatches(pins: dict[str, str] | None = None, found: dict[str, str] | None = None) -> list[str]:
    """고정 버전과 다른 항목 목록. 비어 있으면 일치."""
    pins = read_lock() if pins is None else pins
    found = current() if found is None else found
    return [f"{name}: 고정 {want}, 현재 {found.get(name, '없음')}"
            for name, want in pins.items() if found.get(name) not in allowed(want)]


def main() -> int:
    diff = mismatches()
    if diff:
        print("고정 렌더 환경과 다릅니다. 픽셀 단위 결정성을 보장하지 않습니다.", file=sys.stderr)
        for d in diff:
            print(f"  - {d}", file=sys.stderr)
        return 1
    print("고정 렌더 환경과 일치합니다.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
