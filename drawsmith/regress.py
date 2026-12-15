"""이미지 회귀 검사와 기준 이미지 갱신 (ARCHITECTURE.md D-12, 스펙 "이미지 회귀").

흐름
1. `drawsmith regress [그림 폴더] [--baselines 기준 폴더]`
   모든 검사 대상을 그려 기준 이미지와 비교한다. 다르거나 기준이 없으면 종료 코드 1.
2. `--update`  후보 이미지, 차이 이미지, 후보 메타데이터를 후보 폴더에 만든다. 기준은 건드리지 않는다.
3. 검토자가 차이 이미지를 보고 승인하면 `--approve`로 후보를 기준 폴더로 옮기고 승인 날짜를 적는다.

검사 대상
- 그림 폴더를 주면 그 폴더 바로 아래의 `<이름>.drawing.json`이 대상이다. 기준 이미지는 `<이름>.png`, `<이름>.json`이다.
  기준 폴더를 따로 주지 않으면 그림 폴더에서 찾는다. 폴더 구조와 이름 규칙은 부르는 쪽이 정한다.
- 그림 폴더를 주지 않으면 도구 저장소의 고정 선 묶음을 `tests/baselines/`와 비교한다 (래스터라이저 회귀).
- 그림 파일 짝이 없는 기준 이미지는 알려만 준다. 지운 것인지 빠뜨린 것인지는 부르는 쪽이 판단한다.

저장 형식
- 인물 잉크 레이어만 8비트 회색조+알파 PNG(LA)로 저장한다. L은 0(먹), A는 잉크 농도 × 255.
- "픽셀 차이 0"은 이 8비트 값으로 판정한다.
- 메타데이터 `.json`: 엔진 버전(git 커밋), 입력 해시, 픽셀 해시, 잉크 원본(float64) 해시, 크기, 렌더 환경, 승인 날짜.
  8비트 픽셀은 같은데 원본 해시만 다르면 통과로 보고 경고만 낸다.
"""
from __future__ import annotations

import datetime as _dt
import functools
import hashlib
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
from zoneinfo import ZoneInfo

import numpy as np
from PIL import Image

from drawsmith import env

ROOT = Path(__file__).resolve().parent.parent
BASELINE_DIR = ROOT / "tests" / "baselines"
CANDIDATE_DIR = ROOT / "out" / "regress"
TIMEZONE = ZoneInfo("Asia/Seoul")


@dataclass(frozen=True)
class Case:
    """검사 대상 하나. 이름은 기준 이미지 파일 이름이 된다."""
    name: str
    render: Callable[[], np.ndarray]
    input_digest: Callable[[], str]


def _fixture_case() -> Case:
    from drawsmith.render import fixture

    def input_digest() -> str:
        h = hashlib.sha256(f"{fixture.WIDTH}x{fixture.HEIGHT}|".encode())
        for arr in (a for stroke in fixture.fixture_strokes() for a in stroke):
            h.update(f"{arr.shape}|{arr.dtype.str}|".encode())
            h.update(np.ascontiguousarray(arr).tobytes())
        return h.hexdigest()

    return Case("m0_fixture_strokes", fixture.render_fixture, input_digest)


def default_cases() -> list[Case]:
    """그림 폴더를 주지 않았을 때의 검사 대상: 고정 선 묶음."""
    return [_fixture_case()]


DRAWING_SUFFIX = ".drawing.json"


def drawing_cases(folder) -> list[Case]:
    """폴더 바로 아래의 `<이름>.drawing.json`마다 검사 대상 하나 (이름 순).

    잉크는 렌더 기본(보이는 레이어)과 같다. 입력 해시는 정규화한 그림 파일 내용으로 구해,
    줄바꿈이나 키 순서만 다른 파일은 같은 입력으로 본다. 폴더가 없으면 FileNotFoundError.
    """
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"그림 폴더가 없습니다: {folder}")
    return [_drawing_case(p) for p in sorted(folder.glob(f"*{DRAWING_SUFFIX}")) if p.is_file()]


def _drawing_case(path: Path) -> Case:
    from drawsmith.drawing import document
    from drawsmith.render.compose import render_ink

    def render() -> np.ndarray:
        return render_ink(document.load(path))

    def input_digest() -> str:
        return hashlib.sha256(document.dumps(document.load(path)).encode("utf-8")).hexdigest()

    return Case(path.name[: -len(DRAWING_SUFFIX)], render, input_digest)


def unpaired_baselines(cases: list[Case], baseline_dir: Path) -> list[str]:
    """기준 폴더에 있지만 검사 대상에 없는 기준 이미지 이름 (차이 이미지 `*.diff.png`는 뺀다)."""
    if not baseline_dir.is_dir():
        return []
    names = {c.name for c in cases}
    return sorted(p.stem for p in baseline_dir.glob("*.png")
                  if not p.name.endswith(".diff.png") and p.stem not in names)


# ---------- 변환과 해시 ----------

def ink_to_alpha(ink: np.ndarray) -> np.ndarray:
    """잉크 농도(0~1, float) → 8비트 알파. 반값은 짝수 쪽으로 반올림한다."""
    if ink.ndim != 2:
        raise ValueError(f"잉크 레이어는 2차원이어야 합니다: {ink.shape}")
    if not np.all(np.isfinite(ink)) or ink.min() < 0.0 or ink.max() > 1.0:
        raise ValueError("잉크 농도는 0~1의 유한한 값이어야 합니다.")
    return np.round(ink * 255.0).astype(np.uint8)


def array_digest(a: np.ndarray) -> str:
    h = hashlib.sha256(f"{a.shape}|{a.dtype.str}|".encode())
    h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def save_png(alpha: np.ndarray, path: Path) -> None:
    la = np.stack([np.zeros_like(alpha), alpha], axis=-1)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(la, mode="LA").save(path, optimize=True)


def load_png(path: Path) -> np.ndarray:
    """저장한 PNG의 알파(잉크) 채널."""
    with Image.open(path) as im:
        if im.mode != "LA":
            raise ValueError(f"기준 이미지는 LA 모드여야 합니다: {path} ({im.mode})")
        return np.asarray(im)[:, :, 1].copy()


@functools.lru_cache(maxsize=1)
def engine_version() -> str:
    """git 커밋 짧은 해시. 커밋하지 않은 변경이 있으면 `-dirty`. 프로세스당 한 번만 확인한다."""
    try:
        head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT,
                               capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return head + ("-dirty" if dirty else "")


# ---------- 비교 ----------

@dataclass(frozen=True)
class Diff:
    changed: int                          # 다른 픽셀 수
    bbox: tuple[int, int, int, int] | None  # (x0, y0, x1, y1), x1·y1은 포함하지 않음
    max_delta: int                        # 알파 최대 차이 (0~255)


def compare(base: np.ndarray, new: np.ndarray) -> Diff:
    if base.shape != new.shape:
        raise ValueError(f"크기가 다릅니다: 기준 {base.shape}, 새 그림 {new.shape}")
    delta = np.abs(base.astype(np.int16) - new.astype(np.int16))
    ys, xs = np.nonzero(delta)
    if len(xs) == 0:
        return Diff(0, None, 0)
    return Diff(len(xs), (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1),
                int(delta.max()))


def diff_image(base: np.ndarray | None, new: np.ndarray) -> Image.Image:
    """흰 바탕에 공통 잉크는 연한 회색, 진해진 픽셀은 빨강, 연해진 픽셀은 파랑.

    1/255 차이도 보이도록 바뀐 픽셀은 최소 40% 세기로 칠한다.
    """
    base = np.zeros_like(new) if base is None else base
    common = np.minimum(base, new).astype(np.float64) / 255.0
    delta = new.astype(np.int16) - base.astype(np.int16)
    strength = np.where(delta != 0, 0.4 + 0.6 * np.abs(delta) / 255.0, 0.0)[..., None]
    rgb = np.repeat((1.0 - 0.35 * common)[..., None], 3, axis=-1)
    color = np.where((delta > 0)[..., None], np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.2, 1.0]))
    rgb = rgb * (1.0 - strength) + color * strength
    return Image.fromarray(np.round(np.clip(rgb, 0, 1) * 255).astype(np.uint8), mode="RGB")


# ---------- 동작 ----------

@dataclass
class Result:
    name: str
    status: str          # same, changed, missing
    diff: Diff | None
    warnings: list[str]


def _render(case: Case) -> tuple[np.ndarray, dict]:
    ink = case.render()
    alpha = ink_to_alpha(ink)
    meta = {
        "case": case.name,
        "engine_version": engine_version(),
        "input_sha256": case.input_digest(),
        "pixels_sha256": array_digest(alpha),
        "ink_float64_sha256": array_digest(np.ascontiguousarray(ink, dtype=np.float64)),
        "size": [int(alpha.shape[1]), int(alpha.shape[0])],
        "environment": env.current(),
    }
    return alpha, meta


def check(cases: list[Case], baseline_dir: Path = BASELINE_DIR) -> list[Result]:
    results = []
    for case in cases:
        alpha, meta = _render(case)
        png, js = baseline_dir / f"{case.name}.png", baseline_dir / f"{case.name}.json"
        if not png.exists() or not js.exists():
            results.append(Result(case.name, "missing", None, []))
            continue
        base = load_png(png)
        base_meta = json.loads(js.read_text(encoding="utf-8"))
        warnings = []
        if base.shape != alpha.shape:
            results.append(Result(case.name, "changed",
                                  Diff(alpha.size, (0, 0, alpha.shape[1], alpha.shape[0]), 255),
                                  [f"크기가 다릅니다: 기준 {base.shape[::-1]}, 새 그림 {alpha.shape[::-1]}"]))
            continue
        d = compare(base, alpha)
        if base_meta.get("input_sha256") != meta["input_sha256"]:
            warnings.append("입력 해시가 기준과 다릅니다 (입력이 바뀜).")
        if d.changed == 0 and base_meta.get("ink_float64_sha256") != meta["ink_float64_sha256"]:
            warnings.append("8비트 픽셀은 같지만 잉크 원본(float64) 해시가 다릅니다.")
        results.append(Result(case.name, "same" if d.changed == 0 else "changed", d, warnings))
    return results


def update(cases: list[Case], baseline_dir: Path = BASELINE_DIR,
           candidate_dir: Path = CANDIDATE_DIR) -> list[Result]:
    """후보, 차이 이미지, 후보 메타데이터를 만든다. 기준은 바꾸지 않는다."""
    results = []
    for case in cases:
        alpha, meta = _render(case)
        png = baseline_dir / f"{case.name}.png"
        base = load_png(png) if png.exists() else None
        if base is not None and base.shape != alpha.shape:
            base = None
        save_png(alpha, candidate_dir / f"{case.name}.png")
        diff_image(base, alpha).save(candidate_dir / f"{case.name}.diff.png", optimize=True)
        (candidate_dir / f"{case.name}.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if base is None:
            results.append(Result(case.name, "missing", None, []))
        else:
            d = compare(base, alpha)
            results.append(Result(case.name, "same" if d.changed == 0 else "changed", d, []))
    return results


def approve(cases: list[Case], baseline_dir: Path = BASELINE_DIR,
            candidate_dir: Path = CANDIDATE_DIR, today: _dt.date | None = None) -> list[str]:
    """후보를 기준으로 옮긴다. 후보가 없거나 지금 렌더와 다르면 ValueError (아무것도 바꾸지 않음)."""
    today = today or _dt.datetime.now(TIMEZONE).date()
    staged = []
    for case in cases:
        png, js = candidate_dir / f"{case.name}.png", candidate_dir / f"{case.name}.json"
        if not png.exists() or not js.exists():
            raise ValueError(f"{case.name}: 후보가 없습니다. 먼저 `regress --update`를 실행하세요.")
        cand = load_png(png)
        meta = json.loads(js.read_text(encoding="utf-8"))
        alpha, now_meta = _render(case)
        if cand.shape != alpha.shape or compare(cand, alpha).changed:
            raise ValueError(f"{case.name}: 후보가 지금 렌더와 다릅니다. `regress --update`를 다시 실행하세요.")
        if meta.get("input_sha256") != now_meta["input_sha256"]:
            raise ValueError(f"{case.name}: 후보의 입력 해시가 지금과 다릅니다. `regress --update`를 다시 실행하세요.")
        meta["approved_on"] = today.isoformat()
        staged.append((case.name, alpha, meta))
    for name, alpha, meta in staged:
        save_png(alpha, baseline_dir / f"{name}.png")
        (baseline_dir / f"{name}.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return [name for name, _, _ in staged]


# ---------- 명령 ----------

def _describe(r: Result) -> str:
    if r.status == "same":
        return f"{r.name}: 같음"
    if r.status == "missing":
        return f"{r.name}: 기준 없음"
    x0, y0, x1, y1 = r.diff.bbox
    return (f"{r.name}: 다름. 픽셀 {r.diff.changed}개, 범위 x {x0}~{x1 - 1}, y {y0}~{y1 - 1}, "
            f"최대 차이 {r.diff.max_delta}/255")


def run(update_flag: bool = False, approve_flag: bool = False, cases: list[Case] | None = None,
        folder=None, baselines=None, candidates=None) -> int:
    """`drawsmith regress` 본체. 종료 코드 0 = 모두 같음 또는 작업 성공, 1 = 차이·기준 없음·실패.

    folder: 그림 폴더. 주지 않으면 고정 선 묶음과 `tests/baselines/`.
    baselines: 기준 폴더. 주지 않으면 그림 폴더 (그림 폴더도 없으면 `tests/baselines/`).
    candidates: 후보 폴더. 주지 않으면 도구 저장소의 `out/regress/` (그림 폴더면 그 아래 기준 폴더 이름).
    """
    from drawsmith.drawing.document import DrawingError

    if folder is None and baselines is not None:
        print("--baselines는 그림 폴더와 함께 씁니다.", file=sys.stderr)
        return 2
    baseline_dir = Path(baselines) if baselines else (Path(folder) if folder else BASELINE_DIR)
    if candidates:
        candidate_dir = Path(candidates)
    else:
        candidate_dir = CANDIDATE_DIR / baseline_dir.resolve().name if folder else CANDIDATE_DIR
    if candidate_dir.resolve() == baseline_dir.resolve():
        print("후보 폴더와 기준 폴더가 같으면 --update가 기준 이미지를 덮어씁니다. 다른 폴더를 주세요.", file=sys.stderr)
        return 2
    if cases is None:
        try:
            cases = drawing_cases(folder) if folder else default_cases()
        except FileNotFoundError as e:
            print(e, file=sys.stderr)
            return 1
        if folder and not cases:
            print(f"그림 폴더에 `*{DRAWING_SUFFIX}` 파일이 없습니다: {folder}", file=sys.stderr)
            return 1
    try:
        return _run(cases, update_flag, approve_flag, baseline_dir, candidate_dir)
    except DrawingError as e:
        print(f"그림 파일 오류: {e}", file=sys.stderr)
        return 1


def _run(cases, update_flag, approve_flag, baseline_dir: Path, candidate_dir: Path) -> int:
    env_diff = env.mismatches()
    if env_diff:
        print("고정 렌더 환경과 다릅니다:", file=sys.stderr)
        for d in env_diff:
            print(f"  - {d}", file=sys.stderr)
        if approve_flag:
            print("고정 렌더 환경이 아니면 기준 이미지를 승인할 수 없습니다.", file=sys.stderr)
            return 1

    if update_flag and approve_flag:
        print("--update와 --approve는 따로 실행하세요. 차이 이미지를 본 뒤 승인합니다.", file=sys.stderr)
        return 2

    if approve_flag:
        try:
            names = approve(cases, baseline_dir, candidate_dir)
        except ValueError as e:
            print(e, file=sys.stderr)
            return 1
        for n in names:
            print(f"{n}: 기준 이미지로 승인")
        return 0

    if update_flag:
        results = update(cases, baseline_dir, candidate_dir)
        for r in results:
            print(_describe(r))
        _print_unpaired(cases, baseline_dir)
        print(f"후보와 차이 이미지: {candidate_dir}")
        print("확인 후 같은 인자에 --update 대신 --approve를 붙여 승인합니다.")
        return 0

    results = check(cases, baseline_dir)
    for r in results:
        print(_describe(r))
        for w in r.warnings:
            print(f"  경고: {w}")
    _print_unpaired(cases, baseline_dir)
    return 0 if all(r.status == "same" for r in results) else 1


def _print_unpaired(cases, baseline_dir: Path) -> None:
    for name in unpaired_baselines(cases, baseline_dir):
        print(f"{name}: 그림 파일 없음 (기준 이미지만 있음, 결과에 반영하지 않음)")
