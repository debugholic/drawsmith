"""check 리포트: 판정 라벨(시트용 한 줄)과 판정별 개수 (ARCHITECTURE.md D-10).

규칙 평가 결과(`rules.Result`)를 받아 글로만 바꾼다. 측정이나 판정은 하지 않는다.
"""
from __future__ import annotations

STATUSES = ("pass", "fail", "n/a", "error")

STATUS_LABEL = {"pass": "통과", "fail": "위반", "n/a": "해당 없음", "error": "오류"}


def label(res) -> str:
    """시트 라벨용 한 줄. 예: `R-002 통과 1.52 (1.4~1.6)`."""
    head = f"{res.rule.id} {STATUS_LABEL[res.status]}"
    if res.status in ("n/a", "error"):
        return f"{head} ({res.reason})" if res.reason else head
    return f"{head} {_fmt(res.value)} ({expect_text(res.rule.data['expect'])})"


def expect_text(e: dict) -> str:
    if "is" in e:
        return "참이어야 함" if e["is"] else "거짓이어야 함"
    if "min" in e and "max" in e:
        return f"{_fmt(e['min'])}~{_fmt(e['max'])}"
    return f"≥ {_fmt(e['min'])}" if "min" in e else f"≤ {_fmt(e['max'])}"


def _fmt(v) -> str:
    if isinstance(v, bool):
        return "참" if v else "거짓"
    return f"{v:.4g}"


def summary(results) -> dict:
    return {s: sum(r.status == s for r in results) for s in STATUSES}
