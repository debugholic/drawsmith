"""도구 M1 검수 (t26, 스펙 "검수 기준 > 도구").

검수 기준마다 테스트 하나다. 각 테스트는 명령(`drawsmith.cli`)이나 그림 파일을 거쳐 기준 문장을 그대로 확인한다.
세부 동작 검사는 모듈별 테스트 파일에 있다.
"""
from __future__ import annotations

import ast
import contextlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from drawsmith import cli
from drawsmith.core.spline import Spline3
from drawsmith.drawing import document, edit
from drawsmith.render import compose

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).parent / "fixtures"
BODY = FIXTURES / "stick.skeleton.json"
POSE = json.loads((FIXTURES / "stick.pose.json").read_text(encoding="utf-8"))
BRUSH = {"wobble": 20, "passes": 4, "jitter": 1.0, "taper": [0.1, 0.2]}


def run(*argv) -> tuple[int, dict]:
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
        code = cli.main([*map(str, argv), "--json"])
    return code, json.loads(out.getvalue())


def line(sid, points, width=4.0, **extra):
    return {"id": sid, "layer": "line", "points": [list(p) for p in points], "width": width, **extra}


def ink(path) -> np.ndarray:
    return compose.render_ink(document.load(path))


class ToolAcceptanceTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.d = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def drawing(self, strokes, size=(400, 300)) -> Path:
        path = self.d / "a.drawing.json"
        self.assertEqual(run("new", path, "--size", *size, "--layer", "line")[0], 0)
        (self.d / "s.json").write_text(json.dumps(strokes), encoding="utf-8")
        self.assertEqual(run("stroke", "add", path, self.d / "s.json")[0], 0)
        return path

    def pose_file(self, **change) -> Path:
        path = self.d / f"p{len(list(self.d.glob('p*.json')))}.json"
        path.write_text(json.dumps({**POSE, **change}), encoding="utf-8")
        return path

    def test_ac1_render_twice_same_pixels(self):
        """같은 그림 파일을 같은 명령으로 두 번 렌더하면 픽셀 차이가 0이다. 두 번째는 별도 프로세스."""
        path = self.drawing([line("line/arm.left/outer/0", [(50, 50), (200, 80), (300, 60)], brush=BRUSH)])
        a = self.d / "a.png"
        code, first = run("render", path, "-o", a)
        self.assertEqual(code, 0)
        env = {**os.environ, "PYTHONHASHSEED": "7", "PYTHONPATH": str(ROOT)}
        res = subprocess.run([sys.executable, "-m", "drawsmith", "render", str(path), "-o", str(self.d / "b.png"),
                              "--json"], capture_output=True, text=True, env=env, check=True)
        self.assertEqual(json.loads(res.stdout)["pixels_sha256"], first["pixels_sha256"])
        self.assertTrue(np.array_equal(np.asarray(Image.open(a)), np.asarray(Image.open(self.d / "b.png"))))

    def test_ac2_prefix_remove_and_add_changes_only_inside_bbox(self):
        """`arm.left` 접두어 선을 빼고 새 선을 넣으면, 두 명령이 알려 준 범위의 합집합 밖은 픽셀 차이가 0이다.

        브러시 흔들림(최대 20 px)과 필압 떨림이 있어도 성립해야 한다.
        """
        path = self.drawing([line("line/arm.left/outer/0", [(50, 50), (200, 80), (300, 60)], brush=BRUSH),
                             line("line/leg/outer/0", [(20, 250), (380, 250)], brush=BRUSH)])
        before = ink(path)
        _, removed = run("erase", path, "--prefix", "line/arm.left")
        (self.d / "n.json").write_text(json.dumps(line("line/arm.left/outer/1", [(60, 120), (250, 140)],
                                                       brush=BRUSH)), encoding="utf-8")
        _, added = run("stroke", "add", path, self.d / "n.json")
        after = ink(path)
        self.assertEqual(removed["changed"], ["line/arm.left/outer/0"])
        x0, y0 = min(removed["bbox"][0], added["bbox"][0]), min(removed["bbox"][1], added["bbox"][1])
        x1, y1 = max(removed["bbox"][2], added["bbox"][2]), max(removed["bbox"][3], added["bbox"][3])
        ys, xs = np.nonzero(before != after)
        self.assertGreater(len(xs), 0)
        # 픽셀 (x, y)의 중심은 (x + 0.5, y + 0.5)다.
        outside = (xs + 0.5 < x0) | (xs + 0.5 > x1) | (ys + 0.5 < y0) | (ys + 0.5 > y1)
        self.assertEqual(int(outside.sum()), 0)
        self.assertTrue(np.array_equal(before[240:, :], after[240:, :]), "다리 선 쪽은 그대로")

    def test_ac3_front_left_foot_on_screen_right_named_left(self):
        """정면에서 인물 왼발 관절은 화면 오른쪽(카메라 목표점보다 큰 x)에 오고, 결과 이름은 그대로 left다."""
        code, r = run("skeleton", BODY, self.pose_file(camera={"view": "front"}))
        self.assertEqual(code, 0)
        foot = next(j for j in r["joints"] if j["name"] == "leg.left.c")
        self.assertGreater(foot["screen"][0], 0)
        self.assertGreater(foot["pixel"][0], cli.SKELETON_ORIGIN[0])

    def test_ac4_views_give_different_length_angle_and_ratio(self):
        """한 자세를 정면, 3/4, 측면, 위, 아래로 투영하면 먼 팔다리의 화면 길이·각도·단축 비율이 시점마다 다르다."""
        seen = {}
        for view in ("front", "three_quarter_left", "side_left", "top", "bottom"):
            # 픽셀은 1/1024 단위로 반올림되므로 그림 크기에 맞는 배율을 준다.
            code, r = run("skeleton", BODY, self.pose_file(camera={"view": view}), "--scale", 240)
            self.assertEqual(code, 0)
            px = {j["name"]: np.array(j["pixel"]) for j in r["joints"]}
            v = px["leg.left.c"] - px["leg.left.b"]
            ratio = next(b for b in r["bones"] if b["to"] == "leg.left.c")["foreshortening"]
            seen[view] = (round(float(np.hypot(*v)), 3), round(float(np.degrees(np.arctan2(v[1], v[0]))), 3),
                          round(ratio, 6))
        for k in range(3):
            self.assertEqual(len({s[k] for s in seen.values()}), 5, seen)

    def test_ac5_curve_change_moves_spine_joints_onto_new_curve(self):
        """관절 값은 그대로 두고 동세 곡선만 바꾸면, 척추 관절이 새 곡선 위에 있고 꺾이지 않는다."""
        for bend in (0.2, 0.7):
            pts = [[0, 4, 0], [bend, 5, 0], [0, 6, 0]]
            code, r = run("skeleton", BODY, self.pose_file(curves=[{"id": "line", "points": pts,
                                                                   "joints": ["root", "spine", "top"]}]))
            self.assertEqual(code, 0)
            pos = {j["name"]: np.array(j["position"]) for j in r["joints"]}
            dense = Spline3(pts).sample(4001)
            for name in ("root", "spine", "top"):
                self.assertLess(np.min(np.linalg.norm(dense - pos[name], axis=1)), 1e-3, (bend, name))
            a, b = pos["spine"] - pos["root"], pos["top"] - pos["spine"]
            turn = np.degrees(np.arccos(a @ b / np.linalg.norm(a) / np.linalg.norm(b)))
            self.assertLess(turn, 90.0, "이웃 관절 사이가 곡선에서 되돌아 꺾이지 않음")

    def test_ac6_trace_returns_source_layer_and_covering_eraser(self):
        """출처를 붙여 넣은 선 ID를 조회하면 그 출처, 레이어, 그 선을 덮은 지우개 획이 나온다."""
        source = {"why": "팔 바깥 윤곽", "rule": "R-002"}
        path = self.drawing([line("line/arm.left/outer/0", [(50, 150), (350, 150)], source=source)])
        (self.d / "e.json").write_text(json.dumps({"id": "erase/arm/fix/0", "layers": ["line"],
                                                   "points": [[200, 100], [200, 200]], "width": 10}),
                                       encoding="utf-8")
        self.assertEqual(run("erase", path, "--path", self.d / "e.json")[0], 0)
        code, r = run("trace", path, "line/arm.left/outer/0")
        self.assertEqual(code, 0)
        self.assertEqual((r["source"], r["layer"]), (source, "line"))
        self.assertEqual([e["id"] for e in r["erasers"]], ["erase/arm/fix/0"])

    def test_ac7_pressure_not_repeating_differs_by_id_same_on_rebuild(self):
        """필압 떨림을 켠 선: 한 간격이 그대로 반복되지 않고, ID가 다르면 모양이 다르고, 같은 ID면 값이 같다."""
        from drawsmith.render.brush import pressure_profile
        s = np.arange(0.0, 1500.0, 1.0)
        a, b = pressure_profile("line/a/0/0", s), pressure_profile("line/b/0/0", s)
        np.testing.assert_array_equal(a, pressure_profile("line/a/0/0", s))
        self.assertGreater(float(np.abs(a - b).mean()), 0.05)
        x = a - a.mean()
        ac = np.correlate(x, x, "full")[len(x) - 1:] / (x @ x)
        self.assertLess(float(ac[20:].max()), 0.9, "어느 간격으로 밀어도 거의 같은 모양이 되지 않음")

    def test_ac8_eraser_lightens_only_where_it_passes(self):
        """지우개 획이 지난 부분만 연해지고, 다시 렌더하면 픽셀이 같다."""
        path = self.drawing([line("line/arm/outer/0", [(50, 150), (350, 150)], width=6)])
        before = ink(path)
        (self.d / "e.json").write_text(json.dumps({"id": "erase/arm/cut/0", "layers": ["line"],
                                                   "points": [[200, 100], [200, 200]], "width": 10}),
                                       encoding="utf-8")
        _, r = run("erase", path, "--path", self.d / "e.json")
        after = ink(path)
        ys, xs = np.nonzero(before != after)
        self.assertGreater(len(xs), 0)
        self.assertTrue(np.all(after <= before))
        x0, y0, x1, y1 = r["bbox"]
        self.assertTrue(np.all((xs + 0.5 >= x0) & (xs + 0.5 <= x1) & (ys + 0.5 >= y0) & (ys + 0.5 <= y1)))
        np.testing.assert_array_equal(after, ink(path))

    def test_ac9_check_report_has_value_range_status_and_evidence(self):
        """규칙 검사 리포트에 측정값, 기대 범위, 통과 여부, 근거 기준점·선 ID가 나온다."""
        path = self.drawing([line("line/arm/outer/0", [(50, 100), (50, 220)], width=2)])
        doc = document.load(path)
        edit.set_landmark(doc, "a", [0, 0])
        edit.set_landmark(doc, "b", [30, 40])
        document.save(doc, path)
        rules = self.d / "rules"
        rules.mkdir()
        for rid, measure, expect in (("R-1", {"op": "distance", "from": "lm:a", "to": "lm:b"}, {"min": 40, "max": 60}),
                                     ("R-2", {"op": "bbox", "of": "strokes:line/arm", "get": "height"}, {"max": 100})):
            (rules / f"{rid}.json").write_text(json.dumps({"format": "drawsmith.rule/1", "id": rid,
                                                           "measure": measure, "expect": expect}), encoding="utf-8")
        code, r = run("check", path, rules)
        self.assertEqual(code, 4)
        got = {x["id"]: x for x in r["results"]}
        self.assertEqual((got["R-1"]["value"], got["R-1"]["expect"], got["R-1"]["status"]),
                         (50.0, {"min": 40, "max": 60}, "pass"))
        self.assertEqual(got["R-1"]["evidence"]["landmarks"], ["a", "b"])
        self.assertEqual((got["R-2"]["value"], got["R-2"]["status"]), (120.0, "fail"))
        self.assertEqual(got["R-2"]["evidence"]["strokes"], ["line/arm/outer/0"])


BODY_WORDS = re.compile(r"등신|머리|목덜미|어깨|쇄골|가슴|허리|골반|엉덩|팔|다리|무릎|발목|손목|"
                        r"\b(arm|leg|torso|spine|head|neck|shoulder|chest|waist|pelvis|hip|knee|elbow|wrist|ankle)s?\b")
"""부위 이름. 체형·자세·인체 규칙이 코드에 들어오면 이 이름이 함께 들어온다.
한 글자 '목'은 '목표', '목록'과 겹쳐 뺐다. 영어는 소문자 낱말만 본다 (git의 'HEAD' 제외).
'체형 파일'처럼 입력 파일 종류를 부르는 말은 값이 아니라서 찾지 않는다."""
STRING_ALLOW = {
    "drawsmith/render/fixture.py": "M0 결정성·회귀 검사용 고정 선 묶음의 선 ID 부위 이름",
    "drawsmith/core/ids.py": "선 ID 형식 오류 메시지의 예시",
    "drawsmith/figure/bodymesh.py": "골격 파일 형식 키 head·tail (뼈의 시작·끝 관절 이름 자리, 몸 부위가 아님)",
}
DATA_ALLOW_DIRS = {"tests", "archive", "spikes", "docs", ".github", ".git", ".venv", "out"}  # out/은 gitignore된 그림 결과 폴더
"""데이터 파일 검사에서 빼는 폴더. 테스트용 고정 데이터와 기록, git에 안 들어가는 가상환경(.venv)이다."""
DATA_SUFFIXES = {".json", ".yaml", ".yml", ".csv", ".toml", ".npy", ".npz"}


def _docstring_ids(tree) -> set[int]:
    ids = set()
    for n in ast.walk(tree):
        body = getattr(n, "body", None)
        if isinstance(body, list):
            for x in body:
                if isinstance(x, ast.Expr) and isinstance(x.value, ast.Constant) and isinstance(x.value.value, str):
                    ids.add(id(x.value))
    return ids


class NoBodyKnowledgeTest(unittest.TestCase):
    """AC-10: 도구 저장소에 체형, 자세, 인체 규칙 값이 없다 (번들 폰트와 테스트용 고정 데이터 제외)."""

    def test_ac10_code_has_no_body_strings_or_constants(self):
        found = []
        for f in sorted((ROOT / "drawsmith").rglob("*.py")):
            rel = f.relative_to(ROOT).as_posix()
            src = f.read_text(encoding="utf-8")
            tree = ast.parse(src)
            docs = _docstring_ids(tree)
            if rel not in STRING_ALLOW:
                for n in ast.walk(tree):
                    if (isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs
                            and BODY_WORDS.search(n.value)):
                        found.append(f"{rel}:{n.lineno} 문자열 {n.value!r}")
            lines = src.splitlines()
            for i, n in enumerate(tree.body):
                if not isinstance(n, (ast.Assign, ast.AnnAssign)) or n.value is None:
                    continue
                if not any(isinstance(c, ast.Constant) and type(c.value) in (int, float) for c in ast.walk(n.value)):
                    continue
                nxt = tree.body[i + 1] if i + 1 < len(tree.body) else None
                doc = nxt.value.value if (isinstance(nxt, ast.Expr) and isinstance(nxt.value, ast.Constant)
                                          and isinstance(nxt.value.value, str)) else ""
                text = lines[n.lineno - 1] + " " + doc
                if BODY_WORDS.search(text):
                    found.append(f"{rel}:{n.lineno} 숫자 상수 {lines[n.lineno - 1].strip()}")
        self.assertEqual(found, [])

    def test_ac10_no_data_files_besides_fonts(self):
        found = []
        for f in ROOT.rglob("*"):
            rel = f.relative_to(ROOT)
            if not f.is_file() or rel.parts[0] in DATA_ALLOW_DIRS or rel.parts[:2] == ("data", "fonts"):
                continue
            if f.suffix.lower() in DATA_SUFFIXES or rel.parts[0] == "data":
                found.append(rel.as_posix())
        self.assertEqual(found, [])

    def test_ac10_neutral_projection_defaults(self):
        """카메라 목표점과 픽셀 변환 기본값은 원점·1배다. 인물 크기와 배치는 호출자가 정한다."""
        from drawsmith.geometry.camera import DEFAULT_TARGET
        self.assertEqual(DEFAULT_TARGET, (0.0, 0.0, 0.0))
        self.assertEqual((cli.SKELETON_SCALE, cli.SKELETON_ORIGIN), (1.0, (0.0, 0.0)))


if __name__ == "__main__":
    unittest.main()
