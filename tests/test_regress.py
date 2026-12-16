"""이미지 회귀 검사 (스펙 "이미지 회귀", ARCHITECTURE.md D-12, t07).

1. 저장 구조 단위 검사: 임시 폴더와 가짜 검사 대상으로 check / update / approve 흐름을 확인한다.
2. 실제 회귀 검사: `tests/baselines/`의 기준 이미지와 지금 렌더를 비교한다.
   기준 이미지가 아직 승인되지 않았으면 건너뛴다 (승인 전 상태).
"""
from __future__ import annotations

import contextlib
import datetime as dt
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from drawsmith import cli, env, regress
from drawsmith.drawing import document, edit
from drawsmith.regress import Case
from drawsmith.render import compose


def make_case(name: str, ink: np.ndarray, tag: str = "a") -> Case:
    return Case(name, lambda: ink.copy(), lambda: f"input-{tag}")


def sample_ink() -> np.ndarray:
    ink = np.zeros((40, 60))
    ink[10:20, 5:50] = 0.8
    ink[25, 30] = 0.25
    return ink


class StorageTest(unittest.TestCase):

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name) / "baselines"
        self.cand = Path(tmp.name) / "candidates"
        self.day = dt.date(2026, 12, 10)

    def approve_new(self, case: Case):
        regress.update([case], self.base, self.cand)
        return regress.approve([case], self.base, self.cand, today=self.day)

    def test_png_is_grayscale_alpha_and_round_trips(self):
        alpha = regress.ink_to_alpha(sample_ink())
        path = self.base / "x.png"
        regress.save_png(alpha, path)
        with Image.open(path) as im:
            self.assertEqual(im.mode, "LA")
            self.assertTrue(np.all(np.asarray(im)[:, :, 0] == 0))
        self.assertTrue(np.array_equal(regress.load_png(path), alpha))

    def test_ink_to_alpha_rejects_bad_values(self):
        for bad in (np.full((2, 2), 1.5), np.full((2, 2), -0.1), np.full((2, 2), np.nan), np.zeros(3)):
            with self.assertRaises(ValueError):
                regress.ink_to_alpha(bad)

    def test_missing_baseline_is_reported(self):
        r, = regress.check([make_case("c", sample_ink())], self.base)
        self.assertEqual(r.status, "missing")

    def test_update_does_not_touch_baselines(self):
        regress.update([make_case("c", sample_ink())], self.base, self.cand)
        self.assertFalse(self.base.exists())
        for suffix in (".png", ".diff.png", ".json"):
            self.assertTrue((self.cand / f"c{suffix}").exists())

    def test_approve_then_check_is_same(self):
        case = make_case("c", sample_ink())
        self.assertEqual(self.approve_new(case), ["c"])
        meta = json.loads((self.base / "c.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["approved_on"], "2026-12-10")
        self.assertEqual(meta["input_sha256"], "input-a")
        self.assertEqual(meta["size"], [60, 40])
        for key in ("engine_version", "pixels_sha256", "ink_float64_sha256", "environment"):
            self.assertIn(key, meta)
        r, = regress.check([case], self.base)
        self.assertEqual((r.status, r.diff.changed, r.warnings), ("same", 0, []))

    def test_changed_pixels_are_counted_with_bbox(self):
        self.approve_new(make_case("c", sample_ink()))
        ink = sample_ink()
        ink[3, 7] = 1.0
        ink[30:32, 40:43] = 0.5
        r, = regress.check([make_case("c", ink)], self.base)
        self.assertEqual(r.status, "changed")
        self.assertEqual(r.diff.changed, 1 + 6)
        self.assertEqual(r.diff.bbox, (7, 3, 43, 32))
        self.assertEqual(r.diff.max_delta, 255)

    def test_one_level_change_is_caught_and_visible_in_diff(self):
        self.approve_new(make_case("c", sample_ink()))
        ink = sample_ink()
        ink[25, 30] += 1.0 / 255.0
        r, = regress.check([make_case("c", ink)], self.base)
        self.assertEqual((r.status, r.diff.changed, r.diff.max_delta), ("changed", 1, 1))
        regress.update([make_case("c", ink)], self.base, self.cand)
        with Image.open(self.cand / "c.diff.png") as im:
            red = np.asarray(im)[25, 30]
        self.assertGreater(int(red[0]) - int(red[1]), 80, "1/255 차이가 차이 이미지에서 보이지 않습니다.")

    def test_sub_level_change_passes_with_warning(self):
        self.approve_new(make_case("c", sample_ink()))
        ink = sample_ink()
        ink[12, 12] += 1e-6
        r, = regress.check([make_case("c", ink)], self.base)
        self.assertEqual(r.status, "same")
        self.assertTrue(any("float64" in w for w in r.warnings))

    def test_input_change_is_warned(self):
        self.approve_new(make_case("c", sample_ink(), "a"))
        r, = regress.check([make_case("c", sample_ink(), "b")], self.base)
        self.assertTrue(any("입력 해시" in w for w in r.warnings))

    def test_size_change_is_changed(self):
        self.approve_new(make_case("c", sample_ink()))
        r, = regress.check([make_case("c", np.zeros((41, 60)))], self.base)
        self.assertEqual(r.status, "changed")

    def test_approve_without_candidate_fails(self):
        with self.assertRaises(ValueError):
            regress.approve([make_case("c", sample_ink())], self.base, self.cand, today=self.day)
        self.assertFalse(self.base.exists())

    def test_approve_rejects_stale_candidate_and_changes_nothing(self):
        old = make_case("c", sample_ink())
        self.approve_new(old)
        before = (self.base / "c.png").read_bytes()
        ink = sample_ink()
        ink[0, 0] = 1.0
        regress.update([make_case("c", ink)], self.base, self.cand)
        with self.assertRaises(ValueError):
            regress.approve([old], self.base, self.cand, today=self.day)
        self.assertEqual((self.base / "c.png").read_bytes(), before)

    def test_approve_is_all_or_nothing(self):
        a, b = make_case("a", sample_ink()), make_case("b", sample_ink())
        regress.update([a], self.base, self.cand)
        with self.assertRaises(ValueError):
            regress.approve([a, b], self.base, self.cand, today=self.day)
        self.assertFalse((self.base / "a.png").exists())

    def test_baseline_png_is_small(self):
        from drawsmith.render.fixture import render_fixture
        regress.save_png(regress.ink_to_alpha(render_fixture()), self.base / "f.png")
        self.assertLess((self.base / "f.png").stat().st_size, 200_000)


class DrawingFolderTest(unittest.TestCase):
    """`regress <그림 폴더> [--baselines 기준 폴더]` (t37)."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.drawings = self.root / "drawings"
        self.drawings.mkdir()
        self.cand = self.root / "candidates"

    def write(self, name, y=30, folder=None, layers=None):
        doc = document.new_drawing(80, 60, layers=layers or [("line", True)])
        edit.add_strokes(doc, [{"id": "line/a/0", "layer": "line", "points": [[5, y], [75, y]], "width": 3.0}])
        if layers:
            edit.add_strokes(doc, [{"id": "hidden/a/0", "layer": layers[-1][0], "points": [[40, 5], [40, 55]],
                                    "width": 5.0}])
        path = (folder or self.drawings) / f"{name}.drawing.json"
        document.save(doc, path)
        return path, doc

    def run_cli(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(["regress", *map(str, args)])
        return code, out.getvalue(), err.getvalue()

    def approve(self, *args):
        self.assertEqual(self.run_cli(*args, "--candidates", self.cand, "--update")[0], 0)
        code, out, err = self.run_cli(*args, "--candidates", self.cand, "--approve")
        self.assertEqual(code, 0, err)
        return out

    def test_cases_are_drawing_files_by_name(self):
        self.write("b")
        self.write("a")
        (self.drawings / "note.json").write_text("{}", encoding="utf-8")
        (self.drawings / "sub").mkdir()
        self.write("deep", folder=self.drawings / "sub")
        self.assertEqual([c.name for c in regress.drawing_cases(self.drawings)], ["a", "b"])

    def test_render_matches_compose_and_hash_ignores_formatting(self):
        path, doc = self.write("a", layers=[("line", True), ("hidden", False)])
        case, = regress.drawing_cases(self.drawings)
        self.assertTrue(np.array_equal(case.render(), compose.render_ink(doc)))
        before = case.input_digest()
        path.write_text(json.dumps(json.loads(path.read_text(encoding="utf-8")), indent=4), encoding="utf-8")
        self.assertEqual(case.input_digest(), before)

    def test_same_folder_flow(self):
        self.write("a")
        code, out, _ = self.run_cli(self.drawings, "--candidates", self.cand)
        self.assertEqual((code, out.strip()), (1, "a: 기준 없음"))
        self.assertIn("a: 기준 이미지로 승인", self.approve(self.drawings))
        self.assertTrue((self.drawings / "a.png").exists() and (self.drawings / "a.json").exists())
        self.assertEqual(self.run_cli(self.drawings)[:2], (0, "a: 같음\n"))
        self.write("a", y=31)
        code, out, _ = self.run_cli(self.drawings)
        self.assertEqual(code, 1)
        self.assertIn("a: 다름", out)

    def test_separate_baseline_folder(self):
        base = self.root / "baselines"
        self.write("a")
        self.approve(self.drawings, "--baselines", base)
        self.assertTrue((base / "a.png").exists())
        self.assertFalse((self.drawings / "a.png").exists())
        self.assertEqual(self.run_cli(self.drawings, "--baselines", base)[:2], (0, "a: 같음\n"))

    def test_unpaired_baseline_is_reported_but_does_not_fail(self):
        self.write("a")
        self.write("b")
        self.approve(self.drawings)
        (self.drawings / "b.drawing.json").unlink()
        code, out, _ = self.run_cli(self.drawings)
        self.assertEqual(code, 0)
        self.assertIn("b: 그림 파일 없음", out)

    def test_default_candidate_folder_is_outside_caller_folders(self):
        self.write("a")
        before = sorted(p.name for p in self.drawings.iterdir())
        regress.update(regress.drawing_cases(self.drawings), self.drawings, self.cand)
        self.assertEqual(sorted(p.name for p in self.drawings.iterdir()), before)

    def test_argument_errors(self):
        self.assertEqual(self.run_cli(self.root / "none")[0], 1)
        self.assertEqual(self.run_cli(self.root)[0], 1)  # 그림 파일 없음
        self.assertEqual(self.run_cli("--baselines", self.root)[0], 2)
        self.write("a")
        self.assertEqual(self.run_cli(self.drawings, "--candidates", self.drawings, "--update")[0], 2)
        self.assertFalse((self.drawings / "a.png").exists())

    def test_broken_drawing_file_fails_cleanly(self):
        (self.drawings / "bad.drawing.json").write_text("{", encoding="utf-8")
        code, _, err = self.run_cli(self.drawings)
        self.assertEqual(code, 1)
        self.assertIn("그림 파일 오류", err)


class FixedEnvironmentTest(unittest.TestCase):
    """고정 렌더 환경 검사. platform은 두 환경 중 하나면 일치 (기록 20261216-2236)."""

    def test_lock_allows_both_mac_platforms(self):
        want = env.read_lock()["platform"]
        self.assertEqual(env.allowed(want), ["Darwin arm64", "Darwin x86_64"])

    def test_either_platform_matches_and_others_do_not(self):
        pins = {"python": "3.14.6", "platform": "Darwin arm64 | Darwin x86_64"}
        for machine in ("Darwin arm64", "Darwin x86_64"):
            self.assertEqual(env.mismatches(pins, {"python": "3.14.6", "platform": machine}), [])
        diff = env.mismatches(pins, {"python": "3.14.6", "platform": "Linux x86_64"})
        self.assertEqual(diff, ["platform: 고정 Darwin arm64 | Darwin x86_64, 현재 Linux x86_64"])

    def test_single_value_pin_still_exact(self):
        pins = {"python": "3.14.6"}
        self.assertEqual(len(env.mismatches(pins, {"python": "3.14.10"})), 1)


class BaselineRegressionTest(unittest.TestCase):

    def test_all_cases_match_baselines(self):
        cases = regress.default_cases()
        missing = [c.name for c in cases if not (regress.BASELINE_DIR / f"{c.name}.png").exists()]
        if len(missing) == len(cases):
            self.skipTest("승인된 기준 이미지가 없습니다 (regress --update 후 검토자 승인 필요).")
        for r in regress.check(cases):
            with self.subTest(case=r.name):
                self.assertEqual(r.status, "same", regress._describe(r))


if __name__ == "__main__":
    unittest.main()
