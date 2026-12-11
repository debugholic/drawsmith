"""이미지 회귀 검사 (스펙 "이미지 회귀", ARCHITECTURE.md D-12, t07).

1. 저장 구조 단위 검사: 임시 폴더와 가짜 검사 대상으로 check / update / approve 흐름을 확인한다.
2. 실제 회귀 검사: `tests/baselines/`의 기준 이미지와 지금 렌더를 비교한다.
   기준 이미지가 아직 승인되지 않았으면 건너뛴다 (승인 전 상태).
"""
from __future__ import annotations

import datetime as dt
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from drawsmith import regress
from drawsmith.regress import Case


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
