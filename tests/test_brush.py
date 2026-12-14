"""브러시 검사 (t21, 스펙 AC "필압 떨림").

- 같은 선 ID면 같은 값, 다른 선 ID면 다른 필압 모양
- 한 간격이 그대로 반복되지 않음: 자기상관에 강한 주기가 없고, 봉우리 간격이 제각각
- 패스마다 떨림이 다름, 패스 수에 맞춰 진하기를 나눔
- 끝 가늘어짐, 원래 꼭짓점 유지, 브러시 없으면 입력 그대로
- 브러시 키 검사, 권장 형식이 아닌 선 ID도 시드를 가짐
"""
from __future__ import annotations

import unittest

import numpy as np

from drawsmith.core.ids import stroke_seed
from drawsmith.render.brush import BrushError, check_brush, expand_stroke, pressure_profile
from drawsmith.render.raster import rasterize

S = np.arange(0.0, 2000.0, 1.0)


def periodicity(v: np.ndarray) -> float:
    """처음 0을 지난 뒤 자기상관 최댓값. 주기 신호면 1에 가깝다."""
    v = v - v.mean()
    ac = np.correlate(v, v, "full")[len(v) - 1:]
    ac = ac / ac[0]
    first_neg = int(np.argmax(ac < 0))
    return float(ac[first_neg:len(v) // 2].max())


def peak_spacing_cv(v: np.ndarray) -> float:
    """극댓값 사이 간격의 변동계수 (표준편차 / 평균). 일정한 간격이면 0에 가깝다."""
    peaks = np.where((v[1:-1] > v[:-2]) & (v[1:-1] >= v[2:]))[0]
    d = np.diff(peaks)
    return float(d.std() / d.mean())


def line(n=200, length=1000.0):
    t = np.linspace(0.0, 1.0, n)
    return np.c_[50 + length * t, 100 + 30 * np.sin(np.pi * t)], np.full(n, 4.0), np.full(n, 0.9)


class PressureTest(unittest.TestCase):

    def test_measures_catch_a_periodic_signal(self):
        sine = np.sin(S / 12.0)
        self.assertGreater(periodicity(sine), 0.9)
        self.assertLess(peak_spacing_cv(sine), 0.05)

    def test_no_repeated_interval(self):
        for k in range(10):
            sid = f"line/test.pressure/outer/{k}"
            v = pressure_profile(sid, S)
            with self.subTest(stroke_id=sid):
                self.assertLess(periodicity(v), 0.5)
                self.assertGreater(peak_spacing_cv(v), 0.3)

    def test_same_id_same_values(self):
        sid = "line/test.pressure/outer/0"
        self.assertTrue(np.array_equal(pressure_profile(sid, S), pressure_profile(sid, S)))
        p, w, a = line()
        b = {"taper": [0.1, 0.2], "jitter": 0.5, "passes": 2, "wobble": 1.5}
        r1 = expand_stroke(sid, p, w, a, b)
        r2 = expand_stroke(sid, p, w, a, b)
        for x, y in zip(r1, r2):
            for u, v in zip(x, y):
                self.assertTrue(np.array_equal(u, v))

    def test_different_id_different_shape(self):
        a = pressure_profile("line/test.pressure/outer/0", S)
        b = pressure_profile("line/test.pressure/outer/1", S)
        self.assertLess(abs(np.corrcoef(a, b)[0, 1]), 0.5)

    def test_spacing_varies_within_one_stroke(self):
        v = pressure_profile("line/test.pressure/outer/0", S)
        halves = [peak_spacing_cv(v[:1000]), peak_spacing_cv(v[1000:])]
        self.assertTrue(all(c > 0.3 for c in halves))

    def test_profile_does_not_depend_on_vertex_count(self):
        sid = "line/test.pressure/outer/3"
        b = {"jitter": 1.0}
        p1, w1, a1 = line(n=50)
        p2, w2, a2 = line(n=400)
        (_, ww1, _), = expand_stroke(sid, p1, w1, a1, b)
        (q2, ww2, _), = expand_stroke(sid, p2, w2, a2, b)
        s2 = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(q2, axis=0).T))])
        (q1, _, _), = expand_stroke(sid, p1, w1, a1, b)
        s1 = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(q1, axis=0).T))])
        self.assertLess(np.max(np.abs(np.interp(s1, s2, ww2) - ww1)), 0.2)


class ExpandTest(unittest.TestCase):

    def test_no_brush_is_identity(self):
        p, w, a = line()
        for brush in (None, {}, {"taper": [0, 0], "jitter": 0, "passes": 1, "wobble": 0}):
            (pp, ww, aa), = expand_stroke("line/test/outer/0", p, w, a, brush)
            self.assertTrue(np.array_equal(pp, p) and np.array_equal(ww, w) and np.array_equal(aa, a))

    def test_taper_reaches_zero_at_ends(self):
        p, w, a = line()
        (_, ww, _), = expand_stroke("line/test/outer/0", p, w, a, {"taper": [0.1, 0.2]})
        self.assertEqual(ww[0], 0.0)
        self.assertEqual(ww[-1], 0.0)
        self.assertAlmostEqual(float(ww[len(ww) // 2]), 4.0)

    def test_original_vertices_are_kept(self):
        p = np.array([[0.0, 0.0], [100.0, 0.0], [100.0, 100.0]])
        (pp, _, _), = expand_stroke("line/test/outer/0", p, np.full(3, 3.0), np.full(3, 1.0), {"jitter": 0.5})
        for v in p:
            self.assertTrue(np.any(np.all(pp == v, axis=1)))
        self.assertLessEqual(np.hypot(*np.diff(pp, axis=0).T).max(), 2.0 + 1e-9)

    def test_passes_differ_and_split_alpha(self):
        p, w, a = line()
        out = expand_stroke("line/test/outer/0", p, w, a, {"jitter": 0.5, "passes": 3, "wobble": 1.0})
        self.assertEqual(len(out), 3)
        self.assertFalse(np.array_equal(out[0][1], out[1][1]))
        self.assertFalse(np.array_equal(out[0][0], out[1][0]))
        (_, _, aa), = expand_stroke("line/test/outer/0", p, w, a, {"passes": 1, "taper": [0.1, 0.1]})
        out = expand_stroke("line/test/outer/0", p, w, a, {"passes": 3, "taper": [0.1, 0.1]})
        combined = 1.0 - np.prod([1.0 - x[2] for x in out], axis=0)
        self.assertTrue(np.allclose(combined, aa))

    def test_wobble_is_bounded_and_slow(self):
        p, w, a = line()
        (pp, _, _), = expand_stroke("line/test/outer/0", p, w, a, {"wobble": 2.0})
        (base, _, _), = expand_stroke("line/test/outer/0", p, w, a, {"taper": [0.0, 0.01]})
        off = np.hypot(*(pp - base).T)
        self.assertGreater(off.max(), 0.1)
        self.assertLess(off.max(), 2.0 * 3.0)

    def test_render_is_deterministic(self):
        p, w, a = line()
        b = {"taper": [0.1, 0.2], "jitter": 0.6, "passes": 2, "wobble": 1.0}
        img1 = rasterize(expand_stroke("line/test/outer/0", p, w, a, b), 1100, 200)
        img2 = rasterize(expand_stroke("line/test/outer/0", p, w, a, b), 1100, 200)
        self.assertTrue(np.array_equal(img1, img2))


class CheckBrushTest(unittest.TestCase):

    def test_defaults(self):
        self.assertEqual(check_brush({}), {"taper": (0.0, 0.0), "jitter": 0.0, "passes": 1, "wobble": 0.0})

    def test_errors_name_the_key(self):
        cases = [
            ({"pressure": 1}, "brush"),
            ({"taper": [0.6, 0.6]}, "brush.taper"),
            ({"taper": 0.1}, "brush.taper"),
            ({"jitter": 1.5}, "brush.jitter"),
            ({"jitter": True}, "brush.jitter"),
            ({"passes": 0}, "brush.passes"),
            ({"passes": 2.0}, "brush.passes"),
            ({"wobble": -1}, "brush.wobble"),
            ([], "brush"),
        ]
        for brush, path in cases:
            with self.subTest(brush=brush):
                with self.assertRaises(BrushError) as cm:
                    check_brush(brush)
                self.assertEqual(cm.exception.path, path)


class SeedIdTest(unittest.TestCase):

    def test_any_drawing_id_has_a_seed(self):
        for sid in ("explore/arm/try/0", "erase/arm.left.upper/cut/0", "Mixed-Case_1"):
            self.assertIsInstance(stroke_seed(sid), int)

    def test_bad_ids_are_rejected(self):
        for sid in ("", "has space", "x" * 201, None):
            with self.subTest(stroke_id=sid):
                with self.assertRaises(ValueError):
                    stroke_seed(sid)


if __name__ == "__main__":
    unittest.main()
