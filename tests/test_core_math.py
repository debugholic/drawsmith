"""core 수학 검사 (t13, ARCHITECTURE.md D-03).

실행: PYTHONPATH=$PWD python3 -m unittest -v   (저장소 루트에서)

확인하는 것
1. 쿼터니언 회전이 로드리게스 공식과 같고, 곱이 행렬 곱과 같다.
2. 해부학 축 규칙: 로컬 +y 뼈를 flex는 +z로, abduct는 -x로 돌린다. twist는 뼈 방향을 바꾸지 않는다.
3. 동세 곡선이 제어점을 지나고, 호 길이 비율로 고른 간격의 점을 준다.
4. 고르지 않은 제어점 간격에서도 곡선이 되돌아가지 않는다 (균일 방식은 되돌아감).
5. 잘못된 입력은 오류로 막는다.
"""
from __future__ import annotations

import unittest

import numpy as np

from drawsmith.core import quat as Q
from drawsmith.core import vec as V
from drawsmith.core.spline import Spline3

TOL = 1e-12
LUNGE = [[0, 7.2, 0.3], [0, 4.5, 0], [0.2, 2.0, -0.8], [0.3, 0, -2.4]]   # ARCHITECTURE D-03 예시
UNEVEN = [[0, 0, 0], [1, 0, 0], [1.05, 0.02, 0], [1.1, 0, 0], [5, 0, 0]]


def rodrigues(axis, deg, v):
    k = np.asarray(axis, float) / np.linalg.norm(axis)
    t = np.radians(deg)
    return v * np.cos(t) + np.cross(k, v) * np.sin(t) + k * (k @ v) * (1 - np.cos(t))


class VecTest(unittest.TestCase):
    def test_angle(self):
        self.assertAlmostEqual(float(V.angle_deg([1, 0, 0], [0, 1, 0])), 90.0, places=12)
        self.assertAlmostEqual(float(V.angle_deg([1, 0, 0], [-1, 0, 0])), 180.0, places=12)
        self.assertLess(float(V.angle_deg([1, 0, 0], [1, 1e-9, 0])), 1e-6)

    def test_reject(self):
        r = V.reject([1, 2, 3], [0, 1, 0])
        np.testing.assert_allclose(r, [1, 0, 3], atol=TOL)

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            V.unit([0, 0, 0])
        with self.assertRaises(ValueError):
            V.as_vec([1, 2])
        with self.assertRaises(ValueError):
            V.as_vec([np.nan, 0, 0])


class QuatTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(20261211)

    def test_matches_rodrigues(self):
        for _ in range(200):
            axis, deg, v = self.rng.normal(size=3), self.rng.uniform(-360, 360), self.rng.normal(size=3)
            np.testing.assert_allclose(Q.rotate(Q.from_axis_angle(axis, deg), v), rodrigues(axis, deg, v), atol=1e-12)

    def test_matrix_is_rotation(self):
        for _ in range(100):
            R = Q.to_matrix(Q.from_axis_angle(self.rng.normal(size=3), self.rng.uniform(-180, 180)))
            np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-12)
            self.assertAlmostEqual(np.linalg.det(R), 1.0, places=12)

    def test_mul_order(self):
        """mul(a, b)는 b를 먼저, a를 나중에 적용한다."""
        for _ in range(100):
            a = Q.from_axis_angle(self.rng.normal(size=3), self.rng.uniform(-180, 180))
            b = Q.from_axis_angle(self.rng.normal(size=3), self.rng.uniform(-180, 180))
            np.testing.assert_allclose(Q.to_matrix(Q.mul(a, b)), Q.to_matrix(a) @ Q.to_matrix(b), atol=1e-12)

    def test_conj_is_inverse(self):
        q = Q.from_axis_angle([1, 2, 3], 77)
        np.testing.assert_allclose(Q.mul(q, Q.conj(q)), Q.identity(), atol=TOL)

    def test_anatomical_axes(self):
        bone = [0, 1, 0]
        np.testing.assert_allclose(Q.rotate(Q.from_anatomical(flex=90), bone), [0, 0, 1], atol=TOL)
        np.testing.assert_allclose(Q.rotate(Q.from_anatomical(abduct=90), bone), [-1, 0, 0], atol=TOL)
        np.testing.assert_allclose(Q.rotate(Q.from_anatomical(twist=90), bone), [0, 1, 0], atol=TOL)

    def test_twist_keeps_bone_direction(self):
        for _ in range(100):
            f, a = self.rng.uniform(-150, 150), self.rng.uniform(-90, 90)
            d0 = Q.rotate(Q.from_anatomical(f, a, 0), [0, 1, 0])
            d1 = Q.rotate(Q.from_anatomical(f, a, self.rng.uniform(-180, 180)), [0, 1, 0])
            np.testing.assert_allclose(d0, d1, atol=1e-12)

    def test_angle_deg(self):
        self.assertAlmostEqual(Q.angle_deg(Q.from_axis_angle([0, 0, 1], 270)), 90.0, places=10)
        self.assertAlmostEqual(Q.angle_deg(-Q.from_axis_angle([1, 0, 0], 30)), 30.0, places=10)

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            Q.from_axis_angle([0, 0, 0], 10)
        with self.assertRaises(ValueError):
            Q.normalize([0, 0, 0, 0])


class SplineTest(unittest.TestCase):
    def test_passes_control_points(self):
        s = Spline3(LUNGE)
        for i, p in enumerate(LUNGE):
            np.testing.assert_allclose(s._eval(np.array(float(i))), p, atol=TOL)
        np.testing.assert_allclose(s.at(0.0), LUNGE[0], atol=TOL)
        np.testing.assert_allclose(s.at(1.0), LUNGE[-1], atol=TOL)

    def test_length_not_shorter_than_chord(self):
        s = Spline3(LUNGE)
        chord = np.linalg.norm(np.diff(LUNGE, axis=0), axis=1).sum()
        self.assertGreaterEqual(s.length, chord - 1e-9)
        self.assertLess(s.length, chord * 1.05)

    def test_even_arc_spacing(self):
        gaps = np.linalg.norm(np.diff(Spline3(LUNGE).sample(11), axis=0), axis=1)
        self.assertLess((gaps.max() - gaps.min()) / gaps.mean(), 0.01)

    def test_tangent_is_unit_and_forward(self):
        s = Spline3(LUNGE)
        t = s.tangent(np.linspace(0, 1, 9))
        np.testing.assert_allclose(np.linalg.norm(t, axis=1), 1.0, atol=1e-9)
        self.assertTrue(np.all(t[:, 1] < 0))          # 머리에서 발로 내려가는 곡선

    def test_no_loop_with_uneven_spacing(self):
        x = Spline3(UNEVEN).sample(400)[:, 0]
        self.assertTrue(np.all(np.diff(x) >= -1e-9))
        x_uniform = Spline3(UNEVEN, alpha=0.0).sample(400)[:, 0]
        self.assertFalse(np.all(np.diff(x_uniform) >= -1e-9))   # 균일 방식은 되돌아감 (선택 근거)

    def test_deterministic(self):
        self.assertEqual(Spline3(LUNGE).sample(50).tobytes(), Spline3(LUNGE).sample(50).tobytes())

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            Spline3([[0, 0, 0]])
        with self.assertRaises(ValueError):
            Spline3([[0, 0, 0], [0, 0, 0], [1, 0, 0]])
        with self.assertRaises(ValueError):
            Spline3(LUNGE).at(1.2)


if __name__ == "__main__":
    unittest.main()
