"""카메라 투영 검사 (t17, ARCHITECTURE.md D-02).

실행: PYTHONPATH=$PWD python3 -m unittest -v   (저장소 루트에서)

확인하는 것
1. 정면에서 인물의 왼쪽(+x)이 화면 오른쪽, 위(+y)가 화면 위에 온다 (AC: 왼발이 화면 오른쪽).
2. 깊이 순서: 카메라를 향한 쪽이 앞(깊이가 작음)이다. 3/4 왼쪽·측면 왼쪽에서 인물의 왼쪽이 앞이다.
3. 단축 비율: 같은 팔이 시점마다 다른 비율로 투영되고, 투영 길이 = 실제 길이 × 비율이다.
4. 화면 축은 서로 수직인 단위 벡터이고 오른손 좌표계다. SP-6 yaw 18° 카메라와 축이 같다.
5. 픽셀 변환은 y가 아래로 커진다.
6. 잘못된 입력은 오류로 막는다.
"""
from __future__ import annotations

import unittest

import numpy as np

from drawsmith.geometry.camera import VIEWS, Camera

TOL = 1e-12
LEFT = [0.5, 3.75, 0.0]    # 인물의 왼쪽 (+x)
RIGHT = [-0.5, 3.75, 0.0]
FRONT = [0.0, 3.75, 0.5]   # 인물의 앞 (+z)
BACK = [0.0, 3.75, -0.5]
ARM = ([0.9, 6.0, 0.0], [0.9, 6.0, 2.6])   # 앞으로 뻗은 팔 (어깨 → 손목)
LEG = ([0.4, 3.8, 0.0], [0.4, 0.1, 0.0])   # 곧게 선 다리


class ScreenSideTest(unittest.TestCase):
    def test_front_person_left_is_screen_right(self):
        cam = Camera.from_view("front")
        (lu, _), _ = cam.project(LEFT)
        (ru, _), _ = cam.project(RIGHT)
        self.assertGreater(lu, 0)
        self.assertLess(ru, 0)

    def test_front_up_is_screen_up_and_pixels_go_down(self):
        cam = Camera.from_view("front")
        (_, v), _ = cam.project([0, 5.0, 0])
        self.assertGreater(v, 0)
        px, _ = cam.to_pixels([[0, 3.75, 0], [1.0, 4.75, 0]], 100, (500, 600))
        np.testing.assert_allclose(px, [[500, 600], [600, 500]], atol=TOL)


class DepthTest(unittest.TestCase):
    def test_facing_side_is_nearer(self):
        cases = {"front": (FRONT, BACK), "three_quarter_left": (LEFT, RIGHT),
                 "three_quarter_right": (RIGHT, LEFT), "side_left": (LEFT, RIGHT),
                 "side_right": (RIGHT, LEFT), "top": ([0, 5, 0], [0, 2, 0]), "bottom": ([0, 2, 0], [0, 5, 0])}
        for view, (near, far) in cases.items():
            with self.subTest(view=view):
                cam = Camera.from_view(view)
                self.assertLess(cam.project(near)[1], cam.project(far)[1])


class ForeshorteningTest(unittest.TestCase):
    def test_ratio_per_view(self):
        expect = {"front": (0.0, 1.0), "three_quarter_left": (np.sqrt(0.5), 1.0), "side_left": (1.0, 1.0),
                  "top": (np.sqrt(0.5), np.sqrt(0.5)), "bottom": (np.sqrt(0.5), np.sqrt(0.5))}
        for view, (arm, leg) in expect.items():
            with self.subTest(view=view):
                cam = Camera.from_view(view)
                self.assertAlmostEqual(float(cam.foreshortening(*ARM)), arm, places=12)
                self.assertAlmostEqual(float(cam.foreshortening(*LEG)), leg, places=12)

    def test_ratio_matches_projected_length(self):
        for view in VIEWS:
            for pitch in (-20.0, 0.0, 33.0):
                with self.subTest(view=view, pitch=pitch):
                    cam = Camera.from_view(view, pitch=pitch)
                    uv, _ = cam.project(np.array(ARM))
                    real = np.linalg.norm(np.subtract(*ARM))
                    self.assertAlmostEqual(np.linalg.norm(uv[1] - uv[0]), real * float(cam.foreshortening(*ARM)), places=12)


class AxesTest(unittest.TestCase):
    def test_orthonormal_right_handed(self):
        for yaw in (-90, -45, 0, 18, 45, 90, 170):
            for pitch in (-60, 0, 45):
                cam = Camera(yaw=yaw, pitch=pitch)
                m = np.stack([cam.right, cam.up, cam.forward])
                np.testing.assert_allclose(m @ m.T, np.eye(3), atol=TOL)
                np.testing.assert_allclose(np.cross(cam.right, cam.up), -cam.forward, atol=TOL)
                self.assertAlmostEqual(cam.right[1], 0.0, places=12)   # 화면 가로는 수평 (기울어진 지평선 없음)

    def test_matches_sp6_camera(self):
        y = np.radians(18)
        cam = Camera(yaw=18)
        np.testing.assert_allclose(cam.right, [np.cos(y), 0, -np.sin(y)], atol=TOL)
        np.testing.assert_allclose(cam.forward, [-np.sin(y), 0, -np.cos(y)], atol=TOL)

    def test_pitch_override(self):
        cam = Camera.from_spec({"view": "three_quarter_left", "pitch": -5})
        self.assertEqual((cam.yaw, cam.pitch), (45.0, -5.0))


class BadInputTest(unittest.TestCase):
    def test_rejects(self):
        bad = [lambda: Camera.from_view("diagonal"), lambda: Camera(pitch=90), lambda: Camera(pitch=-90),
               lambda: Camera(yaw=float("nan")), lambda: Camera.from_spec({"view": "front", "zoom": 2}),
               lambda: Camera().foreshortening([1, 1, 1], [1, 1, 1]),
               lambda: Camera().project([1, 2]), lambda: Camera().to_pixels([0, 0, 0], 0, (0, 0))]
        for i, f in enumerate(bad):
            with self.subTest(case=i):
                self.assertRaises(ValueError, f)


if __name__ == "__main__":
    unittest.main()
