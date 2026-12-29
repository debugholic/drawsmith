"""밑색 위에 면을 쌓는 붓질 (ARCHITECTURE.md D-54)."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from drawsmith.light import brush, relief, touch
from drawsmith.light.engine import LightError
from drawsmith.light.image import blur

SIDE = 150


def ball() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """왼쪽 위에서 빛을 받는 공: (색, 공이 보이는 몫, 겉이 보는 쪽)."""
    y, x = ((np.mgrid[0:SIDE, 0:SIDE] + 0.5) / SIDE - 0.5) / 0.4
    on = np.float32(x * x + y * y < 1)
    n = np.float32(np.stack([x, y, -np.sqrt(np.clip(1 - x * x - y * y, 0, 1))], -1)) * on[..., None]
    lit = (0.35 + 0.5 * np.clip(n @ np.float32([-0.5, -0.6, -0.62]), 0, 1))[..., None]
    return np.where(on[..., None] > 0, lit * np.float32([0.95, 0.7, 0.55]), np.float32([0.1, 0.2, 0.5])).astype("f4"), on, n


class Relief(unittest.TestCase):
    def setUp(self):
        self.img, self.on, self.n = ball()
        self.deep = blur(self.on, 3) > 0.999

    def draw(self, **look) -> np.ndarray:
        return relief.draw(self.img, self.on, self.n, look, 2.0)

    def test_light_and_colour_stay_and_the_rest_is_untouched(self):
        out = self.draw()
        np.testing.assert_array_equal(out[self.on == 0], self.img[self.on == 0])
        np.testing.assert_array_equal(out, self.draw())                                       # 같은 값이면 같은 그림
        self.assertGreater(np.abs(out - self.img)[self.deep].mean(), 0.002)
        np.testing.assert_allclose(out[self.deep].mean(0), self.img[self.deep].mean(0), atol=0.03)
        self.assertGreater(np.corrcoef((out @ relief.LUMA)[self.deep], (self.img @ relief.LUMA)[self.deep])[0, 1], 0.95)

    def test_even_takes_blotches_and_leaves_the_edge(self):
        spots = np.random.default_rng(1).normal(0, 0.012, (SIDE, SIDE))
        img = np.repeat((np.where(np.arange(SIDE) < SIDE // 2, 0.35, 0.65)[None] + blur(spots.astype("f4"), 1.5) * 4)[..., None], 3, -1).astype("f4")
        out = relief.even(img, np.ones((SIDE, SIDE), "f4"), 2.0, 1, 9, 0.035, 2)
        left = (slice(20, -20), slice(20, SIDE // 2 - 12))
        self.assertLess(out[left].std(), img[left].std() * 0.6)
        jump = lambda v: v[:, SIDE // 2 + 4].mean() - v[:, SIDE // 2 - 5].mean()
        self.assertGreater(jump(out), jump(img) * 0.9)

    def test_matte_only_presses_what_shines(self):
        y, x = np.mgrid[:SIDE, :SIDE]
        shine = np.exp(-((x - 60) ** 2 + (y - 60) ** 2) / 30.0)[..., None].astype("f4")
        img = np.clip(self.img + 0.3 * shine * self.on[..., None], 0, 1)
        out = relief.matte(img, self.on, 0.8, 2.0)
        self.assertLess(out[60, 60].sum(), img[60, 60].sum() - 0.1)
        np.testing.assert_allclose(out[100, 100], img[100, 100], atol=0.01)

    def test_specks_are_covered_but_other_parts_are_not(self):
        part, poke = self.on.copy(), np.zeros((SIDE, SIDE), "f4")
        img = self.img.copy()
        img[80, 80], part[80, 80], poke[80, 80] = 0, 0, 1
        bare = relief.draw(img, part, self.n, {}, 2.0)
        clean = relief.draw(img, part, self.n, {}, 2.0, specks=poke)
        self.assertLess(bare[80, 80].max(), 0.01)
        self.assertGreater(clean[80, 80].max(), 0.2)

    def test_blend_adds_no_new_colour(self):
        img = np.zeros((40, 60, 3), "f4") + 0.2
        img[:, 30:] = 0.3
        way = np.zeros((40, 60, 2), "f4") + np.float32([1, 0])
        out = brush.blend(img, way, np.ones((40, 60), "f4"), [{"radius": 3, "long": 3, "full": 2, "move": 0.5, "pick": 0.5, "edge": 0.3, "turn": 0.2}])
        self.assertTrue(out.min() >= 0.2 - 1e-5 and out.max() <= 0.3 + 1e-5)
        self.assertGreater(np.abs(out - img).max(), 0.01)
        still = brush.blend(img, way, np.zeros((40, 60), "f4"), [{"radius": 3, "long": 3, "full": 2, "move": 0.5, "pick": 0.5, "edge": 0.3, "turn": 0.2}])
        np.testing.assert_array_equal(still, img)


class Mark(unittest.TestCase):
    def touch(self, mark: dict, marks=None, size: int = SIDE) -> np.ndarray:
        img, on, n = ball()
        with tempfile.TemporaryDirectory() as tmp:
            kept = {"names": np.array(["ball"]), "shares": np.uint8(on * 255)[..., None], "n": n.astype("f2")}
            np.savez(Path(tmp) / "v.npz", **kept, **({} if marks is None else {"marks": np.float32(marks)}))
            (Path(tmp) / "t.json").write_text(json.dumps({"format": touch.FORMAT, "size": [size, size], "marks": [{"do": "relief", **mark}]}))
            return touch.touch(np.concatenate([img, np.ones((SIDE, SIDE, 1), "f4")], -1), touch.load(Path(tmp) / "t.json"), str(Path(tmp) / "v.npz"))[..., :3]

    def test_unit_comes_from_the_mark_or_the_spots(self):
        img, on, n = ball()
        want = relief.draw(img, on, n, {}, 2.0)
        off = lambda got: float(np.abs(got - want).mean())
        spots = np.zeros((68, 2)) + 0.4
        spots[8] = [0.4, 0.4 + 304 / SIDE]                                                    # 두 눈의 가운데에서 턱끝까지가 304화소
        spots[27:36] = -5
        other = off(self.touch({"part": "ball", "look": {"unit": 3}}))
        self.assertLess(off(self.touch({"part": "ball", "look": {"unit": 2}})), other / 10)
        self.assertLess(off(self.touch({"part": "ball", "look": {"unit": 4}}, size=2 * SIDE)), other / 10)         # 자리를 잰 크기가 달라도 같은 붓자국
        self.assertLess(off(self.touch({"part": "ball"}, marks=spots)), other / 10)

    def test_strength_goes_between(self):
        img = ball()[0]
        full, half = (self.touch({"part": "ball", "look": {"unit": 2}, "strength": s}) for s in (1, 0.5))
        np.testing.assert_allclose(half, (img + full) / 2, atol=1e-5)

    def test_wrong_values_are_named(self):
        for bad in ({"part": "ball"}, {"part": "ball", "look": {"unit": 2, "shiny": 1}}, {"part": "cup", "look": {"unit": 2}}):
            with self.assertRaises(LightError):
                self.touch(bad)


if __name__ == "__main__":
    unittest.main()
