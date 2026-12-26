"""면을 나누는 채색과 그 위의 손질 (ARCHITECTURE.md D-47~D-49)."""
from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from drawsmith import cli
from drawsmith.light import brush, facet, press, touch
from drawsmith.light.engine import LightError

from .test_reface import toy

SIDE = 160
STYLE = {"format": "drawsmith.style/1", "paint": {"planes": {
    "lights": {"lamp": {"color": [255, 210, 150]}, "sky": {"color": [70, 90, 140], "strength": 0.4}},
    "parts": {"ball": {"color": [190, 90, 70]}, "*": {}}}}}


def ball(size: int = SIDE, radius: float = 0.38) -> dict:
    """왼쪽 위에서 등불을 받는 공 하나를 measure가 준 것처럼 적은 값."""
    y, x = ((np.mgrid[0:size, 0:size] + 0.5) / size - 0.5) / radius
    on = np.float32(x * x + y * y < 1)
    n = np.float32(np.stack([x, y, -np.sqrt(np.clip(1 - x * x - y * y, 0, 1))], -1))
    lamp = np.clip(n @ np.float32([-0.5, -0.6, -0.62]), 0, 1)
    small = slice(None, None, 2)
    return {"names": ["ball"], "shares": on[..., None], "n": n, "far": np.where(on > 0, 5, 1e4).astype("f4"), "way": None,
            "lights": {"lamp": np.float32(lamp * on)[small, small], "sky": np.float32(on)[small, small]}}


def run(*args) -> dict:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        cli.main([str(a) for a in args])
    return json.loads(out.getvalue())


class Planes(unittest.TestCase):
    def test_split_follows_the_folds(self):
        n = np.zeros((60, 80, 3), "f4")
        n[:, :41], n[:, 41:] = [0, 0, -1], [1, 0, 0]
        t = np.where(np.arange(80) < 41, 0.2, 0.8).astype("f4")[None].repeat(60, 0)
        flat, own = facet.split(t, n, np.zeros((60, 80), int), 16)
        self.assertFalse(set(own[:, :41].ravel()) & set(own[:, 41:].ravel()))        # 면이 꺾인 금을 넘지 않는다
        np.testing.assert_allclose(flat, t, atol=0.02)
        self.assertGreater(len(np.unique(own)), 6)

    def test_ball_keeps_light_shadow_and_paper(self):
        img, used = facet.paint(ball(), STYLE)
        v = img.astype(int)
        self.assertGreater(v[60, 60].sum(), v[105, 105].sum() + 60)
        self.assertTrue((v[2, 2] == 235).all())
        self.assertGreater(v[60, 60, 0] - v[60, 60, 2], v[110, 110, 0] - v[110, 110, 2])       # 빛은 등불의 색, 그늘은 하늘의 색
        np.testing.assert_array_equal(img, facet.paint(ball(), STYLE)[0])
        self.assertEqual(set(used), {"lamp", "sky"})

    def test_shade_turns_only_the_dark_side(self):
        style = json.loads(json.dumps(STYLE))
        style["paint"]["planes"]["parts"]["ball"]["shade"] = {"color": [40, 40, 200]}
        a, b = (facet.paint(ball(), s)[0].astype(int) for s in (STYLE, style))
        blue = lambda v, y, x: v[y, x, 2] - v[y, x, 0]
        self.assertGreater(blue(b, 115, 115), blue(a, 115, 115) + 15)
        self.assertLess(abs(blue(b, 60, 60) - blue(a, 60, 60)), 12)

    def test_part_is_as_bright_as_the_whole(self):
        dim = ball()
        dim["lights"] = {k: v * 0.5 for k, v in dim["lights"].items()}
        whole, used = facet.paint(ball(), STYLE)
        self.assertLess(abs(facet.paint(dim, STYLE)[0].mean() - whole.mean()), 1)                 # 저마다 재면 같아지고
        self.assertLess(facet.paint(dim, STYLE, full=used)[0].mean(), whole.mean() - 5)          # 온 그림의 것을 주면 어두운 채로 남는다

    def test_saved_values_come_back(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "v.npz")
            cells = ball()
            cells["n"] = np.float32(np.float16(cells["n"]))
            facet.save(path, cells, {"part": np.array([0, 0, 1, 1.0])})
            back, more = facet.load(path)
            np.testing.assert_array_equal(facet.paint(back, STYLE)[0], facet.paint(cells, STYLE)[0])
            self.assertEqual(more["part"].tolist(), [0, 0, 1, 1])
            np.savez(path, a=1)
            with self.assertRaises(LightError):
                facet.load(path)

    def test_brush_stays_where_it_is_told(self):
        aim = np.zeros((80, 80, 3), "f4") + np.float32([0.8, 0.3, 0.2])
        on = np.zeros((80, 80), "f4")
        on[20:60, 20:60] = 1
        way = np.zeros((80, 80, 2), "f4") + np.float32([1, 0])
        out = brush.lay(np.zeros_like(aim), aim, way, on, [{"radius": 40, "full": 3}])
        self.assertEqual(np.abs(out[on == 0]).max(), 0)
        self.assertGreater(out[on > 0][:, 0].mean(), 0.4)

    def test_crisp_tightens_only_where_asked(self):
        ramp = np.clip((np.arange(60) - 20) / 20, 0, 1).astype("f4")
        img = np.repeat(np.repeat(ramp[None, :, None], 40, 0), 3, 2)
        much = np.zeros((40, 60), "f4")
        much[:20] = 1
        out = brush.crisp(img, np.ones((40, 60), "f4"), much)
        steep = np.abs(np.diff(out[..., 0], axis=1)).max(1)
        self.assertGreater(steep[8], steep[32] * 1.5)
        self.assertLessEqual(out.max(), 1.0001)

    def test_bad_styles(self):
        for change, word in (({"lights": {}}, "lights"), ({"parts": {"ball": {"tone": 1}}}, "tone"), ({"parts": {"ball": {"light": {"moon": 1}}}}, "moon"), ({"shape": 1}, "shape")):
            with self.assertRaises(LightError) as got:
                facet.recipe({"paint": {"planes": {**STYLE["paint"]["planes"], **change}}})
            self.assertIn(word, f"{got.exception} {got.exception.where}")


class Marks(unittest.TestCase):
    def setUp(self):
        self.img = np.concatenate([np.full((100, 100, 3), 0.6, "f4"), np.ones((100, 100, 1), "f4")], -1)

    def draw(self, *marks, **more):
        d = {"format": touch.FORMAT, "size": [100, 100], "marks": list(marks)}
        return touch.touch(self.img, d, **more)

    def test_lock_is_thin_at_both_ends(self):
        out = self.draw({"do": "lock", "path": [[50, 10], [52, 50], [50, 90]], "width": 16, "color": [[30, 15, 10], [80, 45, 30], [150, 95, 60]], "shade": 0, "loose": 0})
        dark = (out[..., :3].sum(-1) < 1.5).sum(1)
        self.assertGreater(dark[35], 8)
        self.assertLess(dark[87], dark[35] / 2)
        self.assertLess(dark[11], dark[35] / 2)
        self.assertEqual(dark[:8].sum() + dark[93:].sum(), 0)

    def test_fur_leaves_the_band_the_way_it_leans(self):
        fur = {"do": "fur", "path": [[20, 50], [50, 50], [80, 50]], "width": 12, "color": [[60, 40, 30], [170, 130, 100], [250, 230, 210]], "long": 0.8, "spread": 0}
        down, up = self.draw({**fur, "lean": [0, 1]}), self.draw({**fur, "lean": [0, -1]})
        changed = [np.abs(x - self.img)[..., :3].max(-1) > 0.05 for x in (down, up)]
        self.assertGreater(changed[0][59:, 30:70].sum(), 3 * changed[0][:41, 30:70].sum())
        self.assertGreater(changed[1][:41, 30:70].sum(), 3 * changed[1][59:, 30:70].sum())
        self.assertGreater(down[45:55, 30:70, 0].std(), 0.03)                             # 올마다 밝기가 다르다
        self.assertFalse(changed[0][:25].any() or changed[0][75:].any())
        np.testing.assert_array_equal(down, self.draw({**fur, "lean": [0, 1]}))

    def test_paste_puts_a_larger_picture_back(self):
        with tempfile.TemporaryDirectory() as tmp:
            Image.new("RGB", (120, 80), (255, 0, 0)).save(Path(tmp) / "a.png")
            out = self.draw({"do": "paste", "file": "a.png", "box": [20, 30, 80, 70], "soft": 4}, base=Path(tmp))
            np.testing.assert_allclose(out[50, 50, :3], [1, 0, 0], atol=1e-3)
            np.testing.assert_allclose(out[10, 10, :3], 0.6, atol=1e-6)
            self.assertLess(out[50, 21, 0], out[50, 27, 0])                               # 가장자리는 풀린다
            with self.assertRaises(LightError):
                self.draw({"do": "paste", "file": "a.png", "box": [20, 30, 80, 40]}, base=Path(tmp))

    def test_brush_joins_inside_the_shape(self):
        self.img[..., :3] += np.random.default_rng(1).normal(0, 0.06, (100, 100, 1)).astype("f4")
        out = self.draw({"do": "brush", "shape": [[20, 20], [80, 20], [80, 80], [20, 80]], "soft": 1, "strength": 1})
        self.assertGreater(np.abs(out - self.img)[30:70, 30:70].max(), 0.01)
        self.assertLess(np.abs(out - self.img)[:15].max(), 1e-4)

    def test_features_need_a_face(self):
        with self.assertRaises(LightError):
            self.draw({"do": "features"})


class Press(unittest.TestCase):
    EYE = [0, -2, 0]

    @staticmethod
    def sheet(y: float, half: float) -> np.ndarray:
        s = np.linspace(-half, half, 41)
        x, z = np.meshgrid(s, s)
        p = np.stack([x, np.full_like(x, y), z], -1)
        a, b, c, d = p[:-1, :-1], p[:-1, 1:], p[1:, 1:], p[1:, :-1]
        return np.concatenate([np.stack([a, b, c], 2).reshape(-1, 3, 3), np.stack([a, c, d], 2).reshape(-1, 3, 3)])

    def scene(self):
        cloth, hand = self.sheet(-0.02, 0.1), self.sheet(0.0, 0.03)
        return [{"cloth": (cloth, np.zeros((len(cloth), 4)), None)}, {"hand": (hand, np.zeros((len(hand), 4)), None)}]

    def test_cloth_goes_behind_and_comes_back(self):
        made = self.scene()
        press.press(made, [{"part": "cloth", "under": "hand", "slope": 3}], self.EYE)
        p = made[0]["cloth"][0].reshape(-1, 3)
        far = np.abs(p[:, [0, 2]]).max(1)
        self.assertGreater(p[far < 0.02, 1].min(), 0.004)                                  # 손보다 뒤에 있다
        np.testing.assert_allclose(p[far > 0.06, 1], -0.02, atol=1e-3)                    # 먼 천은 그대로다

    def test_within_and_errors(self):
        made = self.scene()
        press.press(made, [{"part": "cloth", "under": "hand", "within": [[1, 0, 0], 0.1]}], self.EYE)
        np.testing.assert_allclose(made[0]["cloth"][0][..., 1], -0.02, atol=1e-6)
        for ask in ({"part": "cloth"}, {"part": "cloth", "under": "foot"}, {"part": "cloth", "under": "hand", "much": 1}):
            with self.assertRaises(LightError):
                press.press(self.scene(), [ask], self.EYE)


class Commands(unittest.TestCase):
    def test_face_from_scene_to_features(self):
        mesh, thing = toy(scale=0.01)
        thing = {k: v for k, v in thing.items() if k != "skin"} | {"file": "face.json", "unit": 1, "material": "clay", "hair": {k: 0 for k in ("beard", "down", "brows", "lashes")}}
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "face.json").write_text(json.dumps({**mesh, "camera": {"yaw": 0, "pitch": 0, "target": [0, 0, 0], "scale": 20, "origin": [60, 75], "size": [120, 150]}}))
            (tmp / "scene.json").write_text(json.dumps({"format": "drawsmith.scene/1", "size": [120, 150], "rays": 4, "bounces": 1, "sky": {"even": 1}, "camera": {"at": [0, -0.8, 0], "look": [0, 0, -0.03], "view": 24},
                                                        "materials": {"clay": {"color": [0.6, 0.5, 0.45]}}, "things": [thing], "lights": [{"name": "lamp", "at": [-0.6, -1, 0.8], "wide": 0.1}, {"name": "sky", "even": 1}]}))
            (tmp / "style.json").write_text(json.dumps(STYLE))
            (tmp / "touch.json").write_text(json.dumps({"format": touch.FORMAT, "size": [120, 150], "marks": [{"do": "features", "look": {"upper": [150, 20, 20]}}]}))
            got = run("paint", tmp / "scene.json", "--style", tmp / "style.json", "-o", tmp / "a.png", "--save-cells", tmp / "v.npz", "--json")
            self.assertTrue(got["ok"], got)
            self.assertEqual(got["size"], [120, 150])
            self.assertTrue(run("paint", tmp / "v.npz", "--style", tmp / "style.json", "-o", tmp / "b.png", "--json")["ok"])
            read = lambda n: np.asarray(Image.open(tmp / n).convert("RGB")).astype(int)
            np.testing.assert_array_equal(read("a.png"), read("b.png"))
            got = run("touch", tmp / "a.png", "--with", tmp / "touch.json", "--cells", tmp / "v.npz", "-o", tmp / "c.png", "--json")
            self.assertTrue(got["ok"], got)
            z = np.load(tmp / "v.npz")
            lips = (z["marks"][48:60] * [120, 150]).round().astype(int)
            moved = np.abs(read("c.png") - read("a.png")).sum(-1)
            self.assertGreater(moved[lips[:, 1].min():lips[:, 1].max() + 1, lips[:, 0].min():lips[:, 0].max() + 1].max(), 40)
            self.assertEqual(moved[:5].max(), 0)
            got = run("paint", tmp / "scene.json", "--style", tmp / "style.json", "-o", tmp / "d.png", "--part", "0.25,0.25,0.75,0.75", "--scale", "2", "--like", tmp / "v.npz", "--json")
            self.assertEqual(got["size"], [120, 150])
            near = np.asarray(Image.open(tmp / "d.png").convert("RGB").resize((60, 75))).astype(int)
            self.assertLess(np.abs(near.mean((0, 1)) - read("a.png")[37:112, 30:90].mean((0, 1))).max(), 12)


if __name__ == "__main__":
    unittest.main()
