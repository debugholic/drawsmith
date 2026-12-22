"""빛 엔진과 살갗 (D-27). 시험 메시는 둥근 공이고, 작은 그림을 적은 빛으로 뽑는다."""
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from drawsmith.light import face, image, scene as S, shape, skin
from drawsmith.light.engine import LightError, Points
from drawsmith.light.surface import SKINS
from tests.test_figure import run


def ball(rows=10, cols=16, r=1.0) -> dict:
    """가운데가 원점인 공(단위 H). 위 반은 뼈 a, 아래 반은 뼈 b."""
    v, f = [(0, r, 0)], []
    for i in range(1, rows):
        t = math.pi * i / rows
        v += [(r * math.sin(t) * math.sin(a), r * math.cos(t), r * math.sin(t) * math.cos(a)) for a in (2 * math.pi * k / cols for k in range(cols))]
    v.append((0, -r, 0))
    at = lambda i, k: 1 + (i - 1) * cols + k % cols
    for k in range(cols):
        f.append((0, at(1, k), at(1, k + 1)))
        f += [(at(i, k), at(i + 1, k), at(i + 1, k + 1), at(i, k + 1)) for i in range(1, rows - 1)]
        f.append((len(v) - 1, at(rows - 1, k + 1), at(rows - 1, k)))
    return {"format": "drawsmith.mesh/1", "camera": {"yaw": 0.0, "pitch": 0.0, "target": [0, 0, 0], "scale": 20.0, "origin": [32.0, 24.0], "size": [64, 48]},
            "vertices": [list(p) for p in v], "faces": [list(x) for x in f], "bones": ["a", "b.L"], "vertex_bone": [0 if p[1] >= 0 else 1 for p in v]}


SCENE = {"format": "drawsmith.scene/1", "size": [64, 48], "rays": 4, "bounces": 3,
         "camera": {"at": [0, -2, 0.5], "look": [0, 0, 0.24], "view": 25},
         "sky": {"sun": [30, 200]},
         "things": [{"use": "ground", "material": "concrete", "area": [-9, 9, -9, 9]},
                    {"use": "mesh", "file": "ball.json", "at": [0, 0, 0.24], "skin": "tan", "cover": ["b.*"], "smooth": 1}]}


class Light(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        (self.dir / "ball.json").write_text(json.dumps(ball()), encoding="utf-8")

    def scene(self, **more) -> str:
        p = self.dir / "s.json"
        p.write_text(json.dumps(S.layer(SCENE, more)), encoding="utf-8")
        return str(p)

    def out(self, name="a.png") -> str:
        return str(self.dir / name)

    # ---------- 엔진
    def test_nearest_points_match_brute_force(self):
        r = np.random.default_rng(1)
        for dim in (2, 3):
            p, q = r.random((400, dim)), r.random((60, dim))
            want = np.sort(np.linalg.norm(q[:, None] - p[None], axis=-1), 1)[:, :5]
            d, i = Points(p).near(q, 5)
            np.testing.assert_allclose(d, want, atol=1e-6)
            np.testing.assert_allclose(np.linalg.norm(p[i] - q[:, None], axis=-1), want, atol=1e-6)
            d, i = Points(p).near(q, far=1e-4)
            self.assertTrue(np.isinf(d[want[:, 0] > 1e-3]).all())
            self.assertTrue((i[want[:, 0] > 1e-3] == 400).all())

    def test_same_scene_same_picture(self):
        s = self.scene()
        for name in ("a.png", "b.png"):
            self.assertEqual(run("light", s, "-o", self.out(name))[0], 0)
        self.assertEqual(Path(self.out("a.png")).read_bytes(), Path(self.out("b.png")).read_bytes())

    def test_light_and_shadow(self):
        code, text = run("light", self.scene(), "-o", self.out(), "--as", "tone", "--rays", "16", "--json")[:2]
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(text)["size"], [64, 48])
        a = np.asarray(Image.open(self.out()).convert("L"), float)
        self.assertGreater(a[24, 20:44].max() - a[24, 20:44].min(), 40)       # 해를 받은 쪽과 그늘

    def test_cells_can_be_finished_again(self):
        s, cells = self.scene(), self.out("c.npz")
        self.assertEqual(run("light", s, "-o", self.out("a.png"), "--save-cells", cells)[0], 0)
        self.assertEqual(run("light", s, "-o", self.out("b.png"), "--cells", cells)[0], 0)
        self.assertEqual(Path(self.out("a.png")).read_bytes(), Path(self.out("b.png")).read_bytes())
        self.assertEqual(run("light", s, "-o", self.out("b.png"), "--cells", self.out("a.png"))[0], 1)

    def test_mesh_camera_matches_outline_pixels(self):
        things = [{**SCENE["things"][1], "at": [3, 1, 2], "turn": 30}]
        d = {**SCENE, "camera": {"mesh": "ball.json"}, "sky": {"even": 1}, "things": things}
        d.pop("size")
        (self.dir / "s.json").write_text(json.dumps(d), encoding="utf-8")
        s = S.Scene(self.dir / "s.json")
        w, h, cam = s.view(1, [0, 0, 1, 1])
        self.assertEqual((w, h), (64, 48))
        on = s.load().render(cam, w, h, 16)[..., 3] > 0.5                      # 반지름 20px, 가운데 (32, 24)
        ys, xs = np.nonzero(on)
        for got, want in ((xs.min(), 12), (xs.max(), 51), (ys.min(), 4), (ys.max(), 43)):
            self.assertLessEqual(abs(int(got) - want), 1)

    # ---------- 살갗
    def test_skin_names_and_changes(self):
        self.assertEqual(skin.who({"like": "fair", "pore": 0.3})["tan"], SKINS["fair"]["tan"])
        self.assertEqual(skin.who({"pore": 0.3})["pore"], 0.3)
        for bad in ("green", {"like": "tan", "wax": 1}):
            with self.assertRaises(LightError):
                skin.who(bad)

    def test_skin_color_follows_pigment(self):
        p = np.random.default_rng(2).random((500, 3)) * 20
        fair, tan, dark = (skin.body(p, 0, skin.who(k))[0].mean(0) for k in ("fair", "tan", "dark"))
        self.assertTrue((fair > tan).all() and (tan > dark).all())
        self.assertTrue((tan[0] > tan[1]) and (tan[1] > tan[2]))

    def test_wax_warnings(self):
        good = {"under": skin.SPREAD, "shine": 0.04}
        self.assertEqual(skin.warnings("s", good, 1.7), [])
        self.assertEqual(len(skin.warnings("s", {"under": [0.003] * 3, "shine": 0.1}, 2.5)), 3)
        code, text = run("light", self.scene(materials={"skin": {"shine": 0.2}}), "-o", self.out(), "--json")[:2]
        self.assertEqual((code, len(json.loads(text)["warnings"])), (0, 1))

    def test_skin_needs_cover(self):
        things = [{k: v for k, v in SCENE["things"][1].items() if k != "cover"}]
        code, text = run("light", self.scene(things=things), "-o", self.out(), "--json")[:2]
        self.assertEqual((code, json.loads(text)["where"]), (1, "things[0]"))

    def test_cover_splits_at_the_bone_line(self):
        s = S.Scene(self.scene())
        from drawsmith.light import body
        out = body.build(s.mesh("ball.json"), s.d["things"][1], "")
        self.assertEqual(set(out), {"skin", "shorts"})
        self.assertGreater(out["skin"][0][..., 2].min(), -0.06)
        self.assertLess(out["shorts"][0][..., 2].max(), 0.06)

    def test_skins_side_by_side(self):
        code, text = run("skins", self.scene(), "-o", self.out(), "--try", "fair,dark", "--json")[:2]
        self.assertEqual((code, json.loads(text)["size"]), (0, [64 * 2 + 8, 48]))
        a = np.asarray(Image.open(self.out()), float)
        self.assertGreater(a[17:22, 28:36].mean(), a[17:22, 100:108].mean() + 20)

    def test_face_relief_needs_marks_on_the_face(self):
        # 앞(-y)이 볼록한 판 위에 기준점을 놓고, 주름이 파이고 입술 자리가 잡히는지 본다
        x, z = np.meshgrid(np.linspace(-7, 7, 180), np.linspace(-7, 9, 200))
        p = np.stack([x, 0.03 * x ** 2 - 9, z], -1).reshape(-1, 3)
        n = shape.unit(np.stack([0.06 * p[:, 0], -np.ones(len(p)), 0 * p[:, 0]], -1))
        m = np.zeros((68, 2))
        m[[31, 35]], m[[19, 24]], m[[21, 22]] = [(-1.5, 0), (1.5, 0)], [(-3, 4), (3, 4)], [(-1, 4), (1, 4)]
        m[[36, 39, 42, 45]] = [(-4.5, 3), (-1.7, 3), (1.7, 3), (4.5, 3)]
        a = np.arange(12) * math.pi / 6
        m[48:60] = np.stack([-2.4 * np.cos(a), -2.5 + 0.8 * np.sin(a)], -1)
        m[62], m[66] = (0, -2.45), (0, -2.55)
        marks = np.stack([m[:, 0], 0.03 * m[:, 0] ** 2 - 9, m[:, 1]], -1)
        young, old = (face.Relief(p, n, marks, skin.who(k)) for k in ("young", "old"))
        self.assertLess(old.push.min(), young.push.min())
        self.assertGreater(young.push.min(), -0.12)
        at = lambda u, v: np.argmin((p[:, 0] - u) ** 2 + (p[:, 2] - v) ** 2)
        self.assertEqual((young.lips[at(0, -2.5)], young.lips[at(0, 1)]), (1, 0))

    # ---------- 계산 도우미
    def test_curve_passes_through_points(self):
        for k in (2, 3, 4, 5, 6):
            pts = np.random.default_rng(k).random((k, 2))
            c = face.curve(pts, (k - 1) * 10 + 1)
            np.testing.assert_allclose(c[::10], pts, atol=1e-9)

    def test_image_helpers(self):
        a = np.random.default_rng(3).random((20, 30, 3)).astype("f4")
        np.testing.assert_allclose(image.blur(np.ones((9, 9)), 2.0), 1, atol=1e-6)
        self.assertLess(image.blur(a, 1.5).std(), a.std() / 2)
        y, x = np.mgrid[0:20, 0:30]
        np.testing.assert_allclose(image.read(a, x, y), a, atol=1e-6)
        np.testing.assert_allclose(image.read(a, x + 30, y, wrap_x=True), a, atol=1e-6)
        np.testing.assert_allclose(image.resize(a, 15, 10, smooth=False), a.reshape(10, 2, 15, 2, 3).mean((1, 3)), atol=1e-5)

    def test_cut_keeps_area(self):
        t = np.random.default_rng(4).random((50, 3, 3))
        area = lambda q: np.linalg.norm(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), axis=1).sum()
        into, out = shape.cut(t, t[..., 0])
        self.assertAlmostEqual(area(into) + area(out), area(t), places=9)
        self.assertGreaterEqual(into[..., 0].min(), 0.5 - 1e-9)
        self.assertLessEqual(out[..., 0].max(), 0.5 + 1e-9)

    # ---------- 장면 파일의 잘못
    def test_errors_say_where(self):
        thing = SCENE["things"][1]
        for more, where in (({"moon": 1}, "장면"), ({"format": "x"}, "format"), ({"sky": {"sum": 1}}, "sky"), ({"camera": {"mesh": "ball.json"}}, "camera"),
                            ({"things": [{"use": "tree"}]}, "things[0]"), ({"things": [{**thing, "cover": ["c"]}]}, "things[0].cover"),
                            ({"things": [{**thing, "marks": [1, 2]}]}, "things[0]"), ({"things": [{**thing, "skin": "green"}]}, "skin"),
                            ({"things": [{**thing, "file": "none.json"}]}, str(self.dir / "none.json")), ({"materials": {"skin": {"wax": 1}}}, "materials.skin")):
            code, text = run("light", self.scene(**more), "-o", self.out(), "--json")[:2]
            self.assertEqual((code, json.loads(text)["where"]), (1, where), more)

    def test_when(self):
        times = {"noon": {"sky": {"sun": [60, 180]}}, "dusk": {"sky": {"sun": [2, 250]}}}
        s = self.scene(times=times)
        self.assertEqual(S.Scene(s).d["sky"]["sun"], [60, 180])
        self.assertEqual(S.Scene(s, "dusk").d["sky"]["sun"], [2, 250])
        self.assertEqual(run("light", s, "-o", self.out(), "--when", "night")[0], 1)


if __name__ == "__main__":
    unittest.main()
