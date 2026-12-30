"""빛 엔진과 살갗 (D-27). 시험 메시는 둥근 공이고, 작은 그림을 적은 빛으로 뽑는다."""
import json
import math
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

from drawsmith.light import body, building, eyes, face, facade, finish, form, hair, image, locks, scene as S, shape, skin, sky, stroke, town, tree
from drawsmith.light.engine import Light as Engine, LightError, Points, gather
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


def plate(cols: int, rows: int):
    """앞(-y)이 볼록한 판과 그 위의 얼굴 기준점 68개. 단위 cm. (자리, 방향, 네모, 기준점의 꼭짓점 번호)"""
    x, z = np.meshgrid(np.linspace(-7, 7, cols), np.linspace(-9, 9, rows))
    p = np.stack([x, 0.03 * x ** 2 - 9, z], -1).reshape(-1, 3)
    n = shape.unit(np.stack([0.06 * p[:, 0], -np.ones(len(p)), 0 * p[:, 0]], -1))
    m = np.zeros((68, 2))
    m[[0, 16]], m[8] = [(-6.9, 3), (6.9, 3)], (0, -7)
    m[[31, 35]], m[[30, 33]] = [(-1.5, 0), (1.5, 0)], [(0, 1), (0, 0)]
    m[17:22], m[22:27] = [(-5 + k, 4.2) for k in range(5)], [(1 + k, 4.2) for k in range(5)]
    for k, s in ((36, -1), (42, 1)):
        m[k:k + 6] = [(s * 3 + 1.4 * math.cos(t), 2.4 + 0.5 * math.sin(t)) for t in (math.pi, 2.1, 1.0, 0, -1.0, -2.1)]
    a = np.arange(12) * math.pi / 6
    m[48:60] = np.stack([-2.4 * np.cos(a), -2.5 + 0.8 * np.sin(a)], -1)
    m[62], m[66] = (0, -2.45), (0, -2.55)
    i = np.arange(rows * cols).reshape(rows, cols)
    q = np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4)
    return p, n, q, np.array([np.argmin((p[:, 0] - u) ** 2 + (p[:, 2] - v) ** 2) for u, v in m])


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

    def test_gather_keeps_edges(self):
        img = np.where(np.arange(24)[None, :] < 12, 0.2, 0.8) * np.ones((16, 1)) + np.random.default_rng(1).normal(0, 0.02, (16, 24))
        out = gather(img[..., None], 4, 0.08, 3)[..., 0]
        self.assertLess(out[:, :12].std(), 0.4 * img[:, :12].std())
        self.assertAlmostEqual(out[:, 12].mean() - out[:, 11].mean(), 0.6, delta=0.03)

    def test_drawing_has_steps_and_lines(self):
        cells = self.out("c.npz")
        s = self.scene(size=[160, 120], things=[SCENE["things"][0], {k: v for k, v in SCENE["things"][1].items() if k not in ("skin", "cover")}])
        self.assertEqual(run("light", s, "-o", self.out(), "--rays", "12", "--save-cells", cells)[0], 0)
        self.assertEqual(run("light", s, "-o", self.out("d.png"), "--cells", cells, "--as", "drawing")[0], 0)
        photo, drawn = (np.asarray(Image.open(self.out(n)), float).mean(-1) for n in ("a.png", "d.png"))
        z = np.load(cells)["cells"]
        ball_ = (z[..., 3] > 0.99) & (np.abs(z[..., 4:7] - [0.42, 0.41, 0.4]).max(-1) < 0.02)       # 회색 점토
        common = lambda a: np.sort(np.histogram(a[ball_], 256, (0, 256))[0])[-12:].sum() / ball_.sum()
        self.assertGreater(common(drawn), common(photo) + 0.15)                                      # 밝기가 몇 단으로 모인다
        self.assertLess(np.percentile(drawn, 0.5), 80)                                               # 윤곽선
        dark = []
        for depth in (1, 0.5):
            s = self.scene(size=[160, 120], drawing={"depth": depth, "line": 0})
            run("light", s, "-o", self.out("d.png"), "--cells", cells, "--as", "drawing")
            dark.append(np.percentile(np.asarray(Image.open(self.out("d.png")), float).mean(-1)[ball_], 5))
        self.assertGreater(dark[1], dark[0] + 10)                                                    # depth를 낮추면 그늘이 옅다

    def test_smoothing_triangles_keeps_the_shape_closed(self):
        m = ball()
        q = shape.quads([t for f in m["faces"] for t in ([f] if len(f) == 3 else [f[:3], [f[0], *f[2:]]])])
        p = np.array(m["vertices"], float)
        for _ in range(3):
            q, p = shape.smoother(q, p)
            e = np.sort(np.stack([q, np.roll(q, -1, 1)], -1).reshape(-1, 2), 1)
            self.assertEqual(set(np.unique(e[e[:, 0] != e[:, 1]], axis=0, return_counts=True)[1].tolist()), {2})     # 모든 모서리를 두 면이 나눈다
            self.assertLessEqual(np.linalg.norm(p, axis=1).max(), 1.001)

    def test_fold_lines_follow_valleys_only(self):
        y, x = np.mgrid[:160, :200].astype("f4")
        slope = 0.5 * (np.exp(-((x - 120) / 9) ** 2) * (x - 120) / 9 - np.exp(-((x - 60) / 9) ** 2) * (x - 60) / 9)       # 60은 볼록한 등, 120은 오목한 골
        cells = np.zeros((160, 200, 13), "f4")
        cells[..., 3], cells[..., 7:10] = 1, shape.unit(np.stack([-slope, -np.ones_like(x), 0 * x], -1))
        line = form.folds(cells, 1.0, 3, [1, 0, 0], [0, 0, -1])
        across = line[40:120].mean(0)
        self.assertLessEqual(abs(int(across.argmax()) - 120), 1)
        self.assertGreater(across.max(), 0.5)
        self.assertLess(across[54:67].max(), 0.05)                                                   # 볼록한 등마루에는 긋지 않는다
        self.assertLessEqual((across[110:131] > 0.2).sum(), 4)                                                # 가는 선

    def test_strokes_do_not_tremble(self):
        y, x = np.mgrid[:120, :300].astype("f4")
        shake = np.random.default_rng(3).normal(0, 1.2, 300)[x.astype(int)]                        # 칸마다 위아래로 떨리는 골짜기
        middle = 60 + 20 * np.sin(x / 60)
        field = np.exp(-((y - middle - shake) / 3) ** 2)
        way = shape.unit(np.stack([np.ones_like(x), np.cos(x / 60) / 3], -1))
        lines = stroke.trace(field, way, 0.5, 0.2, 6, 40)
        self.assertEqual(len(lines), 1)                                                              # 토막 나지 않는다
        line = stroke.ease(lines[0], 10)
        self.assertGreater(np.ptp(line[:, 0]), 270)
        self.assertLess(np.abs(line[:, 1] - 60 - 20 * np.sin(line[:, 0] / 60)).max(), 1.5)
        bend = np.abs(np.diff(np.unwrap(np.arctan2(*np.gradient(line[:, :2], axis=0).T[::-1])))).max()
        self.assertLess(bend, 0.03)                                                                  # 0.5화소마다 꺾이는 각
        ink = stroke.draw(field.shape, [(line[:, :2], 3 * stroke.taper(len(line), 40))])
        self.assertGreater(ink[:, 150].sum(), 2 * ink[:, int(line[:, 0].min()) + 2].sum())           # 끝은 가늘게 빠진다

    def test_form_and_fine_change_only_the_body(self):
        cells = self.out("c.npz")
        plain = self.scene(size=[160, 120], drawing={"fine": 2})
        self.assertEqual(run("light", plain, "-o", self.out("p.png"), "--rays", "16", "--save-cells", cells, "--as", "drawing")[0], 0)
        self.assertEqual(np.load(cells)["cells"].shape[:2], (240, 320))
        solid = self.scene(size=[160, 120], drawing={"form": 1, "fold": 1, "fine": 2})
        self.assertEqual(run("light", solid, "-o", self.out("s.png"), "--cells", cells, "--as", "drawing")[0], 0)
        a, b = (np.asarray(Image.open(self.out(n)), float) for n in ("p.png", "s.png"))
        self.assertEqual(a.shape, (120, 160, 3))
        self.assertEqual(run("light", self.scene(drawing={"fine": 0}), "-o", self.out(), "--as", "drawing")[0], 1)
        where = np.abs(a - b).max(-1) > 2
        z = np.load(cells)["cells"].reshape(120, 2, 160, 2, 13).mean((1, 3))
        ground = (z[..., 9] > 0.99) & (z[..., 3] > 0.99)
        self.assertGreater(where[~ground].mean(), 0.05)
        self.assertLess(where[ground].mean(), 0.05)                                                  # 땅은 그대로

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
        out, *_ = body.build(s.mesh("ball.json"), s.d["things"][1], "")
        self.assertEqual(set(out), {"skin", "shorts"})
        self.assertGreater(out["skin"][0][..., 2].min(), -0.06)
        self.assertLess(out["shorts"][0][..., 2].max(), 0.06)

    def test_skins_side_by_side(self):
        code, text = run("skins", self.scene(), "-o", self.out(), "--try", "fair,dark", "--json")[:2]
        self.assertEqual((code, json.loads(text)["size"]), (0, [64 * 2 + 8, 48]))
        a = np.asarray(Image.open(self.out()), float)
        self.assertGreater(a[17:22, 28:36].mean(), a[17:22, 100:108].mean() + 20)

    def test_face_relief_needs_marks_on_the_face(self):
        p, n, _, m = plate(180, 200)
        marks = p[m]
        young, old = (face.Relief(p, n, marks, skin.who(k)) for k in ("young", "old"))
        self.assertLess(old.push.min(), young.push.min())
        self.assertGreater(young.push.min(), -0.12)
        at = lambda u, v: np.argmin((p[:, 0] - u) ** 2 + (p[:, 2] - v) ** 2)
        self.assertEqual((young.lips[at(0, -2.5)], young.lips[at(0, 1)]), (1, 0))

    # ---------- 눈과 털
    def test_eye_is_round_and_covered_by_the_cornea(self):
        c, r = np.array([3.0, -5, 2]), 1.2
        parts = eyes.build(c, r, eyes.look(20, 0))
        self.assertEqual([p[0] for p in parts], ["eye", "eye", "cornea"])
        ball, clear = parts[1][1], parts[2][1]
        self.assertTrue((np.linalg.norm(clear - c, axis=1) > np.linalg.norm(ball - c, axis=1)).all())
        front = clear[np.linalg.norm(clear - c, axis=1).argmax()] - c              # 각막이 가장 나온 곳이 눈길이다
        self.assertAlmostEqual(math.degrees(math.atan2(-front[0], -front[1])), 20, delta=0.5)
        out = (parts[2][3] * (clear - c)).sum(1)
        self.assertGreater(out.min(), 0)

    def test_iris_size_and_color(self):
        c, r, gaze = np.array([3.0, 0, 0]), 1.2, eyes.look(0, 0)
        wide = lambda **iris: max(np.linalg.norm(v[(t[:, 2] > t[:, 0] * 2)][:, [0, 2]] - [3, 0], axis=1).max(initial=0) for _, v, _, _, t, _ in eyes.build(c, r, gaze, iris={"color": [[0.02, 0.05, 0.4], [0.05, 0.1, 0.8]], **iris}))
        self.assertGreater(wide(size=1.3), wide() * 1.2)

    def test_posed_turns_faces_and_strands(self):
        tri = np.random.default_rng(1).random((4, 3, 3)).astype("f4")
        r, by = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]]), np.array([1, 2, 3.0])
        faces, strands, _ = body.posed({"a": (tri, 0, np.ones((4, 18), "f4"))}, {"h": np.ones((2, 8), "f4")}, {}, {"turn": r.tolist(), "move": by.tolist()}, "t")
        np.testing.assert_allclose(faces["a"][0], tri @ r.T + by, atol=1e-6)
        np.testing.assert_allclose(faces["a"][2][0, :3], r @ np.ones(3), atol=1e-6)
        np.testing.assert_allclose(strands["h"][0, :3], r @ np.ones(3) + by, atol=1e-6)
        with self.assertRaises(LightError):
            body.posed({}, {}, {}, {"turn": [[1, 1, 0], [0, 1, 0], [0, 0, 1]], "move": [0, 0, 0]}, "t")

    def test_lids_stay_outside_the_eye(self):
        r, d = np.random.default_rng(5), np.random.default_rng(6).normal(size=(500, 3))
        p = shape.unit(d) * r.uniform(1.3, 1.9, (500, 1))
        skip = np.arange(500) < 50
        q = eyes.fit_lids(p, np.zeros(3), 1.556, np.eye(3), skip)
        self.assertTrue((q[skip] == p[skip]).all())
        self.assertGreater(np.linalg.norm(q[~skip], axis=1).min(), 1.556)

    def test_hair_grows_where_it_should(self):
        p, n, q, m = plate(90, 110)
        lm, ball = p[m], [(np.array([s * 3, -7.6, 2.4]), 1.4) for s in (1, -1)]
        want = {"brows": 0.2, "lashes": 1, "beard": 0, "down": 0, "grey": 0}
        lines = hair.Hair(p, n, q, lm, np.zeros(len(p)), ball, want).shapes()
        self.assertEqual(set(lines), {"hair"})
        z = lines["hair"][:, 2]
        self.assertTrue(((z > 1) & (z < 6)).all())
        more = hair.Hair(p, n, q, lm, np.zeros(len(p)), ball, {**want, "beard": 0.05, "grey": 1}).shapes()
        self.assertLess(np.median(more["hair_pale"][:, 2]), 4.3)
        self.assertLess(more["hair_pale"][:, 2].min(), -4)

    def test_face_from_scene_and_kept_copy(self):
        p, _, q, m = plate(30, 36)
        v = np.stack([p[:, 0], p[:, 2], -p[:, 1]], -1)
        d = {**ball(), "vertices": v.tolist(), "faces": q.tolist(), "bones": ["a"], "vertex_bone": [0] * len(v)}
        (self.dir / "face.json").write_text(json.dumps(d), encoding="utf-8")
        thing = {"use": "mesh", "file": "face.json", "unit": 0.01, "skin": "tan", "cover": [], "smooth": 1, "marks": m.tolist(), "squint": [5, 2],
                 "eyes": [{"center": [s * 3, 2.4, 7.6], "radius": 1.4} for s in (1, -1)], "hair": {"beard": 0.02, "down": 0}}
        more = {"things": [thing], "camera": {"at": [0, -0.7, 0], "look": [0, 0, 0], "view": 16}}
        with mock.patch.dict(os.environ, {"DRAW_WORK": str(self.dir / "work")}):
            code, text = run("light", self.scene(**more), "-o", self.out("a.png"))
            self.assertEqual(code, 0, text)
            self.assertEqual(len(list((self.dir / "work/light").glob("body-*.npz"))), 1)
            self.assertEqual(run("light", self.scene(**more), "-o", self.out("b.png"))[0], 0)
        self.assertEqual(Path(self.out("a.png")).read_bytes(), Path(self.out("b.png")).read_bytes())
        thing.pop("marks")
        code, text = run("light", self.scene(**more), "-o", self.out(), "--json")[:2]
        self.assertEqual((code, json.loads(text)["where"]), (1, "things[0]"))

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

    # ---------- 배경
    def test_tree_stands_on_the_ground(self):
        parts = tree.tree(3, height=8)
        leaf, bark = (parts[m][0].reshape(-1, 3) for m in ("leaf", "bark"))
        self.assertLess(bark[:, 2].min(), 0)
        self.assertTrue(6 < leaf[:, 2].max() < 10, leaf[:, 2].max())
        self.assertGreater(leaf[:, 2].min(), 1)
        values = parts["leaf"][1][:, 0]
        self.assertTrue(((values >= 0.05) & (values <= 1)).all())

    def test_building_follows_its_plan(self):
        for name, kind in building.KINDS.items():
            plan, parts = building.Plan(name), building.building(name)
            self.assertEqual(len(plan.levels), kind["floors"])
            wall = parts[f"{name}-wall"][0].reshape(-1, 3)
            self.assertAlmostEqual(wall[:, 0].max(), plan.width, delta=0.1)
            self.assertAlmostEqual(wall[:, 2].max(), plan.roof, places=6)
            x0, x1, z0, z1, _ = facade.bounds(plan)                        # 겉면 그림이 벽을 모두 덮는다
            self.assertTrue(x0 <= wall[:, 0].min() and wall[:, 0].max() <= x1 and z0 <= wall[:, 2].min() and wall[:, 2].max() <= z1)
            when = parts["room"][1][:, 1]
            self.assertGreater(len(np.unique(when)), kind["floors"])       # 방마다 불이 켜지는 때가 다르다

    def test_facade_rows_match_the_whole(self):
        with mock.patch.object(facade, "SCALE", 8):
            c = facade.Canvas(building.Plan("brick"))
            np.testing.assert_allclose(c.noise(0.7, 3, seed=5, rows=slice(20, 45)), c.noise(0.7, 3, seed=5)[20:45], atol=1e-4)
            for part in facade.PARTS:
                color, high = facade.draw("brick", part)
                self.assertEqual((color.shape, high.shape), ((c.h, c.w, 3), (c.h, c.w)))
                self.assertGreater(color.std(), 2)

    def test_town_keeps_things_apart(self):
        shapes, places, glow = town.town(5)
        kinds = len(building.KINDS)
        homes = np.array([p for p in places if p[0] < kinds], float)
        self.assertGreater(len(homes), 100)
        self.assertEqual({p[0] for p in places}, set(range(len(shapes))))
        trees = np.array([p for p in places if kinds + town.CARS <= p[0] < len(shapes) - 1], float)
        for k, x, y, _, a, *_ in homes:                                     # 건물 안에 선 나무가 없다
            d = trees[:, 1:3] - [x, y]
            u, v = d[:, 0] * math.cos(a) + d[:, 1] * math.sin(a), d[:, 1] * math.cos(a) - d[:, 0] * math.sin(a)
            self.assertFalse(((u > 0) & (u < building.Plan(list(building.KINDS)[int(k)]).width) & (v > 0) & (v < building.DEPTH)).any())
        self.assertGreater(len(glow), 5)

    def test_windows_light_up_at_night(self):
        scene = {"things": [{"use": "building", "kind": "brick"}, {"use": "ground", "material": "grass", "area": [-60, 90, -60, 60]}, {"use": "lamps", "items": [[20, -6]]}],
                 "camera": {"at": [20, -40, 6], "look": [20, 0, 8], "view": 30}, "sky": {"even": 0.02}}
        with mock.patch.dict(os.environ, {"DRAW_WORK": str(self.dir / "work")}), mock.patch.object(facade, "SCALE", 8):
            dark, night = (S.Scene(self.scene(**scene, night=on)) for on in (0, 0.9))
            w, h, cam = dark.view(1, (0, 0, 1, 1))
            a, b = (s.load().render(cam, w, h, 16, 3)[..., :3].mean(-1) for s in (dark, night))
        self.assertGreater(np.percentile(b - a, 98), 0.1)                   # 불 켜진 창
        self.assertGreater(b[-6:].mean(), 3 * a[-6:].mean())                # 가로등 아래의 땅

    # ---------- 장면 파일의 잘못
    # ---------- 머리카락 (D-33)
    LOCKS = {"format": "drawsmith.locks/1", "center": [0, 0, 0], "line": [[0, 20], [180, 20]], "density": 8, "thick": .02, "fly": 0,
             "strokes": [{"path": [[0, 60, 0], [0, 45, 2], [0, 15, 2]]}, {"path": [[90, 40, 0], [95, 25, 1.5], [100, 5, 1]], "both": True}, {"path": [[180, 60, 0], [180, 40, 2], [180, 10, 1]]}]}

    def grow(self, **more):
        """반지름 10cm인 공에 심은 올. (올의 토막, 셈한 것)"""
        m = ball(24, 40, 10.0)
        p = np.array(m["vertices"])[:, [0, 2, 1]] * [1, -1, 1]
        q = np.array([f if len(f) == 4 else [*f, f[-1]] for f in m["faces"]])
        grown = locks.Locks(p, shape.unit(p), q, [0, 0, 0], locks.check({**self.LOCKS, **more}, "locks"))
        return np.concatenate(list(grown.shapes().values())), grown

    def test_locks_follow_the_strokes(self):
        a, grown = self.grow()
        np.testing.assert_array_equal(a, self.grow()[0])
        up = np.degrees(np.arcsin(grown.root[:, 2] / np.linalg.norm(grown.root, axis=1)))
        self.assertGreater(up.min(), 15)                                           # 선 위에만 난다
        self.assertGreater(np.linalg.norm(a[:, 3:6], axis=1).min(), 9.8)           # 살을 뚫지 않는다
        self.assertLess(np.linalg.norm(a[:, 3:6], axis=1).max(), 15)
        side = np.abs(a[:, 0]) > 6
        self.assertAlmostEqual((a[side, 0] > 0).mean(), .5, delta=.08)             # both는 거울 짝
        root, _, path, _, long, how = grown.strokes()
        self.assertEqual(len(root), 4)
        np.testing.assert_allclose(np.linalg.norm(np.diff(path, axis=1), axis=2).sum(1), long, rtol=.02)

    def test_solid_tresses(self):
        p = np.concatenate([t[1] for t in self.grow(solid=1.5, broad=.4)[1].tresses()]).reshape(-1, locks.TRESS[0], sum(locks.TRESS[1:]), 3)
        wide = np.linalg.norm(p[:, :, 0] - p[:, :, locks.TRESS[1]], axis=2)        # 가닥마다 마디의 폭
        self.assertGreater(len(wide), 100)
        self.assertLess(wide[:, -1].max(), .05)                                    # 끝은 뾰족하다
        self.assertTrue((wide[:, 0] < wide.max(1)).all())                          # 뿌리는 좁다
        self.assertAlmostEqual(np.median(wide.max(1)), .8, delta=.2)         # broad는 반폭이다
        self.assertGreater(np.percentile(wide.max(1), 95), 2.2 * np.percentile(wide.max(1), 5))
        names = {t[0] for t in self.grow(solid=1.5)[1].tresses()}
        self.assertEqual(names, {f"tress{k}" for k in range(4)})

    def test_blunt_tresses_keep_their_width(self):
        """blunt는 끝을 뭉툭하게 할 뿐 길과 가장 넓은 폭은 바꾸지 않는다."""
        def wide(**more):
            p = np.concatenate([t[1] for t in self.grow(solid=1.5, broad=.4, **more)[1].tresses()]).reshape(-1, locks.TRESS[0], sum(locks.TRESS[1:]), 3)
            return p.mean(2), np.linalg.norm(p[:, :, 0] - p[:, :, locks.TRESS[1]], axis=2)
        (a, thin), (b, full) = wide(), wide(blunt=1)
        np.testing.assert_allclose(a.mean(), b.mean(), atol=.05)
        late = locks.TRESS[0] * 3 // 4
        self.assertLess(np.median(thin[:, late] / thin.max(1)), .5)
        self.assertGreater(np.median(full[:, late] / full.max(1)), .95)
        self.assertLess(full[:, -1].max(), .05)
        with self.assertRaises(LightError):
            self.grow(blunt=2)

    def test_blunt_edge_tresses_keep_their_length(self):
        """한 번에 자른 끝에서는 털이 나는 선의 가장자리에 난 가닥도 짧아지지 않는다."""
        def long(**more):
            p, _, rim, _ = self.grow(line=[[0, 17], [180, 17]], sparse=0, ragged=0, thin=0, uneven=0, frizz=0, bundles=[], **more)[1].lines(3000)
            return np.linalg.norm(np.diff(p, axis=1), axis=2).sum(1), rim > .7
        (even, edge), (plain, _) = long(blunt=1), long()                                  # 같은 씨앗이라 가닥이 하나씩 맞는다
        self.assertGreater(edge.sum(), 10)
        self.assertGreater(np.median(even[edge] / plain[edge]), 1.3)
        self.assertLess(np.median(even[~edge] / plain[~edge]), 1.1)

    def test_a_lone_stroke_keeps_its_way(self):
        """둘레와 맞서는 획은 alone이면 제 길로 간다."""
        up = [{"path": [[a, 40, 0], [a, 55, 2], [a, 75, 3]]} for a in (-20, 20)]
        down = {"path": [[0, 40, 0], [0, 38, 1.5], [0, 10, 1]]}

        def off(**more):
            """끝이 획의 끝에서 벗어난 거리."""
            grown = self.grow(strokes=[*up, {**down, **more}], bundles=[[5, 1, 0], [2, 1, 0]], thin=0)[1]
            p = grown.lines(1500)[0][grown.of == 2]
            root, _, path, *_ = grown.strokes()
            return np.linalg.norm(p[:, -1] - p[:, 0] - path[2, -1], axis=1).mean()
        self.assertLess(off(alone=1), off() - .1)

    FLOW = {"from": [180, 60], "size": [[0, 30, 4, 1], [180, 30, 8, 1]]}

    def test_flow_becomes_strokes(self):
        d = {k: v for k, v in self.LOCKS.items() if k != "strokes"}
        way = lambda s, k: locks.toward(*np.array(s["path"])[k, :2])
        a = locks.check({**d, "flow": self.FLOW}, "locks")["strokes"]
        self.assertEqual(a, locks.check({**d, "flow": self.FLOW}, "locks")["strokes"])
        crown = locks.toward(180., 60.)
        self.assertGreater(np.mean([way(s, 0) @ crown > way(s, -1) @ crown for s in a]), .97)          # 가마에서 멀어진다
        long = lambda pick: np.mean([np.arccos(np.clip(way(s, 0) @ way(s, -1), -1, 1)) for s in a if pick(way(s, 0))])
        self.assertGreater(long(lambda w: w[1] > .5), 1.4 * long(lambda w: w[1] < -.5))                 # 길이는 size를 따라 이어진다
        swept = locks.check({**d, "flow": {**self.FLOW, "ways": [{"at": [0, 30], "to": [-1, 0, 0], "pull": 4}]}}, "locks")["strokes"]
        self.assertLess(np.mean([(way(s, -1) - way(s, 0))[0] for s in swept if way(s, 0)[1] < -.6]), -.15)
        self.assertEqual(len(locks.check({**self.LOCKS, "flow": self.FLOW}, "locks")["strokes"]), len(a) + 3)
        self.grow(flow=self.FLOW, strokes=[])[1].tresses()
        for bad in ({"from": [180, 60]}, {**self.FLOW, "size": [[0, 30, 4]]}, {**self.FLOW, "ways": [{"at": [0, 0]}]}, {**self.FLOW, "gap": 0}, {**self.FLOW, "more": 1}):
            with self.assertRaises(LightError):
                locks.check({**d, "flow": bad}, "locks")

    BEARD = {"line": [[0, -60], [90, -60], [180, -60]], "under": [[0, 0], [80, 10], [95, -80], [180, -80]], "holes": [[0, -20, 15, 5]], "strokes": [],
             "flow": {"from": [0, 85], "size": [[0, -20, 1, .3, 1], [0, -50, .5, .3, 5]]}}

    def test_a_beard_grows_between_two_lines(self):
        """under 위와 holes 안에는 나지 않고, 안쪽에 겉이 하나 더 있어도 바깥 살에만 난다."""
        out, inner = ball(48, 80, 10.0), ball(48, 80, 7.0)
        p = np.array(out["vertices"] + inner["vertices"])[:, [0, 2, 1]] * [1, -1, 1]
        q = np.array([[k + n for k in (f if len(f) == 4 else [*f, f[-1]])] for n, m in ((0, out), (len(out["vertices"]), inner)) for f in m["faces"]])
        g = locks.Locks(p, shape.unit(p), q, [0, 0, 0], locks.check({**self.LOCKS, **self.BEARD}, "locks"))
        x = g.lines(3000)[0]
        root = x[:, 0]
        self.assertGreater(np.linalg.norm(root, axis=1).min(), 9.5)
        around, up = np.degrees(np.arctan2(root[:, 0], -root[:, 1])), np.degrees(np.arcsin(root[:, 2] / np.linalg.norm(root, axis=1)))
        self.assertLess(np.percentile(up, 99), 14)
        self.assertLess(np.abs(around).max(), 105)
        self.assertLess(((around / 15) ** 2 + ((up + 20) / 5) ** 2 < .4).mean(), .002)                  # 입술 자리는 빈다
        long = np.linalg.norm(np.diff(x, axis=1), axis=2).sum(1)
        self.assertGreater(long[(up < -45) & (np.abs(around) < 30)].mean(), 1.5 * long[(up > -15) & (np.abs(around) < 30)].mean())    # 늘어지는 길이도 자리마다 다르다
        for bad in ({"under": [[0, 0]]}, {"under": [[-180, 0], [180, 0]]}, {"holes": [[0, 0, 5]]}, {"holes": 3}):
            with self.assertRaises(LightError):
                locks.check({**self.LOCKS, **self.BEARD, **bad}, "locks")

    def test_tresses_stay_narrow(self):
        t = self.grow(solid=6, broad=.2)[1].tresses()
        v = np.concatenate([x[1] for x in t]).reshape(-1, locks.TRESS[0], sum(locks.TRESS[1:]), 3)
        self.assertLess(np.linalg.norm(v[:, :, 0] - v[:, :, locks.TRESS[1]], axis=-1).max(), .2 * 2 * 2.1)

    def test_tresses_lead_the_brush(self):
        """빚은 다발은 올처럼 결이 가는 쪽을 남긴다. 돌려 세워도 따라 돈다."""
        from drawsmith.light import body
        thing = {"unit": .1, "locks": {**self.LOCKS, "solid": 1, "density": 1}}
        faces, _, lies = body.build(ball(24, 32), thing, "")
        for k, v in lies.items():
            self.assertEqual(len(v), len(faces[k][0]))
            np.testing.assert_allclose(v[:, :3], faces[k][0].mean(1), atol=1e-6)
        r = np.array([[0., -1, 0], [1, 0, 0], [0, 0, 1]])
        turned = body.posed(faces, {}, lies, {"turn": r.tolist(), "move": [0, 0, 1]}, "")[2]
        np.testing.assert_allclose(turned["tress0"][:, 3:6], lies["tress0"][:, 3:6] @ r.T, atol=1e-5)
        self.assertEqual(body.build(ball(24, 32), {**thing, "locks": self.LOCKS}, "")[2], {})

    def test_the_hairline_thins_out(self):
        up = lambda g: np.degrees(np.arcsin(g.root[:, 2] / np.linalg.norm(g.root, axis=1)))
        near = lambda g: ((up(g) > 20) & (up(g) < 27)).mean()                      # 선에서 1.2cm 안쪽
        hard, soft = (self.grow(ragged=0, sparse=k, density=30)[1] for k in (.3, 3))
        self.assertLess(near(soft), .75 * near(hard))
        self.assertLess(abs((up(soft) > 50).mean() / (up(hard) > 50).mean() - 1), .25)     # 안쪽은 그대로다

    def test_wind_water_curl_and_fill(self):
        still, dry = self.grow()
        end = lambda a: a[:, 3:6].mean(0)
        self.assertGreater(end(self.grow(wind=[1, 0, 0])[0])[0] - end(still)[0], .5)
        high = lambda a: np.linalg.norm(a[:, 3:6], axis=1).mean()
        self.assertLess(high(self.grow(wet=1)[0]), high(still) - .1)               # 젖으면 가라앉는다
        self.assertEqual(set(self.grow(wet=1)[1].shapes()), {f"wet{k}" for k in range(4)})
        curly = [{**s, "curl": .5} for s in self.LOCKS["strokes"]]
        turns = lambda a: np.linalg.norm(np.diff(shape.unit(a[:, 3:6] - a[:, :3]), axis=0), axis=1).mean()
        self.assertGreater(turns(self.grow(strokes=curly)[0]), 1.5 * turns(still))
        thin = self.grow(strokes=[{**s, "fill": .5} for s in self.LOCKS["strokes"]])[1]
        self.assertAlmostEqual(thin.total / dry.total, .5, places=3)
        self.assertLess(thin.bare()[1].max(), .5)                                  # 성근 자리에는 바탕을 깔지 않는다
        self.assertGreater(dry.bare()[1].max(), .5)

    def test_long_locks_hang_straight_down(self):
        """늘어지는 몫은 뿌리의 방향으로 돌지 않아, 길어도 옆으로 벌어지지 않는다."""
        paths = [{"path": [[a, 50, 0], [a, 30, 1], [a, 5, .8]], "both": True, "hang": 20} for a in (20, 90, 160)]
        g, way, *_ = self.grow(strokes=paths)[1].guides()
        tip = g + way[:, -1]
        self.assertLess(np.median(tip[:, 2]), -14)
        self.assertLess(np.percentile(np.linalg.norm(tip[:, :2], axis=1), 95), 15)
        # wave는 길잡이를 굽힌다: 뿌리 쪽은 그대로 두고 먼 쪽만 넘실거린다
        moved = np.linalg.norm(self.grow(strokes=[{**s, "wave": 1.5} for s in paths])[1].guides()[1] - way, axis=2).mean(0)
        self.assertLess(moved[2], .3)
        self.assertGreater(moved[-6:].mean(), .8)

    def test_opposite_strokes_do_not_cancel(self):
        """가르마 양쪽에서 맞서는 획은 섞이지 않는다. 섞이면 가운데가 납작하게 꺼진다."""
        paths = [{"path": [[90 * d, 86, 0], [90 * d, 78, 2], [90 * d, 55, 3], [90 * d, 30, 2]]} for d in (1, -1)]
        g, way, *_ = self.grow(strokes=paths)[1].guides()
        near = np.abs(g[:, 0]) < .5
        self.assertGreater(near.sum(), 20)
        self.assertGreater(np.percentile(np.abs(way[near, -1, 0]), 10), 5)         # 어느 한쪽으로 분명히 넘어간다

    def test_long_locks_part_and_stay_above(self):
        """긴 머리도 가르마 양쪽이 섞이지 않고, 둥근 정수리를 가로질러 살에 묻히지 않는다."""
        paths = [{"path": [[2 * d, u, 0], [8 * d, u - 1, .5], [18 * d, u - 6, .9], [34 * d, u * .6 - 7, 1], [46 * d, -11, 1], [54 * d, -32, .9]], "hang": 36}
                 for d in (1, -1) for u in range(26, 80, 5)]
        a, _ = self.grow(strokes=paths, line=[[0, 24], [180, 24]])
        low = a[(a[:, 2] > -9) & (a[:, 2] < -5) & (a[:, 1] < -3)]
        self.assertLess((np.abs(low[:, 0]) < 4).mean(), .4)                        # 얼굴 한가운데로 새지 않는다 (섞이면 .7을 넘는다)
        high = np.linalg.norm(a[a[:, 5] > 8.5][:, 3:6], axis=1) - 10
        self.assertGreater(np.percentile(high, 10), .1)                            # 바탕(.04)보다 뜬다

    def test_short_and_long_strokes_do_not_mix(self):
        """짧은 앞머리와 긴 머리가 나란히 있어도 어중간한 길이로 섞이지 않는다."""
        paths = [{"path": [[a, 55, 0], [a, 40, .8], [a, 8, .8]], "both": True, **({} if a < 30 else {"hang": 30})} for a in (0, 12, 24, 36, 50, 80, 120, 160)]
        grown = self.grow(strokes=paths, thin=0, ragged=0, uneven=0)[1]
        long = grown.long.ravel()[grown.root[:, 2] > 5]                            # 가장자리에서는 본디 짧아지므로 안쪽만 본다
        self.assertGreater((long < 14).sum(), 50)
        self.assertLess(((long > 16) & (long < 28)).mean(), .02)
        # 다발로 모을 때에도 짧은 올이 이웃한 긴 올을 따라 길어지지 않는다
        grown, seen = self.grow(strokes=paths, thin=0, ragged=0, uneven=0, density=60)[1], []
        stray = grown.stray
        grown.stray = lambda p: seen.append(np.linalg.norm(np.diff(p, axis=1), axis=2).sum(1)) or stray(p)
        grown.shapes()
        self.assertLess(np.percentile(seen[0][grown.long.ravel() < 14], 99), 10)

    def test_long_locks_slide_and_drift(self):
        """긴 머리는 어깨처럼 넓적한 자리에 닿아도 멈추지 않고 타고 내려가며, fore만큼 앞으로 쏠린다."""
        paths = [{"path": [[a, 80, 0], [a, 70, .5], [a, 55, .5]], "both": True, "hang": 34} for a in (30, 90, 150)]
        flat = np.array([1.6, 1.6, .4])
        m = ball(24, 40, 10.0)
        p = np.array(m["vertices"])[:, [0, 2, 1]] * [1, -1, 1] * flat
        q = np.array([f if len(f) == 4 else [*f, f[-1]] for f in m["faces"]])
        tips = []
        for fore in (0, .4):
            want = locks.check({**self.LOCKS, "strokes": [{**s, "fore": fore} for s in paths]}, "locks")
            root, way, *_ = locks.Locks(p, shape.unit(p / flat ** 2), q, [0, 0, 0], want).guides()
            tips.append(root + way[:, -1])
            self.assertLess(np.percentile(tips[-1][:, 2], 90), -8)
        self.assertLess(np.median(tips[1][:, 1]), np.median(tips[0][:, 1]) - 4)

    def test_ties_gather_and_let_go(self):
        """묶은 올은 살을 뚫지 않고 모두 매듭을 지나며, 꼬리는 늘어지거나 말린다."""
        paths = [{"path": [[a, u, 0], [a, u + 4, .4]], "tie": 1, "both": a not in (0, 180)} for a in range(0, 181, 30) for u in (25, 50, 75)]
        knot = {"at": [180, 40, 1], "out": [180, 30]}
        spot = np.array([0, np.cos(np.radians(40)), np.sin(np.radians(40))]) * 11
        for roll in (0, 2):
            grown = self.grow(strokes=paths, ties=[{**knot, "tail": 30, "roll": roll}])[1]
            seen, tied = [], grown.tied
            grown.tied = lambda *a: seen.append(tied(*a)) or seen[-1]
            self.assertIn("band", grown.shapes())
            x = seen[0][0]
            self.assertGreater(np.linalg.norm(x, axis=2)[:, 1:].min(), 9.8)
            self.assertLess(np.linalg.norm(x - spot, axis=2).min(1).max(), 2)
            tip = x[:, -1]
            if roll:
                self.assertLess(np.linalg.norm(tip - spot, axis=1).max(), 7)
            else:
                self.assertLess(np.median(tip[:, 2]), -8)
                self.assertGreater(np.ptp(np.percentile(tip[:, 2], [1, 60])), 3)   # 끝이 자로 자른 듯 가지런하지 않다

    def test_locks_in_a_scene(self):
        (self.dir / "locks.json").write_text(json.dumps(self.LOCKS), encoding="utf-8")
        thing = SCENE["things"][1]
        shown = {}
        for name, more in (("bald", {}), ("hair", {"locks": "locks.json"}), ("same", {"locks": self.LOCKS})):
            things = [SCENE["things"][0], {**thing, "unit": .1, "at": [0, 0, .24], **more}]
            self.assertEqual(run("light", self.scene(things=things), "-o", self.out(f"{name}.png"))[0], 0)
            shown[name] = np.asarray(Image.open(self.out(f"{name}.png")).convert("L"), float)
        np.testing.assert_array_equal(shown["hair"], shown["same"])
        self.assertLess((shown["hair"] - shown["bald"]).min(), -60)                # 밝은 살 위에 어두운 올이 덮인다
        one = self.LOCKS["strokes"][0]
        for more, where in (({"format": "x"}, ""), ({"moon": 1}, ""), ({"line": [[10, 2], [0, 2]]}, ".line"), ({"wet": 2}, ".wet"), ({"strokes": []}, ".strokes"), ({"bundles": [[0, 1, 1]]}, ".bundles"),
                            ({"strokes": [{**one, "fill": 2}]}, ".strokes[0].fill"), ({"strokes": [one, {"path": [[0, 1, 2]]}]}, ".strokes[1].path"),
                            ({"strokes": [{**one, "tie": 1}]}, ".strokes[0].tie"), ({"ties": [{"wide": 1}]}, ".ties[0]"), ({"ties": [{"at": [0, 90, 1], "tail": -1}]}, ".ties[0].tail")):
            things = [SCENE["things"][0], {**thing, "locks": {**self.LOCKS, **more}}]
            code, text = run("light", self.scene(things=things), "-o", self.out(), "--json")[:2]
            self.assertEqual((code, json.loads(text)["where"]), (1, "things[1].locks" + where), more)

    def test_locks_follow_a_turned_head(self):
        """돌리고 옮긴 메시에 frame을 적으면 획도 같은 만큼 돌아간다."""
        from drawsmith.light import body

        m, a = ball(24, 32), np.radians(25)
        r, to = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]), np.array([0.3, 0.1, -0.2])
        thing = {"unit": .1, "locks": self.LOCKS}
        still = body.build(m, thing, "")[1]
        v = (np.array(m["vertices"]) @ r.T + to).tolist()
        moved = body.build({**m, "vertices": v}, {**thing, "frame": {"turn": r.tolist(), "move": to.tolist()}}, "")[1]
        for k in still:
            want = np.concatenate([body.turned(np.stack([s[:, 0], s[:, 2], -s[:, 1]], -1) @ r.T + to * .1) for s in (still[k][:, :3],)])
            np.testing.assert_allclose(moved[k][:, :3], want, atol=2e-4)
        with self.assertRaises(LightError):
            body.build(m, {**thing, "frame": {"turn": [[1, 0], [0, 1]], "move": [0, 0, 0]}}, "")

    def test_white_fibres_give_back_all_light(self):
        """빛을 먹지 않는 올은 사방이 고르게 밝은 곳에서 받은 만큼 돌려준다."""
        scene = S.Scene(self.scene(materials={"lock0": {"color": [1, 1, 1]}}))
        light = Engine()
        light.materials(scene.table(["lock0"], []))
        x = np.random.default_rng(1).uniform(-.3, .3, 60)
        p = np.stack([x, 0 * x, 0 * x - .6], -1)
        light.strands(hair.segments(np.stack([p, p + [0, 0, 1.6]], 1), .012), np.zeros(60, int))
        light.copies([0], [[0, 0, 0, 0, 1, 0]])
        light.sky(np.ones((8, 16, 3), "f4"))
        w, h, cam = scene.view(1, (0, 0, 1, 1))
        cells = light.render(cam, w, h, 64, 40)
        full = cells[..., 3] > .9                                                  # 올로 꽉 찬 화소. 빈 하늘은 0으로 남는다
        self.assertGreater(full.mean(), .2)
        self.assertAlmostEqual(float(cells[full][:, :3].mean()), 1, delta=.03)

    def globe(self, material: dict, sky, rays=32, under=None) -> np.ndarray:
        """둥근 공 하나(반지름 0.24m)를 앞에서 본 화소들. under = 그 안에 든 조금 작은 공의 재질."""
        scene = S.Scene(self.scene(materials={"clay": material, "white": under or {}}))
        light = Engine()
        light.materials(scene.table(["clay", "white"], []))
        d = ball(24, 48)
        p, q = body.turned(np.array(d["vertices"])), np.array([[*f, f[-1]][:4] for f in d["faces"]])
        n = shape.unit(p)
        for k, r in ((0, .24), (1, .235))[:2 if under else 1]:
            f = body.solid(body.corners(q, p * r, n, np.ones_like(p)))
            light.mesh(f[..., :3].reshape(-1, 9), np.full(len(f), k), np.zeros((len(f), 4)), np.c_[f[..., 3:6].reshape(-1, 9), f[..., 6:].reshape(-1, 9)])
        light.copies([0, 1][:2 if under else 1], [[0, 0, .24, 0, 1, 0]] * (2 if under else 1))
        light.sky(np.float32(sky))
        w, h, cam = scene.view(2, (0, 0, 1, 1))
        return light.render(cam, w, h, rays, 12)

    def test_coat_gives_back_no_more_than_it_gets(self):
        """빛을 먹지 않는 바탕에 광택 막을 얹어도 사방이 고르게 밝은 곳에서 받은 것보다 밝아지지 않는다."""
        for coat in (0, 1):
            cells = self.globe({"color": [1, 1, 1], "coat": coat, "coat_rough": 0.2, "rough": 0.5}, np.ones((8, 16, 3)), 64)
            got = float(cells[cells[..., 3] > .99][:, :3].mean())
            self.assertLess(got, 1.02)
            self.assertGreater(got, .88)

    def test_coat_is_the_same_on_skin(self):
        """살갗은 겉과 속을 갈라 셈하지만, 그 위의 막은 한 번만 더한다."""
        black = {"color": [0, 0, 0], "shine": 0, "rough": 0.9, "coat": 1, "coat_rough": 0.3}
        plain, skin = (self.globe({**black, "kind": k}, np.ones((8, 16, 3)), 64) for k in ("plain", "skin"))
        on = plain[..., 3] > .99
        self.assertAlmostEqual(float(skin[on][:, 0].mean() / plain[on][:, 0].mean()), 1, delta=.05)

    def test_coat_shine_follows_the_lamp(self):
        """광택은 조명판이 있는 쪽에 맺히고, 막이 없으면 그만큼 밝지 않다."""
        black = {"color": [0.01, 0.01, 0.01], "rough": 0.8, "coat_rough": 0.15}
        spot = {}
        for name, toward, coat in (("left", 240, 1), ("right", 120, 1), ("bare", 240, 0)):
            c = self.globe({**black, "coat": coat}, sky.studio([{"from": [20, toward], "wide": [25, 25], "power": 20}], [0, 0, 0], 128))[..., 1]
            spot[name] = np.argmax(c.max(0)), c.max()
        self.assertLess(spot["left"][0] + 8, spot["right"][0])
        self.assertGreater(spot["left"][1], 3 * spot["bare"][1])

    def test_leather_grain_breaks_the_shine(self):
        look = {"color": [0.01, 0.01, 0.01], "coat": 1, "coat_rough": 0.15, "coat_even": 0}
        lamp = sky.studio([{"from": [20, 200], "wide": [30, 30], "power": 20}], [0, 0, 0], 128)
        plain, rough = (self.globe({**look, "grain": g}, lamp)[..., 1].max() for g in ([0, 0], [0.004, 0.0006]))
        self.assertLess(rough, .8 * plain)

    def test_sheer_is_darker_at_the_edge(self):
        """비치는 천은 가운데서 속이 비치고, 비스듬히 보는 가장자리로 갈수록 짙다. 가리는 몫이 0이면 없는 것과 같다."""
        even, skin = np.ones((8, 16, 3)), {"color": [0.6, 0.6, 0.6]}
        def bands(cover):
            c = self.globe({"kind": "sheer", "color": [0.01, 0.01, 0.01], "shine": 0, "cover": cover}, even, 64, skin)
            row = c[c.shape[0] // 2]
            x = np.flatnonzero(row[:, 3] > .99)
            mid = len(x) // 2
            return row[x[mid - 3:mid + 3], :3].mean(), row[np.r_[x[2:5], x[-5:-2]], :3].mean()
        (clear, clear_edge), (mid, edge), (dark, _) = bands(0), bands(.5), bands(.9)
        self.assertGreater(clear, .5)
        self.assertGreater(clear, 1.5 * mid)
        self.assertGreater(mid, 2 * dark)
        self.assertLess(edge / clear_edge, .85 * mid / clear)

    def test_studio_lamps_hang_where_written(self):
        scene = S.Scene(self.studio())
        at = lambda e, z: scene.sky_at(np.array([[[math.sin(math.radians(z)) * math.cos(math.radians(e)), math.cos(math.radians(z)) * math.cos(math.radians(e)), math.sin(math.radians(e))]]]))[0, 0]
        np.testing.assert_allclose(at(30, 90), [2.1, 1.1, 0.1], atol=.05)
        np.testing.assert_allclose(at(30, 270), [0.1, 0.1, 0.1], atol=.01)
        self.assertGreater(at(45, 90)[0], 1)                                        # 세로로 긴 판
        np.testing.assert_allclose(at(30, 108), [0.1, 0.1, 0.1], atol=.01)
        for lamp, where in (({"wide": [20]}, "sky.studio[0].wide"), ({"wide": [20, 200]}, "sky.studio[0].wide"), ({"tall": 1}, "sky.studio[0]")):
            code, text = run("light", self.studio(**lamp), "-o", self.out(), "--json")[:2]
            self.assertEqual((code, json.loads(text)["where"]), (1, where))

    def studio(self, **lamp) -> str:
        d = {**SCENE, "sky": {"back": [0.1, 0.1, 0.1], "studio": [{"from": [30, 90], "wide": [20, 40], "color": [1, 0.5, 0], "power": 2, **lamp}]}}
        p = self.dir / "studio.json"
        p.write_text(json.dumps(d), encoding="utf-8")
        return str(p)

    def test_surface_sheet(self):
        """재질을 견주는 시험 장면(tests/fixtures/surface)이 그려진다."""
        code, text = run("light", str(Path(__file__).parent / "fixtures/surface/scene.json"), "-o", self.out(), "--rays", "2", "--scale", "0.12")[:2]
        self.assertEqual(code, 0, text)

    def test_errors_say_where(self):
        thing = SCENE["things"][1]
        for more, where in (({"moon": 1}, "장면"), ({"format": "x"}, "format"), ({"sky": {"sum": 1}}, "sky"), ({"drawing": {"inkk": 1}}, "drawing"), ({"camera": {"mesh": "ball.json"}}, "camera"),
                            ({"things": [{"use": "moon"}]}, "things[0]"), ({"things": [{"use": "building"}]}, "things[0].kind"), ({"things": [{"use": "building", "kind": "x"}]}, "building"), ({"things": [{**thing, "cover": ["c"]}]}, "things[0].cover"),
                            ({"things": [{**thing, "marks": [1, 2]}]}, "things[0].marks"), ({"things": [{**thing, "skin": "green"}]}, "skin"),
                            ({"things": [{**thing, "file": "none.json"}]}, str(self.dir / "none.json")), ({"materials": {"skin": {"wax": 1}}}, "materials.skin"), ({"materials": {"skin": {"coat": 2}}}, "materials.skin.coat"), ({"materials": {"skin": {"grain": 1}}}, "materials.skin.grain")):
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
