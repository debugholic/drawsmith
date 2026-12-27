"""번지는 물감, 펜 획, 둘레 선, 선 정리 (ARCHITECTURE.md D-43)."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from drawsmith import cli
from drawsmith.drawing import document, tidy
from drawsmith.light import touch, wash
from drawsmith.light.engine import LightError

SIZE = 160


def cells(path: Path, size: int = SIZE) -> str:
    """가운데에 네모난 천이 있고, 왼쪽은 밝고 오른쪽은 어둡다. 어두운 쪽에 작은 빛 조각이 하나 있다. 천의 색은 짙다."""
    s = size / SIZE
    on, light = np.zeros((size, size), "f4"), np.full((size, size), 0.2, "f4")
    on[int(40 * s):int(120 * s), int(40 * s):int(120 * s)] = 1
    light[:, :int(80 * s)] = 1
    light[int(60 * s):int(68 * s), int(100 * s):int(108 * s)] = 1
    c = np.zeros((size, size, 13), "f4")
    c[..., 3], c[..., 4:7] = on, on[..., None] * 0.25
    np.savez(path, color=(light * on * 0.25)[..., None].repeat(3, -1), cells=c, shares=np.uint8(on * 255)[..., None], names=["cloth"])
    return str(path)


class Marks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.cells = cells(self.dir / "v.npz")
        self.paper = np.ones((SIZE, SIZE, 4), "f4")

    def do(self, *marks, k: int = 1, **more) -> np.ndarray:
        img = np.ones((SIZE * k, SIZE * k, 4), "f4")
        return touch.touch(img, {"size": [SIZE, SIZE], "marks": list(marks), **more}, self.cells, self.dir)

    def test_wash_shade_comes_from_the_light(self):
        flat = {"do": "wash", "part": "cloth", "color": [100, 100, 100], "light": [0.5, 0.6], "even": 1, "flow": 0, "pool": 0}
        out = self.do(flat)[..., 0]
        self.assertGreater(out[50:110, 50:74].min(), 0.98)                    # 밝은 쪽은 비운다
        self.assertAlmostEqual(float(out[100, 100]), 100 / 255, places=2)     # 어두운 쪽은 적은 색이다. 천의 색은 섞이지 않는다
        self.assertGreater(out[10, 10], 0.99)
        self.assertGreater(out[64, 104], 0.9)                                 # 작은 빛 조각
        self.assertLess(self.do({**flat, "least": 400})[64, 104, 0], 0.45)

    def test_wash_flows_pools_and_multiplies(self):
        one = {"do": "wash", "shape": [[30, 30], [130, 30], [130, 130], [30, 130]], "color": [200, 120, 120]}
        out = self.do({**one, "flow": 0, "pool": 0.3})[..., 1]
        self.assertLess(out[80, 32:36].mean(), out[80, 80] - 0.03)            # 가장자리에 고인다
        self.assertGreater(self.do({**one, "flow": 0.2, "pool": 0, "grain": 40})[50:110, 50:110, 1].std(), 0.02)
        flat = {**one, "flow": 0, "pool": 0}
        self.assertAlmostEqual(float(self.do(flat, flat)[80, 80, 1]), (120 / 255) ** 2, places=2)
        self.assertAlmostEqual(float(self.do(flat, {**flat, "fresh": True})[80, 80, 1]), 120 / 255, places=2)

    def test_same_stains_at_any_size(self):
        mark = {"do": "wash", "part": "cloth", "color": [90, 120, 160], "flow": 0.2, "grain": 50}
        small, big = self.do(mark)[..., 0], self.do(mark, k=2)[..., 0]
        big = big.reshape(SIZE, 2, SIZE, 2).mean((1, 3))
        self.assertGreater(np.corrcoef(small[50:110, 50:110].ravel(), big[50:110, 50:110].ravel())[0, 1], 0.95)

    def test_wash_on_clear_paper(self):
        img = np.zeros((SIZE, SIZE, 4), "f4")
        out = touch.touch(img, {"size": [SIZE, SIZE], "marks": [{"do": "wash", "part": "cloth", "color": [100, 100, 100], "flow": 0, "pool": 0}]}, self.cells)
        self.assertAlmostEqual(float(out[80, 80, 3]), 1, places=2)
        self.assertAlmostEqual(float(out[80, 80, 0]), 100 / 255, places=2)
        self.assertEqual(out[10, 10, 3], 0)

    def test_pen_presses_the_root(self):
        out = self.do({"do": "pen", "path": [[20, 80], [140, 80]], "width": 12, "color": [0, 0, 0], "root": 0.2})
        wide = (1 - out[..., 0]).sum(0)
        self.assertGreater(wide[44], 11)
        self.assertLess(wide[132], 0.3 * wide[44])
        self.assertLess(wide[22], 0.5 * wide[44])

    def test_edge_follows_the_part(self):
        mark = {"do": "edge", "part": "cloth", "width": 3, "color": [0, 0, 0]}
        ink = 1 - self.do(mark)[..., 0]
        self.assertAlmostEqual(float(ink[80, 30:50].sum()), 3, delta=0.4)
        self.assertLess(ink[80, 60:100].max(), 0.01)
        inward = 1 - self.do({**mark, "inward": 8})[80, :80, 0]
        self.assertAlmostEqual(float((inward * np.arange(80)).sum() / inward.sum()), 47.5, delta=1)
        line = {"do": "line", "path": [[40, 30], [40, 130]], "width": 5, "color": [0, 0, 0], "ends": 0, "outside": True}
        gaps = self.do(line, {**mark, "color": [255, 0, 0], "gaps": True})
        self.assertLess(gaps[80, 40, 0], 0.05)
        self.assertGreater(gaps[80, 119:121, 0].min() - gaps[80, 119:121, 1].min(), 0.8)

    def lines(self, points) -> str:
        doc = document.new_drawing(SIZE, SIZE)
        doc["layers"].append({"id": "line", "visible": True})
        doc["strokes"] = [{"id": f"line/{i}", "layer": "line", "order": i, "points": p, "width": [3.0] * len(p), "alpha": [1.0] * len(p),
                           "brush": {"taper": [0, 0], "jitter": 0}, "source": {"note": "contour"}} for i, p in enumerate(points)]
        document.save(document.validate(doc) or doc, self.dir / "line.json")
        return "line.json"

    def test_trim_fills_enclosed_holes(self):
        fill = {"do": "wash", "part": "cloth", "color": [90, 120, 160], "flow": 0, "pool": 0}
        box = [[40, 40], [120, 40], [120, 120], [40, 120], [40, 40]]
        out = [[40, 70], [28, 72], [28, 82], [40, 84]]                         # 면 밖으로 12만큼 나간 선이 둘러싼 구멍
        shut = self.do(fill, {"do": "trim", "part": "cloth", "file": self.lines([box, out])})
        self.assertLess(shut[77, 34, 0], 0.5)
        self.assertGreater(shut[77, 22, 0], 0.95)
        open_ = self.do(fill, {"do": "trim", "part": "cloth", "file": self.lines([box, out[:3]])})
        self.assertGreater(open_[77, 34, 0], 0.95)                            # 트인 곳은 바깥이다

    def test_edge_after_trim_keeps_one_line(self):
        fill = {"do": "wash", "part": "cloth", "color": [90, 120, 160], "flow": 0, "pool": 0}
        name = self.lines([[[34, 34], [126, 34], [126, 126], [34, 126], [34, 34]]])   # 면보다 6 바깥의 선
        out = self.do(fill, {"do": "trim", "part": "cloth", "file": name, "fill": 10}, {"do": "lines", "file": name, "color": [0, 0, 0]},
                      {"do": "edge", "part": "cloth", "width": 2, "color": [255, 0, 0], "gaps": True})
        self.assertLess((out[80, :, 0] - out[80, :, 2]).max(), 0.3)

    def test_lines_and_trim(self):
        box = lambda a, b: [[a, a], [b, a], [b, b], [a, b], [a, a]]
        fill = {"do": "wash", "part": "cloth", "color": [90, 120, 160], "flow": 0, "pool": 0}
        name = self.lines([box(44, 116)])
        out = self.do(fill, {"do": "trim", "part": "cloth", "file": name})
        self.assertGreater(out[80, 41, 0], 0.9)                               # 선 밖으로 샌 색
        self.assertLess(out[80, 50, 0], 0.4)
        name = self.lines([box(37, 123)])
        self.assertLess(self.do(fill, {"do": "trim", "part": "cloth", "file": name, "fill": 6})[80, 39, 0], 0.5)       # 선과 면 사이의 틈
        ink = self.do({"do": "lines", "file": name, "color": [0, 0, 0]})[..., 0]
        self.assertLess(ink[80, 37], 0.1)
        self.assertGreater(ink[80, 80], 0.99)

    def test_trim_shows_what_was_kept(self):
        fill = {"do": "wash", "part": "cloth", "color": [90, 120, 160], "flow": 0, "pool": 0}
        name = self.lines([[[44, 44], [116, 44], [116, 116], [44, 116], [44, 44]]])
        back = {"do": "fill", "shape": [[0, 0], [160, 0], [160, 160], [0, 160]], "color": [255, 220, 0]}
        out = self.do(back, {"do": "keep"}, {**fill, "fresh": True}, {"do": "trim", "part": "cloth", "file": name})
        np.testing.assert_allclose(out[80, 41, :3], [1, 220 / 255, 0], atol=0.1)
        np.testing.assert_allclose(out[10, 10, :3], [1, 220 / 255, 0], atol=0.01)

    def test_use_places_another_file(self):
        inner = {"format": "drawsmith.touch/1", "size": [100, 100], "marks": [{"do": "line", "path": [[20, 50], [80, 50]], "width": 20, "color": [0, 0, 0], "ends": 0, "outside": True}]}
        (self.dir / "in.json").write_text(json.dumps(inner), encoding="utf-8")
        ink = 1 - self.do({"do": "use", "file": "in.json", "at": [40, 60], "scale": 0.5})[..., 0]
        y, x = np.where(ink > 0.5)
        self.assertAlmostEqual(y.mean(), 85, delta=0.6)
        self.assertAlmostEqual(np.ptp(y), 9, delta=1)
        self.assertAlmostEqual(x.mean(), 65, delta=0.6)
        (self.dir / "in.json").write_text(json.dumps({**inner, "marks": [{"do": "use", "file": "in.json"}]}), encoding="utf-8")
        with self.assertRaises(LightError):
            self.do({"do": "use", "file": "in.json"})

    def spotted(self, spots) -> str:
        on = np.uint8(np.full((SIZE, SIZE, 1), 255))
        path = self.dir / "spots.npz"
        np.savez(path, names=["clay"], shares=on, skin="clay", marks=np.float32(spots) / SIZE, rings=np.zeros((2, 33, 2), "f4"))
        return str(path)

    def test_use_moves_with_the_spots(self):
        """견본의 점들이 다른 자리에 있으면 손질도 그 점들을 따라간다. 색은 이름으로 바꾸고, 빛은 모든 색에 곱한다."""
        grid = np.stack(np.meshgrid(np.linspace(20, 80, 5), np.linspace(20, 80, 5)), -1).reshape(-1, 2)
        dot = lambda x, y: [[x - 3, y - 3], [x + 3, y - 3], [x + 3, y + 3], [x - 3, y + 3]]
        inner = {"format": "drawsmith.touch/1", "size": [100, 100], "spots": grid.tolist(), "colors": {"dot": [200, 0, 0]},
                 "marks": [{"do": "fill", "shape": dot(50, 50), "color": "dot"}, {"do": "fill", "shape": dot(80, 20), "color": [0, 0, 200]}]}
        (self.dir / "in.json").write_text(json.dumps(inner), encoding="utf-8")
        new = grid * 1.2 + [10, 5]
        new[12] += [12, 0]                                                        # 가운데 점 하나만 오른쪽으로 더 간다
        d = lambda **more: {"format": touch.FORMAT, "size": [SIZE, SIZE], "marks": [{"do": "use", "file": "in.json", "fit": True, **more}]}
        at = self.spotted(new)
        out = touch.touch(self.paper, d(colors={"dot": [0, 200, 0]}, tint=[255, 127.5, 127.5]), at, self.dir)
        y, x = np.where((out[..., 0] < 0.5) & (out[..., 2] < 0.2) & (out[..., 1] > 0.3))
        self.assertAlmostEqual(y.mean(), 65, delta=1)
        self.assertGreater(x.mean(), 73)                                          # 고른 기울임만이면 70.5다
        self.assertAlmostEqual(float(np.median(out[y, x, 1])), 100 / 255, delta=0.02)
        y, x = np.where((out[..., 0] < 0.2) & (out[..., 1] < 0.2))
        self.assertAlmostEqual(x.mean(), 106, delta=2)
        self.assertAlmostEqual(y.mean(), 29, delta=2)
        self.assertAlmostEqual(float(np.median(out[y, x, 2])), 100 / 255, delta=0.02)
        half = touch.touch(self.paper, d(strength=0.5), at, self.dir)
        self.assertAlmostEqual(float(half[..., 1].min()), 0.5, delta=0.02)
        for more, cells_, word in (({}, None, "--cells"), ({"colors": {"moon": [0, 0, 0]}}, at, "moon"), ({}, self.spotted(new[:9]), "spots"), ({}, self.spotted(np.concatenate([new, new[:3]])), "spots")):
            with self.assertRaises(LightError) as e:
                touch.touch(self.paper, d(**more), cells_, self.dir)
            self.assertIn(word, e.exception.message)

    def test_use_scales_lengths_but_not_ratios(self):
        marks = [{"do": "tuft", "path": [[0, 0], [9, 9]], "width": 4, "color": [0, 0, 0], "spread": 30}, {"do": "fur", "path": [[0, 0], [9, 9]], "width": 12, "color": [0, 0, 0], "spread": 0.4}]
        (self.dir / "in.json").write_text(json.dumps({"format": touch.FORMAT, "size": [100, 100], "marks": marks}), encoding="utf-8")
        tuft, fur = (m for _, m in touch.unfold([{"do": "use", "file": "in.json", "scale": 0.5}], self.dir))
        self.assertEqual((tuft["width"], tuft["spread"], fur["width"], fur["spread"]), (2, 15, 6, 0.4))

    def test_tuft_parts_toward_the_ends(self):
        tuft = {"do": "tuft", "path": [[20, 80], [80, 80], [140, 80]], "width": 6, "color": [0, 0, 0], "count": 12, "spread": 30, "short": 0.6}
        ink = 1 - self.do(tuft)[..., 0]
        wide = [np.ptp(np.where(ink[:, x] > 0.2)[0]) for x in (40, 100)]
        self.assertGreater(wide[1], 1.8 * wide[0])                                # 뿌리는 모이고 끝은 벌어진다
        rows = (ink[:, 100] > 0.2).astype(int)
        self.assertGreater((np.diff(rows) == 1).sum(), 3)
        self.assertTrue(np.array_equal(self.do(tuft), self.do(tuft)))
        self.assertFalse(np.array_equal(self.do(tuft), self.do({**tuft, "seed": 2})))

    def test_clump_swells_then_parts(self):
        """뿌리와 끝은 가늘고 가운데가 넓다. 밝은 면은 빛을 받는 쪽에만 놓인다."""
        mark = {"do": "clump", "path": [[20, 80], [80, 80], [140, 80]], "width": 40, "color": [[20, 20, 20], [90, 90, 90], [220, 220, 220]], "lit": 1}
        out = self.do(mark)[..., 0]
        dark = lambda x, o=out: int((o[:, x] < 0.95).sum())
        self.assertGreater(dark(66), 30)
        self.assertLess(dark(24), dark(66) / 2)
        self.assertLess(dark(132), dark(66) / 2)
        self.assertGreater(out[66:80, 70].max(), 0.6)
        self.assertLess(out[82:94, 70].max(), 0.5)
        other = self.do({**mark, "side": -0.45})[..., 0]
        self.assertGreater(other[80:94, 70].max(), 0.6)

    def test_wide_soft_fill_has_no_seam(self):
        out = self.do({"do": "fill", "shape": [[-20, -20], [20, -20], [20, 180], [-20, 180]], "color": [0, 0, 0], "soft": 40, "outside": True})
        self.assertLess(np.abs(np.diff(out[80, :, 0])).max(), 0.03)

    def test_errors(self):
        for mark, word in (({"do": "wash", "part": "wood", "color": [0, 0, 0]}, "없는 부분"), ({"do": "wash", "color": [0, 0, 0]}, "part나 shape"),
                           ({"do": "wash", "part": "cloth", "color": [0, 0, 0], "light": [0.6, 0.5]}, "light"), ({"do": "lines", "file": "x.json", "color": [0, 0, 0]}, "x.json")):
            with self.assertRaises(LightError) as e:
                self.do(mark)
            self.assertEqual(e.exception.where, "marks[0]")
            self.assertIn(word, e.exception.message)
        with self.assertRaises(LightError) as e:
            touch.touch(self.paper, {"size": [SIZE, SIZE], "marks": [{"do": "wash", "part": "cloth", "color": [0, 0, 0]}]})
        self.assertIn("--cells", e.exception.message)

    def test_command_starts_from_paper(self):
        d = {"format": "drawsmith.touch/1", "size": [SIZE, SIZE], "paper": [255, 250, 240], "marks": [{"do": "wash", "part": "cloth", "color": [100, 100, 100]}]}
        (self.dir / "t.json").write_text(json.dumps(d), encoding="utf-8")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = cli.main(["touch", "--with", str(self.dir / "t.json"), "--cells", self.cells, "--scale", "2", "-o", str(self.dir / "o.png"), "--json"])
        self.assertEqual((code, json.loads(out.getvalue())["size"]), (0, [2 * SIZE, 2 * SIZE]))
        self.assertEqual(Image.open(self.dir / "o.png").getpixel((4, 4)), (255, 250, 240))


class Tidy(unittest.TestCase):
    def stroke(self, points, note="contour", i=0) -> dict:
        return {"id": f"line/{note}/{i}", "layer": "line", "order": i, "points": np.asarray(points, float).tolist(), "width": 3.0, "alpha": 1.0, "source": {"note": note, "sketch": True}}

    def test_joins_smooths_and_drops_doubles(self):
        x = np.arange(0, 201, 4.0)
        shake = 1.5 * np.sin(x * 1.1)
        a, b = np.c_[x, 50 + shake], np.c_[x + 208, 50 + shake]
        double, short = np.c_[x[5:40], np.full(35, 54.0)], np.c_[x[:5], np.full(5, 120.0)]
        out = tidy.tidy([self.stroke(a), self.stroke(b[::-1], i=1), self.stroke(double, "crease"), self.stroke(short, "crease", 1)])
        self.assertEqual([s["id"] for s in out], ["line/contour/0"])
        p = np.array(out[0]["points"])
        self.assertAlmostEqual(abs(p[-1, 0] - p[0, 0]), 408, delta=0.1)         # 양 끝은 제자리
        self.assertLess(np.abs(p[8:-8, 1] - 50).max(), 0.5)
        self.assertTrue(out[0]["source"]["sketch"])                            # 다시 뽑으면 sketch가 바꿔 넣는다

    def test_keeps_corners_and_does_not_stray(self):
        t = np.arange(0, 100, 4.0)
        corner = np.r_[np.c_[t, np.zeros_like(t)], np.c_[np.full_like(t, 100), t]]
        p = np.array(tidy.tidy([self.stroke(corner)])[0]["points"])
        self.assertLess(np.linalg.norm(p - [100, 0], axis=1).min(), 4)
        a = np.linspace(0, 2 * np.pi, 80)
        ring = 40 * np.c_[np.cos(a), np.sin(a)]
        p = np.array(tidy.tidy([self.stroke(ring)], {"even": 0.4, "most": 40, "corner": 180, "stray": 2})[0]["points"])
        self.assertGreater(np.linalg.norm(p, axis=1).min(), 37.5)

    def test_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            doc = document.new_drawing(300, 200)
            doc["layers"].append({"id": "line", "visible": True})
            doc["strokes"] = [self.stroke([[10, 20], [100, 20]]), self.stroke([[104, 20], [200, 20]], i=1), self.stroke([[10, 150], [200, 150]], i=2)]
            a, b, out = str(Path(tmp) / "a.json"), str(Path(tmp) / "b.json"), io.StringIO()
            document.save(doc, a)
            with contextlib.redirect_stdout(out):
                code = cli.main(["tidy", a, "-o", b, "--within", "0", "0", "300", "100", "--jitter", "0", "--json"])
            self.assertEqual((code, json.loads(out.getvalue())["strokes"]), (0, {"before": 2, "after": 1, "kept": 1}))
            new = document.load(b)["strokes"]
            self.assertEqual(len({s["id"] for s in new}), 2)
            self.assertEqual(new[1]["brush"]["jitter"], 0)


class Scraps(unittest.TestCase):
    def test_leaves_the_edge_alone(self):
        mark = np.zeros((80, 80), "f4")
        mark[:, 40:] = 1
        self.assertLess(np.abs(wash.scraps(mark, np.ones_like(mark), 200, 1) - mark).max(), 0.01)


if __name__ == "__main__":
    unittest.main()
