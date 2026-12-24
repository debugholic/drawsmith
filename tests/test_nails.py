"""손톱 얹기 (ARCHITECTURE.md D-39). 관 다섯을 붙인 장난감 손으로 확인한다."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from drawsmith import cli
from drawsmith.figure import nails
from drawsmith.figure.figure import FigureError
from drawsmith.light import object as thing

SPEC = {"format": "drawsmith.nails/1", "hands": [{"labels": [1], "side": 1}], "plates": [{"wide": 0.6, "long": 0.6}] * 5}
ROWS = [(-0.5, 0.5), (0.9, 0.5), (2.3, 0.5), (3.7, 0.5)]


def solid(inside, low, high, step):
    """안쪽을 채운 칸들의 겉을 고르게 다듬은 그물."""
    n = np.ceil((np.array(high) - low) / step).astype(int)
    at = np.stack(np.meshgrid(*[low[k] + (np.arange(n[k]) + 0.5) * step for k in range(3)], indexing="ij"), -1)
    on = np.pad(inside(at), 1)
    quads = []
    for k in range(3):
        i, j = (k + 1) % 3, (k + 2) % 3
        for s in (1, -1):
            c = np.argwhere(on & ~np.roll(on, -s, k))
            c[:, k] += s > 0
            e, f = np.eye(3, dtype=int)[[i, j]]
            q = np.stack([c, c + e, c + e + f, c + f], 1)
            quads.append(q if s > 0 else q[:, ::-1])
    q = np.concatenate(quads)
    keys, name = np.unique(q.reshape(-1, 3), axis=0, return_inverse=True)
    q = name.reshape(-1, 4)
    t = np.concatenate([q[:, :3], q[:, [0, 2, 3]]])
    v = nails.Net(t, len(keys)).even(low + (keys - 1) * step, 6)
    return v, t


def hand(curl: float = 0.0, mirror: bool = False):
    """x로 늘어선 네 손가락이 -y로 뻗고, 엄지는 -x로 뻗는다. 손등은 +z. curl은 손끝이 손바닥 쪽(-z)으로 굽는 정도."""
    def inside(p):
        x, y, z = np.moveaxis(p, -1, 0)
        on = (np.abs(x - 1.6) < 2.6) & (y > 0) & (y < 6) & (np.abs(z) < 0.6)
        for cx, r in ROWS:
            on |= ((x - cx)**2 + z**2 < r**2) & (y <= 0.3) & (y > -4.5)
        return on | (((y - 3)**2 + z**2 < 0.6**2) & (x < 0) & (x > -4.5))

    v, t = solid(inside, (-5, -5, -1), (5, 7, 1), 0.16)
    label = np.where(v[:, 1] > 5, 0, 1)
    v[:, 2] -= curl * np.clip(-v[:, 1] - 0.5, 0, None)**2
    if mirror:
        v, t = v * [-1, 1, 1], t[:, ::-1]
    return {"arrays": "b.npz"}, {"body_V": v, "body_T": t, "body_J": label}


class Nails(unittest.TestCase):
    def middles(self, body, spec=SPEC):
        rows, found = nails.nails(body, spec)
        self.assertEqual(len(rows), 5)
        k = nails.SIZE // 2 + 1
        up = [np.cross(p[k, k + 3] - p[k, k - 3], p[k - 3, k] - p[k + 3, k]) for p in rows]
        return np.array([p[k, k] for p in rows]) * 100, nails.unit(np.array(up)), found[0]

    def test_order_and_places(self):
        at, _, found = self.middles(hand())
        self.assertLess(at[0][0], -3)                                             # 따로 갈라진 것이 첫째
        np.testing.assert_allclose(at[1:, 0], [r[0] for r in ROWS], atol=0.2)       # 그 옆부터 차례로
        self.assertLess(at[1:, 1].max(), -3)
        np.testing.assert_allclose(found["widths"][1:], 1.0, atol=0.15)

    def test_back_of_the_hand_whether_straight_or_curled(self):
        for curl in (0, 0.03, 0.09, -0.02):
            v = hand(curl)
            at, _, _ = self.middles(v)
            z = v[1]["body_V"]
            for p in at[1:]:                                                      # 그 자리의 살보다 손등 쪽에 있다
                near = z[np.linalg.norm(z[:, :2] - p[:2], axis=1) < 0.3]
                self.assertGreater(p[2], np.median(near[:, 2]), curl)

    def test_other_hand_needs_the_other_side(self):
        spec = {**SPEC, "hands": [{"labels": [1], "side": -1}]}
        a, b = self.middles(hand(0.03))[0], self.middles(hand(0.03, True), spec)[0]
        np.testing.assert_allclose(a[1:] * [-1, 1, 1], b[1:], atol=0.1)

    def test_too_few_tips(self):
        with self.assertRaises(FigureError) as c:
            nails.nails(hand(), {**SPEC, "plates": SPEC["plates"] + SPEC["plates"][:1]})
        self.assertIn("5개만", c.exception.message)

    def test_command_writes_a_thing(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            meta, z = hand()
            np.savez(d / "b.npz", **z)
            (d / "b.json").write_text(json.dumps({"format": "drawsmith.figure/1", **meta}), encoding="utf-8")
            (d / "n.json").write_text(json.dumps(SPEC), encoding="utf-8")
            self.assertEqual(cli.main(["nails", str(d / "b.json"), "--with", str(d / "n.json"), "-o", str(d / "o.json"), "--points", str(d / "p.json"), "--json"]), 0)
            at = json.loads((d / "p.json").read_text(encoding="utf-8"))["joints"]
            self.assertEqual(len(at), 10)                                         # 손가락마다 끝과 뿌리
            np.testing.assert_allclose(at["1.2.tip"][:2], [ROWS[0][0], -4.2], atol=0.3)
            self.assertAlmostEqual(at["1.2.root"][1], -0.8, delta=0.4)
            made = thing.shapes(thing.read(d / "o.json"), "o.json")
            self.assertEqual(list(made), ["nail"])
            tri = made["nail"][0] * 100
            np.testing.assert_allclose(tri[..., 2].min(), -4.4, atol=0.5)            # 몸의 y가 장면의 높이가 된다
            self.assertEqual(cli.main(["nails", str(d / "b.json"), "--with", str(d / "b.json"), "-o", str(d / "o.json"), "--json"]), 1)


if __name__ == "__main__":
    unittest.main()
