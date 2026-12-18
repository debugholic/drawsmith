"""자세 편집기 메시 잘게 나누기: 틈(T자 이음) 없이, 넓이·감는 방향 그대로."""
import sys
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "poseeditor"))
from refine import lerp, refine, triangles  # noqa: E402


def grid(n):
    V = np.array([[x, y, 0.0] for y in range(n + 1) for x in range(n + 1)])
    F = [(i, i + 1, i + n + 2, i + n + 1) for y in range(n) for x in range(n) for i in [(n + 1) * y + x]]
    return V, triangles(F, list(range(len(V))))


class RefineTest(unittest.TestCase):
    def check(self, regions, n=6):
        V, tri = grid(n)
        P, T, pos = refine(V, tri, regions)
        ec = Counter((t[k], t[(k + 1) % 3]) for t in T for k in range(3))
        self.assertFalse([e for e in ec if ec[e] > 1])
        boundary = [e for e in ec if (e[1], e[0]) not in ec]
        self.assertEqual(len(boundary), 4 * n)   # 바깥 테두리만 짝이 없음: 안쪽에 틈 없음
        z = [np.cross(pos[b] - pos[a], pos[c] - pos[a])[2] for a, b, c in T]
        self.assertGreater(min(z), 0)
        self.assertAlmostEqual(sum(z) / 2, n * n)
        for j, (a, b) in enumerate(P):
            self.assertLess(max(a, b), len(V) + j)   # 부모는 먼저 만든 정점
            np.testing.assert_allclose(pos[len(V) + j], (pos[a] + pos[b]) / 2)
        return P, T

    def test_one_level(self):
        P, T = self.check([[3, 3, 0, 1.6, 1.6, 1, 1]])
        self.assertGreater(len(P), 0)

    def test_two_levels_two_regions(self):
        self.check([[3, 3, 0, 2.2, 1.6, 1, 2], [1, 1, 0, 1.2, 1.2, 1, 1]])

    def test_capsule(self):
        P, T = self.check([{"a": [1, 1, 0], "b": [5, 4, 0], "r": 1.0, "n": 2}, [3, 3, 0, 1.2, 1.2, 1, 1]])
        self.assertGreater(len(P), 0)

    def test_lerp(self):
        V, tri = grid(4)
        P, T, pos = refine(V, tri, [[2, 2, 0, 1.6, 1.6, 1, 2]])
        np.testing.assert_allclose(lerp(V[:, 0], P), pos[:, 0])


if __name__ == "__main__":
    unittest.main()
