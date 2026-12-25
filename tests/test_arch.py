"""발등 관절 검사: 자세 values의 foot.<쪽>.arch가 발볼·발끝 관절만 돌리고, 발목·뒤꿈치와 값 없는 자세는 그대로인지. engine/solver.js를 직접 부른다."""
from __future__ import annotations

import json
import math
import shutil
import subprocess
import unittest
from pathlib import Path

ENGINE = Path(__file__).resolve().parent.parent / "drawsmith" / "engine"
SETUP = """
const N = ['pelvis', 'ankle.left', 'heel.left', 'ball_big.left', 'ball_small.left', 'toe.left'], PAR = [-1, 0, 1, 1, 1, 1], IDX = {}; N.forEach((n, i) => IDX[n] = i);
const OFF = [[0, 0, 0], [0.4, -3, 0], [0, -0.3, -0.2], [-0.1, -0.3, 0.55], [0.1, -0.3, 0.45], [0, -0.28, 0.8]], FR = N.map(() => [[1, 0, 0], [0, 1, 0], [0, 0, 1]]), D = {root: [0, 3.3, 0]}, CH = {};
"""


@unittest.skipUnless(shutil.which("node"), "node가 없음")
class ArchTest(unittest.TestCase):
    def solve(self, values, rotations=None):
        pose = json.dumps({"rotations": rotations or {}, "values": values})
        src = SETUP + (ENGINE / "solver.js").read_text(encoding="utf-8") + f"\nconst s = solve({pose}); console.log(JSON.stringify([s.P, s.arch]));"
        out = subprocess.run(["node", "-"], input=src, capture_output=True, text=True, timeout=60)
        self.assertEqual(out.returncode, 0, out.stderr[-500:])
        return json.loads(out.stdout)

    def test_no_value_changes_nothing(self):
        self.assertEqual(self.solve({}), self.solve({"foot.left.arch": 0}))
        self.assertEqual(self.solve({})[1], {})

    def test_forefoot_points_down(self):
        rest, bent = self.solve({})[0], self.solve({"foot.left.arch": 30})[0]
        self.assertEqual(rest[:3], bent[:3])   # 골반·발목·뒤꿈치는 그대로
        down = lambda P: math.degrees(math.atan2((P[3][1] + P[4][1]) / 2 - P[5][1], P[5][2] - (P[3][2] + P[4][2]) / 2))
        self.assertAlmostEqual(down(bent) - down(rest), 30, delta=1e-6)
        for i, j in ((3, 4), (3, 5), (4, 5)):   # 앞발의 모양은 그대로
            self.assertAlmostEqual(math.dist(rest[i], rest[j]), math.dist(bent[i], bent[j]))

    def test_turns_with_the_ankle(self):
        P, arch = self.solve({"foot.left.arch": 30}, {"ankle.left": {"twist": 90}})
        self.assertAlmostEqual(abs(arch["left"]["ax"][2]), 1, delta=1e-6)   # 발이 옆을 보면 축도 같이 돎


if __name__ == "__main__":
    unittest.main()
