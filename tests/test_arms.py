"""팔의 비틀림 나누기와 머리 겉 재기 검사 (engine/skin.js, engine/arms.js의 자료 없이 도는 셈)."""
import json
import re
import shutil
import subprocess
import unittest
from pathlib import Path

ENGINE = Path(__file__).resolve().parent.parent / "drawsmith" / "engine"


def pick(name, pattern):
    return re.search(pattern, (ENGINE / name).read_text(encoding="utf-8"), re.M | re.S).group(0)


@unittest.skipUnless(shutil.which("node"), "node가 없음")
class ArmTest(unittest.TestCase):
    def run_js(self, src):
        out = subprocess.run(["node", "-"], input=src, capture_output=True, text=True, timeout=60)
        self.assertEqual(out.returncode, 0, out.stderr)
        return json.loads(out.stdout)

    def test_twist_is_spread_evenly(self):
        src = pick("skin.js", r"^const SPREAD = .*?$") + "\n" + pick("skin.js", r"^const even = .*?$")
        v = self.run_js(src + "\nconsole.log(JSON.stringify(Array.from({length: 121}, (_, i) => even((i - 10) / 100))));")
        self.assertEqual((v[0], v[-1]), (0, 1))
        step = [b - a for a, b in zip(v, v[1:])]
        self.assertGreaterEqual(min(step), -1e-12)
        self.assertLess(max(step), 0.012)   # 고른 기울기(0.01)보다 크게 몰린 데가 없음 (둥근 계단이면 0.015)

    def test_head_cells(self):
        src = "const norm = v => Math.hypot(...v), HEADC = {nu: 24, nv: 12};\n" + pick("arms.js", r"^function headCell.*?$")
        up, down, ahead = self.run_js(src + "\nconsole.log(JSON.stringify([[0, 2, 0], [0, -1, 0], [0, 0, 1]].map(headCell)));")
        self.assertEqual((up[0] // 24, up[1]), (0, 2))
        self.assertEqual(down[0] // 24, 11)
        self.assertEqual((ahead[0] // 24, ahead[0] % 24), (6, 12))


if __name__ == "__main__":
    unittest.main()
