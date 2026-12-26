"""公开示例和双频回放集成测试。"""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import adaptive
import demo


class DemoTests(unittest.TestCase):
    def test_demo_is_a_paired_recording(self):
        with TemporaryDirectory() as dest:
            file = Path(dest) / "demo.wav"
            demo.generate(file)
            out = adaptive.replay(file, demo.FREQ, target=adaptive.BOTH,
                                  paired=True, rapid=True)
            meta = out["adaptive"]
            self.assertEqual(meta["seconds"], 1)
            self.assertEqual(meta["comparison"]["status"], "差异在容差内")
            self.assertTrue(all(b["detected"] for b in out["signals"][0]["bands"]))


if __name__ == "__main__":
    unittest.main()
