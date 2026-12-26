"""联合早停的因果性、保护条件、对照与真实录音回归。无需打开麦克风。"""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

import numpy as np
from openpyxl import load_workbook
from scipy.io import wavfile

import adaptive as a
import coherent as c
import dual_stop as dual
from records import KEYS,Records,export_excel
from test_adaptive import F,data,stream
import wave_capture as w


def noisy():
    x = data()
    rng = np.random.default_rng(1800)
    return np.rint(x+rng.normal(0,3200,len(x))).astype(np.int16)


class DualStopTests(unittest.TestCase):
    def test_two_checks_and_legacy_modes(self):
        x = noisy()
        s = stream(x)
        self.assertEqual(len(s.frames),5)
        before,end = s.trace[-2:]
        self.assertTrue(before["joint"]["candidate"])
        self.assertFalse(before["ready"])
        self.assertTrue(end["joint"]["passed"])
        self.assertFalse(all(end["individual"]))
        self.assertEqual(end,a.check(x[:5*w.RATE],w.RATE,F))
        self.assertFalse(a.check(x[:5*w.RATE],w.RATE,F,joint=False)["ready"])
        for target in list(a.TARGETS)[1:]:
            self.assertEqual(a.check(x[:5*w.RATE],w.RATE,F,target),
                             a.check(x[:5*w.RATE],w.RATE,F,target,joint=False))
        full = a.compare(s.audio("mock.wav","模拟"),x)
        self.assertEqual(full["adaptive"]["comparison"]["status"],"差异在容差内")

    def test_bad_input_cannot_enter_joint_path(self):
        for value in (32767,0):
            x = noisy()
            x[w.RATE:2*w.RATE] = value
            with patch.object(dual,"evaluate",side_effect=AssertionError("有输入故障时不应放行")):
                s = stream(x)
            self.assertEqual(len(s.frames),8)
            self.assertTrue(all(b["review"] for b in s.result()["bands"]))

    def test_uncertain_future_compared_only_after_stop(self):
        x = noisy()
        normal = stream(x)
        x[5*w.RATE:] = 0
        s = stream(x)
        self.assertEqual(normal.trace,s.trace)
        self.assertEqual(normal.result(),s.result())
        out = a.compare(s.audio("mock.wav","模拟"),x)
        self.assertEqual(out["adaptive"]["comparison"]["status"],"8 秒未确认，待复核")
        self.assertTrue(all(b["review"] and not b["detected"] for b in out["signals"][0]["bands"]))

    def test_capture_saves_prefix_or_full_audio(self):
        x = noisy()
        with TemporaryDirectory() as d:
            for paired,length in ((False,5),(True,8)):
                received = []
                def source(device,cancel):
                    for i,block in enumerate(x.reshape(8,w.RATE),1):
                        received.append(i)
                        yield block
                out = w.record(0,"模拟",d,F,a.BOTH,lambda _:None,Event(),source,paired=paired)
                rate,raw = wavfile.read(out["path"])
                self.assertEqual(len(received),length)
                self.assertEqual(out["adaptive"]["seconds"],5)
                self.assertEqual(out["duration"],length)
                np.testing.assert_array_equal(raw,x[:length*rate])
                replay = a.replay(out["path"],F,paired=paired)
                self.assertEqual(replay["adaptive"]["trace"],out["adaptive"]["trace"])
                self.assertEqual(replay["signals"],out["signals"])
                self.assertEqual("comparison" in out["adaptive"],paired)

    def test_excel_keeps_joint_and_individual_separate(self):
        x = noisy()
        out = a.compare(stream(x).audio("mock.wav","模拟"),x)
        store = Records(":memory:")
        self.addCleanup(store.db.close)
        values = dict(zip(KEYS,["S3","正弦波",F,2,0,F,2]))
        store.save({},{},dict(values,audio=out))
        with TemporaryDirectory() as d:
            path = Path(d)/"check.xlsx"
            export_excel(path,store.all())
            book = load_workbook(path)
            try:
                sheet = book["自适应测量"]
                self.assertEqual(sheet["N5"].value,a.VERSION)
                self.assertEqual(sheet["O5"].value,dual.METHOD)
                self.assertIn("否",sheet["K5"].value)
                self.assertTrue(sheet["S4"].value)
                self.assertFalse(sheet["T4"].value)
                self.assertTrue(sheet["T5"].value)
                self.assertGreaterEqual(sheet["Q5"].value,sheet["R5"].value)
                self.assertEqual(book["早停对照"]["E2"].value,"差异在容差内")
            finally:
                book.close()


if __name__=="__main__":
    unittest.main()
