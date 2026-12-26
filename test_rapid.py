"""快速双频回放与录音流程，使用模拟输入和只读实录。"""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest

import numpy as np
from openpyxl import load_workbook
from scipy.io import wavfile

import adaptive as a
import coherent as c
from records import KEYS,Records,export_excel
from test_adaptive import F,data
import wave_capture as w


def paired(rate,freq,raw,rapid=True):
    session = a.Session(rate,freq,rapid=rapid)
    for block in raw.reshape(a.LIMIT,rate):
        if session.push(block)["done"]:
            break
    return a.compare(session.audio("回放.wav","逐秒回放",8),raw)["adaptive"]


def errors(meta):
    pairs = meta["comparison"]["pairs"]
    failed = meta["early"] and meta["comparison"]["status"]!="差异在容差内"
    db,hz = (max((p[k] for p in pairs if p[k] is not None),default=0.) for k in ("amplitude","frequency"))
    return int(failed),db,hz


class RapidTests(unittest.TestCase):
    def test_one_second_is_only_for_stable_both(self):
        x = data()
        meta = paired(w.RATE,F,x)
        self.assertEqual(meta["seconds"],1)
        self.assertFalse(errors(meta)[0])
        self.assertEqual(paired(w.RATE,F,x,False)["seconds"],2)
        for target in list(a.TARGETS)[1:]:
            s = a.Session(w.RATE,F,target,rapid=True)
            self.assertFalse(s.push(x[:w.RATE])["done"])
        for slope in (-2,2):
            gain = 10**(slope*(np.arange(len(x))/w.RATE-4)/160)
            m = paired(w.RATE,F,np.rint(x*gain).astype(np.int16))
            self.assertGreater(m["seconds"],1)
            self.assertFalse(errors(m)[0])

    def test_clip_missing_or_silent(self):
        for kind in ("missing","clip","blank"):
            x = data(0 if kind=="missing" else 1200)
            if kind=="clip":
                x[29] = 32767
            if kind=="blank":
                x[10:10+w.RATE//10] = 0
            self.assertEqual(paired(w.RATE,F,x)["seconds"],8)
        with TemporaryDirectory() as folder:
            path = Path(folder)/"one.wav"
            wavfile.write(path,w.RATE,x[:w.RATE])
            with self.assertRaisesRegex(ValueError,"尚未满足"):
                a.replay(path,F,rapid=True)

    def test_realtime_stops_and_export(self):
        x = data()
        with TemporaryDirectory() as folder:
            for paired,n in ((False,1),(True,8)):
                received = []
                def source(device,cancel):
                    for block in x.reshape(-1,w.RATE):
                        received.append(1)
                        yield block
                out = w.record(0,"模拟",folder,F,a.BOTH,lambda _:None,Event(),source,
                               paired=paired,rapid=True)
                self.assertEqual(len(received),n)
                self.assertEqual(out["signal_method"],c.BRIEF_METHOD)
                self.assertEqual(out["adaptive"]["seconds"],1)
                fs,raw = wavfile.read(out["path"])
                np.testing.assert_array_equal(raw,x[:n*fs])
                auto = a.replay(out["path"],F,paired=paired,rapid=True)
                self.assertEqual(out["signals"],auto["signals"])
                if not paired:
                    with self.assertRaisesRegex(ValueError,"8 秒"):
                        a.replay(out["path"],F,paired=True,rapid=True)
            store = Records(":memory:")
            self.addCleanup(store.db.close)
            values = dict(zip(KEYS,["S3","正弦波",F,2,0,F,2]))
            store.save({},{},dict(values,audio=out))
            path = Path(folder)/"check.xlsx"
            export_excel(path,store.all())
            book = load_workbook(path)
            try:
                sheet = book["自适应测量"]
                self.assertEqual(sheet["N2"].value,a.RAPID_VERSION)
                self.assertEqual(sheet["U2"].value,"强信号稳定")
                self.assertEqual(book["早停对照"]["E2"].value,"差异在容差内")
            finally:
                book.close()

    def test_unpredictable_late_fault(self):
        x = data()
        good = paired(w.RATE,F,x)
        x[w.RATE:] = 0
        bad = paired(w.RATE,F,x)
        self.assertEqual(good["trace"],bad["trace"])
        self.assertEqual(bad["comparison"]["status"],"8 秒未确认，待复核")


if __name__=="__main__":
    unittest.main()
