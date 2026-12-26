"""自适应测量。流式输入、硬件接口和界面均不使用实际麦克风。"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic,sleep
import unittest
from unittest.mock import Mock,patch

import numpy as np
from openpyxl import load_workbook
from scipy.io import wavfile

import adaptive as a
import capacitor
import wave_capture as w
from records import KEYS,Records,export_excel
from signal_model import decision


F = 4297


def data(second=1200):
    t = np.arange(w.RATE*8)/w.RATE
    rng = np.random.default_rng(341)
    y = 2000*np.sin(2*np.pi*F*t)+second*np.cos(4*np.pi*F*t)
    return np.rint(y+rng.normal(0,1,len(t))).astype(np.int16)


def stream(x,target=a.BOTH):
    s = a.Session(w.RATE,F,target)
    for block in x.reshape(-1,w.RATE):
        if s.push(block)["done"]:
            break
    return s


class TimingTests(unittest.TestCase):
    def test_strong_and_no_future_information(self):
        x = data()
        session = stream(x)
        self.assertEqual(len(session.frames),2)
        self.assertEqual(session.trace[0]["cutoffs"],[.95,.95])
        self.assertTrue(all(b["detected"] for b in session.result()["bands"]))
        self.assertAlmostEqual(session.result()["difference"],20*np.log10(.6),places=2)
        with self.assertRaises(ValueError):
            session.push(x[:w.RATE])
        x[w.RATE*2:] = 0
        with TemporaryDirectory() as directory:
            path = Path(directory)/"stereo.wav"
            wavfile.write(path,w.RATE,np.column_stack([x,np.zeros_like(x)]))
            original = path.read_bytes()
            result = a.replay(path,F)
            self.assertEqual(result["adaptive"]["trace"],session.trace)
            self.assertEqual(result["segments"],[[0,2]])
            self.assertEqual(result["duration"],8.)
            self.assertEqual(result["signals"][0],session.result())
            self.assertEqual(path.read_bytes(),original)
            json.dumps(result,allow_nan=False)

    def test_missing_component_waits_unless_explicitly_excluded(self):
        x = data(0)
        both = stream(x)
        self.assertEqual(len(both.frames),8)
        self.assertEqual([decision(b) for b in both.result()["bands"]],["检出","未检出"])
        one = stream(x,"仅基频")
        self.assertEqual(len(one.frames),2)
        self.assertEqual(decision(one.result()["bands"][1]),"未测量")
        self.assertIsNone(one.result()["difference"])
        second = stream(data(),"仅二倍频")
        self.assertEqual(decision(second.result()["bands"][0]),"未测量")
        self.assertTrue(second.result()["bands"][1]["detected"])

    def test_invalid_input_and_short_read(self):
        for args in [(44110,F),(16000,F),(48000,float("nan")),(48000,0),(48000,F,"非法")]:
            with self.assertRaises(ValueError):
                a.Session(*args)
        a.Session(16000,F,"仅基频")
        s = a.Session(44100,F)
        with self.assertRaises(ValueError):
            s.push(np.zeros(100))
        with self.assertRaises(ValueError):
            s.result()
        with TemporaryDirectory() as d:
            path = Path(d)/"short.wav"
            wavfile.write(path,w.RATE,data()[:w.RATE])
            with self.assertRaisesRegex(ValueError,"2 秒"):
                a.replay(path,F)
            wavfile.write(path,w.RATE,data(0)[:-1])
            with self.assertRaisesRegex(ValueError,"8 秒"):
                a.replay(path,F)

    def test_silence_across_boundary_and_clipping(self):
        for blank in (False,True):
            x = data()
            if blank:
                x[123:123+w.RATE//10] = 0
            else:
                x[113] = 32767
            s = stream(x)
            self.assertEqual(len(s.frames),8)
            self.assertEqual(s.trace[0]["blank"],blank)
            self.assertEqual(s.trace[0]["clipped"],not blank)
            self.assertEqual([decision(b) for b in s.result()["bands"]],["待复核"]*2)
            self.assertIsNone(s.result()["difference"])

    def test_jump_prevents_early_stop(self):
        x = data().astype(float)
        x[:w.RATE] *= .25
        state = a.check(x[:w.RATE*2]/32768,w.RATE,F)
        self.assertFalse(state["done"])
        self.assertFalse(any(state["passed"]))
        x = data()
        x[:w.RATE] //= 4
        s = stream(x)
        self.assertEqual(len(s.frames),8)
        self.assertTrue(s.trace[-1]["jump"])
        self.assertEqual([decision(b) for b in s.result()["bands"]],["待复核"]*2)
        self.assertIsNone(s.result()["difference"])

    def test_capture_stops_reading_and_keeps_only_measured_samples(self):
        x = data()
        called = []
        def source(device,cancel):
            try:
                yield x[:w.RATE]
                yield x[w.RATE:2*w.RATE]
                self.fail("已结束仍请求后续数据")
            finally:
                called.append("closed")
        with TemporaryDirectory() as d:
            out = w.record(0,"模拟输入",d,F,a.BOTH,lambda row:called.append(row["seconds"]),Event(),source)
            self.assertEqual(called,[1,2,"closed"])
            fs,y = wavfile.read(out["path"])
            self.assertEqual(w.RATE,fs)
            np.testing.assert_array_equal(x[:2*fs],y)
            self.assertEqual(out["adaptive"]["seconds"],2)
            self.assertIsNotNone(out["adaptive"]["wall_time"])
            replay = a.replay(out["path"],F)
            self.assertEqual(replay["signals"],out["signals"])
            self.assertEqual(replay["adaptive"]["trace"],out["adaptive"]["trace"])

    def test_cancel_and_incomplete_input_leave_no_file(self):
        x = data()
        cancelled = Event()
        def source(device,cancel):
            yield x[:w.RATE]
        with TemporaryDirectory() as d:
            result = w.record(0,"输入",d,F,a.BOTH,lambda _:cancelled.set(),cancelled,source)
            self.assertIsNone(result)
            with self.assertRaisesRegex(OSError,"提前中断"):
                w.record(0,"输入",d,F,a.BOTH,lambda _:None,Event(),source)
            self.assertFalse(list(Path(d).iterdir()))

    def test_paired_stream_saves_full_data_and_freezes_decision(self):
        x = data()
        events = []
        def source(device,cancel):
            yield from x.reshape(-1,w.RATE)
            self.fail("对照采集超过了八秒")
        with TemporaryDirectory() as d:
            audio = w.record(0,"模拟设备",d,F,a.BOTH,events.append,Event(),source,paired=True)
            self.assertEqual(audio["adaptive"]["seconds"],2)
            self.assertEqual(audio["duration"],8)
            self.assertEqual([r["seconds"] for r in events],list(range(1,9)))
            self.assertEqual(audio["adaptive"]["comparison"]["status"],"差异在容差内")
            self.assertEqual(audio["signals"],[stream(x).result()])
            np.testing.assert_array_equal(wavfile.read(audio["path"])[1],x)
            replay = a.replay(audio["path"],F,paired=True)
            self.assertEqual(audio["adaptive"]["comparison"],replay["adaptive"]["comparison"])
            inputs = dict(zip(KEYS,["S3","正弦波",F,2,0,F,2]))
            bookpath = Path(d)/"analysis.xlsx"
            export_excel(bookpath,{(1,1):("now",{},{},dict(inputs,audio=audio))})
            book = load_workbook(bookpath)
            self.addCleanup(book.close)
            sheet = book["早停对照"]
            self.assertEqual(sheet.max_row,3)
            self.assertEqual(sheet["C2"].value,2)
            self.assertEqual(sheet["D2"].value,8)
            self.assertLess(sheet["J2"].value,.5)
            self.assertLess(sheet["K3"].value,.05)

    def test_paired_rejects_late_change_without_rewriting_history(self):
        x = data()
        x[w.RATE*3:] = np.rint(x[w.RATE*3:]*.80).astype(np.int16)
        with TemporaryDirectory() as d:
            path = Path(d)/"change.wav"
            wavfile.write(path,w.RATE,x)
            plain = a.replay(path,F)
            paired = a.replay(path,F,paired=True)
            self.assertEqual(plain["adaptive"]["trace"],paired["adaptive"]["trace"])
            self.assertEqual(paired["adaptive"]["seconds"],2)
            pair = paired["adaptive"]["comparison"]
            self.assertEqual(pair["status"],"差异超限，待复核")
            self.assertGreater(pair["pairs"][0]["amplitude"],.5)
            self.assertTrue(plain["signals"][0]["bands"][0]["detected"])
            self.assertIsNone(paired["signals"][0]["difference"])
            self.assertEqual(decision(paired["signals"][0]["bands"][0]),"待复核")
            x[w.RATE*3:] = 0
            wavfile.write(path,w.RATE,x)
            paired = a.replay(path,F,paired=True)
            self.assertEqual(paired["adaptive"]["comparison"]["status"],"8 秒未确认，待复核")
            wavfile.write(path,w.RATE,x[:w.RATE*2])
            with self.assertRaisesRegex(ValueError,"8 秒"):
                a.replay(path,F,paired=True)

    def test_cancel_after_early_decision_in_paired_mode(self):
        x = data()
        cancelled = Event()
        def source(device,cancel):
            yield from x.reshape(-1,w.RATE)
        def progress(state):
            if state["seconds"]==4:
                cancelled.set()
        with TemporaryDirectory() as d:
            out = w.record(0,"模拟设备",d,F,a.BOTH,progress,cancelled,source,paired=True)
            self.assertIsNone(out)
            self.assertFalse(list(Path(d).iterdir()))

    def test_winmm_release_on_cancel_and_driver_failure(self):
        for mode in ("cancel","error","success"):
            lib = Mock()
            for op in ("Open","Start","PrepareHeader","Reset","UnprepareHeader","Close"):
                getattr(lib,"waveIn"+op).return_value = 0
            cancelled = Event()
            def add(handle,pointer,size):
                header = pointer._obj
                header.flags = 1
                header.count = header.length
                return int(mode=="error")
            lib.waveInAddBuffer.side_effect = add
            if mode=="cancel":
                lib.waveInStart.side_effect = lambda *_:cancelled.set() or 0
            with patch.object(w,"winmm",return_value=lib):
                stream = w.blocks(0,cancelled)
                if mode=="error":
                    with self.assertRaisesRegex(OSError,"AddBuffer"):
                        next(stream)
                elif mode=="cancel":
                    self.assertEqual(list(stream),[])
                else:
                    self.assertEqual(len(next(stream)),w.RATE)
                    stream.close()
            lib.waveInReset.assert_called_once()
            lib.waveInClose.assert_called_once()
            self.assertEqual(lib.waveInUnprepareHeader.call_count,1 if mode=="error" else 8)

    def test_history_roundtrip_and_excel(self):
        with TemporaryDirectory() as d:
            out = stream(data(),"仅二倍频").audio(Path(d)/"input.wav","WAV 回放",8)
            values = dict(zip(KEYS,["S3","正弦波",F,2,0,F,2]))
            store = Records(":memory:")
            self.addCleanup(store.db.close)
            store.save({},{},dict(values,audio=out))
            path = Path(d)/"records.xlsx"
            export_excel(path,store.all())
            book = load_workbook(path)
            self.addCleanup(book.close)
            measure = book["自适应测量"]
            self.assertEqual(measure["C2"].value,"仅二倍频")
            self.assertEqual(measure["D2"].value,2)
            self.assertEqual(measure["F2"].value,6)
            self.assertEqual(measure["J2"].value,"0.950")
            self.assertEqual(measure["N2"].value,a.VERSION)
            self.assertEqual(book["AI 谱线识别"].max_row,2)
            self.assertEqual(book["AI 谱线识别"]["D2"].value,"二倍频")
            self.assertIsNone(book["AI 谱线识别"]["I2"].value)

    @patch.object(w,"devices",return_value={})
    @patch.object(w,"record",side_effect=AssertionError("回放不应打开麦克风"))
    def test_dialog_applies_only_after_explicit_acceptance(self,record,devices):
        root = capacitor.tk.Tk()
        self.addCleanup(root.destroy)
        app = capacitor.Workbench(root)
        app.values["freq"].set(str(F))
        root.update()
        dialog = app.measure()
        self.assertTrue(dialog.record.instate(["disabled"]))
        with TemporaryDirectory() as d,patch("adaptive_view.messagebox.showerror") as errors:
            path = Path(d)/"input.wav"
            wavfile.write(path,w.RATE,data())
            dialog.begin(path)
            deadline = monotonic()+8
            while dialog.running and monotonic()<deadline:
                root.update()
                sleep(.01)
            errors.assert_not_called()
            record.assert_not_called()
            self.assertFalse(dialog.running)
            self.assertIsNone(app.audio)
            self.assertEqual(dialog.result["method"],a.RAPID_VERSION)
            self.assertEqual(dialog.result["adaptive"]["seconds"],1)
            dialog.apply()
            self.assertEqual(app.audio["adaptive"]["seconds"],1)
            self.assertIn("自适应 1 秒",app.window_note["text"])
            while app.plots.poll and monotonic()<deadline:
                root.update()
                sleep(.01)
            self.assertIsNotNone(app.plots.data)


if __name__=="__main__":
    unittest.main()
