from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

import numpy as np
from scipy.io import wavfile
from openpyxl import load_workbook

import capacitor as c
from audio_segments import analyze


class AudioTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "开关模拟.wav"
        self.rate = 16000
        t = np.arange(12 * self.rate) / self.rate
        signal = np.random.default_rng(7).normal(0, 5, len(t))
        active = ((t > 1) & (t < 5)) | ((t > 7) & (t < 11))
        signal[active] += 600 * np.sin(2 * np.pi * 2000 * t[active])
        wavfile.write(self.path, self.rate, signal.astype("int16"))

    def test_two_bursts(self):
        spans = analyze(self.path, 1000)["segments"]
        self.assertEqual(len(spans), 2)
        for (a, b), mid in zip(spans, [3, 9]):
            self.assertLess(a, mid)
            self.assertGreater(b, mid)
            self.assertFalse(a < 6 < b)

    def test_silence_and_invalid(self):
        wavfile.write(self.path, self.rate, np.zeros((64000, 2), dtype="int16"))
        self.assertEqual(analyze(self.path, 1000)["segments"], [])
        with self.assertRaises(ValueError):
            analyze(self.path, 8100)
        wavfile.write(self.path, self.rate, np.zeros(100, dtype="int16"))
        with self.assertRaises(ValueError):
            analyze(self.path, 1000)

    def test_import_save_load_export(self):
        root = c.tk.Tk()
        self.addCleanup(root.destroy)
        app = c.Workbench(root)
        root.update()
        for k, v in dict(sample="测试", freq="1", bias="0", vpp="2").items():
            app.values[k].set(v)
        app.units["freq"].set("kHz")
        self.assertEqual(app.readouts[1]["text"], "2000 Hz")
        with patch.object(c.filedialog, "askopenfilename", return_value=str(self.path)):
            app.import_button.invoke()
        deadline = time.monotonic() + 8
        while not app.audio and time.monotonic() < deadline:
            root.update()
            time.sleep(.02)
        self.assertEqual(len(app.audio["segments"]), 2)
        self.assertEqual(app.segments.current(), int(np.argmin(app.audio["anomaly"])))
        app.segments.current(1)
        app.select_segment()
        app.save()
        app.reset()
        self.assertIsNone(app.audio)
        rows = app.store.all()
        app.load((1, 1), rows[1, 1])
        self.assertEqual(app.segments.current(), 1)
        self.assertIn("第 2 段", app.signal_info["text"])
        self.assertEqual(app.signal_cells[1][0]["text"], "检出")
        self.assertEqual(app.readouts[1]["text"], "2000 Hz")
        self.assertTrue(app.audio["signals"][1]["bands"][1]["detected"])
        output = self.path.with_suffix(".xlsx")
        c.export_excel(output, rows)
        book = load_workbook(output)
        self.assertEqual(book["AI 候选段"]["H3"].value, "是")
        self.assertEqual([row[9] for row in list(book["AI 候选段"].values)[1:]].count("是"), 1)
        self.assertEqual(book["AI 谱线识别"]["F5"].value, "检出")
        book.close()
        app.units["freq"].set("Hz")
        self.assertIsNone(app.audio)
        self.assertEqual(app.signal_info["text"], "")
        self.assertEqual(app.signal_cells[1][0]["text"], "—")
