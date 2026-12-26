from pathlib import Path
from tempfile import TemporaryDirectory
import tkinter as tk
import time
from types import SimpleNamespace
import unittest
import numpy as np
from scipy.io.wavfile import write
from plots import AudioPlots, envelope, preview


class PlotTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / "双段.wav"
        t = np.arange(16000)/8000
        signal = np.r_[.5*np.sin(2*np.pi*1000*t), .25*np.sin(2*np.pi*2000*t)]
        write(path, 8000, signal)
        self.audio = dict(path=str(path), rate=8000, duration=4, freq=1000,
                          segments=[[0, 2], [2, 4]], signals=[dict(channel=1)]*2, selected=0)

    def test_spectrum(self):
        for index in (0, 1):
            wave, f, db, ch = preview(self.audio, index)
            self.assertEqual(f[db.argmax()], (index+1)*1000)
            self.assertAlmostEqual(db.max(), [-6.021, -12.041][index], places=3)
        self.audio["rate"] = 1000
        with self.assertRaises(ValueError):
            preview(self.audio, 0)

    def test_peak(self):
        x = np.zeros(40001)
        x[20000:20002] = [1,-1]
        lo, hi = envelope(x, 200)
        self.assertEqual((lo.min(), hi.max()), (-1,1))

    def test_interactive(self):
        root = tk.Tk()
        self.addCleanup(root.destroy)
        root.geometry("750x500")
        selected = []
        plot = AudioPlots(root, selected.append)
        plot.pack(fill="both", expand=True)
        root.update()
        plot.display(self.audio)
        self.audio["selected"] = 1
        plot.display(self.audio)
        end = time.monotonic()+5
        while plot.data is None and time.monotonic()<end:
            root.update()
            time.sleep(.02)
        self.assertIsNotNone(plot.bounds)
        f,y,w,h = plot.bounds
        self.assertEqual(f[y.argmax()], 2000)
        plot.pick(SimpleNamespace(x=100))
        self.assertEqual(selected, [0])
        plot.zoom.current(2)
        plot.draw_spectrum()
        plot.hover(SimpleNamespace(x=58+w/2,y=50))
        self.assertIn("2000 Hz", plot.cursor["text"])
        plot.display(None)
        self.assertIsNone(plot.bounds)
