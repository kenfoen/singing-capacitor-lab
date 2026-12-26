import unittest
import numpy as np
from signal_model import recognize, decision


class SignalTest(unittest.TestCase):
    rate = 16000

    def tone(self, freq):
        return np.sin(2*np.pi * freq * np.arange(4*self.rate) / self.rate)

    def test_levels_and_ratio(self):
        x = .5*self.tone(1000) + .25*self.tone(2000)
        result = recognize(np.column_stack((np.zeros_like(x), x)), self.rate, 1000)
        self.assertEqual(result["channel"], 2)
        self.assertAlmostEqual(result["bands"][0]["level"], -6.0206, places=3)
        self.assertAlmostEqual(result["difference"], -6.0206, places=3)

    def test_neighbor_interference(self):
        band = recognize(.5*self.tone(1002), self.rate, 1000)["bands"][0]
        self.assertGreater(band["contrast"], 15)
        self.assertFalse(band["detected"])

    def test_noise_and_bandwidth(self):
        noise = np.random.default_rng(101).normal(0, .02, self.rate*4)
        result = recognize(noise, self.rate, 5000)
        self.assertFalse(result["bands"][0]["detected"])
        self.assertIsNone(result["bands"][1])
        self.assertIsNone(result["difference"])

    def test_fractional_frequency(self):
        x = (.25*self.tone(4297.3)*32768).astype("int16")
        result = recognize(x, self.rate, 4297.3)
        self.assertTrue(result["bands"][0]["detected"])
        self.assertAlmostEqual(result["bands"][0]["level"], -12.04, places=2)

    def test_long_review_and_short_limit(self):
        fs = 8000
        t = np.arange(8*fs)/fs
        noise = np.random.default_rng(2026).normal(size=len(t))
        weak = .05*(noise + .06*np.sin(2*np.pi*1000*t))
        output = recognize(weak, fs, 1000)
        band = output["bands"][0]
        self.assertEqual(decision(band), "待复核")
        self.assertFalse(band["detected"])
        self.assertIsNone(output["difference"])
        self.assertEqual(band["long"]["frames"], 4)
        self.assertIsNone(recognize(weak[:6*fs-1], fs, 1000)["bands"][0]["long"])
        self.assertEqual(decision(recognize(noise, fs, 1000)["bands"][0]), "未检出")
        neighbor = .2*np.sin(2*np.pi*1002*t)
        self.assertEqual(decision(recognize(neighbor, fs, 1000)["bands"][0]), "未检出")
        self.assertEqual(decision(dict(detected=True)), "检出")
