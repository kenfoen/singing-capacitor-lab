import time
import unittest
import tkinter as tk
from unittest.mock import patch

import numpy as np
from regression import Comparison, from_history, unseen_voltage
from regression_view import RegressionView


class RegressionTest(unittest.TestCase):
    def setUp(self):
        self.train = [(x, -90+40*np.log10(x)) for x in (1, 2, 3)]
        self.groups = [("训练", self.train), ("验证", [(2, -78)])]

    def test_square_law_and_no_leakage(self):
        model = Comparison(1, self.groups)
        expected = -90+40*np.log10(1.5)
        np.testing.assert_allclose(model.predict(1.5), [expected, expected])
        other = Comparison(1, [self.groups[0], ("验证", [(2, -40)])])
        np.testing.assert_allclose(model.predict(2), other.predict(2))
        with self.assertRaises(ValueError):
            model.predict(4)
        with self.assertRaises(ValueError):
            model.predict(float("nan"))

    def test_bias(self):
        values = [(b, 20*np.log10(abs(.00001+.0001*b))) for b in (0, -1, 1, -2, 2)]
        model = Comparison(2, [("训练", values), ("验证", [(0, -100), (1, -80)])])
        np.testing.assert_allclose(model.predict(0), [-100, -100])
        self.assertAlmostEqual(model.predict(-1.5)[1], 20*np.log10(.00014))
        with self.assertRaises(ValueError):
            model.predict(.1)

    def test_new_voltage(self):
        calibration = [self.train[0], self.train[-1]]
        groups = [("四档", self.train), ("两档", calibration)]
        model = unseen_voltage(1, groups)
        self.assertEqual(model.test[:, 0].tolist(), [2])
        self.assertEqual(model.train_name, "两档")
        np.testing.assert_allclose(model.mae, 0, atol=1e-10)
        altered = unseen_voltage(1, [("四档", [(2, -35)]), ("两档", calibration)])
        np.testing.assert_allclose(model.predictions, altered.predictions)
        with self.assertRaises(ValueError):
            unseen_voltage(2, groups)
        with self.assertRaises(ValueError):
            unseen_voltage(1, [("同一", self.train), ("同一", calibration)])
        with self.assertRaises(ValueError):
            unseen_voltage(1, [("一", calibration), ("二", calibration)])

    def test_group_by_file(self):
        rows = {}
        for i, x in enumerate([2, 1, 2, 3]):
            audio = dict(path="test.wav" if i == 0 else "train.wav",
                         segments=[[i, i+1]], selected=0,
                         signals=[dict(channel=1, bands=[dict(level=-10*x, detected=True)])])
            data = dict(sample="A", freq=4297, actual_v=x, bias=1, wave="正弦波", audio=audio)
            rows[i] = ("", {}, {}, data)
        train, test = from_history(rows, 0)
        self.assertEqual(len(train[1]), 3)
        self.assertEqual(test, ("test.wav", [(2, -20)]))
        band = audio["signals"][0]["bands"][0]
        band["review"] = True
        with self.assertRaisesRegex(ValueError, "待复核"):
            from_history(rows, 0)
        del band["review"]
        data["sample"] = "B"
        with self.assertRaises(ValueError):
            from_history(rows, 0)

    def test_residual_summary(self):
        m = Comparison(1, [self.groups[0], ("验证", [(1, -89), (1, -91), (2, -78)])])
        rows, text = m.residual_report()
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0][1], 2)
        self.assertAlmostEqual(rows[0][2], 0)
        self.assertAlmostEqual(rows[0][5], 1)
        self.assertAlmostEqual(sum(r[1]*r[-1] for r in rows)/3, m.mae[1]-m.corrected_mae)
        self.assertIn("普通回归", text)
        m.flags = (("验证", 1, "未检出"),)
        self.assertIn("不判断", m.residual_report()[1])

    def test_window(self):
        root = tk.Tk()
        self.addCleanup(root.destroy)
        root.update()
        with patch("regression.reference_data", return_value=self.groups):
            view = RegressionView(root)
            deadline = time.monotonic() + 5
            while view.model is None and time.monotonic() < deadline:
                root.update()
                time.sleep(.01)
            self.assertEqual(len(view.tree.get_children()), 1)
            view.report.invoke()
            self.assertEqual(view.tree.heading(7)["text"], "误差减少量")
            view.report.invoke()
            self.assertEqual(view.tree.heading(7)["text"], "绝对误差")
            self.assertEqual(len(view.tree.get_children()), 1)
            view.value.insert(0, "1")
            view.predict_button.invoke()
            self.assertIn("-90.00", view.answer["text"])
