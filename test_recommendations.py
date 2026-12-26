import csv
import tempfile
import time
import tkinter as tk
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from recommendations import Options, frequency_options, voltage_options, planned_predictions
from regression import Comparison, ReferenceGroups, unseen_voltage
from regression_view import RegressionView, RecommendationView


class ResidualTest(unittest.TestCase):
    def setUp(self):
        self.train = [(x, -90+45*np.log10(x)) for x in (1, 2, 3, 4)]
        self.groups = [('a', self.train), ('b', [(1, -90), (4, -63)])]

    def test_train_only(self):
        model = Comparison(1, self.groups)
        altered = Comparison(1, [self.groups[0], ('b', [(1, -30), (4, -110)])])
        np.testing.assert_allclose(model.corrected, altered.corrected)
        np.testing.assert_allclose(model.residuals-model.corrections,
                                   model.test[:, 1]-model.corrected)
        self.assertLess(model.corrected_mae, model.mae[1])
        self.assertEqual(voltage_options(altered).rank()[0][:2], voltage_options(model).rank()[0][:2])
        for v in (0, 5, np.nan):
            with self.assertRaises(ValueError):
                model.adjusted(v)

    def test_exact_physics(self):
        points = [(x, -90+40*np.log10(x)) for x in (1, 2, 3)]
        m = unseen_voltage(1, [('test', points), ('train', points[::2])])
        np.testing.assert_allclose(m.corrections, 0, atol=1e-10)
        self.assertAlmostEqual(m.corrected_mae, 0)
        self.assertTrue(all(p[2] is None for p in voltage_options(m).points))

    def test_flagged_segments_are_not_recommended(self):
        groups = ReferenceGroups()
        groups.extend(self.groups)
        groups.flags.append(("b", 1, "待复核"))
        with self.assertRaisesRegex(ValueError, "暂不推荐"):
            voltage_options(Comparison(1, groups))
        self.assertTrue(unseen_voltage(1, groups).flags)
        groups.flags = [("a", 1, "未检出")]
        self.assertFalse(unseen_voltage(1, groups).flags)
        with self.assertRaisesRegex(ValueError, "暂不推荐"):
            voltage_options(Comparison(0, self.groups), Comparison(1, groups))

    def test_bias_domain(self):
        train = [(v, 20*np.log10(abs(1e-6+1e-4*v))) for v in (-2, -1, 0, 1, 2)]
        m = Comparison(2, [('a', train), ('b', [(0, -121), (1, -80)])])
        self.assertEqual(m.adjusted(0), m.zero)
        self.assertEqual(len(voltage_options(m).rank(limit=1)), 3)
        with self.assertRaises(ValueError):
            m.adjusted(-.5)

    def test_limits_and_targets(self):
        m = Comparison(1, self.groups)
        o = voltage_options(m)
        self.assertEqual(o.rank(limit=2.1)[0][0], 2)
        self.assertEqual(o.rank(target=m.adjusted(3))[0][0], 3)
        for x in (np.nan, np.inf, -1, 0):
            with self.assertRaises(ValueError):
                o.rank(limit=x)
        a = Comparison(0, self.groups)
        ratio = voltage_options(a, m)
        self.assertAlmostEqual(ratio.points[1][1], m.adjusted(2)-a.adjusted(2))
        with self.assertRaises(ValueError):
            voltage_options(m, a)

    def test_frequency_no_self_or_repeat_leakage(self):
        with tempfile.TemporaryDirectory() as path:
            folder = Path(path)/'复核数据'
            folder.mkdir()
            def simulate(value, repeat):
                with (folder/'扫频A.csv').open('w', encoding='utf-8-sig', newline='') as f:
                    w = csv.writer(f)
                    w.writerow(['时标','驱动 Hz','输出 Hz','2f 校正 dBFS'])
                    for stamp, v, y in [('a',1,-20),('b',2,value),('c',3,-25),
                                        ('d',4,-30),('e',2,repeat)]:
                        w.writerow([stamp,v,2*v,y])
                return frequency_options(folder.parent)
            o = simulate(-30, -33)
            self.assertEqual(o.points[0][1], simulate(-80,-33).points[0][1])
            self.assertEqual([p[:2] for p in o.rank()], [p[:2] for p in simulate(-30,-91).rank()])
            self.assertEqual([p[0] for p in o.points], [2,3])

    def test_ranking_diagnostics(self):
        o = Options("驱动 / Hz", "幅度", "", [(1, -90, -94), (2, -90.1, -91)], 1)
        text = o.explain(o.rank())
        self.assertIn("相反", text)
        self.assertIn("两档复测", text)
        self.assertIn("相反", o.explain(o.rank(target=-94), -94))
        self.assertIn("排序一致", o.explain(o.rank(target=-91), -91))
        self.assertIn("仅一档", o.explain(o.rank(limit=1)))
        o.points[1] = (2, -90.1, None)
        self.assertIn("实测不全", o.explain(o.rank()))

    def test_planned(self):
        with patch("recommendations.reference_data", return_value=[("voltage-A", self.train), self.groups[1]]):
            rows = planned_predictions()
        self.assertEqual([r[0] for r in rows], [1.56, 1.9, 2.4, 2.9])
        for _, f, second, delta in rows:
            self.assertAlmostEqual(second-f, delta)

    def test_window(self):
        root = tk.Tk()
        self.addCleanup(root.destroy)
        root.update()
        def wait(check):
            end = time.monotonic()+5
            while not check() and time.monotonic()<end:
                root.update()
                time.sleep(.01)
            self.assertTrue(check())
        with patch('regression.reference_data', return_value=self.groups):
            parent = RegressionView(root)
            wait(lambda: parent.model is not None)
            view = RecommendationView(parent)
            wait(lambda: view.options is not None)
            view.limit.insert(0, "2")
            view.apply.invoke()
            self.assertEqual(len(view.table.get_children()), 2)
            view.target.insert(0, "nan")
            view.apply.invoke()
            self.assertFalse(view.table.get_children())
