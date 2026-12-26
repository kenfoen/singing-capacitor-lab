import unittest
from unittest.mock import patch
import capacitor as c

class ManualTest(unittest.TestCase):
    def setUp(self):
        self.raw = dict(sample="S3", wave="正弦波", freq="4297", vpp="2", bias="-0.5",
                        actual_f="", actual_v="")

    def test_optional(self):
        data = c.validate(self.raw)
        self.assertIsNone(data["actual_f"])
        self.assertEqual(data["bias"], -0.5)

    def test_control(self):
        self.assertEqual(c.validate(dict(self.raw, vpp="0", bias="0"))["vpp"], 0)

    def test_invalid(self):
        for key, items in dict(sample=[" "], wave=[""], freq=["0", "-1", "1e308", "1Hz"],
                               vpp=["-2", "NaN"], bias=["", "inf", "1e999"],
                               actual_f=["0"], actual_v=["-1"]).items():
            for item in items:
                with self.subTest(key=key, value=item), self.assertRaises(c.FieldError) as error:
                    c.validate(dict(self.raw, **{key: item}))
                self.assertEqual(error.exception.key, key)

    def test_window(self):
        root = c.tk.Tk()
        self.addCleanup(root.destroy)
        app = c.Workbench(root)
        root.update()
        app.check.invoke()
        self.assertIsNone(app.record)
        for key, value in dict(self.raw, actual_f="4296", actual_v="1.98").items():
            app.values[key].set(value)
        app.check.invoke()
        root.update()
        self.assertEqual([w["text"] for w in app.readouts], ["4297 Hz", "8594 Hz"])
        with patch.object(root, "clipboard_clear"), patch.object(root, "clipboard_append") as put:
            app.copy.invoke()
            self.assertIn("实测频率  4296 Hz", put.call_args.args[0])
            self.assertIn("设定频率  4297 Hz", put.call_args.args[0])
        app.values["freq"].set("0")
        self.assertTrue(app.copy.instate(["disabled"]))
        self.assertEqual(app.readouts[1]["text"], "—")
        app.check.invoke()
        self.assertIsNone(app.record)
        app.clear()
        root.update()
        self.assertTrue(app.pending.winfo_ismapped())
        app.cancel.invoke()
        self.assertEqual(app.values["sample"].get(), "S3")
        app.clear()
        app.reset()
        self.assertEqual(app.values["sample"].get(), "")

    def test_units(self):
        root = c.tk.Tk()
        self.addCleanup(root.destroy)
        app = c.Workbench(root)
        for k, v in dict(self.raw, freq="4.297", actual_f="4296", bias="-500",
                         vpp="2000", actual_v="1980").items():
            app.values[k].set(v)
        for k, v in dict(freq="kHz", bias="mV", vpp="mVpp", actual_v="mVpp").items():
            app.units[k].set(v)
        app.confirm()
        self.assertEqual(app.record, dict(sample="S3", wave="正弦波", freq=4297, actual_f=4296,
                                          bias=-0.5, vpp=2, actual_v=1.98))
        self.assertEqual(app.readouts[1]["text"], "8594 Hz")
        with patch.object(root, "clipboard_clear"), patch.object(root, "clipboard_append") as put:
            app.copy.invoke()
            self.assertIn("设定频率  4.297 kHz", put.call_args.args[0])
        app.units["freq"].set("MHz")
        self.assertIsNone(app.record)
        app.reset()
        self.assertEqual(app.units["freq"].get(), "Hz")

    def test_layout(self):
        root = c.tk.Tk()
        self.addCleanup(root.destroy)
        app = c.Workbench(root)
        root.update()
        self.assertFalse(app.segments.winfo_ismapped())
        self.assertTrue(app.detach.instate(["disabled"]))
        for button in (app.import_button, app.copy, app.save_button, app.check):
            self.assertTrue(button["image"])
            button.event_generate("<Enter>")
            self.assertEqual(str(button["cursor"]), "arrow" if button.instate(["disabled"]) else "hand2")
            button.event_generate("<Leave>")
        for width in (root.winfo_width(), 960):
            root.geometry(f"{width}x620")
            root.update()
            for key, actual in (("freq", "actual_f"), ("vpp", "actual_v")):
                left, right = app.inputs[key], app.inputs[actual]
                self.assertEqual(left.winfo_rooty(), right.winfo_rooty())
                self.assertLessEqual(abs(left.winfo_width()-right.winfo_width()), 1)
                self.assertLess(left.winfo_rootx()+left.winfo_width(), right.winfo_rootx())
            self.assertGreater(app.status.winfo_width(), 0)
