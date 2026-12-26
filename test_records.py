from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import openpyxl
import capacitor as c


def find(parent, cls, text=None):
    for child in parent.winfo_children():
        if isinstance(child, cls) and (text is None or child["text"] == text):
            return child
        match = find(child, cls, text)
        if match is not None:
            return match


class HistoryTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "实验.sqlite3"
        self.start()
        self.addCleanup(lambda: self.root.destroy())
        for k, v in dict(sample="=S3", freq="4.297", vpp="500", bias="-100").items():
            self.app.values[k].set(v)
        for k, v in dict(freq="kHz", vpp="mVpp", bias="mV").items():
            self.app.units[k].set(v)
        self.app.save_button.invoke()

    def start(self):
        self.root = c.tk.Tk()
        self.app = c.Workbench(self.root, self.path)
        self.root.update()

    def test_reopen_edit_and_delete(self):
        self.root.destroy()
        self.start()
        a = self.app
        win = a.history()
        self.root.update()
        tree = find(win, c.ttk.Treeview)
        self.assertEqual(tree.get_children(), ("1",))
        self.assertTrue(find(win, c.ttk.Button, "编辑").instate(["disabled"]))
        tree.selection_set("1")
        self.root.update()
        self.assertTrue(find(win, c.ttk.Button, "编辑").instate(["!disabled"]))
        find(win, c.ttk.Button, "编辑").invoke()
        self.assertEqual(a.units["freq"].get(), "kHz")
        self.assertEqual(a.values["freq"].get(), "4.297")
        a.values["actual_f"].set("4296")
        a.save_button.invoke()
        a.save_button.invoke()
        rows = a.store.all()
        self.assertEqual(list(rows), [(1, 2)])
        self.assertEqual(rows[1, 2][-1]["actual_f"], 4296)
        with self.assertRaises(ValueError):
            a.store.remove((1, 1))
        win = a.history()
        find(win, c.ttk.Treeview).selection_set("1")
        self.root.update()
        with patch.object(c.messagebox, "askyesno", side_effect=[False, True]):
            delete = find(win, c.ttk.Button, "删除")
            delete.invoke()
            self.assertTrue(a.store.all())
            delete.invoke()
            self.assertFalse(a.store.all())
            self.assertTrue(delete.instate(["disabled"]))

    def test_search_and_export(self):
        self.app.values["sample"].set("空板")
        self.app.save_button.invoke()
        win = self.app.history()
        self.root.update()
        tree = find(win, c.ttk.Treeview)
        self.assertEqual(len(tree.get_children()), 2)
        find(win, c.ttk.Entry).insert(0, "S3")
        self.assertEqual(tree.get_children(), ("1",))
        path = self.path.with_suffix(".xlsx")
        with patch.object(c.filedialog, "asksaveasfilename", return_value=str(path)):
            find(win, c.ttk.Button, "导出当前列表").invoke()
        book = openpyxl.load_workbook(path)
        sheet = book.active
        self.assertEqual(sheet.max_row, 2)
        self.assertEqual(sheet["C2"].data_type, "s")
        self.assertEqual(list(sheet.values)[1][2:], ("=S3", "正弦波", 4297, 0.5, -0.1, None, None))
        book.close()

    def test_invalid_and_unsaved(self):
        self.app.values["freq"].set("-1")
        self.app.save_button.invoke()
        self.assertEqual(len(self.app.store.all()), 1)
        with patch.object(c.messagebox, "askyesno", return_value=False):
            self.app.close()
        self.assertTrue(self.root.winfo_exists())
