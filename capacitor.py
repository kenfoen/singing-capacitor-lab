"""发声电容实验台，手动录入单组实验参数。"""
import math
import re
import tkinter as tk
from queue import Queue
from threading import Thread
from pathlib import Path
from tkinter import ttk, filedialog, messagebox
from sqlite3 import Error as DatabaseError
from records import Records, HEADERS, as_row, export_excel
from regression_view import RegressionView
from controls import Action, install_buttons

BLACK = "#000000"
WHITE = "#ffffff"
FONT = "Microsoft YaHei UI"
FIELDS = [
    ("sample", "样品编号", ""),
    ("wave", "波形", ""),
    ("freq", "设定频率", "Hz"),
    ("vpp", "设定峰峰值", "Vpp"),
    ("bias", "直流偏置", "V"),
    ("actual_f", "实测频率", "Hz"),
    ("actual_v", "实测峰峰值", "Vpp"),
]
SCALES = {
    "Hz": {"Hz": 1, "kHz": 1000, "MHz": 1000000},
    "Vpp": {"Vpp": 1, "mVpp": 0.001},
    "V": {"V": 1, "mV": 0.001},
}
BASE = {key: unit for key, _, unit in FIELDS if unit}


class FieldError(ValueError):
    def __init__(self, key, message):
        super().__init__(message)
        self.key = key


def validate(raw, units=None, fields=FIELDS):
    units = units or {}
    record = {}
    for key, title, unit in fields:
        value = raw[key].strip()
        if not value and key in ("actual_f", "actual_v"):
            record[key] = None
            continue
        if not value:
            raise FieldError(key, f"请填写{title}")
        if not unit:
            record[key] = value
            continue
        if not re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", value):
            raise FieldError(key, f"{title}请只填数字，无需单位")
        number = float(value) * SCALES[unit][units.get(key, unit)]
        if not math.isfinite(number) or (key == "freq" and not math.isfinite(2 * number)):
            raise FieldError(key, f"{title}超出计算范围")
        if key in ("freq", "actual_f") and number <= 0:
            raise FieldError(key, f"{title}必须大于 0")
        if key in ("vpp", "actual_v") and number < 0:
            raise FieldError(key, f"{title}不能为负数")
        record[key] = number
    return record


def configure_style(root):
    root.configure(bg=WHITE)
    root.option_add("*Font", "{Microsoft YaHei UI} 11")
    root.option_add("*TCombobox*Listbox.selectBackground", BLACK)
    root.option_add("*TCombobox*Listbox.selectForeground", WHITE)
    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure(".", background=WHITE, foreground=BLACK, font=(FONT, 11),
                    bordercolor=BLACK, lightcolor=WHITE, darkcolor=WHITE,
                    focuscolor=BLACK, arrowcolor=BLACK)
    for name in ("TEntry", "TCombobox"):
        style.configure(name, padding=(9, 7), fieldbackground=WHITE,
                        selectbackground=BLACK, selectforeground=WHITE)
        style.map(name, bordercolor=[("focus", BLACK)], lightcolor=[("focus", BLACK)],
                  darkcolor=[("focus", BLACK)], background=[("active", WHITE)],
                  fieldbackground=[("readonly", WHITE)], arrowcolor=[("active", BLACK)],
                  selectbackground=[("focus", BLACK), ("!focus", WHITE)],
                  selectforeground=[("focus", WHITE), ("!focus", BLACK)])
    install_buttons(root, style)


class Workbench:
    def __init__(self, root, database=":memory:"):
        self.root = root
        self.store = Records(database)
        self.editing = None
        self.dirty = False
        root.bind("<Destroy>", self.close_store)
        root.title("发声电容实验台  |  手动录入")
        configure_style(root)
        from plots import AudioPlots
        shell = tk.Frame(root, bg=WHITE, padx=22, pady=15)
        shell.pack(fill="both", expand=True)
        shell.columnconfigure(2, weight=1)
        shell.rowconfigure(2, weight=1)
        sheet = tk.Frame(shell, bg=WHITE)
        sheet.grid(row=2, column=0, sticky="nsew")
        sheet.columnconfigure(0, weight=1)
        tk.Frame(shell, bg=BLACK, width=1).grid(row=2,column=1,sticky="ns",padx=20)
        right = tk.Frame(shell, bg=WHITE)
        right.grid(row=2,column=2,sticky="nsew")
        right.columnconfigure(0,weight=1,minsize=625)
        right.rowconfigure(1,weight=1)
        self.plots = AudioPlots(right, self.pick_segment)
        self.plots.grid(row=1,column=0,sticky="nsew")
        def band(row, gap=0, parent=sheet):
            frame = tk.Frame(parent, bg=WHITE)
            frame.grid(row=row, column=0, columnspan=3 if parent is shell else 1, sticky="ew", pady=(gap, 0))
            return frame

        def rule(row, gap, height=1, parent=sheet):
            tk.Frame(parent, bg=BLACK, height=height).grid(
                row=row, column=0, columnspan=3 if parent is shell else 1, sticky="ew", pady=(gap, 0))

        def label(parent, text, size=11, bold=False):
            return tk.Label(parent, text=text, bg=WHITE, fg=BLACK, padx=0, pady=0,
                            font=(FONT, size, "bold" if bold else "normal"))

        header = band(0, parent=shell)
        label(header, "发声电容实验台", 19, True).pack(side="left")
        Action(header, text="实验记录", command=self.history).pack(side="right")
        self.adaptive_button = Action(header,text="自适应测量",command=self.measure,
                                      style="Primary.TButton")
        self.adaptive_button.pack(side="right",padx=8)
        self.mode = label(header, "手动录入", 10)
        self.mode.pack(side="left", padx=18)
        rule(1, 12, 2, shell)

        self.values, self.inputs, self.units = {}, {}, {}

        def field(parent, key, row, column):
            numeric = key in BASE
            if numeric:
                parent = tk.Frame(parent, bg=WHITE)
                parent.grid(row=row, column=column, sticky="ew")
                parent.columnconfigure(0, weight=1)
                row = column = 0
            var = self.values[key] = tk.StringVar(root, "正弦波" if key == "wave" else "")
            if key == "wave":
                widget = ttk.Combobox(parent, textvariable=var, width=15, state="readonly",
                                      values=("正弦波", "方波", "三角波", "锯齿波", "其他"))
            else:
                widget = ttk.Entry(parent, textvariable=var, width=6 if numeric else 12,
                                   justify="right" if numeric else "left")
            self.inputs[key] = widget
            widget.grid(row=row, column=column, sticky="ew")
            var.trace_add("write", self.invalidate)
            if numeric:
                unit = self.units[key] = tk.StringVar(root, BASE[key])
                selector = ttk.Combobox(parent, textvariable=unit, state="readonly",
                                        values=tuple(SCALES[BASE[key]]), width=5)
                selector.grid(row=0, column=1, padx=(5, 0))
                unit.trace_add("write", self.invalidate)

        setup = band(2, 16)
        setup.columnconfigure(1,weight=1)
        label(setup, "实验参数", 13, True).grid(row=0,column=0,columnspan=2,sticky="w",pady=(0,10))
        for i,(key,title) in enumerate((("sample","样品编号"),("wave","驱动波形"),("bias","直流偏置"))):
            label(setup,title,10).grid(row=1+2*i,column=0,sticky="w",padx=(0,24))
            field(setup,key,1+2*i,1)
            setup.rowconfigure(2+2*i,minsize=8)
        table = band(3, 7)
        table.columnconfigure(0,weight=1,uniform="data")
        table.columnconfigure(2,weight=1,uniform="data")
        table.columnconfigure(1,minsize=12)
        for col,title,keys in ((0,"信号源设定",("freq","vpp")),(2,"示波器读数",("actual_f","actual_v"))):
            label(table,title,11,True).grid(row=0,column=col,sticky="w")
            for i,key in enumerate(keys):
                label(table,("频率","峰峰值")[i],10).grid(row=1+2*i,column=col,sticky="w",pady=(9,4))
                field(table,key,2+2*i,col)
        rule(4, 18)
        audio = band(0, 13, right)
        audio.columnconfigure(1, weight=1)
        self.audio = None
        self.import_button = Action(audio, text="导入 WAV", command=self.import_audio,
                                        style="Primary.TButton")
        self.import_button.grid(row=0, column=0)
        self.filename = label(audio, "AI 稳定段分析", 10)
        self.filename.grid(row=0, column=1, sticky="w", padx=12)
        self.segments = ttk.Combobox(audio, width=23, state="disabled")
        self.segments.grid(row=0, column=2)
        self.selection_status = label(audio, "", 10)
        self.selection_status.grid(row=0, column=2, sticky="e", padx=6)
        self.segments.bind("<<ComboboxSelected>>", self.select_segment)
        self.detach = Action(audio, text="移除", width=4, command=self.remove_audio)
        self.detach.grid(row=0, column=3, padx=(8, 0))
        results = band(6, 12)
        label(results, "AI 谱线识别", 12, True).grid(row=0, column=0, sticky="w")
        self.signal_info = label(results, "", 10)
        self.signal_info.grid(row=1,column=0,columnspan=3,sticky="w",pady=(2,6))
        results.columnconfigure(0,minsize=124)
        for col,title in enumerate(("基频  f","二倍频  2f"),1):
            results.columnconfigure(col,weight=1,uniform="result")
            label(results,title,10,True).grid(row=2,column=col,sticky="e")
        tk.Frame(results,height=1,bg=BLACK).grid(row=3,column=0,columnspan=3,sticky="ew",pady=5)
        self.readouts, self.signal_cells = [], [[],[]]
        for row,name in enumerate(("参考频率","判定","幅度 (dBFS)","短窗突出度 (dB)","长窗突出度 (dB)"),4):
            label(results,name,10).grid(row=row,column=0,sticky="w",pady=2)
            for j in range(2):
                cell=label(results,"—",10,row==5)
                cell.grid(row=row,column=j+1,sticky="e")
                (self.readouts if row==4 else self.signal_cells[j]).append(cell)
        self.window_note = label(right, "", 9)
        self.window_note.grid(row=2,column=0,sticky="w",pady=(4,0))
        rule(7, 10, parent=shell)
        self.show_audio(None)
        for var in (self.values["freq"], self.units["freq"]):
            var.trace_add("write", lambda *_: self.show_audio(None))
        footer = band(8, 10, shell)
        self.footer = footer
        self.check = Action(footer, text="核对参数", command=self.confirm)
        self.copy = Action(footer, text="复制本组", command=self.copy_record)
        self.save_button = Action(footer, text="保存本组", command=self.save,
                                      style="Primary.TButton")
        self.save_button.pack(side="right")
        self.check.pack(side="right", padx=(0, 10))
        self.copy.pack(side="right", padx=10)
        Action(footer, text="清空", command=self.clear, width=5).pack(side="right")
        self.status = label(footer, "", 10, True)
        self.status.pack(side="left")
        self.pending = tk.Frame(shell, bg=WHITE)
        self.pending.grid(row=8, column=0, columnspan=3, sticky="nsew", pady=(10, 0))
        label(self.pending, "确定清空本组全部输入？", bold=True).pack(side="left")
        self.cancel = Action(self.pending, text="取消", command=self.cancel_clear)
        self.cancel.pack(side="right")
        Action(self.pending, text="确认清空", command=self.reset,
                   style="Primary.TButton").pack(side="right", padx=12)
        self.pending.grid_remove()
        self.footer.grid()
        self.invalidate()
        self.dirty = False
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.bind("<Escape>", self.cancel_clear)
        root.bind("<Return>", self.on_enter)
        self.inputs["sample"].focus_set()
        root.update_idletasks()
        root.minsize(root.winfo_reqwidth(), root.winfo_reqheight())
        width = min(1220, root.winfo_screenwidth()-50)
        height = min(815, root.winfo_screenheight()-95)
        root.geometry(f"{width}x{height}+{max(0,(root.winfo_screenwidth()-width)//2)}+30")

    def input_frequency(self):
        return validate({"freq": self.values["freq"].get()}, {"freq": self.units["freq"].get()},
                        [item for item in FIELDS if item[0] == "freq"])["freq"]

    def measure(self):
        try:
            freq = self.input_frequency()
        except FieldError as exc:
            self.inputs["freq"].focus_set()
            self.status.configure(text=str(exc))
            return
        from adaptive_view import Measure
        return Measure(self,freq)

    def import_audio(self):
        try:
            freq = self.input_frequency()
        except FieldError as error:
            self.status.configure(text=str(error))
            self.inputs["freq"].focus_set()
            return
        path = filedialog.askopenfilename(parent=self.root, filetypes=[("WAV", "*.wav")])
        if not path:
            return
        progress = tk.Toplevel(self.root, bg=WHITE)
        progress.title("AI 选段")
        progress.transient(self.root)
        progress.grab_set()
        tk.Label(progress, text="正在分析基频与二倍频…", bg=WHITE).pack(padx=30, pady=18)
        Action(progress, text="取消", command=progress.destroy).pack(pady=(0, 12))
        result = Queue()

        def run():
            try:
                from audio_segments import analyze
                result.put(analyze(path, freq))
            except Exception as error:
                result.put(error)

        def finish():
            if result.empty():
                progress.after(80, finish)
                return
            progress.destroy()
            output = result.get()
            if isinstance(output, Exception):
                messagebox.showerror("录音分析失败", str(output), parent=self.root)
                return
            self.show_audio(output)
            self.invalidate()

        Thread(target=run, daemon=True).start()
        progress.after(80, finish)

    def show_audio(self, data):
        self.audio = data
        spans = data["segments"] if data else []
        name = Path(data["path"]).name if data else "输入设定频率后导入录音"
        self.filename.configure(text=name if len(name) <= 26 else name[:12] + "…" + name[-12:])
        self.detach.configure(state="normal" if data else "disabled")
        choices = [f"{i}/{len(spans)}   {a:g} – {b:g} s"
                   for i, (a, b) in enumerate(spans, 1)]
        self.segments.configure(values=choices, state="readonly" if choices else "disabled")
        if spans:
            self.selection_status.grid_remove()
            self.segments.grid()
            self.segments.current(data.get("selected", 0))
        else:
            self.segments.grid_remove()
            self.selection_status.configure(text="未找到稳定段" if data else "")
            self.selection_status.grid()
        self.plots.display(data)
        self.show_signal()

    def show_signal(self):
        self.window_note.grid_remove()
        for cells in self.signal_cells:
            for cell in cells:
                cell.configure(text="—")
        if not self.audio or not self.audio.get("signals"):
            self.signal_info.configure(text="重新导入 WAV 可识别谱线" if self.audio else "")
            return
        index = self.audio.get("selected") or 0
        result = self.audio["signals"][index]
        scope = f"第 {index+1} 段" if self.audio["segments"] else "全录音（无稳定段）"
        channel = result["channel"]
        title = scope
        if channel:
            title += f"    声道 {channel}"
        if result["difference"] is not None:
            title += f"    二倍频相对基频 {result['difference']:+.1f} dB"
        self.signal_info.configure(text=title)
        from signal_model import decision
        if "score" in (result["bands"][0] or {}):
            offsets = [f"{b['offset']:+.3f}" if b and b["detected"] else "—" for b in result["bands"]]
            meta = self.audio.get("adaptive")
            source = f"自适应 {meta['seconds']} 秒" if meta else "相干测量"
            if meta and meta.get("comparison"):
                source += "   ·   "+meta["comparison"]["status"]
            note = source+"   ·   频偏 f / 2f  " + " / ".join(offsets) + " Hz"
            if any(b and b["review"] for b in result["bands"]):
                note += "   ·   建议延长录音或复核空板"
            self.window_note.configure(text=note)
            self.window_note.grid()
        elif "long" in (result["bands"][0] or {}):
            note = "短窗 0.5 秒，长窗 2 秒。"
            if any(b and b.get("review") for b in result["bands"]):
                note += "待复核表示仅长窗支持，请对照空板或关断录音。"
            elif not any(b and b.get("long") for b in result["bands"]):
                note += "当前片段不足 6 秒，仅分析短窗。"
            self.window_note.configure(text=note)
            self.window_note.grid()
        for cells, band in zip(self.signal_cells, result["bands"]):
            if band is None:
                cells[0].configure(text="带宽不足")
                continue
            cells[0].configure(text=decision(band))
            if band.get("excluded"):
                continue
            cells[1].configure(text="—" if band["level"] is None or ("score" in band and not band["detected"]) else f"{band['level']:.1f}")
            cells[2].configure(text=f"{band['contrast']:+.1f}")
            if band.get("long"):
                cells[3].configure(text=f"{band['long']['contrast']:+.1f}")

    def remove_audio(self):
        self.show_audio(None)
        self.invalidate()

    def select_segment(self, event=None):
        if self.audio and self.segments.current() >= 0:
            self.audio["selected"] = self.segments.current()
            self.plots.display(self.audio)
            self.show_signal()
            self.invalidate()

    def pick_segment(self, index):
        self.segments.current(index)
        self.select_segment()

    def invalidate(self, *_):
        self.dirty = True
        self.save_button.configure(state="normal", text="保存修改" if self.editing else "保存本组")
        self.pending.grid_remove()
        self.footer.grid()
        self.record = None
        self.copy.configure(state="disabled", text="待核对")
        self.status.configure(text="")
        try:
            freq = self.input_frequency()
        except FieldError:
            freq = None
        for multiplier, label in enumerate(self.readouts, 1):
            label.configure(text=f"{multiplier*freq:.9g} Hz" if freq else "—")

    def confirm(self, event=None):
        try:
            self.record = validate({k: v.get() for k, v in self.values.items()},
                                   {k: v.get() for k, v in self.units.items()})
        except FieldError as error:
            self.status.configure(text=str(error))
            self.inputs[error.key].focus_set()
            return
        self.status.configure(text="")
        self.copy.configure(state="normal", text="复制本组")

    def copy_record(self):
        if self.record is None:
            return
        lines = []
        for key, title, unit in FIELDS:
            value = self.values[key].get().strip()
            if value:
                if unit:
                    unit = self.units[key].get()
                lines.append(f"{title}  {value} {unit}".rstrip())
        self.root.clipboard_clear()
        self.root.clipboard_append("\n".join(lines))
        self.copy.configure(text="已复制")

    def on_enter(self, event):
        if isinstance(event.widget, ttk.Button):
            event.widget.invoke()
        elif not self.pending.winfo_ismapped():
            self.confirm()

    def clear(self):
        self.footer.grid_remove()
        self.pending.grid()
        self.pending.tkraise()
        self.cancel.focus_set()

    def cancel_clear(self, event=None):
        self.pending.grid_remove()
        self.footer.grid()
        self.inputs["sample"].focus_set()

    def reset(self):
        for key, unit in self.units.items():
            unit.set(BASE[key])
        for key, var in self.values.items():
            var.set("正弦波" if key == "wave" else "")
        self.cancel_clear()
        self.set_target(None)
        self.dirty = False

    def close_store(self, event):
        if event.widget == self.root:
            self.store.db.close()

    def can_discard(self):
        return not self.dirty or messagebox.askyesno(
            "未保存", "放弃当前未保存的输入？", parent=self.root)

    def close(self):
        if self.can_discard():
            self.root.destroy()

    def set_target(self, target):
        self.editing = target
        self.mode.configure(text=f"编辑记录 #{target[0]}" if target else "手动录入")
        self.save_button.configure(text="保存修改" if target else "保存本组")

    def save(self):
        self.confirm()
        if self.record is None:
            return
        try:
            number = self.store.save({k: v.get() for k, v in self.values.items()},
                                     {k: v.get() for k, v in self.units.items()},
                                     dict(self.record, audio=self.audio), self.editing)
        except (DatabaseError, ValueError) as error:
            messagebox.showerror("保存失败", str(error), parent=self.root)
            return
        self.set_target(None)
        self.dirty = False
        self.save_button.configure(state="disabled", text=f"已保存 #{number}")

    def load(self, target, record):
        _, values, units, saved = record
        for key, value in values.items():
            self.values[key].set(value)
        for key, unit in units.items():
            self.units[key].set(unit)
        self.show_audio(saved.get("audio"))
        self.set_target(target)
        self.confirm()
        self.dirty = False

    def history(self):
        try:
            rows = self.store.all()
        except DatabaseError as error:
            messagebox.showerror("读取失败", str(error), parent=self.root)
            return
        window = tk.Toplevel(self.root, bg=WHITE, padx=20, pady=18)
        window.title("实验记录")
        window.transient(self.root)
        window.grab_set()
        window.columnconfigure(0, weight=1)
        window.rowconfigure(1, weight=1)
        bar = tk.Frame(window, bg=WHITE)
        bar.grid(row=0, column=0, sticky="ew", pady=(0, 14))
        tk.Label(bar, text="搜索编号或样品", bg=WHITE).pack(side="left")
        query = tk.StringVar(window)
        ttk.Entry(bar, textvariable=query).pack(side="left", padx=12)
        total = tk.Label(bar, bg=WHITE)
        total.pack(side="right")
        style = ttk.Style(window)
        style.configure("Treeview", rowheight=32, fieldbackground=WHITE)
        style.map("Treeview", background=[("selected", BLACK)], foreground=[("selected", WHITE)])
        style.map("Treeview.Heading", background=[("active", WHITE)])
        tree = ttk.Treeview(window, columns=HEADERS, show="headings", selectmode="browse")
        tree.grid(row=1, column=0, sticky="nsew")
        for title, width in zip(HEADERS, (58, 168, 105, 85, 122, 145, 110, 122, 145)):
            tree.heading(title, text=title)
            tree.column(title, width=width, minwidth=width, anchor="center")
        for direction, row, col, sticky in (("vertical", 1, 1, "ns"), ("horizontal", 2, 0, "ew")):
            scroll = ttk.Scrollbar(window, orient=direction,
                                   command=tree.yview if col else tree.xview)
            scroll.grid(row=row, column=col, sticky=sticky)
            tree.configure(**{("yscrollcommand" if col else "xscrollcommand"): scroll.set})
        actions = tk.Frame(window, bg=WHITE)
        actions.grid(row=3, column=0, sticky="ew", pady=(15, 0))
        visible = {}

        def sync_actions(event=None):
            state = "normal" if tree.selection() else "disabled"
            edit.configure(state=state)
            delete_button.configure(state=state)

        def refresh(*_):
            tree.delete(*tree.get_children())
            visible.clear()
            term = query.get().strip().casefold()
            for target, record in rows.items():
                data = as_row(target, record)
                if term in str(data[0]) or term in data[2].casefold():
                    visible[target] = record
                    tree.insert("", "end", iid=str(target[0]),
                                values=["—" if x is None else x for x in data])
            total.configure(text=f"共 {len(visible)} 组")
            export.configure(state="normal" if visible else "disabled")
            regression.configure(state="normal" if visible else "disabled")
            sync_actions()

        def change(delete=False):
            if not tree.selection():
                return
            target = next(t for t in visible if str(t[0]) == tree.selection()[0])
            if delete:
                if self.editing == target:
                    messagebox.showinfo("正在编辑", "请先保存或清空正在编辑的记录", parent=window)
                    return
                if messagebox.askyesno("删除记录", f"删除记录 #{target[0]}？", parent=window):
                    try:
                        self.store.remove(target)
                    except (DatabaseError, ValueError) as error:
                        messagebox.showerror("删除失败", str(error), parent=window)
                        return
                    del rows[target]
                    refresh()
            elif self.can_discard():
                self.load(target, rows[target])
                window.destroy()

        def download():
            path = filedialog.asksaveasfilename(parent=window, defaultextension=".xlsx",
                    initialfile="发声电容实验记录.xlsx", filetypes=[("Excel", "*.xlsx")])
            if path:
                try:
                    export_excel(path, visible)
                except ImportError:
                    messagebox.showerror("缺少导出组件", "请使用“start.cmd”打开程序", parent=window)
                except (OSError, ValueError) as error:
                    messagebox.showerror("导出失败", str(error), parent=window)
                else:
                    total.configure(text=f"已导出 {len(visible)} 组")

        edit = Action(actions, text="编辑", command=change)
        edit.pack(side="left")
        delete_button = Action(actions, text="删除", command=lambda: change(True))
        delete_button.pack(side="left", padx=10)
        regression = Action(actions, text="列表回归", command=lambda: RegressionView(window, visible.copy()))
        regression.pack(side="left")
        export = Action(actions, text="导出当前列表", command=download, style="Primary.TButton")
        export.pack(side="right")
        tree.bind("<Double-1>", lambda event: change() if tree.identify_row(event.y) else None)
        tree.bind("<<TreeviewSelect>>", sync_actions)
        query.trace_add("write", refresh)
        refresh()
        return window


if __name__ == "__main__":
    window = tk.Tk()
    Workbench(window, Path(__file__).with_name("capacitor.sqlite3"))
    window.mainloop()
