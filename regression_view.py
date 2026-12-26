"""模型对照窗口。只读现有记录，不向实验数据库写入预测值。"""
from queue import Queue
from threading import Thread
import tkinter as tk
from tkinter import ttk
from plots import ComparisonPlot
from controls import Action


class RegressionView:
    def __init__(self, parent, rows=None):
        self.rows = rows
        self.model = None
        self.window = w = tk.Toplevel(parent, bg="white", padx=24, pady=20)
        w.title("发声电容实验台  |  模型对照")
        w.transient(parent)
        w.columnconfigure(0, weight=1)
        w.rowconfigure(4, weight=1)

        def line(row, size=10, weight="normal"):
            text = tk.Label(w, bg="white", fg="black", anchor="w", justify="left",
                            font=("Microsoft YaHei UI", size, weight), wraplength=770)
            text.grid(row=row, column=0, sticky="ew", pady=4)
            return text

        bar = tk.Frame(w, bg="white")
        bar.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        title = "实验记录对照" if rows is not None else "模型验证  /  4297 Hz"
        tk.Label(bar, text=title, bg="white", font=("Microsoft YaHei UI", 15, "bold")).pack(side="left")
        self.run = Action(bar, text="重算", width=5, style="Primary.TButton", command=self.compute)
        self.run.pack(side="right")
        modes = ["交流峰峰值 → 基频", "交流峰峰值 → 二倍频", "直流偏置 → 基频"]
        self.duration = ttk.Combobox(bar, state="readonly", width=10, values=("原窗 6 秒", "前 4 秒"))
        self.duration.current(0)
        if rows is None:
            modes = ["同档复测 · 基频", "同档复测 · 二倍频", "偏置复测 · 基频",
                     "新电压档 · 基频", "新电压档 · 二倍频"]
            self.duration.pack(side="right", padx=(0, 10))
            self.duration.bind("<<ComboboxSelected>>", self.compute)
        self.mode = ttk.Combobox(bar, state="readonly", width=22, values=modes)
        self.mode.current(1)
        self.mode.pack(side="right", padx=12)
        self.mode.bind("<<ComboboxSelected>>", self.compute)
        self.source = line(1)
        self.score = line(2, 12, "bold")
        self.method = line(3)
        self.chart = ComparisonPlot(w)
        self.chart.grid(row=4, column=0, columnspan=2, sticky="nsew")
        self.tree = ttk.Treeview(w, show="headings", columns=tuple(range(8)), height=5)
        self.tree.grid(row=5, column=0, sticky="nsew", pady=10)
        scroll = ttk.Scrollbar(w, orient="vertical", command=self.tree.yview)
        scroll.grid(row=5, column=1, sticky="ns", pady=10)
        self.tree.configure(yscrollcommand=scroll.set)
        self.detail = False
        self.headings = ("输入", "录音幅度", "普通回归", "物理预测", "实测残差", "预测修正", "修正后", "绝对误差")
        for i, name in enumerate(self.headings):
            self.tree.heading(i, text=name)
            self.tree.column(i, width=130 if not i else 94, anchor="center")
        self.range = line(6)
        form = tk.Frame(w, bg="white")
        form.grid(row=7, column=0, sticky="ew", pady=(6, 0))
        self.value = ttk.Entry(form, width=11)
        self.value.pack(side="left")
        self.value.bind("<Return>", self.predict)
        self.predict_button = Action(form, text="预测", width=6, command=self.predict)
        self.predict_button.pack(side="left", padx=10)
        self.answer = tk.Label(form, bg="white", anchor="w")
        self.answer.pack(side="left")
        self.recommend = Action(form, text="参数推荐", command=lambda: RecommendationView(self))
        self.recommend.pack(side="right")
        self.report = Action(form, text="残差分析", command=self.toggle_report)
        self.report.pack(side="right", padx=8)
        previous = w.grab_current()
        def close():
            w.destroy()
            if previous is not None and previous.winfo_exists():
                previous.grab_set()
        w.protocol("WM_DELETE_WINDOW", close)
        w.grab_set()
        self.compute()

    def compute(self, event=None):
        choice = self.mode.current()
        mode = choice if choice < 3 else choice - 3
        short = self.duration.current() == 1
        self.model = None
        self.chart.clear()
        self.tree.delete(*self.tree.get_children())
        self.value.delete(0, "end")
        for label in (self.score, self.answer, self.method, self.range):
            label.configure(text="")
        self.source.configure(text="正在按录音分组计算…")
        self.run.configure(state="disabled")
        self.mode.configure(state="disabled")
        self.duration.configure(state="disabled")
        self.predict_button.configure(state="disabled")
        self.recommend.configure(state="disabled")
        self.report.configure(state="disabled")
        result = Queue()

        def worker():
            try:
                from regression import Comparison, from_history, reference_data, unseen_voltage
                data = reference_data(mode, short=short) if self.rows is None else from_history(self.rows, mode)
                result.put(unseen_voltage(mode, data) if choice >= 3 else Comparison(mode, data))
            except Exception as error:
                result.put(error)

        def finish():
            if result.empty():
                self.window.after(60, finish)
                return
            self.run.configure(state="normal")
            self.mode.configure(state="readonly")
            self.duration.configure(state="readonly")
            model = result.get()
            if isinstance(model, Exception):
                self.source.configure(text=str(model))
                return
            self.model = model
            self.render()

        Thread(target=worker, daemon=True).start()
        self.window.after(60, finish)

    def toggle_report(self):
        self.detail = not self.detail
        self.render()

    def render(self):
        m = self.model
        self.chart.model_data(m, self.detail)
        self.tree.delete(*self.tree.get_children())
        self.report.configure(state="normal", text="逐段读数" if self.detail else "残差分析")
        self.source.configure(text=f"训练  {m.train_name}（{len(m.train)} 段）     验证  {m.test_name}（{len(m.test)} 段）")
        heading = "探索性误差" if m.flags else "验证集平均绝对误差"
        self.score.configure(text=f"{heading}（dB）    物理  {m.mae[1]:.3f}     "
                                  f"残差修正  {m.corrected_mae:.3f}     普通回归  {m.mae[0]:.3f}")
        if m.mode == 2:
            unit = "设定偏置 (V)"
            desc = "物理模型为 |a + bB|，用非零偏置的对数幅值和极性学习偏差。零偏置共用训练均值。"
        else:
            unit = "板端峰峰值 (Vpp)"
            desc = f"对数线性回归拟合指数 {m.fit.coef_[0]:.3f}，物理模型固定指数 {m.slope}。"
        if m.calibration:
            desc += " 只验证两档之间的插值。"
        if m.flags:
            levels = "、".join(f"{v:g}" for v in sorted({v for _, v, _ in m.flags}))
            desc += f"\n注意：输入 {levels} 有 {len(m.flags)} 段未检出或待复核，以下仅供排查，暂停预测及推荐。"
        self.tree.heading(0, text=unit)
        if self.detail:
            rows, summary = m.residual_report()
            for i, name in enumerate(("验证段数", "平均残差", "平均修正量", "剩余偏差",
                                      "修正前 MAE", "修正后 MAE", "误差减少量"), 1):
                self.tree.heading(i, text=name)
            for x, count, *values in rows:
                self.tree.insert("", "end", values=(f"{x:g}", count, *(f"{v:.3f}" for v in values)))
            self.method.configure(text=summary + "\nMAE 为平均绝对误差（dB）。残差为录音幅度减物理预测，正值表示物理模型低估。误差减少量为负表示修正后变差。")
        else:
            for i, name in enumerate(self.headings[1:], 1):
                self.tree.heading(i, text=name)
            self.method.configure(text=desc + "\n实测残差 = 录音 − 物理预测。岭回归仅从训练段学习修正量。幅度为 dBFS，差值为 dB。")
            for (x, y), (ml, theory), delta in zip(m.test, m.predictions, m.corrections):
                self.tree.insert("", "end", values=(f"{x:g}", *(f"{v:.3f}" for v in
                                 (y, ml, theory, y-theory, delta, theory+delta, abs(theory+delta-y)))))
        levels = "、".join(f"{v:g}" for v in m.levels)
        self.range.configure(text=f"输入{unit}    训练档位  {levels}")
        if not m.flags:
            self.predict_button.configure(state="normal")
            self.recommend.configure(state="normal")

    def predict(self, event=None):
        if self.model is None or self.model.flags:
            return
        try:
            x = float(self.value.get())
        except ValueError:
            self.answer.configure(text="请输入数值")
            return
        try:
            ml, theory = self.model.predict(x)
            self.answer.configure(text=f"物理  {theory:.2f}    修正后  {self.model.adjusted(x):.2f}    回归  {ml:.2f} dBFS")
        except ValueError as error:
            self.answer.configure(text=str(error))

class RecommendationView:
    """候选值只用于设计下一次复测，不控制仪器。"""
    def __init__(self, owner):
        self.owner = owner
        self.window = w = tk.Toplevel(owner.window, bg="white", padx=22, pady=16)
        w.title("发声电容实验台  |  参数推荐")
        w.transient(owner.window)
        w.columnconfigure(0, weight=1)
        w.rowconfigure(5, weight=1)

        def label(row, bold=False):
            node = tk.Label(w, bg="white", fg="black", anchor="w", justify="left",
                            font=("Microsoft YaHei UI", 11 if bold else 10, "bold" if bold else "normal"),
                            wraplength=750)
            node.grid(row=row, column=0, sticky="ew", pady=5)
            return node

        self.source = label(1)
        self.summary = label(4, True)
        self.note = label(7)
        self.default_note = "仅供复测。各组装夹及输入条件不同，不可拼成一组设置。— 表示该档无留出实测。"
        self.note.configure(text=self.default_note)
        top = tk.Frame(w, bg="white")
        top.grid(row=0, column=0, sticky="ew")
        tk.Label(top, text="参数推荐", bg="white", font=("Microsoft YaHei UI", 15, "bold")).pack(side="left")
        modes = ["当前模型"]
        if owner.rows is None:
            modes += ["4297 Hz 扫压 · 二倍频与基频之差", "装夹 A 扫频 · 二倍频",
                      "4297 Hz 新电压档 · 复测前预测"]
        self.choice = ttk.Combobox(top, values=modes, state="readonly", width=38)
        self.choice.current(0)
        self.choice.pack(side="right")
        self.choice.bind("<<ComboboxSelected>>", self.load)
        self.controls = controls = tk.Frame(w, bg="white")
        controls.grid(row=2, column=0, sticky="ew", pady=6)
        self.limit, self.target = [ttk.Entry(controls, width=10) for _ in range(2)]
        for name, entry in (("输入绝对值上限", self.limit), ("目标值（留空取最大）", self.target)):
            tk.Label(controls, text=name, bg="white").pack(side="left")
            entry.pack(side="left", padx=8)
            entry.bind("<Return>", self.update)
        self.apply = Action(controls, text="重新排序", command=self.update)
        self.apply.pack(side="right")
        self.info = label(3)
        self.chart = ComparisonPlot(w)
        self.chart.grid(row=5, column=0, columnspan=2, sticky="nsew")
        self.table = ttk.Treeview(w, show="headings", columns=tuple(range(5)), height=5)
        self.table.grid(row=6, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(w, orient="vertical", command=self.table.yview)
        scroll.grid(row=6, column=1, sticky="ns")
        self.table.configure(yscrollcommand=scroll.set)
        for i, name in enumerate(("排序", "输入", "预测", "留出实测均值", "预测 − 实测 / dB")):
            self.table.heading(i, text=name)
            self.table.column(i, width=[68, 125, 202, 148, 160][i], anchor="center")

        def close():
            w.destroy()
            owner.window.grab_set()
        w.protocol("WM_DELETE_WINDOW", close)
        w.grab_set()
        self.load()

    def load(self, event=None):
        from recommendations import frequency_options, paired_options, voltage_options, planned_predictions
        choice = self.choice.current()
        short = self.owner.duration.current() == 1
        self.options = None
        self.chart.clear()
        self.controls.grid()
        self.note.configure(text=self.default_note)
        for i, name in enumerate(("排序", "输入", "预测", "留出实测均值", "预测 − 实测 / dB")):
            self.table.heading(i, text=name)
        if choice == 3:
            self.controls.grid_remove()
            self.note.configure(text="以下均为预测值。板端峰峰值以示波器读数为准，复测时保持样品、装夹与拾音位置一致。")
        for entry in (self.limit, self.target):
            entry.delete(0, "end")
        self.table.delete(*self.table.get_children())
        self.source.configure(text="正在计算…")
        self.summary.configure(text="")
        self.info.configure(text="")
        self.apply.configure(state="disabled")
        self.choice.configure(state="disabled")
        queue = Queue()

        def worker():
            try:
                if choice == 0:
                    options = voltage_options(self.owner.model)
                elif choice == 1:
                    options = paired_options(short)
                elif choice == 2:
                    options = frequency_options()
                else:
                    options = planned_predictions()
                queue.put(options)
            except Exception as error:
                queue.put(error)

        def finish():
            if queue.empty():
                self.window.after(60, finish)
                return
            self.choice.configure(state="readonly")
            o = queue.get()
            if isinstance(o, Exception):
                self.source.configure(text=str(o))
                return
            if choice == 3:
                self.chart.set_data("Vpp","dBFS",[
                    ("基频预测","dash",[(x,f) for x,f,_,_ in o]),
                    ("二倍频预测","solid",[(x,y) for x,_,y,_ in o])])
                self.source.configure(text="4297 Hz 正弦驱动，设定偏置 +1 V。固定使用 voltage-A 录音的 6 秒窗标定。")
                self.info.configure(text="先测参考档，再对三个新档位各复测三轮。预测值不随主窗口的时间窗切换。")
                self.summary.configure(text="物理模型与岭回归残差修正的联合预测")
                for i, name in enumerate(("用途", "板端 / Vpp", "预测基频 / dBFS", "预测二倍频 / dBFS", "二倍频 − 基频 / dB")):
                    self.table.heading(i, text=name)
                for i, (x, f, harmonic, delta) in enumerate(o):
                    self.table.insert("", "end", values=("参考" if i == 0 else "复测",
                                      f"{x:.2f}", f"{f:.3f}", f"{harmonic:.3f}", f"{delta:+.3f}"))
                return
            self.options = o
            context = o.context
            if choice == 0:
                context = self.owner.mode.get() + " · " + context
            if choice != 2 and self.owner.rows is None:
                context += " · " + self.owner.duration.get()
            self.source.configure(text=context)
            self.info.configure(text=f"输入为{o.unit}，目标为{o.output}。验证平均绝对误差 {o.mae:.3f} dB。")
            self.table.heading(1, text=o.unit)
            self.table.heading(2, text="预测" + o.output)
            self.apply.configure(state="normal")
            self.update()

        Thread(target=worker, daemon=True).start()
        self.window.after(60, finish)

    def update(self, event=None):
        if self.options is None:
            return
        self.chart.clear()
        self.table.delete(*self.table.get_children())
        try:
            limit, target = (float(s) if (s := e.get().strip()) else None for e in (self.limit, self.target))
        except ValueError:
            self.summary.configure(text="请输入数值或留空")
            return
        try:
            points = self.options.rank(limit, target)
        except ValueError as error:
            self.summary.configure(text=str(error))
            return
        for i, (x, y, obs) in enumerate(points, 1):
            actual = ("—", "—") if obs is None else (f"{obs:.3f}", f"{y-obs:+.3f}")
            self.table.insert("", "end", values=(i, f"{x:g}", f"{y:.3f}", *actual))
        series = [("模型预测","solid",[(x,y) for x,y,_ in points]),
                  ("优先复测","circle",[points[0][:2]])]
        if any(obs is not None for x,y,obs in points):
            series.append(("留出实测","point",[(x,obs) for x,y,obs in points]))
        self.chart.set_data(self.options.unit.split()[-1],self.options.output.split()[-1],series)
        self.summary.configure(text=self.options.explain(points, target))
