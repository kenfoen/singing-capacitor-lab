"""自适应录音与本地回放共用检查过程。"""
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Thread
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

from controls import Action
from plots import FONT

DEFAULT_DIR = Path(__file__).resolve().parent/"自适应录音"


def label(parent,text,size=11,bold=False,**kw):
    return tk.Label(parent,text=text,fg="black",bg="white",anchor="w",
                    font=(FONT,size,"bold" if bold else "normal"),**kw)


class Measure(tk.Toplevel):
    def __init__(self,app,freq):
        import adaptive
        import wave_capture as capture
        super().__init__(app.root,bg="white",padx=25,pady=16)
        self.app,self.freq,self.folder = app,freq,DEFAULT_DIR
        self.title("发声电容实验台   /   自适应测量")
        self.transient(app.root)
        self.grab_set()
        self.protocol("WM_DELETE_WINDOW",self.close)
        self.bind("<Escape>",lambda _:self.close())
        self.running = False
        self.result = self.timer = None
        self.cancelled = Event()

        def row(pad=6):
            r = tk.Frame(self,bg="white")
            r.pack(fill="x",pady=pad)
            return r
        def line():
            tk.Frame(self,bg="black",height=1).pack(fill="x",pady=6)
        bar = row()
        label(bar,"自适应测量",18,True).pack(side="left")
        label(bar,f"驱动   {freq:g} Hz",12,True).pack(side="right")
        line()
        label(self,"固定驱动。双频从第 1 秒开始检查，单频从第 2 秒开始，最长 8 秒。",10).pack(fill="x",pady=5)
        try:
            devices = capture.devices()
        except OSError:
            devices = {}
        self.options = list(devices.items())
        self.inputs = []
        for name,values in (("测量分量",list(adaptive.TARGETS)),
                            ("录音设备",[f"{key+1}   {v}" for key,v in self.options])):
            bar = row()
            label(bar,name,10,True,width=10).pack(side="left")
            box = ttk.Combobox(bar,values=values,state="readonly",width=39)
            box.pack(side="left",fill="x",expand=True)
            if values:
                box.current(0)
            else:
                box.set("无可用设备，可使用 WAV 回放")
            self.inputs.append(box)
        self.target,self.device = self.inputs
        self.target.bind("<<ComboboxSelected>>",self.clear_result)
        self.paired = tk.BooleanVar(self,value=False)
        bar = row(2)
        self.compare_box = tk.Checkbutton(bar,text="录满 8 秒做对照",variable=self.paired,
            command=self.clear_result,cursor="hand2",font=(FONT,10,"bold"),bg="white",fg="black",
            selectcolor="white",activebackground="white",activeforeground="black",highlightthickness=0)
        self.compare_box.pack(side="left")
        label(bar,"保留早停读数，核对完整 8 秒",9).pack(side="right")
        bar = row()
        self.location = label(bar,"",9)
        self.location.pack(side="left")
        self.browse = Action(bar,text="保存位置",command=self.browse_folder)
        self.browse.pack(side="right")
        self.show_folder()
        line()
        bar = row()
        self.elapsed = label(bar,"0 / 8 秒",18,True)
        self.elapsed.pack(side="left")
        self.mode = label(bar,"待开始",11,True)
        self.mode.pack(side="right")
        self.steps = []
        bar = row(1)
        for i in range(8):
            bar.columnconfigure(i,weight=1,uniform="step")
            cell = tk.Label(bar,text=f"{i+1}",font=(FONT,10),bg="white",fg="black",
                            highlightbackground="black",highlightthickness=1,pady=5)
            cell.grid(row=0,column=i,sticky="ew",padx=(0,4 if i<7 else 0))
            self.steps.append(cell)
        self.reason = label(self,"",10,wraplength=565,height=2)
        self.reason.pack(fill="x",pady=(8,0))
        self.reading = label(self,"",11,True)
        self.reading.pack(fill="x",pady=(1,9))
        line()
        bar = row()
        self.record = Action(bar,text="开始录音",command=self.begin,style="Primary.TButton")
        self.record.pack(side="left")
        self.replay = Action(bar,text="回放 WAV",command=self.open_wav)
        self.replay.pack(side="left",padx=8)
        self.accept = Action(bar,text="采用结果",command=self.apply)
        self.accept.pack(side="right")
        self.dismiss = Action(bar,text="关闭",command=self.close)
        self.dismiss.pack(side="right",padx=8)
        self.clear_result()
        self.lock(False)
        self.update_idletasks()
        self.minsize(max(630,self.winfo_reqwidth()),self.winfo_reqheight())

    def show_folder(self):
        path = str(self.folder)
        self.location.configure(text="录音目录   "+(path if len(path)<40 else "…"+path[-37:]))

    def browse_folder(self):
        folder = filedialog.askdirectory(parent=self,title="录音文件保存位置")
        if folder:
            self.folder = Path(folder)
            self.show_folder()

    def lock(self,busy):
        self.running = busy
        for button in (self.browse,self.record,self.replay,self.compare_box):
            button.configure(state="disabled" if busy else "normal")
        if not self.options:
            self.record.configure(state="disabled")
        for box in self.inputs:
            box.configure(state="disabled" if busy else "readonly")
        self.dismiss.configure(text="取消" if busy else "关闭")
        self.accept.configure(state="normal" if self.result and not busy else "disabled")

    def clear_result(self,event=None):
        self.result = None
        self.accept.configure(state="disabled")
        self.reason.configure(text="开始录音会使用所选麦克风并自动保存 WAV。回放只分析原文件，不会开启麦克风。")
        note = "对照模式需要 8 秒单档信号，超限结果将转入复核。" if self.paired.get() else "回放取第一声道的同一档信号，支持已提前停止的短录音。"
        self.reading.configure(text=note)
        self.mode.configure(text="待开始")
        self.draw(0)

    def draw(self,sec):
        self.elapsed.configure(text=f"{sec} / 8 秒")
        for i,cell in enumerate(self.steps):
            cell.configure(bg="black" if i<sec else "white",fg="white" if i<sec else "black")

    def open_wav(self):
        path = filedialog.askopenfilename(parent=self,title="选择单档定频录音",filetypes=[("WAV","*.wav")])
        if path:
            self.begin(path)

    def begin(self,path=None):
        if self.running:
            return
        import adaptive
        import wave_capture as capture
        target,paired = self.target.get(),self.paired.get()
        if path is None:
            if not self.options:
                return
            device,name = self.options[self.device.current()]
        self.clear_result()
        self.lock(True)
        self.cancelled.clear()
        self.mode.configure(text="回放中" if path else "正在录音")
        self.reason.configure(text="正在检查输入…")
        self.reading.configure(text="")
        q = Queue()
        def run():
            try:
                if path:
                    data = adaptive.replay(path,self.freq,target,q.put,self.cancelled,paired=paired,rapid=True)
                else:
                    if capture.devices().get(device)!=name:
                        raise OSError("设备列表已变化，请关闭并重新打开测量窗口")
                    if not capture.supports(device):
                        raise OSError("该设备不支持 48 kHz 单声道，请更换设备")
                    data = capture.record(device,name,self.folder,self.freq,target,q.put,self.cancelled,paired=paired,rapid=True)
                q.put(("result",data))
            except Exception as exc:
                q.put(("error",exc))

        def poll():
            self.timer = None
            try:
                while True:
                    state = q.get_nowait()
                    if isinstance(state,tuple):
                        self.finish(*state)
                        return
                    self.draw(state["seconds"])
                    self.reason.configure(text=state["reason"])
                    if "passed" in state:
                        lines = [("f" if i==0 else "2f")+(" 已稳定" if good else " 继续观察")
                                 for i,good in zip(adaptive.TARGETS[target],state["passed"])]
                        self.reading.configure(text="      ".join(lines))
            except Empty:
                self.timer = self.after(40,poll)
        Thread(target=run,daemon=False).start()
        self.timer = self.after(40,poll)

    def finish(self,kind,data):
        from signal_model import decision
        self.lock(False)
        if kind=="error":
            self.clear_result()
            messagebox.showerror("测量失败",str(data),parent=self)
            return
        if data is None:
            self.clear_result()
            self.mode.configure(text="已取消")
            return
        self.result = data
        meta = data["adaptive"]
        self.accept.configure(state="normal")
        comparison = meta.get("comparison")
        self.draw(meta["limit"] if comparison else meta["seconds"])
        replay = meta["wall_time"] is None
        prefix = "回放模拟" if replay else "已保存 WAV"
        saving = meta["limit"]-meta["seconds"]
        timing = f"较 8 秒短 {saving} 秒" if saving else "录满 8 秒"
        if replay and data["duration"]<meta["limit"]:
            timing = f"短录音复核   ·   判定 {meta['seconds']} 秒"
        if comparison:
            timing = f"对照 8 秒   ·   判定 {meta['seconds']} 秒"
        if meta["trace"][-1].get("fast"):
            timing = "快速双频   ·   "+timing
        elif (meta["trace"][-1].get("joint") or {}).get("passed"):
            timing = "双频联合   ·   "+timing
        self.mode.configure(text=prefix+"   ·   "+timing)
        why = meta["reason"]
        if not meta["early"] and not meta["trace"][-1]["ready"]:
            why = "已用满 8 秒，未满足提前停止条件。"+why
        if comparison and meta["early"]:
            why = comparison["status"]
            pairs = comparison["pairs"]
            if all(p["amplitude"] is not None for p in pairs):
                db = max(p["amplitude"] for p in pairs)
                hz = max(p["frequency"] for p in pairs)
                why += f"    最大幅度差 {db:.3f} dB    最大频偏差 {hz:.4f} Hz"
            else:
                why += "    "+comparison["reason"]
            self.reason.configure(text=why)
        else:
            self.reason.configure(text=why+"   /   "+Path(data["path"]).name)
        results = []
        for i,b in enumerate(data["signals"][0]["bands"]):
            if not b or b.get("excluded"):
                continue
            value = f"{b['level']:.2f} dBFS" if b["detected"] else decision(b)
            results.append(("f" if not i else "2f")+"   "+value)
        self.reading.configure(text="      ".join(results))

    def apply(self):
        if self.result and not self.running:
            self.app.show_audio(self.result)
            self.app.invalidate()
            self.destroy()

    def close(self):
        if self.running:
            self.cancelled.set()
            self.mode.configure(text="正在取消…")
        else:
            self.destroy()

    def destroy(self):
        self.cancelled.set()
        if self.timer is not None:
            self.after_cancel(self.timer)
        super().destroy()
