"""黑白实验图，图形缓存只在内存中存在。"""
import tkinter as tk
from tkinter import ttk
from queue import Queue
from threading import Thread
from pathlib import Path

FONT = "Microsoft YaHei UI"


def envelope(x, count):
    import numpy as np
    starts = np.linspace(0, len(x), min(count, len(x)), endpoint=False, dtype=int)
    return np.minimum.reduceat(x, starts), np.maximum.reduceat(x, starts)


def preview(audio, index):
    import numpy as np
    from scipy.io.wavfile import read
    path = Path(audio["path"])
    if path.stat().st_size > 256 * 1024**2:
        raise ValueError("录音过大")
    fs, raw = read(path)
    if fs != audio["rate"] or abs(len(raw)/fs - audio["duration"]) > .002:
        raise ValueError("录音已变化，请重新导入")
    ch = audio["signals"][index]["channel"] or 1
    if raw.ndim > 1:
        raw = raw[:, ch-1]
    size = round(fs*.5)
    offset = 128 if raw.dtype.kind == "u" else 0
    scale = 2**(8*raw.itemsize-1) if raw.dtype.kind in "iu" else 1
    low, high = envelope(raw, 4096)
    wave = (np.array([low, high], float)-offset)/scale
    start, end = audio["segments"][index] if audio["segments"] else (0, audio["duration"])
    x = raw[round(start*fs):round(end*fs)]
    # 长录音均匀抽取至多 128 个完整窗，保证图形缓存大小有界。
    n = len(x)//size
    frames = np.linspace(0, n-1, min(n,128), dtype=int)
    window = np.hanning(size)
    spectra = []
    for i in frames:
        segment = x[i*size:(i+1)*size].astype(float)
        spectra.append(abs(np.fft.rfft((segment-segment.mean())*window)))
    amp = np.median(spectra, axis=0) * 2 / (scale*window.sum())
    return wave, np.fft.rfftfreq(size, 1/fs), 20*np.log10(np.maximum(amp, 1e-10)), ch


def text(c, x, y, value, anchor="center", bold=False, size=9, color="black"):
    c.create_text(x, y, text=value, anchor=anchor, fill=color,
                  font=(FONT, size, "bold" if bold else "normal"))


def plot_canvas(parent, height):
    return tk.Canvas(parent, bg="white", highlightthickness=0, width=1, height=height)


class AudioPlots(tk.Frame):
    def __init__(self, parent, select):
        super().__init__(parent, bg="white")
        self.select = select
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=2)
        self.rowconfigure(3, weight=3)
        self.audio = self.data = None
        self.version = 0
        self.poll = None
        self.bind("<Destroy>", self.cancel_poll)
        self.message = ""
        def toolbar(row, title):
            bar = tk.Frame(self, bg="white")
            bar.grid(row=row, column=0, sticky="ew", pady=(6, 0))
            tk.Label(bar, text=title, bg="white", font=(FONT,12,"bold")).pack(side="left")
            return bar
        top = toolbar(0, "录音波形")
        self.meta = tk.Label(top, bg="white", font=(FONT,10))
        self.meta.pack(side="right")
        self.wave = plot_canvas(self, 135)
        self.wave.grid(row=1,column=0,sticky="nsew")
        lower = toolbar(2, "选区频谱")
        self.zoom = ttk.Combobox(lower, state="readonly", values=("全频段","基频 ±100 Hz","二倍频 ±100 Hz"), width=15)
        self.zoom.current(0)
        self.zoom.pack(side="right")
        self.cursor = tk.Label(lower, bg="white", font=(FONT,10))
        self.cursor.pack(side="right", padx=10)
        self.spectrum = plot_canvas(self, 185)
        self.spectrum.grid(row=3,column=0,sticky="nsew")
        self.wave.bind("<Button-1>", self.pick)
        self.wave.bind("<Configure>", self.draw_wave)
        self.spectrum.bind("<Configure>", self.draw_spectrum)
        self.zoom.bind("<<ComboboxSelected>>", self.draw_spectrum)
        self.spectrum.bind("<Motion>", self.hover)
        self.spectrum.bind("<Leave>", self.reset_cursor)
        self.bounds = None

    def cancel_poll(self, event=None):
        if self.poll is not None:
            self.after_cancel(self.poll)
            self.poll = None

    def display(self, audio):
        self.cancel_poll()
        self.version += 1
        token = self.version
        self.audio, self.data = audio, None
        self.meta.configure(text="")
        self.message = "计算中…" if audio else "输入驱动频率并导入 WAV"
        if not audio:
            self.zoom.current(0)
        self.draw_wave()
        self.draw_spectrum()
        if not audio:
            return
        if not audio.get("signals"):
            self.message = "请重新导入原始录音"
            self.draw_wave()
            return
        idx = audio.get("selected") or 0
        q = Queue()
        def work():
            try:
                q.put(preview(audio, idx))
            except OSError:
                q.put("原始录音不可读，请重新导入")
            except Exception as exc:
                q.put(str(exc))
        def receive():
            self.poll = None
            if token != self.version:
                return
            if q.empty():
                self.poll = self.after(40, receive)
                return
            data = q.get()
            if isinstance(data, str):
                self.message = data
            else:
                self.data = data
                best = audio.get("recommended")
                prefix = f"AI 推荐第 {best+1} 段    " if best is not None else (("待复核选区    " if audio.get("signal_method") else "人工选区    ") if audio.get("segments") else "全录音    ")
                if audio.get("adaptive"):
                    meta = audio["adaptive"]
                    prefix = f"自适应 {meta['seconds']} 秒    "
                self.meta.configure(text=prefix + f"声道 {data[3]}    {audio['rate']/1000:g} kHz    {audio['duration']:g} s")
            self.draw_wave()
            self.draw_spectrum()
        Thread(target=work,daemon=True).start()
        self.poll = self.after(40, receive)

    def pick(self, event):
        if not self.data:
            return
        t = (event.x-58)/max(1,self.wave.winfo_width()-78)*self.audio["duration"]
        for i,(a,b) in enumerate(self.audio["segments"]):
            if a <= t < b:
                self.select(i)
                break

    def draw_wave(self, event=None):
        c = self.wave
        c.delete("all")
        w,h = c.winfo_width()-78,c.winfo_height()-47
        if w < 50 or h < 40:
            return
        mid = 18+h/2
        c.create_rectangle(58,18,58+w,18+h)
        if not self.data:
            text(c,58+w/2,mid,self.message)
            return
        wave = self.data[0]
        peak = float(abs(wave).max()) or 1.
        text(c,50,18,"+1","e")
        text(c,50,mid,"0","e")
        text(c,50,18+h,"−1","e")
        text(c,5,6,"归一化","w")
        for i in range(6):
            x = 58+w*i/5
            text(c,x,h+33,f"{self.audio['duration']*i/5:.2f}" + (" s" if i==5 else ""), "e" if i==5 else "center")
        lo = envelope(wave[0],w)[0]
        hi = envelope(wave[1],w)[1]
        # 每列保留正负峰，细小信号不会因跳点采样而消失。
        for j,(a,b) in enumerate(zip(lo,hi)):
            x = 58+j*w/len(lo)
            c.create_line(x,mid-a*h/(2*peak),x,mid-b*h/(2*peak)-1)
        for i,(a,b) in enumerate(self.audio["segments"]):
            x,y = [58+w*v/self.audio["duration"] for v in (a,b)]
            active = i == self.audio["selected"]
            c.create_rectangle(x,17,y,18+h,width=2 if active else 1,dash=() if active else (4,4))
            c.create_rectangle(x,3,y,16,fill="black" if active else "white")
            if y-x>20:
                text(c,(x+y)/2,9,str(i+1),color="white" if active else "black",size=8)

    def reset_cursor(self,event=None):
        self.spectrum.delete("cross")
        self.cursor.configure(text="0.5 秒窗 · 中位幅度" if self.data else "")

    def hover(self,event):
        self.reset_cursor()
        if not self.bounds:
            return
        f,y,w,h = self.bounds
        if not 58 <= event.x <= 58+w or not 20 <= event.y <= 20+h:
            return
        i = min(len(f)-1,round((len(f)-1)*(event.x-58)/w))
        self.spectrum.create_line(event.x,20,event.x,20+h,dash=(3,3),tags="cross")
        self.cursor.configure(text=f"{f[i]:g} Hz    {y[i]:.1f} dBFS")

    def draw_spectrum(self,event=None):
        c = self.spectrum
        c.delete("all")
        self.reset_cursor()
        self.bounds = None
        w,h = c.winfo_width()-78,c.winfo_height()-53
        if w<50 or h<50:
            return
        c.create_rectangle(58,20,58+w,20+h)
        text(c,3,7,"dBFS","w")
        if not self.data:
            text(c,58+w/2,20+h/2,"选中时间段后显示频谱" if not self.audio else self.message)
            return
        import numpy as np
        _,freq,db,_ = self.data
        target = self.audio["freq"]
        mode = self.zoom.current()
        lo,hi = (max(0,mode*target-100),min(freq[-1],mode*target+100)) if mode else (0,freq[-1])
        if mode and mode*target>=freq[-1]:
            text(c,58+w/2,20+h/2,"目标频率超出采样带宽")
            return
        chosen = (freq>=lo)&(freq<=hi)
        f,y = freq[chosen],db[chosen]
        upper = max(-180,10*np.ceil((y.max()+4)/10))
        lower = max(-200,10*np.floor((np.percentile(y,1)-5)/10))
        lower = min(lower,upper-40)
        for i in range(5):
            py=20+h*i/4
            text(c,49,py,f"{upper-(upper-lower)*i/4:g}","e")
            if i in (1,2,3):
                c.create_line(58,py,58+w,py,dash=(1,9))
        for i in range(6):
            text(c,58+w*i/5,h+36,f"{lo+(hi-lo)*i/5:.0f}" + (" Hz" if i==5 else ""), "e" if i==5 else "center")
        def xx(v):
            return 58+w*(v-lo)/(hi-lo)
        if len(y)>w:
            # 每像素取最高谱峰，保留窄带峰值。
            buckets = np.linspace(0,len(y),w,endpoint=False,dtype=int)
            peaks = np.maximum.reduceat(y,buckets)
            indexes = np.repeat(np.arange(w),np.diff(np.r_[buckets,len(y)]))
            hits = np.flatnonzero(y==peaks[indexes])
            f = f[hits[np.r_[True,np.diff(indexes[hits])>0]]]
            y = peaks
        self.bounds = f,y,w,h
        coords = np.column_stack((np.linspace(58,58+w,len(y)),20+h*np.clip((upper-y)/(upper-lower),0,1)))
        c.create_line(*coords.ravel().tolist())
        last = -100
        for k in (1,2):
            pos=xx(k*target)
            if 58<=pos<=58+w:
                c.create_line(pos,20,pos,20+h,dash=(6,3),width=2)
                caption = ("f" if k==1 else "2f") + f"  {k*target:g} Hz"
                if pos-last>78:
                    text(c,max(102,min(14+w,pos)),9,caption,bold=True)
                last=pos

class ComparisonPlot(tk.Canvas):
    """横轴使用实际输入值，实测点不参与曲线绘制。"""
    def __init__(self, parent):
        super().__init__(parent, bg="white", width=1, height=195, highlightthickness=0)
        self.series = []
        self.bind("<Configure>", self.draw)

    def set_data(self, unit, ylabel, series):
        self.unit, self.ylabel, self.series = unit, ylabel, series
        self.draw()

    def clear(self):
        self.series = []
        self.delete("all")

    def draw(self, event=None):
        self.delete("all")
        if not self.series:
            return
        w,h = self.winfo_width()-115,self.winfo_height()-63
        if w<200 or h<50:
            return
        pairs = [(x,y) for _,_,data in self.series for x,y in data if y is not None]
        if not pairs:
            return
        xs,ys = zip(*pairs)
        xmin,xmax = min(xs),max(xs)
        ymin,ymax = min(ys),max(ys)
        if self.ylabel=="dB":
            ymin,ymax = min(ymin,0),max(ymax,0)
        dy = max(.1,ymax-ymin)
        ymin,ymax = ymin-.12*dy,ymax+.12*dy
        def px(x):
            return 70+(w-20)*((x-xmin)/(xmax-xmin) if xmax>xmin else .5)
        def py(y):
            return 33+h*(ymax-y)/(ymax-ymin)
        text(self,3,13,self.ylabel,"w",True)
        text(self,101+w,51+h,self.unit,"e")
        for j in range(5):
            value = ymin+(ymax-ymin)*j/4
            y = py(value)
            self.create_line(60,y,60+w,y,dash=(1,9))
            text(self,54,y,f"{value:.2f}","e")
        self.create_rectangle(60,33,60+w,33+h)
        if ymin<0<ymax:
            self.create_line(60,py(0),60+w,py(0))
        ticks = sorted(set(xs))
        if len(ticks)>8 or any(px(b)-px(a)<54 for a,b in zip(ticks,ticks[1:])):
            ticks = [xmin+(xmax-xmin)*i/5 for i in range(6)]
        for v in ticks:
            text(self,px(v),h+50,f"{v:.5g}","e" if v==xmax and xmax!=xmin else "center")
        def symbol(x,y,kind):
            if kind=="point":
                self.create_oval(x-4,y-4,x+4,y+4,fill="black")
            elif kind=="circle":
                self.create_oval(x-4,y-4,x+4,y+4,fill="white",width=2)
            elif kind=="cross":
                self.create_line(x-4,y-4,x+4,y+4,width=2)
                self.create_line(x-4,y+4,x+4,y-4,width=2)
        for i,(name,kind,data) in enumerate(self.series):
            x = 75+i*min(165,w/len(self.series))
            text(self,x+31,13,name,"w")
            if kind in ("point","circle","cross"):
                symbol(x+12,13,kind)
                for a,b in data:
                    if b is not None:
                        symbol(px(a),py(b),kind)
            else:
                style = dict(width=2 if kind=="solid" else 1,
                             dash={"solid":(),"dash":(7,4),"dot":(2,3)}[kind])
                self.create_line(x,13,x+25,13,**style)
                coords = [(px(a),py(b)) for a,b in sorted(data) if b is not None]
                if len(coords)>1:
                    self.create_line(*coords,**style)
                elif coords:
                    symbol(*coords,"circle")

    def model_data(self, m, detail):
        unit = "V" if m.mode==2 else "Vpp"
        x = m.test[:,0]
        if detail:
            self.set_data(unit,"dB",[
                ("物理残差","circle",list(zip(x,m.residuals))),
                ("修正后残差","cross",list(zip(x,m.residuals-m.corrections)))])
        elif m.mode==2:
            self.set_data(unit,"dBFS",[
                ("物理预测","circle",list(zip(x,m.predictions[:,1]))),
                ("修正预测","cross",list(zip(x,m.corrected))),
                ("验证读数","point",list(m.test))])
        else:
            import numpy as np
            grid = np.linspace(m.levels[0],m.levels[-1],100)
            preds = m.fit.predict(m.design(grid))
            base = m.intercept+m.slope*20*np.log10(grid)
            corrected = base+m.residual_fit.predict((m.design(grid)-m.center)/m.scale)
            self.set_data(unit,"dBFS",[
                ("物理模型","dash",list(zip(grid,base))),
                ("残差修正","solid",list(zip(grid,corrected))),
                ("普通回归","dot",list(zip(grid,preds))),
                ("验证读数","point",list(m.test))])
