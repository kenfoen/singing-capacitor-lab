"""单档定频测量。只使用已采集的前缀，提前停止只允许于强、稳定的阳性。"""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

import coherent as c
import dual_stop as dual

BASE_VERSION = "Stop-GB-v1"
VERSION = "Stop-GB-v2"
RAPID_VERSION = "Stop-GB-v3"
MODEL = Path(__file__).with_name("adaptive_model.json")
TARGETS = {"基频 + 二倍频":(0,1), "仅基频":(0,), "仅二倍频":(1,)}
BOTH = next(iter(TARGETS))
TIMES = tuple(range(2,9))
LIMIT = TIMES[-1]
DB_LIMIT = .5
HZ_LIMIT = .05
FEATURES = (*c.FEATURES,"detection_score","offset_hz","half_diff","spread","phase_spread",
            "worst_db","max_phase","noise_ratio","short_vs_integral")


@lru_cache(maxsize=1)
def model():
    obj = json.loads(MODEL.read_text(encoding="utf-8"))
    if (obj["method"]!=BASE_VERSION or obj["source"]!=c.METHOD or
            obj["features"]!=list(FEATURES)):
        raise ValueError("停录模型与谱线模型不匹配")
    return obj["base"],np.asarray(obj["trees"],float),obj["cutoffs"]


def describe(z):
    """z 每行是一个目标的复基带，特征只取当前整秒内的数据。"""
    n = z.shape[1]
    x,level,shift,short,_ = c.describe(z)
    probability = c.classify(x,level)
    aligned = z*np.exp(-2j*np.pi*shift[:,None]*np.arange(n)/c.FS)
    frames = aligned.reshape(len(z),-1,c.FS//2)
    phasors = frames.mean(axis=2)
    amplitude = c.db(abs(phasors))
    angle = np.angle(phasors*np.conj(phasors.mean(axis=1,keepdims=True)))
    halves = c.db(abs(aligned.reshape(len(z),2,-1).mean(axis=2)))
    noise = np.mean(abs(np.diff(frames,axis=-1))**2,axis=2)
    peak_noise = np.max(noise,axis=1)/np.maximum(np.median(noise,axis=1),1e-25)
    features = np.column_stack((x,probability,abs(shift),abs(halves[:,1]-halves[:,0]),
                                amplitude.std(axis=1),angle.std(axis=1),
                                np.max(abs(amplitude-level[:,None]),axis=1),
                                np.max(abs(angle),axis=1),np.log10(1+peak_noise),abs(short[2]-level)))
    # 一次孤立的噪声冲击只阻止早停。连续两个半秒窗同向偏离超过 3 dB
    # 才将整段标成幅度不稳，避免误伤已做过瞬态降权的读数。
    deviation = amplitude-level[:,None]
    above,below = deviation>3,deviation< -3
    sustained = np.any((above[:,1:]&above[:,:-1])|(below[:,1:]&below[:,:-1]),axis=1)
    return features,level,shift,sustained&unstable(features)


def guard(x):
    """信号未检出、邻频太强、半段变化或漂移明显时，禁止早停。"""
    return ((x[:,15]>=.97)&(x[:,16]<=.20)&(x[:,17]<=.55)&(x[:,20]<=1.5)&
            (x[:,21]<=.30)&(x[:,2]>=5)&(x[:,0]>=20)&(x[:,22]<=1.5))


def thresholds(x,cutoffs):
    """前四秒仅对高信噪比、低漂移的目标开放快速判读。"""
    t = x[:,12]
    # 线性漂移下，前后半段的幅度差乘 (8-t)/t，可估计当前和八秒均值之差。
    # 叠加半秒窗离散度惩罚。该量是经验筛选指标，不是统计置信限。
    margin = (x[:,17]+4*x[:,18]/np.sqrt(2*t))*(LIMIT-t)/t
    precise = ((t<=4)&(x[:,0]>=40)&(x[:,19]<=.020)&(x[:,18]<=.12)&
               (margin<=.20)&(x[:,22]<=.85)&(x[:,23]<=.1))
    regular = np.asarray(cutoffs)[np.minimum(t.astype(int)-2,len(cutoffs)-1)]
    return np.where(precise,.95,regular)


def assess(z):
    x,level,shift,step = describe(z)
    weights = model()
    score = c.probability(x,weights)
    cutoff = thresholds(x,weights[2])
    return guard(x)&(score>=cutoff),score,x,level,shift,cutoff,step


def validate(rate,freq,target=BOTH):
    if target not in TARGETS:
        raise ValueError("请选择测量分量")
    if rate<1000 or rate%100:
        raise ValueError("自适应测量需要 100 Hz 整数倍的采样率，如 44.1 或 48 kHz")
    if not 20<=freq or not (max(TARGETS[target])+1)*freq+30<rate/2:
        raise ValueError("所选频率超出录音带宽，请检查频率和单位")


def unstable(x):
    return (x[:,15]>=.97)&(x[:,0]>=25)&(x[:,20]>3)


def joint_check(z,x,level,offset):
    """距上限还有两秒或更多时，要求连续两次联合判定均达标。"""
    result = dual.evaluate(z,x,level,offset)
    t = z.shape[1]//c.FS
    result["candidate"] = result["passed"]
    if result["candidate"] and t<LIMIT-1:
        result["passed"] = False
        if t>dual.TIMES[0]:
            # 复现上一秒独立解调的右端点，单次 check 与逐秒 Session 结果相同。
            prev = z[:,:-c.FS].copy()
            prev[:,-1] = prev[:,-2]
            features,levels,shifts,step = describe(prev)
            if not step.any():
                result["passed"] = dual.evaluate(prev,features,levels,shifts)["passed"]
    return result


def check(raw,rate,freq,target=BOTH,*,joint=True,rapid=False):
    """按整秒检查第一声道。启用新版双频检查时可在第 1 秒判定。"""
    validate(rate,freq,target)
    rapid = rapid and joint and target==BOTH
    first = 1 if rapid else TIMES[0]
    if len(raw)%rate or not first<=len(raw)//rate<=LIMIT:
        raise ValueError(f"请按 {first} 至 8 整秒检查")
    t = len(raw)//rate
    if raw.ndim>1:
        raw = raw[:,0]
    selected = TARGETS[target]
    if raw.dtype.kind in "iu":
        bounds = np.iinfo(raw.dtype)
        clipped = np.any((raw==bounds.min)|(raw==bounds.max))
        zero = 128 if raw.dtype.kind=="u" else 0
    else:
        clipped = np.any(abs(raw)>=1.)
        zero = 0
    # 通过候选全零区查找连续静音，避免跨 100 ms 边界漏检。
    silent = raw==zero
    blank = False
    if silent.any():
        ends = np.flatnonzero(np.diff(silent,prepend=False,append=False))
        blank = np.any(ends[1::2]-ends[::2]>=rate//10)
    # 另一条强谱线突然跳变也可能意味着切档，单分量模式仍监测此类变化。
    targets = [f for f in (freq,2*freq) if f+30<rate/2]
    z = c.project(raw,rate,targets)[:,0]
    if t==1:
        x,level,offset,step = describe(z)
        good = np.zeros(2,dtype=bool)
        score = cutoff = None
    else:
        good,score,x,level,offset,cutoff,step = assess(z)
    jump = bool(unstable(x).any())
    # 基础路径保留原单分量判据。双频补充路径仍须通过输入质量和持续波动门槛。
    extra = fast = None
    if (joint and target==BOTH and t<LIMIT and not (clipped or blank or step.any())
            and not (good.all() and not jump)):
        if rapid:
            fast = dual.rapid_rule(z,x,level,offset)
        if not fast and t in dual.TIMES:
            extra = joint_check(z,x,level,offset)
    together = bool(extra and extra["passed"])
    good,x,level,offset = [v[list(selected)] for v in (good,x,level,offset)]
    if clipped:
        reason = "满幅样点，请降低增益复测"
    elif blank:
        reason = "存在连续静音，请复核输入"
    elif step.any():
        reason = "强谱线持续波动，请保持驱动不变后复测"
    elif fast:
        reason = fast
    elif t==1:
        reason = "首秒不足以确认，继续采集"
    elif together:
        reason = "双频联合判定通过，幅度与频偏稳定"
    elif extra and extra["candidate"]:
        reason = "双频初判稳定，继续一秒复查"
    elif jump:
        reason = "局部幅度波动，已延长观察"
    elif (x[:,15]<.97).any():
        reason = "等待目标谱线"
    elif not guard(x).all():
        reason = "幅度、相位或邻频尚不稳定"
    elif not good.all():
        reason = "等待更多稳定样本"
    else:
        reason = "所选分量均稳定"
    passed = (good & (not clipped and not blank and not jump))
    ready = bool(passed.all() or together or fast)
    return dict(seconds=t,ready=ready,done=ready or t==LIMIT,reason=reason,
                clipped=bool(clipped),blank=bool(blank),jump=jump,step=bool(step.any()),
                scores=score[list(selected)].tolist() if score is not None else [],
                cutoffs=cutoff[list(selected)].tolist() if 1<t<LIMIT else [],
                passed=(passed | ready).tolist(),individual=passed.tolist(),joint=extra,fast=fast,
                detection=x[:,15].tolist(),levels=level.tolist(),offsets=offset.tolist())


class Session:
    """流式会话。每次交付一秒，返回结束标志后不再请求输入。"""
    def __init__(self,rate,freq,target=BOTH,*,joint=True,rapid=False):
        validate(rate,freq,target)
        self.rate,self.freq,self.target = rate,freq,target
        self.joint = joint
        self.rapid = rapid and joint and target==BOTH
        self.trace = []
        self.frames = []
        self.done = False

    def push(self,block):
        if self.done:
            raise ValueError("本次测量已结束")
        if len(block)!=self.rate or block.ndim!=1:
            raise ValueError("每次需要一整秒单声道录音")
        self.frames.append(block.copy())
        if not self.rapid and len(self.frames)<TIMES[0]:
            return dict(seconds=1,done=False,reason="积累首个时间窗")
        row = check(self.samples,self.rate,self.freq,self.target,joint=self.joint,rapid=self.rapid)
        self.done = row["done"]
        self.trace.append(row)
        return row

    @property
    def samples(self):
        return np.concatenate(self.frames)

    def result(self):
        if not self.done:
            raise ValueError("测量尚未结束")
        out = c.analyze_clip(self.samples,self.rate,self.freq,one_second=self.rapid)
        return apply_quality(out,self.trace[-1],self.target)

    def audio(self,path,source,duration=None,wall_time=None):
        seconds = len(self.frames)
        meta = dict(target=self.target,source=source,seconds=seconds,limit=LIMIT,
                    reason=self.trace[-1]["reason"],trace=self.trace,wall_time=wall_time,
                    threshold=model()[2],early=seconds<LIMIT)
        if self.joint and self.target==BOTH:
            meta["joint_model"] = dual.METHOD
        version = RAPID_VERSION if self.rapid else VERSION if self.joint else BASE_VERSION
        return dict(path=str(Path(path).resolve()),rate=self.rate,duration=duration or seconds,
                    freq=self.freq,segments=[[0,seconds]],method=version,signals=[self.result()],
                    signal_method=c.BRIEF_METHOD if seconds==1 else c.METHOD,
                    anomaly=[],recommended=None,selected=0,adaptive=meta)


def apply_quality(out,state,target):
    for i,b in enumerate(out["bands"]):
        if b is None:
            continue
        if i not in TARGETS[target]:
            b.update(excluded=True,detected=False,review=False,level=None)
        elif state["clipped"] or state["blank"] or state["step"]:
            b.update(review=True,detected=False)
    if not all(b and b["detected"] for b in out["bands"]):
        out["difference"] = None
    return out


def compare(audio,raw):
    """决定已封存后才读取后续样点。差异超限时保留原读数供核查，禁止自动用于拟合。"""
    meta = audio["adaptive"]
    fs,freq,target = audio["rate"],audio["freq"],meta["target"]
    if len(raw)<LIMIT*fs:
        raise ValueError("对照测量要用满 8 秒。短录音请取消勾选对照选项")
    x = raw[:LIMIT*fs]
    state = check(x,fs,freq,target)
    full = apply_quality(c.analyze_clip(x,fs,freq),state,target)
    short = audio["signals"][0]
    pairs = []
    from signal_model import decision
    for i in TARGETS[target]:
        p,q = short["bands"][i],full["bands"][i]
        valid = p["detected"] and q["detected"]
        pairs.append(dict(part="基频" if i==0 else "二倍频",early_status=decision(p),
                          full_status=decision(q),early_level=p["level"] if p["detected"] else None,
                          full_level=q["level"] if q["detected"] else None,
                          full_offset=q["offset"] if q["detected"] else None,
                          amplitude=abs(p["level"]-q["level"]) if valid else None,
                          frequency=abs(p["offset"]-q["offset"]) if valid else None))
    if not meta["early"]:
        status = "未提前停止"
    elif any(p["amplitude"] is None for p in pairs):
        status = "8 秒未确认，待复核"
    elif any(p["amplitude"]>DB_LIMIT or p["frequency"]>HZ_LIMIT for p in pairs):
        status = "差异超限，待复核"
    else:
        status = "差异在容差内"
    if meta["early"] and status!="差异在容差内":
        for i in TARGETS[target]:
            short["bands"][i].update(review=True,detected=False)
        short["difference"] = None
    meta["comparison"] = dict(status=status,pairs=pairs,reason=state["reason"],
                              db_limit=DB_LIMIT,hz_limit=HZ_LIMIT)
    return audio


def comparing(second,decision_time):
    return dict(seconds=second,done=second==LIMIT,
                reason=f"已在第 {decision_time} 秒做出早停决定，继续采集至 8 秒供独立对照")


def replay(path,freq,target=BOTH,progress=None,cancel=None,paired=False,*,joint=True,rapid=False):
    """本地回放。原 WAV 不改写，决策器按秒读取第一声道。"""
    from scipy.io import wavfile
    if Path(path).stat().st_size>256*1024**2:
        raise ValueError("请选择不超过 256 MB 的录音")
    fs,x = wavfile.read(path)
    session = Session(fs,freq,target,joint=joint,rapid=rapid)
    first = 1 if session.rapid else TIMES[0]
    if len(x)<first*fs:
        raise ValueError(f"自适应回放至少需要 {first} 秒的单档录音")
    if x.ndim>1:
        x = x[:,0]
    for i in range(min(LIMIT,len(x)//fs)):
        if cancel is not None and cancel.is_set():
            return None
        state = session.push(x[i*fs:(i+1)*fs])
        if progress:
            progress(state)
        if session.done:
            break
    if cancel is not None and cancel.is_set():
        return None
    if not session.done:
        raise ValueError("录音结束前尚未满足早停条件，请使用完整 8 秒的单档录音复核")
    audio = session.audio(path,"WAV 回放",len(x)/fs)
    return compare(audio,x) if paired else audio
