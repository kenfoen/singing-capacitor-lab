"""目标频率同步解调和相干谱线识别。输入为录音数字量，输出为峰值 dBFS。"""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

METHOD = "Sync-GB-v1"
WEIGHTS = Path(__file__).with_name("coherent_model.json")
BRIEF = WEIGHTS.with_name("one_second_model.json")
BRIEF_METHOD = "Sync-1s-v1"
FS = 100                 # 解调后每秒保留 100 个复数采样点
FEATURES = ("full_db", "offset_bins", "near_db", "phase", "median_db",
            "persistent", "consistency_db", "weak_db", "short_peak", "variation_db",
            "long_db", "long_peak", "duration", "side_shape", "center_db")


def mono_if_identical(raw):
    if raw.ndim == 1:
        return raw[:, None]
    if raw.shape[1] == 2 and np.array_equal(raw[:,0], raw[:,1]):
        return np.ascontiguousarray(raw[:, :1])
    return raw


def project(raw, rate, targets):
    """按 10 ms 积分。每块内用局部振荡器，块间补偿相位，支持非整数频率。"""
    if rate<1000 or rate % FS:
        raise ValueError("同步解调需要采样率为 100 Hz 的整数倍")
    if len(raw)<4*(rate//FS):
        raise ValueError("录音过短")
    if raw.ndim == 1:
        raw = raw[:,None]
    if raw.dtype.kind == "f" and not np.isfinite(raw).all():
        raise ValueError("录音含无效样点")
    size = rate//FS
    blocks = len(raw)//size
    x = raw[:blocks*size].reshape(blocks,size,-1)
    unit = 2**(raw.itemsize*8-1) if raw.dtype.kind in "iu" else 1
    freqs = np.asarray(targets,float)
    # 四段三次 B 样条低通，响应近似 sinc⁴。先滤波再抽取，防止强基频折叠到倍频。
    u = (np.arange(size)+.5)/size
    taper = np.stack([u**3, 4-6*(1-u)**2+3*(1-u)**3,
                      4-6*u**2+3*u**3, (1-u)**3])/6
    osc = np.exp(-2j*np.pi*freqs[:,None]*np.arange(4*size)/rate)
    osc = osc.reshape(len(freqs),4,size)*taper
    kernels = np.ascontiguousarray(np.vstack([osc.real,osc.imag]))
    z = np.einsum("ntc,kjt->kjcn",x,kernels)
    if raw.dtype.kind == "u":
        z -= 128*kernels.sum(axis=-1)[:,:,None,None]
    total = sum(z[:,j,:,j:j+blocks-3] for j in range(4))
    a,b = np.split(total,2)
    phase = np.exp(-2j*np.pi*(freqs % FS)[:,None]*np.arange(blocks-3)/FS)
    values = (a+1j*b)*phase[:,None,:]*(2/(size*unit))
    # 边界只取本段内部信息，不能借用相邻电压档的样点。
    return np.pad(values,((0,0),(0,0),(2,1)),mode="edge")


def db(value):
    return 20*np.log10(np.maximum(value,1e-16))


def frame_stats(data, size):
    n = data.shape[1]//size
    frames = data[:,:n*size].reshape(len(data),n,size)
    w = np.hanning(size)
    bands = abs(np.fft.fft(frames*w,axis=2)[:,:,np.arange(-15,16)])/w.sum()
    levels = db(bands)
    center = levels[:,:,15]
    contrast = center-np.median(levels[:,:,np.abs(np.arange(-15,16))>=5],axis=-1)
    sharp = center-levels[:,:,[13,14,16,17]].max(axis=-1)
    return (np.median(contrast,axis=1), np.mean(sharp>0,axis=1),
            db(np.median(bands[:,:,15],axis=1)), np.percentile(contrast,20,axis=1),
            np.median(abs(center-np.median(center,axis=1,keepdims=True)),axis=1))


def robust_level(data,offset,near_tone):
    """以相邻复采样差估计局部噪声，减小高噪声短片的权重。"""
    n = data.shape[1]
    frames = n//25
    cut = frames*25
    pieces = data[:,:cut].reshape(-1,frames,25)
    noise = np.mean(abs(np.diff(pieces,axis=2))**2,axis=-1)
    # 权重只依赖局部波动，限制权重上限，避免把数字零放大。
    # 低四分位代表较安静的底噪，不受后半程持续增噪主导。
    reference = np.quantile(noise,.25,axis=1,keepdims=True)
    ref = np.maximum(reference*2,noise.mean(axis=1,keepdims=True)*.0025)
    weights = np.minimum(1,(ref+1e-32)/(noise+1e-32))
    w = np.repeat(weights,25,axis=1)
    if cut<n:
        w = np.pad(w,((0,0),(0,n-cut)),mode="edge")
    # 检查到明显邻频时抑制谱泄漏。
    w[near_tone] = np.hanning(n)
    # 突发噪声可能拖偏原峰位，用抑制干扰后的谱峰再估一次频偏。
    adjust = (weights.min(axis=1)<.25)&~near_tone
    shift = offset.copy()
    if np.any(adjust):
        spectrum = abs(np.fft.fft((data*w)[adjust],n=4*n,axis=1))
        radius = max(1,round(n/FS))
        indices = np.arange(-radius,radius+1)
        peak = indices[spectrum[:,indices].argmax(axis=1)]
        a,b,d = db(spectrum[np.arange(len(peak))[:,None],peak[:,None]+[-1,0,1]]).T
        frac = np.clip((d-a)/(2*np.maximum(2*b-a-d,1e-8)),-.5,.5)
        shift[adjust] = (peak+frac)*FS/(4*n)
    carrier = np.exp((-2j*np.pi/FS)*shift[:,None]*np.arange(n))
    return db(abs((data*w*carrier).sum(axis=1))/w.sum(axis=1)),shift


def describe(data):
    """每行一个 1–8 秒复基带片段。频移搜索及同相累积均只在该段内进行。"""
    count,n = data.shape
    duration = n/FS
    # 压低偶发宽带冲击。对稳定的单频信号不进行幅度压缩。
    magnitude = abs(data)
    cap = 4*np.quantile(magnitude,.85,axis=1,keepdims=True)
    cap = np.maximum(cap,np.sqrt(np.mean(magnitude**2,axis=1,keepdims=True)))
    cap = np.maximum(cap,1e-16)
    clean = data * (cap/np.maximum(cap,magnitude))
    short = frame_stats(clean,50)
    long = frame_stats(clean,200) if n>=200 else short
    # 长窗内插谱。限制搜索区防止把 ±1 Hz 邻频的主峰作为目标。
    w = np.hanning(n)
    step = 1/(duration*4)
    radius = max(1,round(.25/step))
    fft = abs(np.fft.fft(clean*w,n=4*n,axis=1))/w.sum()
    idx = np.arange(-radius,radius+1)
    peak = idx[np.argmax(fft[:,idx],axis=1)]
    left,top,right = db(fft[np.arange(count)[:,None],peak[:,None]+[-1,0,1]]).T
    bend = np.maximum(2*top-left-right,1e-8)
    shift = np.clip((right-left)/(2*bend),-.5,.5)
    offset = (peak+shift)*step
    height = top + .25*(right-left)*shift
    # 邻近谱峰与噪声底分开统计。噪声底跳过主瓣。
    k = np.arange(4,round(15*duration)+1)*4
    floor = np.median(db(fft[:,np.r_[-k,k]]),axis=1)
    j = np.arange(max(3,round(.48/step)),round(3.5/step)+1)
    nearby = db(fft[:,np.r_[-j,j]].max(axis=1))
    demod = clean * np.exp((-2j*np.pi/FS)*offset[:,None]*np.arange(n))
    m = n//25
    pieces = demod[:,:m*25].reshape(count,m,25).mean(axis=2)
    coherence = abs(pieces.sum(axis=1))/np.maximum(abs(pieces).sum(axis=1),1e-16)
    phasor = demod.mean(axis=1)
    aligned = (pieces*np.conj(phasor)[:,None]).real>0
    central = db(abs(phasor))
    gap = abs(height-central)
    # 用相同物理估计器测量两条谱线，不从分类分数推算幅度。
    estimate,refined = robust_level(data,offset,(height-nearby<8)&(nearby-floor>=15)&(duration>=3))
    values = np.column_stack([height-floor,abs(offset)*duration,height-nearby,coherence,
                              short[0],aligned.mean(axis=1),gap,short[3],short[1],
                              short[4],long[0],long[1],np.full(count,duration),bend,
                              db(fft[:,0])-floor])
    return np.clip(values,-60,90), estimate, refined, short, long


@lru_cache(maxsize=1)
def weights():
    data = json.loads(WEIGHTS.read_text(encoding="utf-8"))
    if data["method"] != METHOD or data["features"] != list(FEATURES):
        raise ValueError("谱线模型与代码版本不一致，请重新训练")
    return data["base"], np.asarray(data["trees"],float), data["cutoff"]


@lru_cache(maxsize=1)
def brief_weights():
    data = json.loads(BRIEF.read_text(encoding="utf-8"))
    if data["method"]!=BRIEF_METHOD or data["features"]!=list(FEATURES):
        raise ValueError("一秒谱线模型与代码不匹配")
    return data["base"],np.asarray(data["trees"],float),data["cutoff"]


def probability(matrix, model=None):
    """同时遍历所有浅树。模型文件只包含特征、阈值和节点值。"""
    base,trees,_ = weights() if model is None else model
    x = matrix.astype(np.float32)
    tree_index = np.arange(len(trees))
    node = np.zeros((len(x),len(trees)),int)
    for _ in range(trees.shape[1].bit_length()-1):
        split = trees[tree_index,node]
        rows = x[np.arange(len(x))[:,None],split[:,:,0].astype(int)]
        node = node*2+1+(rows>split[:,:,1])
    return 1/(1+np.exp(-(base+trees[tree_index,node,2].sum(axis=1))))


def classify(features,level):
    # 旧模型只训练过 1.5 秒以上的窗，不能直接外推到 1 秒。
    scores = probability(features,brief_weights() if np.all(features[:,12]==1) else None)
    # 数值零附近的舍入残差没有物理意义。
    scores[level < -200] = 0
    return scores


def analyze_clip(raw,rate,freq,*,one_second=False):
    """每个声道分别判定，长段分成长度相近的子段，避免单次突发主导结论。"""
    raw = mono_if_identical(raw)
    targets = [f for f in (freq,2*freq) if f+30<rate/2]
    if not targets:
        return dict(channel=None,bands=[None,None],difference=None)
    if len(raw)<1.5*rate and not (one_second and len(raw)==rate):
        raise ValueError("选段至少需要 1.5 秒")
    blocks = (len(raw)+8*rate-1)//(8*rate)
    length = len(raw)//(blocks*(rate//FS))
    n = length*(rate//FS)
    parts = []
    for i in range(blocks):
        parts.append(project(raw[i*n:(i+1)*n],rate,targets))
    data = np.stack(parts,axis=2)
    shape = data.shape[:3]
    inputs,level,offset,short,long = describe(data.reshape(-1,length))
    score = classify(inputs,level).reshape(shape)
    # 合成验证集的短段误报更高，单次短观测要求更强证据。
    cutoff = max(weights()[2],.90) if length<4*FS else weights()[2]
    if length==FS:
        cutoff = brief_weights()[2]
    # 用同一个实际声道测量两条谱线，避免立体声相消或跨声道相除。
    ch = int(np.argmax(np.max(np.median(score,axis=2),axis=0)))
    def channel(values):
        return np.median(values.reshape(shape)[:,ch],axis=1)
    def measurement(stats,j,size):
        value = float(channel(stats[2])[j])
        return dict(level=value if value>=-200 else None,contrast=float(channel(stats[0])[j]),
                    peak_fraction=float(channel(stats[1])[j]),frames=(length//size)*blocks)
    bands = []
    for j in range(len(targets)):
        s = score[j,ch]
        value = float(channel(level)[j])
        eligible = (s>=cutoff)&(abs(offset.reshape(shape)[j,ch])<=.27)
        detected = bool(value>=-200 and np.mean(eligible)>=2/3)
        review = bool(not detected and value>=-200 and (np.median(s)>=.35 or np.any(s>=cutoff)))
        band = measurement(short,j,50)
        band.update(short_level=band["level"],level=value if value>=-200 else None,
                    detected=detected,review=review,score=float(np.median(s)),
                    offset=float(channel(offset)[j]),blocks=blocks,long=None)
        if length>=200:
            band["long"] = measurement(long,j,200)
        bands.append(band)
    if len(bands)<2:
        bands.append(None)
    diff = None
    if all(b and b["detected"] for b in bands):
        diff = bands[1]["level"]-bands[0]["level"]
    return dict(channel=ch+1,bands=bands,difference=diff)
