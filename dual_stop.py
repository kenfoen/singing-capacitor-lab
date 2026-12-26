"""双频联合早停。只看当前前缀；不改变检出阈值、幅度估计器或 8 秒读数。"""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import coherent as c

MODEL = Path(__file__).with_name("dual_stop_model.json")
METHOD = "Dual-GB-v1"
TIMES = (4,5,6,7)
FEATURES = ("seconds","min_snr","min_near","min_coherence","min_half_snr",
            "min_detection","max_gap","max_phase","max_spread","max_peak",
            "max_half_diff","max_noise","max_offset","harmonic_gap",
            "tail_scatter","tail_phase","tail_noise","tail_worst",
            "last_second","last_two","imbalance","jump","change","risk_scale")


@lru_cache(maxsize=1)
def model():
    obj = json.loads(MODEL.read_text(encoding="utf-8"))
    if (obj["method"]!=METHOD or obj["source"]!=c.METHOD or obj["features"]!=list(FEATURES)
            or obj["times"]!=list(TIMES)):
        raise ValueError("双频停录模型与特征不匹配")
    return obj["base"],np.asarray(obj["trees"],float),obj["cutoffs"]


def tail_stats(z,level,offset):
    """首半秒只从稳定性检查中分离。最终读数仍包含开头。"""
    n = z.shape[1]
    t = n//c.FS
    aligned = z*np.exp((-2j*np.pi/c.FS)*offset[:,None]*np.arange(n))
    frames = aligned.reshape(len(z),2*t,-1)
    tail = frames[:,1:]
    phasors = tail.mean(axis=-1)
    dev = c.db(abs(phasors))-level[:,None]
    phase = np.angle(phasors*np.conj(phasors.mean(axis=1,keepdims=True)))
    noise = np.mean(abs(np.diff(tail,axis=-1))**2,axis=-1)
    ratio = np.max(noise,axis=1)/np.maximum(np.median(noise,axis=1),1e-30)
    return phasors,dev,phase,ratio


def features(z,x,level,offset):
    """每两行依次为 f 和 2f。只在局部稳定性诊断中分开首半秒。"""
    t = z.shape[1]//c.FS
    phasors,dev,phase,ratio = tail_stats(z,level,offset)
    last = abs(c.db(abs(phasors[:,-2:].mean(axis=1)))-level)
    recent = abs(c.db(abs(phasors[:,-4:].mean(axis=1)))-level)
    left,right = np.array_split(phasors,2,axis=1)
    drift = abs(c.db(abs(left.mean(axis=1)))-c.db(abs(right.mean(axis=1))))
    scatter = dev.std(axis=1)
    worst = abs(dev).max(axis=1)
    jumps = abs(np.diff(dev,axis=1)).max(axis=1)
    delta = abs(c.db(abs(phasors.mean(axis=1)))-level)
    gap = abs(offset[1::2]-2*offset[::2])
    scale = (recent+scatter/np.sqrt(8-t))*(8-t)/8
    low = x[:,[0,2,3,4,15]].reshape(-1,2,5).min(axis=1)
    high = x[:,[6,19,18,20,17,22,16]].reshape(-1,2,7).max(axis=1)
    variation = np.column_stack((scatter,abs(phase).max(axis=1),np.log10(1+ratio),worst,
                                 last,recent,drift,jumps,delta,scale))
    pair = np.column_stack((x[::2,12],low,high,gap,variation.reshape(-1,2,10).max(axis=1)))
    # 两条谱线都要可信，不能由较强的分量补偿较弱的分量。
    valid = ((x[:,15]>=.97)&(x[:,0]>=17)&(x[:,2]>=5)&(x[:,3]>=.88)&
             (abs(offset)<=.12)&(worst<=6)&(ratio<=30)&(abs(phase).max(axis=1)<=.9))
    gate = valid.reshape(-1,2).all(axis=1)&(gap<=.035)
    return pair,gate


def rapid_rule(z,x,level,offset):
    """快速双频检查。返回触发原因，不改写电平、频率或检出状态。"""
    t = z.shape[1]//c.FS
    if min(x[:,15])<.97 or min(x[:,3])<.90 or abs(offset[1]-2*offset[0])>.03:
        return None
    snr = min(x[:,0])
    # 对持续稳定的强信号，估计按当前趋势外推至 8 秒会产生的幅度差。
    # 半段差和半秒窗离散度都必须足够小。一秒窗不调用旧停录模型。
    if t<=4 and snr>=32 and (max(abs(offset))<=.04 or snr>=40):
        margin = (x[:,17]+2*x[:,18]/np.sqrt(t))*(8-t)/t
        if (max(margin)<=.20 and max(x[:,22])<=.45 and max(x[:,21])<=.12
                and max(x[:,20])<=.8):
            return "强信号稳定"
    # 起始噪声较大时，先确认半秒之后噪声已回落，两条谱线仍保持相干。
    if t<4 or max(x[:,22])<.5 or snr<19 or max(abs(offset))>.04:
        return None
    h,dev,phase,noise = tail_stats(z,level,offset)
    if max(np.log10(1+noise))>.45 or np.max(abs(phase))>.60:
        return None
    scatter = max(dev.std(axis=1))
    if t==7:
        return "起始噪声已回落" if scatter<=2.5 else None
    # 半秒幅度的协方差用于区分共同起伏和各谱线独立的随机扰动。
    variation = dev-dev.mean(axis=1,keepdims=True)
    if (snr<23 or scatter>1.8 or np.max(abs(phase))>.40
            or np.mean(variation[0]*variation[1])<.35):
        return None
    def mean_db(part):
        return c.db(abs(part.mean(axis=1)))
    if max(abs(mean_db(h)-level))>.45:
        return None
    # 去掉首半秒后剩下奇数个半秒窗。按整秒边界分段，中间窗归到后段。
    middle = h.shape[1]//2
    drift = max(abs(mean_db(h[:,:middle])-mean_db(h[:,middle:])))
    if ((drift<=.4 and max(abs(mean_db(h[:,-4:])-level))<=.4)
            or (t==6 and drift<=2.25 and max(abs(mean_db(h[:,-2:])-level))<=1.35)):
        return "双频变化一致，起始噪声已回落"
    return None


def release_gate(data,eligible):
    # 训练可观察边界附近的负例，实际释放时还要求相位稳定、两条频偏相互印证。
    return eligible & (data[...,FEATURES.index("tail_phase")]<=.30) & (
        data[...,FEATURES.index("harmonic_gap")]<=.01)


def evaluate(z,x,level,offset):
    t = z.shape[1]//c.FS
    params = model()
    data,gate = features(z,x,level,offset)
    # 共同漂移时仅核对倍频关系还不够。另给起始瞬态和近期变化分配经验余量。
    # 未录时长越长，越不能用一次好分数抵消这些不确定性。
    startup = data[0,FEATURES.index("change")]
    recent = data[0,FEATURES.index("last_second")]
    stable = startup*(8-t)<=.40 and (t==7 or recent*(8-t)/8<=.16)
    gate = release_gate(data,gate) & (np.max(abs(offset))<=.04) & stable
    score = float(c.probability(data,params)[0])
    threshold = params[2][TIMES.index(t)]
    return dict(score=score,threshold=threshold,eligible=bool(gate[0]),
                passed=bool(gate[0] and score>=threshold))
