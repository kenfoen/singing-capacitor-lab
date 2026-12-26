"""固定驱动频率下的候选稳定时间窗，时间单位为秒。"""
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from sklearn.ensemble import IsolationForest
from signal_model import METHOD, recognize


def features(samples, rate, freq):
    size = round(rate * 0.5)
    step = round(rate * 0.25)
    bins = np.fft.rfftfreq(size, 1 / rate)
    bands = []
    for target in (freq, 2 * freq):
        if target >= rate / 2 - 6:
            continue
        distance = abs(bins - target)
        nearby = (distance >= 12) & (distance <= 100) & (bins > 10)
        for other in (freq, 2 * freq):
            nearby &= abs(bins - other) > 10
        bands.append((distance <= rate / size * 0.51, nearby))
    taper = np.hanning(size)[:, None]
    rows = []
    for start in range(0, len(samples) - size + 1, step):
        frame = samples[start:start + size].astype(float)
        if samples.dtype.kind == "u":
            frame -= 128
        if not np.isfinite(frame).all():
            raise ValueError("录音含无效样点")
        frame -= frame.mean(axis=0)
        spectrum = abs(np.fft.rfft(frame * taper, axis=0))
        levels = 20 * np.log10(np.maximum(spectrum, 1e-14))
        contrasts, peaks = [], []
        for core, noise in bands:
            peak = levels[core].max(axis=0)
            contrasts.append(peak - np.median(levels[noise], axis=0))
            peaks.append(peak)
        rows.append((np.max(contrasts), np.max(peaks), np.median(levels),
                     *np.max(contrasts, axis=1), *np.max(peaks, axis=1)))
    return np.array(rows), step / rate, size / rate


def analyze_legacy(path, freq, *, use_ai=True):
    path, rate, samples = load_audio(path,freq)
    matrix, step, width = features(samples, rate, freq)
    valid, scores = screen(matrix, use_ai)
    segments, anomaly = intervals(valid, scores, step, width)
    # 分数只在同一段录音内部比较，不作为置信概率。
    recommended = int(np.argmin(anomaly)) if anomaly else None
    if segments and not use_ai:
        recommended = int(np.argmax([b-a for a,b in segments]))
    # 无候选段时仍分析整段，避免把选段失败直接解释为没有信号。
    signals = [recognize(samples[round(a*rate):round(b*rate)], rate, freq, use_ai=use_ai)
               for a, b in segments] or [recognize(samples, rate, freq, use_ai=use_ai)]
    return dict(path=str(path.resolve()), rate=int(rate), duration=round(len(samples) / rate, 3),
                freq=freq, segments=segments, method="IsolationForest-v1" if use_ai else "rule",
                signals=signals, signal_method=METHOD if use_ai else "rule",
                anomaly=anomaly, recommended=recommended, selected=recommended)


def screen(matrix, use_ai=True):
    contrast, peak, background = matrix[:, :3].T
    # 只学习变化幅度和底噪，避免把持续的低电压平台当成异常。
    changes = abs(np.diff(matrix[:, :3], axis=0))
    local = np.maximum(np.vstack([changes[0], changes]), np.vstack([changes, changes[-1]]))
    def sides(series):
        padded = np.pad(series, 4, mode="edge")
        windows = np.lib.stride_tricks.sliding_window_view(padded, 9)
        return np.median(windows[:, :4], axis=1), np.median(windows[:, 5:], axis=1)

    left, right = sides(peak)
    shift = abs(left - right)
    # 偏置改变时较弱的基频也可能跳变，单看最强谱峰会漏掉切换。
    for strength, amplitude in zip(*np.split(matrix[:, 3:].T, 2)):
        left, right = sides(amplitude)
        reliable = np.maximum(*sides(strength)) >= 18
        shift = np.maximum(shift, np.where(reliable, abs(left - right), 0))
    inputs = np.column_stack((local, background, shift))
    if not use_ai:
        return (contrast >= 15) & (shift < 2.5), np.zeros(len(matrix))
    model = IsolationForest(n_estimators=100, random_state=42, n_jobs=1)
    scores = -model.fit(inputs).score_samples(inputs)
    # 谱峰突出程度为物理筛选条件，孤立森林分数用于剔除异常帧。
    valid = (contrast >= 15) & (scores < 0.63) & (shift < 2.5)
    return valid, scores


def intervals(valid, scores, step, width):
    edges = np.flatnonzero(np.diff(np.r_[False, valid, False].astype(int)))
    segments = []
    anomaly = []
    for begin, end in edges.reshape(-1, 2):
        start = begin * step
        stop = (end - 1) * step + width
        if stop - start >= 1.5:
            segments.append([round(float(start), 3), round(float(stop), 3)])
            anomaly.append(float(np.mean(scores[begin:end])))
    return segments, anomaly


def load_audio(path, freq):
    path = Path(path)
    if path.stat().st_size > 256 * 1024 ** 2:
        raise ValueError("请选择不超过 256 MB 的 WAV 文件")
    rate, samples = wavfile.read(path)
    if rate < 1000 or not 20 <= freq < rate / 2 - 6:
        raise ValueError("请检查设定频率，需在 20 Hz 至采样率一半以下，并留出 6 Hz 余量")
    if len(samples) < rate * 3:
        raise ValueError("请导入至少 3 秒的录音")
    if samples.ndim == 1:
        samples = samples[:, None]
    return path, rate, samples


def narrow_features(samples,rate,freq):
    """与旧版同一时间栅格和谱峰规则，只计算需要的邻域统计量。"""
    size,hop = rate//2,rate//4
    bins = np.fft.rfftfreq(size,1/rate)
    bands = []
    for target in (freq,2*freq):
        if target>=rate/2-6:
            continue
        delta = abs(bins-target)
        noise = (delta>=12)&(delta<=100)&(bins>10)
        for f in (freq,2*freq):
            noise &= abs(bins-f)>10
        bands.append((np.flatnonzero(delta<=1.02),np.flatnonzero(noise)))
    taper = np.hanning(size)
    frames = np.lib.stride_tricks.sliding_window_view(samples,size,axis=0)[::hop]
    rows = []
    chunk = max(1,512000//(size*samples.shape[1]))
    for i in range(0,len(frames),chunk):
        x = frames[i:i+chunk].astype(float)
        if samples.dtype.kind=="f" and not np.isfinite(x).all():
            raise ValueError("录音含无效样点")
        x -= x.mean(axis=2,keepdims=True)
        spectrum = np.fft.rfft(x*taper,axis=-1)
        contrasts,peaks = [],[]
        def levels(idx):
            return 20*np.log10(np.maximum(abs(spectrum[:,:,idx]),1e-14))
        for core,noise in bands:
            peak = levels(core).max(axis=-1)
            contrasts.append((peak-np.median(levels(noise),axis=-1)).max(axis=1))
            peaks.append(peak.max(axis=1))
        rows.append(np.column_stack((np.max(contrasts,axis=0),np.max(peaks,axis=0),
                                     np.zeros(len(x)),*contrasts,*peaks)))
    return np.vstack(rows),.25,.5


def analyze(path,freq,*,use_ai=True):
    """默认使用预训练相干分类器，旧规则和旧版模型另保留供对照。"""
    if not use_ai:
        return analyze_legacy(path,freq,use_ai=False)
    import coherent
    path,rate,samples = load_audio(path,freq)
    if rate%coherent.FS:
        return analyze_legacy(path,freq)
    samples = coherent.mono_if_identical(samples)
    matrix,step,width = narrow_features(samples,rate,freq)
    valid,_ = screen(matrix,False)
    spans,_ = intervals(valid,np.zeros(len(valid)),step,width)
    results = [coherent.analyze_clip(samples[round(a*rate):round(b*rate)],rate,freq)
               for a,b in spans] or [coherent.analyze_clip(samples,rate,freq)]
    # 同等检出条件下优先更长、连续观测更充分的片段。
    penalties = []
    for (a,b),result in zip(spans,results):
        strength = max((band["score"] if band["detected"] else 0.
                        for band in result["bands"] if band),default=0.)
        penalties.append(1-strength*min(1.,(b-a)/8))
    best = int(np.argmin(penalties)) if penalties and min(penalties)<1 else None
    return dict(path=str(path.resolve()),rate=int(rate),duration=round(len(samples)/rate,3),
                freq=freq,segments=spans,method="Stable-Sync-v1",signals=results,
                signal_method=coherent.METHOD,anomaly=penalties,recommended=best,selected=(best or 0) if spans else None)
