"""识别设定频率附近的持续窄带谱线，不推断声源。"""
from functools import lru_cache

import numpy as np
from sklearn.ensemble import RandomForestClassifier

METHOD = "RF-sim-dual-v2"
OFFSETS = np.arange(-15, 16)


def descriptors(spectra):
    """末两维为时间帧、频点。所有特征都是相对量。"""
    levels = 20 * np.log10(np.maximum(spectra, 1e-15))
    center = levels[..., 15]
    floor = np.median(levels[..., abs(OFFSETS) >= 5], axis=-1)
    contrast = center - floor
    side = levels[..., [13, 14, 16, 17]]
    sharpness = center - side.max(axis=-1)
    return np.stack((np.median(contrast, axis=-1),
                     np.percentile(contrast, 20, axis=-1),
                     np.median(sharpness, axis=-1),
                     np.mean(sharpness > 0, axis=-1),
                     np.median(abs(center - np.median(center, axis=-1, keepdims=True)), axis=-1)),
                    axis=-1)


@lru_cache(maxsize=1)
def classifier():
    # 模拟移到零频后的复信号。特征按频点定义，0.5 秒窗间隔 2 Hz，
    # 同一组归一化频偏在 2 秒窗上对应四分之一的实际频偏。
    rng = np.random.default_rng(42)
    t = np.arange(64) / 128
    rows, labels = [], []
    for _ in range(16):
        shape = (128, 4, len(t))
        noise = rng.normal(size=shape) + 1j * rng.normal(size=shape)
        kind = np.arange(128) % 4
        # 两组持续目标，一组邻频干扰，一组纯噪声或短脉冲。
        offset = rng.uniform(-0.6, 0.6, len(kind))
        offset[kind == 2] = rng.choice([-1, 1], 32) * rng.uniform(2, 8, 32)
        amp = 10 ** rng.uniform(-0.3, 2.5, (128, 1, 1))
        phase = rng.uniform(0, 2*np.pi, (128, 4, 1))
        tone = amp * np.exp(1j * (2*np.pi * offset[:, None, None] * t + phase))
        tone[kind == 3, 1:] = 0
        tone[3::8, 0] = 0
        spectrum = np.fft.fft((noise + tone) * np.hanning(len(t)), axis=-1)
        rows.append(descriptors(abs(spectrum[..., OFFSETS])))
        labels.extend(kind < 2)
    return RandomForestClassifier(n_estimators=80, max_depth=8, random_state=42,
                                  n_jobs=1).fit(np.vstack(rows), labels)


def extract(samples, rate, target, seconds=.5, *, complex_bins=False):
    """对每个声道独立计算峰值幅度，比值使用同一声道。"""
    if target + 30 >= rate / 2:
        return None
    size = round(rate * seconds)
    window = np.hanning(size)
    nearest = round(target * size / rate)
    residual = target - nearest * rate / size
    kernel = window * np.exp(-2j * np.pi * residual * np.arange(size) / rate)
    unit = 2 ** (8 * samples.dtype.itemsize - 1) if samples.dtype.kind in "iu" else 1
    spectra = []
    for i in range(0, len(samples) - size + 1, size):
        frame = samples[i:i+size].astype(float)
        frame -= frame.mean(axis=0)
        fft = np.fft.fft(frame * kernel[:, None], axis=0)
        spectra.append(fft[nearest + OFFSETS] * (2 / (unit * window.sum())))
    result = np.array(spectra).transpose(2, 0, 1)
    return result if complex_bins else abs(result)


def evidence(data, use_ai=True):
    """每个频点的幅度、相对邻域的突出度和跨帧局部峰占比。"""
    row = descriptors(data)
    amplitude = float(np.median(data[:, 15]))
    return dict(level=float(20*np.log10(amplitude)) if amplitude > 0 else None,
                contrast=float(row[0]), peak_fraction=float(row[3]), frames=len(data),
                detected=bool(amplitude > 0 and (classifier().predict([row])[0] if use_ai else row[0] >= 15)))


def decision(band):
    if band is None:
        return "带宽不足"
    if band.get("excluded"):
        return "未测量"
    if band.get("review"):
        return "待复核"
    return "检出" if band["detected"] else "未检出"


def recognize(samples, rate, freq, *, use_ai=True):
    if samples.ndim == 1:
        samples = samples[:, None]
    bands = [extract(samples, rate, f) for f in (freq, 2 * freq)]
    available = [b for b in bands if b is not None]
    if not available:
        return {"channel": None, "bands": [None, None], "difference": None}
    # 选目标突出度最高的声道，不混合相位可能相反的左右声道。
    features = [descriptors(b) for b in available]
    ch = int(np.argmax(np.max([row[:, 0] for row in features], axis=0)))
    result = []
    for multiple, data in enumerate(available, 1):
        band = evidence(data[ch], use_ai)
        band.update(long=None, review=False)
        # 长窗至少需要三个不重叠观测，不跨越所选时间段边界。
        if len(samples) >= 6 * rate:
            long_data = extract(samples[:, ch:ch+1], rate, multiple*freq, seconds=2)
            long = evidence(long_data[0], use_ai)
            # 长窗只补充证据，不替换短窗的定量读数或改变幅度比。
            long["persistent"] = long["peak_fraction"] >= .75
            band["long"] = long
            band["review"] = not band["detected"] and long["detected"] and long["persistent"]
        result.append(band)
    if len(result) == 1:
        result.append(None)
    diff = None
    if all(b and b["detected"] for b in result):
        diff = result[1]["level"] - result[0]["level"]
    return dict(channel=ch+1, bands=result, difference=diff)
